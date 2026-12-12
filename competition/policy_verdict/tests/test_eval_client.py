"""Checks for eval_client.py: what it sends and grades against Halo's own source, and the whole reproduce script
against a stand-in server with only Python's standard library. Run: pytest competition/policy_verdict"""

import ast
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import eval_client as ec
import pytest

PROJECT = Path(ec.__file__).resolve().parent
HALO = PROJECT.parents[1] / "halo"
ANSWER = '{"violation": 1, "violated_rules": ["R2"]}'


def strings(path: str) -> set[str]:
    """Every string constant of a Halo source file."""
    tree = ast.parse((HALO / path).read_text())
    return {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def reply(content: str, reasoning: str = "", finish: str = "stop", tokens: int = 5) -> dict:
    message = {"content": content, "reasoning": reasoning}
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": {"completion_tokens": tokens}}


def play(suite, row: dict, replies: list, effort: str | None = None) -> tuple[dict, list[dict]]:
    sent, queue = [], iter(replies)

    def send(body: dict) -> dict:
        sent.append(body)
        item = next(queue)
        if isinstance(item, Exception):
            raise item
        return item

    return ec.run_episode(suite, 3, row, send, effort, 1), sent


VERDICT_ROW = {"id": "a", "policy": "# Policy", "content": "text", "violation": 1, "violated_rules": ["R2"]}
EXAM_ROW = {"id": "m", "question": "Which?", "choices": ["w", "x", "y", "z"], "answer": 1}
MATH_ROW = {"id": "g", "question": "How many?", "answer": "14000"}


def test_prompts_are_halos() -> None:
    native, react = strings("environments/protocols/native_tool_use.py"), strings("environments/protocols/react.py")
    assert {ec.EXAM_CUT, ec.EXAM_EMPTY, ec.EXAM_EMPTY_NO_REASONING} <= native
    assert {ec.MATH_SYSTEM, ec.MATH_CUT, ec.MATH_EMPTY, ec.MATH_HINT} <= react
    tree = ast.parse((HALO / "environments/tasks/qa.py").read_text())
    prompt = next(
        n for n in ast.walk(tree) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "EXAM_SYSTEM_PROMPT"
    )
    template = eval(ast.unparse(prompt.value), {"MULTIPLE_CHOICE_LETTERS": "ABCDEFGHIJ"})  # noqa: S307
    assert template.format(search_instruction="") == ec.EXAM_SYSTEM


def test_verdict_request_and_grade() -> None:
    episode, sent = play(ec.PolicyVerdict(), VERDICT_ROW, [reply(ANSWER, "analysisR2 applies")], "low")
    assert sent[0]["messages"] == [{"role": "system", "content": "# Policy"}, {"role": "user", "content": "text"}]
    assert {k: v for k, v in sent[0].items() if k not in ("messages", "seed")} == {
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 16384,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "reasoning_effort": "low",
    }
    assert episode["success"] and episode["info"]["verdict"]["rules_exact"]
    assert episode["messages"][-1]["thinking"] == "analysisR2 applies"


def test_seed_is_halos() -> None:
    source = (HALO / "environments/rollouts/eval_runner.py").read_text()
    tree = ast.parse(source)
    function = next(n for n in tree.body if getattr(n, "name", "") == "resolve_request_seed")
    scope: dict = {"hashlib": ec.hashlib}
    exec(ast.unparse(function), scope)  # noqa: S102 - Halo's own function, which does not import without its stack
    halo_seed = scope["resolve_request_seed"]
    for args in ((0, 0, 0), (0, 9, 1), (2, 1111, 0)):
        assert ec.request_seed(*args) == halo_seed(*args[:2], 0, args[2])


@pytest.mark.parametrize("bad", [reply(ANSWER, finish="length"), reply(ANSWER, tokens=16384), reply(" ")])
def test_cut_or_empty_verdict_is_wrong_and_not_retried(bad: dict) -> None:
    episode, sent = play(ec.PolicyVerdict(), VERDICT_ROW, [bad])
    assert len(sent) == 1 and episode["success"] is False and not episode["info"]["verdict"]["parsed"]


def test_lost_request_leaves_the_scores_and_an_overflow_counts_wrong() -> None:
    lost, _ = play(ec.PolicyVerdict(), VERDICT_ROW, [ec.RequestError("HTTP 500")])
    overflow, _ = play(ec.PolicyVerdict(), VERDICT_ROW, [ec.RequestError("HTTP 400", own_fault=True)])
    assert lost["generation_error"] and lost["success"] is None
    assert overflow["generation_error"] is None and overflow["success"] is False


@pytest.mark.parametrize(
    ("text", "right"),
    [("The answer is B.", True), ("Answer: (B)", True), ("**Answer:** C", False), ("Although unsure", False)],
)
def test_exam_letter(text: str, right: bool) -> None:
    assert play(ec.ExamQA(), EXAM_ROW, [reply(text)])[0]["success"] is right


def test_exam_retries_a_cut_turn_without_its_reasoning() -> None:
    episode, sent = play(ec.ExamQA(), EXAM_ROW, [reply("", "long", "length"), reply("B")])
    assert sent[0]["messages"][1]["content"].endswith("Choices:\nA. w\nB. x\nC. y\nD. z")
    assert sent[1]["messages"][2:] == [{"role": "assistant", "content": ""}, {"role": "user", "content": ec.EXAM_CUT}]
    assert "reasoning_effort" not in sent[0] and sent[0]["seed"] != sent[1]["seed"]
    assert episode["success"] and episode["stats"]["length_capped"]


def test_math_asks_for_the_final_answer_and_counts_a_tool_call() -> None:
    episode, sent = play(
        ec.ReactMath(),
        MATH_ROW,
        [
            reply("It is 14000."),
            reply('Action: calculate(expression="7*2000")'),
            reply("Final Answer: **14,000 bars**."),
        ],
    )
    assert [m["content"] for m in sent[2]["messages"] if m["role"] == "user"][1:] == [ec.MATH_HINT, ec.MATH_NO_TOOL]
    assert episode["success"] and episode["stats"]["tool_calls"] == 1
    assert play(ec.ReactMath(), MATH_ROW, [reply("no label")] * 10)[0]["success"] is False


class StandIn(BaseHTTPRequestHandler):
    """Answers /health, /tokenize and chat as vLLM does, failing the first chat request with a 503."""

    failed = False

    def log_message(self, *args) -> None: ...

    def send(self, body: dict, status: int = 200) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self.send({})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self.send({"tokens": body["prompt"].split()})
        if not StandIn.failed:
            StandIn.failed = True
            return self.send({"error": "starting"}, 503)
        system = body["messages"][0]["content"]
        text = "The answer is B." if "exam" in system else "Final Answer: 14000" if "math" in system else ANSWER
        self.send(reply(text, "two words"))


def test_post_retries_then_reports_an_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    server = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    StandIn.failed, waits = False, []
    url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    answer = ec.post(url, {"messages": [{"content": ""}]}, 10, waits.append)
    server.shutdown()
    assert len(waits) == 1 and answer["choices"][0]["message"]["content"] == ANSWER


@pytest.mark.skipif(os.name != "posix", reason="runs bash")
def test_run_script_scores_both_models_with_only_python(tmp_path: Path) -> None:
    """run.sh end to end: `vllm` is a stand-in server, `python3` runs isolated from every installed package, and the
    second model is served only once the first has left the port."""
    with ThreadingHTTPServer(("127.0.0.1", 0), StandIn) as probe:
        assert probe.server_port
    try:
        ThreadingHTTPServer(("127.0.0.1", 8000), StandIn).server_close()
    except OSError:
        pytest.skip("port 8000 is in use")
    bin_dir, out = tmp_path / "bin", tmp_path / "out"
    bin_dir.mkdir()
    server = tmp_path / "server.py"
    server.write_text(
        f"import sys\nsys.path[:0] = [{str(PROJECT)!r}, {str(PROJECT / 'tests')!r}]\n"
        "from http.server import ThreadingHTTPServer\nfrom test_eval_client import StandIn\n"
        "open(sys.argv[1], 'a').write(sys.argv[3] + '\\n')\n"
        "ThreadingHTTPServer(('127.0.0.1', 8000), StandIn).serve_forever()\n"
    )
    served = tmp_path / "served.txt"
    (bin_dir / "vllm").write_text(f'#!/bin/bash\nexec "{sys.executable}" "{server}" "{served}" "$@"\n')
    (bin_dir / "python3").write_text(f'#!/bin/bash\nexec "{sys.executable}" -S "$@"\n')
    for tool in ("vllm", "python3"):
        (bin_dir / tool).chmod(0o755)
    data = out / "data"
    data.mkdir(parents=True)
    policy_row = VERDICT_ROW | {"n_rules": 2, "slice": "few_rule", "injection": ""}
    for name, row in (("eval", policy_row), ("mmlu_500", EXAM_ROW), ("gsm8k_300", MATH_ROW)):
        (data / f"{name}.jsonl").write_text(json.dumps(row) + "\n")
    env = os.environ | {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "OUT_DIR": str(out),
        "SUITES": "frozen,mmlu,gsm8k",
        "EFFORTS": "low",
        "SEEDS": "0,1",
    }
    run = subprocess.run(["bash", str(PROJECT / "eval/run.sh")], env=env, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    assert served.read_text().split() == ["openai/gpt-oss-safeguard-20b", "raun4k/gpt-oss-safeguard-20b-apollo"]
    assert "| accuracy | 100.0% | 100.0% |" in run.stdout
    assert run.stdout.count("| apollo | 1/1 | 100.0% | 0 |") == 2
    summary = json.loads((out / "apollo/frozen/summary.json").read_text())
    assert summary["low"]["seeds"] == 2 and summary["low"]["reasoning_tokens_median"] == 2
