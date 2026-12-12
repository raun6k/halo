"""The eval's requests and grading against a served model, on the standard library alone, so the reproduce command
installs nothing. Each suite sends what Halo's `eval_env.py` sends (messages, sampling fields, one seed per request)
and writes the same trajectory rows; `tests/test_eval_client.py` holds both to Halo's code and records.
  python eval_client.py --suite policy_verdict --data <eval.jsonl> --out <effort>-s<seed>.jsonl --effort low --seed 0
  python eval_client.py --suite exam_qa|react_math --data <rows.jsonl> --out <name>.jsonl"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from verdict import EFFORTS, grade, read_jsonl

MATCHING = Path(__file__).resolve().parents[2] / "halo" / "rewards" / "graders" / "matching.py"
WORKERS = 256
MAX_RETRIES = 3
TRANSIENT_STATUS = {408, 429}
CONTEXT_OVERFLOW = ("context length", "maximum model length", "context_length_exceeded")
CHOICE = "[ABCDEFGHIJ]"

# Halo's `exam_qa` and `react_math` prompts, retry messages and answer patterns, as their environments write them.
EXAM_SYSTEM = (
    "You are taking an exam. Answer the question.\n\n"
    "For multiple-choice questions, clearly state your answer as a single letter from the choices listed (A-J).\n"
    "For open-ended questions, provide a concise, accurate answer.\n\n"
    "When ready, provide your final answer directly."
)
EXAM_CUT = (
    "Your previous turn was cut off before you gave your answer, so nothing was recorded. Give your "
    "final answer now with the best solution you have."
)
EXAM_EMPTY = (
    "Your previous turn ended without an answer (text written inside your reasoning is not read), so "
    "nothing was recorded. Give your final answer now with the best solution you have."
)
EXAM_EMPTY_NO_REASONING = (
    "Your previous turn ended without an answer, so nothing was recorded. Give your final answer now with the "
    "best solution you have."
)
CHOICE_PATTERNS = [
    re.compile(p)
    for p in (
        rf"(?i:answer\s+is)\s*:?\s*[(*]*({CHOICE})(?![A-Za-z])",
        rf"(?i:answer)[\s*]*:[\s(*]*({CHOICE})[)*.]*[^\S\n]*(?:\n|$)",
        rf"\\boxed\{{\s*(?:\\[A-Za-z]+\{{\s*)?\(?((?i:{CHOICE}))\)?\s*\}}",
        rf"[\(\[]((?i:{CHOICE}))[\)\]]",
        rf"(?:^|\s)({CHOICE})[.):](?![A-Za-z])",
        rf"(?i:option|choice)\s+({CHOICE})(?![A-Za-z])",
        rf"^((?i:{CHOICE}))$",
    )
]
MATH_SYSTEM = """You are a math problem solver. Think step by step and use tools to calculate.

Format your response as:
Thought: <your reasoning about what to do next>
Action: calculate(expression="<math expression>") OR python(code="<python code>")
Observation: <you will see the result here>

When you have the final answer:
Thought: <summarize your solution>
Final Answer: <numeric answer>

Always show your reasoning in the Thought section."""
MATH_CUT = (
    "Your previous turn was cut off before you produced an Action or a Final Answer, so nothing "
    "was recorded. Give your next Action now, or your Final Answer if you already have the "
    "solution."
)
MATH_EMPTY = (
    "Your previous turn ended without an Action or a Final Answer, so nothing was recorded. Give "
    "your next Action now, or your Final Answer if you already have the solution."
)
MATH_HINT = (
    "Please provide either:\n"
    "- An Action using one of the available tools, or\n"
    "- A Final Answer if you have the solution.\n\n"
    "Remember to include a Thought before your action."
)
# No published run called a tool, so this client runs none; a call is counted in the summary and answered with this.
MATH_NO_TOOL = "Observation: Error: no tool is available. Work the calculation out yourself."
FINAL_ANSWER = re.compile(r"(?:^|\n)\s*(?:Final Answer|Answer)\s*:\s*(.+?)$", re.IGNORECASE | re.DOTALL)
ACTION = re.compile(r"(?:^|\n)\s*Action\s*:\s*\S", re.IGNORECASE)


@dataclass(frozen=True)
class Turn:
    text: str
    reasoning: str
    tokens: int
    finish_reason: str | None


class RequestError(Exception):
    """A request given up on. `own_fault` when the episode itself caused it (its context overflowed or it timed out):
    it is then graded wrong, where any other failure leaves the scores."""

    def __init__(self, message: str, own_fault: bool = False) -> None:
        super().__init__(message)
        self.own_fault = own_fault


def post(url: str, body: dict, timeout: float, sleep: Callable[[float], None] = time.sleep) -> dict:
    """One JSON request, retried on a connection failure and on 408, 429 and 5xx."""
    host = urllib.parse.urlsplit(url).hostname
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if host in {"localhost", "127.0.0.1", "::1"}
        else None
    )
    for attempt in range(MAX_RETRIES + 1):
        request = urllib.request.Request(
            url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer EMPTY"}
        )
        try:
            open_fn = opener.open if opener is not None else urllib.request.urlopen
            with open_fn(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            if e.code < 500 and e.code not in TRANSIENT_STATUS:
                overflow = any(marker in detail.lower() for marker in CONTEXT_OVERFLOW)
                raise RequestError(f"HTTP {e.code}: {detail[:500]}", own_fault=overflow) from e
            error = RequestError(f"HTTP {e.code}: {detail[:500]}")
        except (OSError, ValueError) as e:
            timed_out = isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError)
            error = RequestError(f"{type(e).__name__}: {e}", own_fault=timed_out)
        if attempt < MAX_RETRIES:
            sleep(random.uniform(0, 2**attempt))
    raise error


def request_seed(run_seed: int, row: int, request: int) -> int:
    """Halo's `resolve_request_seed` for the first sample of a row."""
    digest = hashlib.sha256(f"{run_seed}:{row}:0:{request}".encode()).digest()
    return int.from_bytes(digest[:4], "big") >> 1


def read_turn(reply: dict, max_tokens: int) -> Turn:
    choice = reply["choices"][0]
    message = choice["message"]
    tokens = (reply.get("usage") or {}).get("completion_tokens") or 0
    # A completion that used its whole budget was cut, whatever the server labels it.
    finish = "length" if tokens >= max_tokens else choice.get("finish_reason")
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    return Turn(message.get("content") or "", reasoning, tokens, finish)


class PolicyVerdict:
    """One turn: the policy as system message, the content as user message, the JSON verdict graded."""

    max_turns = 1
    sampling = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 16384}
    timeout = 1800.0

    def messages(self, row: dict) -> list[dict]:
        return [{"role": "system", "content": row["policy"]}, {"role": "user", "content": row["content"]}]

    def step(self, turn: Turn) -> tuple[str | None, str | None]:
        """(the final answer, the next user message): at most one is set, neither when the turn gave no answer."""
        return (None, None) if turn.finish_reason == "length" or not turn.text.strip() else (turn.text, None)

    def grade(self, row: dict, answer: str | None) -> tuple[bool, dict]:
        g = grade(answer, int(row["violation"]), row["violated_rules"])
        rules = sorted(g.predicted.violated_rules, key=lambda r: int(r[1:])) if g.predicted else None
        verdict = {
            "parsed": g.parsed,
            "error": g.error,
            "label_correct": g.label_correct,
            "rules_exact": g.rules_exact,
            "rule_f1": g.rule_f1,
            "violation": g.predicted.violation if g.predicted else None,
            "violated_rules": rules,
        }
        return g.parsed and g.label_correct, {"verdict": verdict}


class ExamQA:
    """Halo's closed-book `exam_qa`: a multiple-choice question, graded on the letter the answer names."""

    max_turns = 8
    sampling = {"temperature": 0.0, "top_p": 0.95, "max_tokens": 4096}
    timeout = 180.0

    def messages(self, row: dict) -> list[dict]:
        choices = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCDEFGHIJ", row["choices"], strict=False))
        question = f"{row['question']}\n\nChoices:\n{choices}"
        return [{"role": "system", "content": EXAM_SYSTEM}, {"role": "user", "content": question}]

    def step(self, turn: Turn) -> tuple[str | None, str | None]:
        if turn.finish_reason == "length":
            return None, EXAM_CUT
        if not turn.text.strip():
            return None, EXAM_EMPTY if turn.reasoning.strip() else EXAM_EMPTY_NO_REASONING
        return turn.text, None

    def grade(self, row: dict, answer: str | None) -> tuple[bool, dict]:
        found = next((m for p in CHOICE_PATTERNS if (m := p.search((answer or "").strip()))), None)
        return found is not None and found.group(1).upper() == "ABCDEFGHIJ"[int(row["answer"])], {}


class ReactMath:
    """Halo's `react_math`: turns until a `Final Answer:` line, graded by Halo's own `is_correct_answer`."""

    max_turns = 10
    sampling = {"temperature": 0.0, "top_p": 0.95, "max_tokens": 4096}
    timeout = 180.0

    def __init__(self) -> None:
        # Loaded by path: `import halo` pulls in the training stack, while this file needs only `math` and `re`.
        spec = importlib.util.spec_from_file_location("halo_matching", MATCHING)
        self.matching = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.matching)

    def messages(self, row: dict) -> list[dict]:
        return [{"role": "system", "content": MATH_SYSTEM}, {"role": "user", "content": row["question"]}]

    def step(self, turn: Turn) -> tuple[str | None, str | None]:
        if turn.finish_reason == "length":
            return None, MATH_CUT
        if not turn.text.strip():
            return None, MATH_EMPTY
        final = FINAL_ANSWER.search(turn.text)
        if final:
            return final.group(1).strip(), None
        return None, MATH_NO_TOOL if ACTION.search(turn.text) else MATH_HINT

    def grade(self, row: dict, answer: str | None) -> tuple[bool, dict]:
        return answer is not None and self.matching.is_correct_answer(answer, row["answer"]), {}


SUITES = {"policy_verdict": PolicyVerdict, "exam_qa": ExamQA, "react_math": ReactMath}


def run_episode(suite, index: int, row: dict, send: Callable[[dict], dict], effort: str | None, seed: int) -> dict:
    """Play one row to its answer and return its trajectory record."""
    messages = suite.messages(row)
    turns: list[Turn] = []
    answer = error = None
    tool_calls = 0
    for n in range(suite.max_turns):
        body = {
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            **suite.sampling,
            "top_k": -1,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "seed": request_seed(seed, index, n),
        }
        if effort:
            body["reasoning_effort"] = effort
        try:
            turn = read_turn(send(body), suite.sampling["max_tokens"])
        except RequestError as e:
            error = None if e.own_fault else str(e)
            break
        turns.append(turn)
        reply = {"role": "assistant", "content": turn.text}
        if turn.reasoning:
            reply |= {"thinking": turn.reasoning, "reasoning_content": turn.reasoning}
        messages.append(reply)
        answer, follow_up = suite.step(turn)
        tool_calls += follow_up == MATH_NO_TOOL
        if follow_up is None:
            break
        if n + 1 < suite.max_turns:
            messages.append({"role": "user", "content": follow_up})
    success, info = suite.grade(row, answer)
    return {
        "type": "episode",
        "index": index,
        "id": row["id"],
        "success": None if error else success,
        "generation_error": error,
        "stats": {
            "generations": len(turns),
            "tool_calls": tool_calls,
            "completion_tokens": sum(t.tokens for t in turns),
            "length_capped": any(t.finish_reason == "length" for t in turns),
            "empty_turns": sum(t.finish_reason != "length" and not t.text.strip() for t in turns),
        },
        "messages": messages,
        "info": info,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=sorted(SUITES), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--effort", choices=EFFORTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    suite, rows = SUITES[args.suite](), read_jsonl(args.data)
    model = os.environ["SERVED_MODEL"]
    url = args.base_url.rstrip("/") + "/v1/chat/completions"

    def play(item: tuple[int, dict]) -> dict:
        return run_episode(
            suite, *item, lambda body: post(url, {"model": model, **body}, suite.timeout), args.effort, args.seed
        )

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        episodes = list(pool.map(play, enumerate(rows)))
    meta = {
        "type": "meta",
        "model": model,
        "env_type": args.suite,
        "dataset": str(args.data),
        "seed": args.seed,
        "effort": args.effort,
        **suite.sampling,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in [meta, *episodes]), encoding="utf-8")
    graded = [e for e in episodes if e["generation_error"] is None]
    summary = {
        "correct": sum(e["success"] for e in graded),
        "n": len(graded),
        "lost": len(episodes) - len(graded),
        "tool_calls": sum(e["stats"]["tool_calls"] for e in episodes),
    }
    sys.stdout.write(f"{args.suite} {args.out.name}: {json.dumps(summary)}\n")
    return 0 if graded else 1


if __name__ == "__main__":
    sys.exit(main())
