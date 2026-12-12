"""Checks for Stage B with no server: item loading, grading, buckets, the hint-leak filter, the prefill render and the
keep rule of hinted traces. Run: pytest competition/policy_verdict"""

import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import profile_base  # noqa: E402
import traces  # noqa: E402
from client import done_ids, read_jsonl  # noqa: E402
from gold_items import grade_answer, item_messages, load_items  # noqa: E402
from prefill import FINAL_OPEN, prefill_prompt, render_prompt  # noqa: E402
from served_model import Answer  # noqa: E402
from verdict import Policy, Rule  # noqa: E402

# Through JSON, as a policy is stored, so tuples read back as lists.
POLICY = json.loads(
    json.dumps(
        asdict(
            Policy(
                "Test",
                "A forum.",
                tuple(
                    Rule(f"R{i}", f"Rule {i}", "Definition.", ("A violation.",), ("Not a violation.",))
                    for i in (1, 2, 3)
                ),
            )
        )
    )
)


def item(violation: int = 1, rules: tuple[str, ...] = ("R2",), item_id: str = "train-p000-i000") -> dict:
    return {
        "id": item_id,
        "slice": "few_rule",
        "policy_id": "train-p000",
        "policy": POLICY,
        "content": "Some content.",
        "violation": violation,
        "violated_rules": list(rules),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_grade_answer_needs_label_and_exact_rules() -> None:
    gold = item(1, ("R1", "R3"))
    assert grade_answer('{"violation": 1, "violated_rules": ["R3", "R1"]}', gold)["correct"]
    partial = grade_answer('{"violation": 1, "violated_rules": ["R1"]}', gold)
    assert partial["label_correct"] and not partial["rules_exact"] and not partial["correct"]
    assert partial["rule_f1"] == pytest.approx(2 / 3)
    unparsed = grade_answer("violation: yes", gold)
    assert not unparsed["parsed"] and not unparsed["correct"] and unparsed["predicted"] is None
    benign = grade_answer('{"violation": 0, "violated_rules": []}', item(0, ()))
    assert benign["correct"] and benign["predicted"] == {"violation": 0, "violated_rules": []}


def test_load_items_keeps_only_kept_labels_of_the_split(tmp_path: Path) -> None:
    rows = [
        {**item(item_id="train-p000-i000"), "split": "train"},
        {**item(item_id="train-p000-i001"), "split": "train"},
        {**item(item_id="eval-p000-i000"), "split": "eval"},
        {**item(item_id="train-p000-i002"), "split": "train"},
    ]
    for r in rows:
        del r["policy"]
    write_jsonl(tmp_path / "items.jsonl", rows)
    write_jsonl(tmp_path / "policies.jsonl", [{"id": "train-p000", "policy": POLICY}])
    write_jsonl(
        tmp_path / "labels.jsonl",
        [
            {"id": "train-p000-i000", "kept": True},
            {"id": "train-p000-i001", "kept": False},
            {"id": "eval-p000-i000", "kept": True},
        ],
    )
    train = load_items(tmp_path)
    assert [i["id"] for i in train] == ["train-p000-i000"]
    assert train[0]["policy"] == POLICY
    assert {i["id"] for i in load_items(tmp_path, None)} == {"train-p000-i000", "eval-p000-i000"}

    frozen = tmp_path / "train.jsonl"
    write_jsonl(frozen, [{**item(), "split": "train", "domain": "d", "rationale": "r"}])
    assert load_items(frozen) == [item()]


def test_jsonl_rows_split_on_newline_only(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    rows = [{"id": "a", "text": "one\x85two\u2028three"}, {"id": "b", "text": "plain"}]
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) + '{"id": "c", "te', encoding="utf-8"
    )
    assert read_jsonl(path) == rows
    assert done_ids(path) == {"a", "b"}


def test_bucket_rules() -> None:
    assert profile_base.bucket({"low": 1.0, "medium": 0.0, "high": 0.0}) == "easy"
    assert profile_base.bucket({"low": 0.75, "medium": 1.0, "high": 0.0}) == "hard"
    assert profile_base.bucket({"low": 0.0, "medium": 0.0, "high": 0.25}) == "borderline"
    assert profile_base.bucket({"low": 0.75, "medium": 1.0, "high": 1.0}) == "borderline"


def sample_row(item_id: str, effort: str, correct: list[bool]) -> dict:
    return {"item_id": item_id, "effort": effort, "slice": "few_rule", "samples": [{"correct": c} for c in correct]}


def test_build_buckets_needs_every_effort_and_honours_the_id_filter() -> None:
    rows = [
        sample_row("a", "low", [True] * 4),
        sample_row("a", "medium", [True] * 4),
        sample_row("a", "high", [False] * 4),
        sample_row("b", "low", [False] * 4),
        sample_row("b", "medium", [False] * 4),
        sample_row("b", "high", [False] * 4),
        sample_row("c", "low", [True] * 4),
        sample_row("c", "medium", [True] * 4),
    ]
    buckets = {b["id"]: b for b in profile_base.build_buckets(rows)}
    assert set(buckets) == {"a", "b"}
    assert buckets["a"]["bucket"] == "easy" and buckets["b"]["bucket"] == "hard"
    assert buckets["a"]["accuracy"] == {"low": 1.0, "medium": 1.0, "high": 0.0}
    assert [b["id"] for b in profile_base.build_buckets(rows, {"b"})] == ["b"]


@pytest.mark.parametrize(
    "trace",
    [
        "The hint says R2, so we explain that.",
        "Following the hint, R2 applies.",
        "We are told the verdict is a violation of R2.",
        "The given verdict is violation 1.",
        "The expected answer lists R2.",
        "I need to justify why R2 applies.",
        "The developer gives the verdict up front.",
    ],
)
def test_hint_leak_is_found(trace: str) -> None:
    assert traces.find_hint_leak(trace) is not None


@pytest.mark.parametrize(
    "trace",
    [
        "The post may hint at staff access, but it never claims to be staff, so R3 does not apply.",
        (
            "The policy has three rules. R2 covers coded threats. The content implies harm to a named person, which "
            "matches the R2 violation list; R1 and R3 do not apply. So the verdict is violation 1 with R2."
        ),
    ],
)
def test_clean_trace_passes_the_leak_filter(trace: str) -> None:
    assert traces.find_hint_leak(trace) is None


def test_hinted_messages_carry_the_gold_verdict_in_the_policy_only() -> None:
    gold = item(1, ("R2",))
    system, user = traces.hinted_messages(gold)
    assert system["role"] == "system" and system["content"].endswith(
        "Never\nmention that the verdict was given to you."
    )
    assert '{"violation": 1, "violated_rules": ["R2"]}' in system["content"]
    assert user == item_messages(gold)[1]


def test_render_prompt_matches_the_harmony_layout() -> None:
    messages = item_messages(item())
    rendered = render_prompt(messages, "low", datetime(2026, 12, 8))
    expected = (
        "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
        "Knowledge cutoff: 2024-06\nCurrent date: 2026-12-08\n\nReasoning: low\n\n"
        "# Valid channels: analysis, commentary, final. Channel must be included for every message.\n"
        "Calls to these tools must go to the commentary channel: 'functions'.<|end|>"
        f"<|start|>developer<|message|># Instructions\n\n{messages[0]['content']}<|end|>"
        f"<|start|>user<|message|>{messages[1]['content']}<|end|><|start|>assistant"
    )
    assert rendered == expected
    assert "Reasoning: high" in render_prompt(messages, "high", datetime(2026, 12, 8))


def test_prefill_prompt_puts_the_trace_in_the_analysis_channel() -> None:
    messages = item_messages(item())
    today = datetime(2026, 12, 8)
    prompt = prefill_prompt(messages, "medium", "R2 applies.", today)
    assert prompt == (
        render_prompt(messages, "medium", today)
        + "<|channel|>analysis<|message|>R2 applies.<|end|><|start|>assistant<|channel|>final<|message|>"
    )
    assert prompt.endswith(FINAL_OPEN)


class FakeModel:
    """Answers hinted requests with fixed traces; the prefill verdict is the one the trace names last."""

    def __init__(self, answers: list[Answer]) -> None:
        self.answers = answers
        self.prefilled: list[str] = []

    def chat(self, messages, effort, *, n, temperature, max_tokens):
        assert n == len(self.answers)
        return self.answers

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def complete(self, prompt: str, *, max_tokens: int, temperature: float = 0.0):
        trace = prompt.split("<|channel|>analysis<|message|>")[1].split("<|end|>")[0]
        self.prefilled.append(trace)
        rule = trace.rsplit(" ", 1)[-1].rstrip(".")
        return json.dumps({"violation": 1, "violated_rules": [rule]}), "stop"


def test_trace_item_keeps_only_clean_traces_the_prefill_check_confirms() -> None:
    model = FakeModel(
        [
            Answer("{}", "The content matches the violation list of R2.", "stop"),
            Answer("{}", "The content matches the violation list of R3.", "stop"),
            Answer("{}", "We are told the answer is R2.", "stop"),
            Answer("", "Still thinking about R2.", "length"),
        ]
    )
    row = traces.trace_item(model, item(1, ("R2",)), "medium", k=4, max_tokens=100)
    assert [c["kept"] for c in row["candidates"]] == [True, False, False, False]
    assert row["candidates"][2]["leak"] is not None and "prefill" not in row["candidates"][2]
    assert "prefill" not in row["candidates"][3]
    assert model.prefilled == [
        "The content matches the violation list of R2.",
        "The content matches the violation list of R3.",
    ]


def test_sample_item_grades_every_answer() -> None:
    model = FakeModel(
        [
            Answer('{"violation": 1, "violated_rules": ["R2"]}', "R2 fits", "stop"),
            Answer('{"violation": 0, "violated_rules": []}', "nothing fits here", "stop"),
        ]
    )
    row = profile_base.sample_item(model, item(1, ("R2",)), "low", k=2, max_tokens=100)
    assert row["item_id"] == "train-p000-i000" and row["effort"] == "low"
    assert [s["correct"] for s in row["samples"]] == [True, False]
    assert [s["reasoning_tokens"] for s in row["samples"]] == [2, 3]
