"""Checks for the Stage C row builder with no server: trace choice per effort level, the hard-item and low-fallback
paths, the channel-name strip, anchor mixing and the length filter. Run: pytest competition/policy_verdict"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anchors  # noqa: E402
import sft_rows  # noqa: E402
from test_stage_b import item  # noqa: E402

GOLD = '{"violation": 1, "violated_rules": ["R2"]}'


def sample(tokens: int, correct: bool = True, finish: str = "stop", text: str | None = None) -> dict:
    return {
        "content": GOLD if correct else '{"violation": 0, "violated_rules": []}',
        "reasoning": "analysis" + (text or f"trace of {tokens}"),
        "reasoning_tokens": tokens,
        "finish_reason": finish,
        "correct": correct,
    }


def sample_rows(item_id: str, by_effort: dict[str, list[dict]]) -> list[dict]:
    return [{"item_id": item_id, "effort": e, "samples": s} for e, s in by_effort.items()]


def build(by_effort, bucket="easy", traces=(), low_prefill=None):
    it = item()
    rows, missing = sft_rows.build_item_rows(
        {it["id"]: it}, sample_rows(it["id"], by_effort), {it["id"]: bucket}, list(traces), low_prefill or {}
    )
    return {r["reasoning_effort"]: r for r in rows}, missing


def thinking(row: dict) -> str:
    return row["messages"][-1]["thinking"]


def test_clean_reasoning_strips_only_a_leading_channel_name() -> None:
    assert sft_rows.clean_reasoning("analysisWe need to check R1.") == "We need to check R1."
    assert sft_rows.clean_reasoning("We do the analysis.") == "We do the analysis."


def test_each_level_takes_its_rule() -> None:
    rows, missing = build(
        {
            "low": [sample(90), sample(40), sample(20, correct=False), sample(10, finish="length")],
            "medium": [sample(300), sample(200)],
            "high": [sample(400), sample(1000), sample(600), sample(5000, correct=False)],
        }
    )
    assert not missing
    assert thinking(rows["low"]) == "trace of 40"  # shortest correct, finished
    assert thinking(rows["medium"]) == "trace of 200"
    assert thinking(rows["high"]) == "trace of 600"  # closest to the median of the correct ones
    for effort, row in rows.items():
        system, user, assistant = row["messages"]
        assert (system["role"], user["role"], assistant["role"]) == ("system", "user", "assistant")
        assert json.loads(assistant["content"]) == {"violation": 1, "violated_rules": ["R2"]}
        assert row["reasoning_effort"] == effort and row["source"] == "sample"
        assert not assistant["thinking"].startswith("analysis")


def test_low_without_a_correct_sample_uses_only_a_prefill_verified_trace() -> None:
    by_effort = {"low": [sample(30, correct=False)], "medium": [sample(250)], "high": [sample(700)]}
    rows, missing = build(by_effort)
    assert "low" not in rows and missing == {"low: no correct sample, not checked": 1}

    failed = {item()["id"]: {"kept": None, "tried": []}}
    rows, missing = build(by_effort, low_prefill=failed)
    assert "low" not in rows and missing == {"low: no correct sample, none passed prefill": 1}

    kept = {item()["id"]: {"kept": {"trace": "medium trace", "reasoning_tokens": 250}, "tried": []}}
    rows, missing = build(by_effort, low_prefill=kept)
    assert thinking(rows["low"]) == "medium trace" and rows["low"]["source"] == "low_fallback"
    assert not missing


def test_low_candidates_are_the_shortest_distinct_correct_traces_of_other_levels() -> None:
    samples = {
        "low": [sample(10, correct=False)],
        "medium": [sample(300), sample(120, text="same"), sample(130, text="same")],
        "high": [sample(200), sample(100, correct=False), sample(50, finish="length")],
    }
    candidates = sft_rows.low_candidates(samples, k=3)
    assert [c["trace"] for c in candidates] == ["same", "trace of 200", "trace of 300"]


def test_hard_items_take_verified_traces_at_medium_and_high() -> None:
    it = item()

    def trace_row(effort, candidates):
        return {"item_id": it["id"], "effort": effort, "candidates": candidates}

    def cand(tokens, kept):
        return {"trace": f"hinted {tokens}", "reasoning_tokens": tokens, "kept": kept}

    traces = [
        trace_row("medium", [cand(500, True), cand(300, True), cand(100, False)]),
        trace_row("high", [cand(900, False)]),
    ]
    rows, missing = build(
        {"low": [sample(50)], "medium": [sample(200)], "high": [sample(400, correct=False)]},
        bucket="hard",
        traces=traces,
    )
    assert thinking(rows["low"]) == "trace of 50"
    assert thinking(rows["medium"]) == "hinted 300" and rows["medium"]["source"] == "trace"
    assert "high" not in rows and missing == {"high: hard item without a verified trace": 1}


def test_anchor_rows_and_mix_fraction() -> None:
    anchors = [
        {
            "id": f"anchor-{i}",
            "prompt": "Write a haiku.",
            "content": "Leaves fall.",
            "reasoning": "analysisThink.",
            "reasoning_tokens": 3,
            "finish_reason": "stop",
        }
        for i in range(50)
    ]
    anchors.append({**anchors[0], "id": "cut", "finish_reason": "length"})
    anchors.append({**anchors[0], "id": "empty", "content": " "})
    anchors.append({**anchors[0], "id": "tool", "content": 'commentary to=functions.run {"a": 1}'})
    anchors.append({**anchors[0], "id": "channel", "reasoning": "commentary to=x analysisThink."})
    rows = sft_rows.anchor_rows(anchors)
    assert len(rows) == 50
    assert rows[0]["messages"] == [
        {"role": "user", "content": "Write a haiku."},
        {"role": "assistant", "content": "Leaves fall.", "thinking": "Think."},
    ]
    assert rows[0]["reasoning_effort"] == "medium"
    task = [{"id": f"t{i}"} for i in range(88)]
    mixed = sft_rows.mix(task, rows, 0.12)
    assert len(mixed) == 100 and sum(r["id"].startswith("anchor") for r in mixed) == 12
    assert sft_rows.mix(task, rows, 0.12) == mixed  # seeded


def test_length_filter_drops_rows_over_the_budget() -> None:
    rows, _ = build({"low": [sample(90)], "medium": [sample(200)], "high": [sample(400)]})
    row = rows["high"]
    assert sft_rows.fits(row)
    assert not sft_rows.fits({**row, "reasoning_tokens": sft_rows.MAX_LENGTH})


def test_anchor_prompts_are_distinct_first_user_turns_of_a_sensible_length() -> None:
    def row(i, text, role="user"):
        return {"prompt_id": f"{i:064x}", "messages": [{"role": role, "content": text}]}

    rows = [row(1, "x" * 100), row(2, "x" * 100), row(3, "short"), row(4, "y" * 5000), row(5, "z" * 50, "system")]
    rows += [row(10 + i, f"Explain topic number {i} in detail.") for i in range(20)]
    picked = anchors.select_prompts(rows, 10)
    assert len(picked) == 10 and len({p["prompt"] for p in picked}) == 10
    assert all(anchors.MIN_CHARS <= len(p["prompt"]) <= anchors.MAX_CHARS for p in picked)
    assert anchors.select_prompts(rows, 10) == picked
    assert len(anchors.select_prompts(rows, 100)) == 21  # one of the two duplicates, none of the rejects
