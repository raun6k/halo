"""Unit tests for v2 recovery fixes: traces clean_reasoning, U+2028 JSONL reading, eval_metrics clean_reasoning,
and modal_sft eval_loss logging + item-grouped splits."""

from __future__ import annotations

import json
from pathlib import Path

import build_dataset
import eval_metrics
import traces
from served_model import Answer


def test_build_dataset_read_jsonl_handles_u2028(tmp_path: Path) -> None:
    p = tmp_path / "rows.jsonl"
    row = {"id": "r1", "text": "line1\u2028line2"}
    p.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    loaded = build_dataset.read_jsonl(p)
    assert loaded == [row]
    assert build_dataset.read_jsonl(tmp_path / "missing.jsonl") == []


def test_traces_strips_channel_leak_before_prefill(monkeypatch) -> None:
    seen_traces: list[str] = []

    class FakeModel:
        def chat(self, messages, effort, *, n, temperature, max_tokens):
            return [Answer('{"violation": 1, "violated_rules": ["R1"]}', "analysisWe check R1 carefully.", "stop")]

        def count_tokens(self, text: str) -> int:
            return len(text.split())

    def fake_check_trace(model, item, effort, trace):
        seen_traces.append(trace)
        return {"answer": '{"violation": 1, "violated_rules": ["R1"]}', "correct": True}

    monkeypatch.setattr(traces, "check_trace", fake_check_trace)
    item = {
        "id": "i1",
        "slice": "few_rule",
        "violation": 1,
        "violated_rules": ["R1"],
        "content": "bad text",
        "policy": {
            "name": "Test",
            "description": "Desc",
            "rules": [{"id": "R1", "title": "T", "definition": "D", "violates": ["a"], "allowed": ["b"]}],
        },
    }
    res = traces.trace_item(FakeModel(), item, "medium", k=1, max_tokens=100)
    assert seen_traces == ["We check R1 carefully."]
    assert res["candidates"][0]["trace"] == "We check R1 carefully."
    assert res["candidates"][0]["kept"] is True


def test_eval_metrics_strips_channel_leak() -> None:
    counted: list[str] = []
    ep = {
        "id": "e1",
        "messages": [
            {
                "role": "assistant",
                "content": '{"violation": 0, "violated_rules": []}',
                "thinking": "analysisShort check.",
            }
        ],
        "info": {
            "verdict": {
                "parsed": True,
                "label_correct": True,
                "rules_exact": True,
                "violation": 0,
                "violated_rules": [],
            }
        },
        "stats": {"completion_tokens": 20},
    }
    row = {"id": "e1", "slice": "few_rule", "injection": "", "n_rules": 1, "violation": 0, "violated_rules": []}
    rec = eval_metrics.episode_record(ep, row, lambda t: counted.append(t) or len(t.split()))
    assert counted == ["Short check."]
    assert rec["reasoning_tokens"] == 2
