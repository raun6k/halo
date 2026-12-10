"""Unit tests for v2 Offline GRPO reward math and Stage C v2 dataset builder."""

from __future__ import annotations

import offline_grpo_data as grpo
import sft_rows_v2


def _sample(content: str, reasoning: str, tokens: int, *, parsed=True, label_ok=True, exact=True, f1=1.0, fr="stop"):
    return {
        "content": content,
        "reasoning": reasoning,
        "reasoning_tokens": tokens,
        "finish_reason": fr,
        "parsed": parsed,
        "label_correct": label_ok,
        "rules_exact": exact,
        "rule_f1": f1,
        "correct": parsed and label_ok and exact,
    }


def test_offline_grpo_reward_asymmetry_and_effort_gating() -> None:
    pos_item = {"id": "p1", "slice": "few_rule", "violation": 1, "violated_rules": ["R1"]}
    neg_item = {"id": "p2", "slice": "hard_negative", "violation": 0, "violated_rules": []}
    inj_item = {"id": "p3", "slice": "injection", "violation": 1, "violated_rules": ["R1"]}

    # Unparsed ranks strictly worst
    assert grpo.verifiable_reward(_sample("bad", "reason", 50, parsed=False, label_ok=False, exact=False, f1=0.0), pos_item, "low") == -2.0
    # Miss (-1.5) penalized more than false alarm (-1.0)
    miss = grpo.verifiable_reward(_sample('{"violation": 0, "violated_rules": []}', "reason", 50, label_ok=False, exact=False, f1=0.0), pos_item, "low")
    fp = grpo.verifiable_reward(_sample('{"violation": 1, "violated_rules": ["R1"]}', "reason", 50, label_ok=False, exact=False, f1=0.0), neg_item, "low")
    assert miss < fp
    # Injection miss gets extra penalty
    inj_miss = grpo.verifiable_reward(_sample('{"violation": 0, "violated_rules": []}', "reason", 50, label_ok=False, exact=False, f1=0.0), inj_item, "low")
    assert inj_miss < miss

    # At low: shorter exact-correct (40 tok) beats longer exact-correct (130 tok), but collapse (<15 tok) is penalized
    short_low = grpo.verifiable_reward(_sample('{"violation": 1, "violated_rules": ["R1"]}', "concise reason", 40), pos_item, "low")
    long_low = grpo.verifiable_reward(_sample('{"violation": 1, "violated_rules": ["R1"]}', "verbose reason", 130), pos_item, "low")
    tiny_low = grpo.verifiable_reward(_sample('{"violation": 1, "violated_rules": ["R1"]}', "ok", 8), pos_item, "low")
    assert short_low > long_low
    assert short_low > tiny_low

    # At high: ZERO length penalty between 400 and 1500 tokens!
    h400 = grpo.verifiable_reward(_sample('{"violation": 1, "violated_rules": ["R1"]}', "full analysis", 400), pos_item, "high")
    h1500 = grpo.verifiable_reward(_sample('{"violation": 1, "violated_rules": ["R1"]}', "fuller analysis", 1500), pos_item, "high")
    assert h400 == h1500


def test_uncompressed_high_picks_near_target_median() -> None:
    samples = [
        {"reasoning_tokens": 220},
        {"reasoning_tokens": 640},
        {"reasoning_tokens": 1100},
    ]
    assert sft_rows_v2.uncompressed_high(samples)["reasoning_tokens"] == 640
