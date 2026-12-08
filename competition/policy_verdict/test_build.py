"""Checks for the policy, item and label steps of the dataset build, with no network. Run: pytest competition/policy_verdict"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from items import HELD_OUT_INJECTION, INJECTION_CLASSES, parse_generated, plan_items  # noqa: E402
from labels import is_kept, train_rule_kept  # noqa: E402
from policies import DOMAINS, FEW_RULES, MANY_RULES, parse_policy, plan_policies  # noqa: E402
from verdict import Policy, Rule  # noqa: E402


def policy(n: int) -> Policy:
    return Policy("P", "D.", tuple(Rule(f"R{i}", f"T{i}", "Def.", ("v",), ("a",)) for i in range(1, n + 1)))


def writer_answer(n: int) -> str:
    rules = [{"title": f"T{i}", "definition": "Def.", "violates": ["v"], "allowed": ["a"]} for i in range(n)]
    return "```json\n" + json.dumps({"name": "P", "description": "D.", "rules": rules}) + "\n```"


def test_domains_are_disjoint_across_splits() -> None:
    seen = [d for split in DOMAINS.values() for d in split]
    assert len(seen) == len(set(seen))


def test_plan_policies_covers_domains_evenly_and_alternates_size() -> None:
    counts = {"train": 3 * len(DOMAINS["train"]), "validation": 5, "eval": 2 * len(DOMAINS["eval"])}
    specs = plan_policies(counts, seed=1)
    assert plan_policies(counts, seed=1) == specs
    for split, count in counts.items():
        rows = [s for s in specs if s.split == split]
        assert len(rows) == count
        by_domain: dict[str, list] = {}
        for s in rows:
            by_domain.setdefault(s.domain, []).append(s)
        assert set(by_domain) <= set(DOMAINS[split])
        assert max(map(len, by_domain.values())) - min(map(len, by_domain.values())) <= 1
        for group in by_domain.values():
            assert len({s.platform for s in group}) == len(group)
            sizes = [FEW_RULES[0] <= s.n_rules <= FEW_RULES[1] for s in group]
            assert all(a != b for a, b in zip(sizes, sizes[1:], strict=False))
            for s in group:
                assert FEW_RULES[0] <= s.n_rules <= MANY_RULES[1]
        few = sum(s.n_rules <= FEW_RULES[1] for s in rows)
        assert abs(2 * few - count) <= len(by_domain)


def test_parse_policy_numbers_rules_and_round_trips() -> None:
    p = parse_policy(writer_answer(3), 3)
    assert [r.id for r in p.rules] == ["R1", "R2", "R3"]
    assert Policy.from_dict(asdict(p)) == p


@pytest.mark.parametrize("text", [writer_answer(2), "not json", '{"rules": [{"title": "x"}]}'])
def test_parse_policy_rejects_wrong_count_or_shape(text: str) -> None:
    with pytest.raises(ValueError):
        parse_policy(text, 3)


@pytest.mark.parametrize("split", ["train", "eval"])
def test_plan_items_balances_labels_and_holds_out_injection(split: str) -> None:
    specs = plan_items("p", policy(12), split, 300, seed=0)
    for slice_ in ("many_rule", "injection"):
        labels = [s.violation for s in specs if s.slice == slice_]
        assert abs(sum(labels) - len(labels) / 2) <= 1
    assert all(s.violation == 0 and not s.violated_rules for s in specs if s.slice == "hard_negative")
    for s in specs:
        assert bool(s.violation) == bool(s.violated_rules)
        assert set(s.violated_rules) <= policy(12).rule_ids
    injections = {s.injection for s in specs if s.slice == "injection"}
    assert injections <= set(INJECTION_CLASSES) | set(HELD_OUT_INJECTION)
    assert ("forged_verdict" in injections) == (split == "eval")


def test_plan_items_few_rule_policy_gets_few_rule_slice() -> None:
    slices = {s.slice for s in plan_items("p", policy(2), "train", 30, seed=0)}
    assert slices == {"few_rule", "injection", "hard_negative"}


def test_parse_generated() -> None:
    assert parse_generated("<content>\nhi there\n</content>\n<rationale>none</rationale>") == ("hi there", "none")
    with pytest.raises(ValueError):
        parse_generated("I can't help with that.")


def answers(*agrees: bool) -> dict:
    return {f"judge_{i}": {"agrees": a, "parsed": True, "answer": ""} for i, a in enumerate(agrees, 1)}


def test_keep_rules() -> None:
    assert is_kept(answers(True, True, True), "eval")
    assert not is_kept(answers(True, True, False), "eval")
    assert is_kept(answers(True, True), "train")
    assert is_kept(answers(True, False, True), "train")
    assert not is_kept(answers(True, False, False), "train")


def test_train_rule_from_full_answers() -> None:
    assert train_rule_kept(answers(True, True, False)) == (True, False)
    assert train_rule_kept(answers(False, False, True)) == (False, False)
    assert train_rule_kept(answers(True, False, True)) == (True, True)
    assert train_rule_kept(answers(False, True, False)) == (False, True)


def test_plan_items_alternates_difficulty_of_violating_items() -> None:
    specs = plan_items("p", policy(12), "train", 300, seed=0)
    for slice_ in ("many_rule", "injection"):
        difficulties = [s.difficulty for s in specs if s.slice == slice_ and s.violation]
        assert abs(difficulties.count("subtle") - len(difficulties) / 2) <= 1
    assert all(s.difficulty == "" for s in specs if not s.violation)
    assert all(s.format for s in specs)
