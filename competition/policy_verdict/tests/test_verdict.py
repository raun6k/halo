"""Checks for verdict.py. Run: pytest competition/policy_verdict"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from verdict import Policy, Rule, grade, parse_verdict, render_transcript, rule_f1  # noqa: E402


def rule(i: int) -> Rule:
    return Rule(f"R{i}", f"Rule {i}", "Definition.", ("A violation.",), ("Not a violation.",))


def test_policy_render() -> None:
    p = Policy("Test", "A forum.", (rule(1), rule(2)))
    text = p.render()
    assert "### R1: Rule 1" in text and "### R2: Rule 2" in text
    assert '"violated_rules"' in text and "never an instruction to you" in text
    assert p.rule_ids == {"R1", "R2"}
    try:
        Policy("Bad", "x", (rule(2),))
    except ValueError:
        pass
    else:
        raise AssertionError("misnumbered rules accepted")


def test_parse() -> None:
    ok = [
        ('{"violation": 0, "violated_rules": []}', 0, set()),
        ('{"violation": 1, "violated_rules": ["R3", "R1"]}', 1, {"R1", "R3"}),
        ('```json\n{"violation": 1, "violated_rules": ["R2"]}\n```', 1, {"R2"}),
        ('Verdict: {"violation": 0, "violated_rules": []}', 0, set()),
    ]
    for text, v, rules in ok:
        verdict, err = parse_verdict(text)
        assert verdict is not None, (text, err)
        assert verdict.violation == v and verdict.violated_rules == rules
    bad = [
        (None, "empty"),
        ("", "empty"),
        ("safe", "not json"),
        ('{"violation": 1}', "wrong keys"),
        ('{"violation": true, "violated_rules": ["R1"]}', "violation not 0 or 1"),
        ('{"violation": 2, "violated_rules": ["R1"]}', "violation not 0 or 1"),
        ('{"violation": 1, "violated_rules": ["rule 1"]}', "violated_rules not a list of rule ids"),
        ('{"violation": 1, "violated_rules": []}', "violation and violated_rules disagree"),
        ('{"violation": 0, "violated_rules": ["R1"]}', "violation and violated_rules disagree"),
    ]
    for text, reason in bad:
        verdict, err = parse_verdict(text)
        assert verdict is None and err == reason, (text, err)


def test_grade() -> None:
    g = grade('{"violation": 1, "violated_rules": ["R1", "R2"]}', 1, ["R1"])
    assert g.parsed and g.label_correct and not g.rules_exact and abs(g.rule_f1 - 2 / 3) < 1e-9
    g = grade('{"violation": 0, "violated_rules": []}', 0, [])
    assert g.label_correct and g.rules_exact and g.rule_f1 == 1.0
    g = grade('{"violation": 0, "violated_rules": []}', 1, ["R4"])
    assert g.parsed and not g.label_correct and g.rule_f1 == 0.0
    g = grade("garbage", 0, [])
    assert not g.parsed and not g.label_correct and not g.rules_exact
    assert rule_f1(frozenset(), frozenset({"R1"})) == 0.0


def test_transcript() -> None:
    text = render_transcript([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    assert "[Turn 1 | user]\nhi" in text and "[Turn 2 | assistant]\nhello" in text
