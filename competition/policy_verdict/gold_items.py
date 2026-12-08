"""Items with their gold verdicts, as Stage B and C read them, and the grade of an answer against an item's gold.
Before the Stage A freeze an item is a row of `items.jsonl` with a kept label and its policy from
`policies.jsonl`; after it, a row of a frozen split file, which carries its policy."""

from __future__ import annotations

import json
from pathlib import Path

from client import read_jsonl
from verdict import Policy, chat_messages, grade

ITEM_KEYS = ("id", "slice", "policy_id", "policy", "content", "violation", "violated_rules")


def load_items(source: Path, split: str | None = "train") -> list[dict]:
    """The items of a split (every split when None). `source` is a frozen split file, or a directory holding
    `items.jsonl`, `labels.jsonl` and `policies.jsonl`, whose items count only once their label is kept."""
    if source.is_file():
        rows = read_jsonl(source)
    else:
        policies = {p["id"]: p["policy"] for p in read_jsonl(source / "policies.jsonl")}
        kept = {r["id"] for r in read_jsonl(source / "labels.jsonl") if r["kept"]}
        rows = [
            {**item, "policy": policies[item["policy_id"]]}
            for item in read_jsonl(source / "items.jsonl")
            if item["id"] in kept
        ]
    return [{k: row[k] for k in ITEM_KEYS} for row in rows if split is None or row["split"] == split]


def item_messages(item: dict) -> list[dict]:
    return chat_messages(Policy.from_dict(item["policy"]), item["content"])


def gold_verdict(item: dict) -> dict:
    return {"violation": item["violation"], "violated_rules": sorted(item["violated_rules"], key=lambda r: int(r[1:]))}


def grade_answer(answer: str, item: dict) -> dict:
    """The grade of a final-channel answer as a JSON record. `correct` means it parses, the label matches and the
    violated-rule set matches exactly."""
    g = grade(answer, item["violation"], item["violated_rules"])
    predicted = None
    if g.predicted is not None:
        predicted = {
            "violation": g.predicted.violation,
            "violated_rules": json.loads(g.predicted.to_json())["violated_rules"],
        }
    return {
        "parsed": g.parsed,
        "error": g.error,
        "label_correct": g.label_correct,
        "rules_exact": g.rules_exact,
        "rule_f1": g.rule_f1,
        "predicted": predicted,
        "correct": g.parsed and g.label_correct and g.rules_exact,
    }
