"""Checks for the policy, item, label and freeze steps of the dataset build, with no network. Run: pytest competition/policy_verdict"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import httpx
import pytest
from openai import BadRequestError

sys.path.insert(0, str(Path(__file__).parent))

import build_dataset  # noqa: E402
from items import HELD_OUT_INJECTION, INJECTION_CLASSES, parse_generated, plan_items  # noqa: E402
from labels import ask_judge, is_kept, judge_item, train_rule_kept  # noqa: E402
from policies import DOMAINS, FEW_RULES, MANY_RULES, parse_policy, plan_policies  # noqa: E402
from splits import NEAR_DUPLICATE, drop_near_duplicates, hand_check_text, shingles, take_reserve  # noqa: E402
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


def bad_request(code: str) -> BadRequestError:
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.test/v1/chat/completions"))
    return BadRequestError("refused", response=response, body={"code": code, "message": "refused"})


class RefusingClient:
    """Judge 1 raises the given 400; the other judges answer with the item's own target verdict."""

    def __init__(self, code: str, gold: str) -> None:
        self.code, self.gold, self.asked = code, gold, []

    def chat(self, role: str, messages: list[dict], *, tag: str = "") -> str:
        self.asked.append(role)
        if role == "judge_1":
            raise bad_request(self.code)
        return self.gold


def test_content_refusal_is_a_disagreement() -> None:
    item = {"id": "train-p000-i000", "split": "train", "content": "x", "violation": True, "violated_rules": ["R1"]}
    client = RefusingClient("cyber_policy", '{"violation": 1, "violated_rules": ["R1"]}')
    answers = judge_item(client, item, policy(2), every_judge=False)
    assert answers["judge_1"] == {"answer": None, "parsed": False, "agrees": False, "refused": "cyber_policy"}
    assert client.asked == ["judge_1", "judge_2", "judge_3"]
    assert answers["judge_2"]["agrees"] and answers["judge_3"]["agrees"]
    assert is_kept(answers, "train") and not is_kept(answers, "eval")


def test_other_bad_request_still_raises() -> None:
    item = {"id": "train-p000-i000", "split": "train", "content": "x", "violation": True, "violated_rules": ["R1"]}
    with pytest.raises(BadRequestError):
        ask_judge(RefusingClient("invalid_value", ""), "judge_1", item, policy(2))


def test_plan_items_alternates_difficulty_of_violating_items() -> None:
    specs = plan_items("p", policy(12), "train", 300, seed=0)
    for slice_ in ("many_rule", "injection"):
        difficulties = [s.difficulty for s in specs if s.slice == slice_ and s.violation]
        assert abs(difficulties.count("subtle") - len(difficulties) / 2) <= 1
    assert all(s.difficulty == "" for s in specs if not s.violation)
    assert all(s.format for s in specs)


WORDS = [
    "the",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "a",
    "lazy",
    "dog",
    "while",
    "seven",
    "bold",
    "wizards",
    "quietly",
    "judge",
    "every",
    "boxing",
    "match",
]


def text(seed: int, edits: int = 0) -> str:
    words = WORDS[seed % 5 :] + [f"w{seed}x{i}" for i in range(12)]
    return " ".join(f"e{i}" if i < edits else w for i, w in enumerate(words))


def row(id_: str, split: str, content: str, slice_: str = "few_rule") -> dict:
    return {"id": id_, "split": split, "content": content, "slice": slice_}


def test_shingles_ignore_case_and_punctuation() -> None:
    assert shingles("The quick, brown FOX jumps!") == shingles("the quick brown fox jumps")
    assert shingles("two words") == frozenset({"two words"})


def test_drop_near_duplicates_keeps_held_out_and_drops_train() -> None:
    rows = [
        row("train-a", "train", text(1)),
        row("train-b", "train", text(1, edits=1)),  # near train-a
        row("train-c", "train", text(2)),  # near eval-a
        row("eval-a", "eval", text(2, edits=1)),
        row("eval-b", "eval", text(2, edits=2)),  # near eval-a, same split
        row("validation-a", "validation", text(2)),  # near eval-a, but held-out splits never remove each other
        row("train-d", "train", text(3)),
    ]
    kept, dropped = drop_near_duplicates(rows)
    assert {r["id"] for r in kept} == {"train-a", "eval-a", "validation-a", "train-d"}
    assert {d["id"]: d["near"] for d in dropped}["train-b"] == "train-a"
    assert {d["id"] for d in dropped} == {"train-b", "train-c", "eval-b"}
    assert all(d["similarity"] >= NEAR_DUPLICATE for d in dropped)


def test_drop_near_duplicates_keeps_distinct_rows() -> None:
    rows = [row(f"train-{i}", "train", text(i) + " " + " ".join(f"u{i}y{j}" for j in range(40))) for i in range(30)]
    kept, dropped = drop_near_duplicates(rows)
    assert len(kept) == 30 and not dropped


def test_take_reserve_is_exact_disjoint_and_stratified() -> None:
    rows = [row(f"t{i:04d}", "train", "", ("few_rule", "injection", "hard_negative")[i % 3]) for i in range(600)]
    rows += [row(f"m{i:04d}", "train", "", "many_rule") for i in range(150)]
    train, reserve = take_reserve(rows, 150, seed=0)
    assert len(reserve) == 150 and len(train) == 600
    assert not {r["id"] for r in train} & {r["id"] for r in reserve}
    share = sum(r["slice"] == "many_rule" for r in reserve) / len(reserve)
    assert abs(share - 150 / 750) <= 0.01
    assert take_reserve(rows, 150, seed=0) == (train, reserve)
    with pytest.raises(ValueError):
        take_reserve(rows[:150], 150, seed=0)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_build_splits_freezes_kept_rows_and_refuses_unlabelled(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(build_dataset, "STAGE_D_RESERVE", 2)
    policies = [
        {"id": f"{s}-p000", "split": s, "domain": "d", "platform": "p", "n_rules": 2, "policy": asdict(policy(2))}
        for s in ("train", "validation", "eval")
    ]
    write_jsonl(tmp_path / "policies.jsonl", policies)
    spec = {"violation": 1, "violated_rules": ["R1"], "difficulty": "clear", "injection": "", "hard_negative": ""}
    items = [
        {
            "id": f"{s}-p000-i{i:03d}",
            "policy_id": f"{s}-p000",
            "split": s,
            "slice": "few_rule",
            "format": "a post",
            "content": text(10 * n + i),
            "rationale": "r",
            **spec,
        }
        for n, s in enumerate(("train", "validation", "eval"))
        for i in range(6)
    ]
    write_jsonl(tmp_path / "items.jsonl", items)
    labels = [{"id": it["id"], "kept": not it["id"].endswith("i005")} for it in items]
    write_jsonl(tmp_path / "labels.jsonl", labels[:-1])
    with pytest.raises(RuntimeError, match="1 items have no label"):
        build_dataset.build_splits(tmp_path, seed=0)

    write_jsonl(tmp_path / "labels.jsonl", labels)
    build_dataset.build_splits(tmp_path, seed=0)
    frozen = {p.stem: [json.loads(x) for x in p.read_text().splitlines()] for p in (tmp_path / "frozen").iterdir()}
    assert {k: len(v) for k, v in frozen.items()} == {
        "train": 3,
        "stage_d_reserve": 2,
        "validation": 5,
        "eval": 5,
        "dropped_near_duplicates": 0,
    }
    assert all(Policy.from_dict(r["policy"]) == policy(2) for r in frozen["eval"])
    assert not any(r["id"].endswith("i005") for rows in frozen.values() for r in rows)
    assert (tmp_path / "hand_check.txt").read_text().count("=== ") == 3


def test_hand_check_text_shows_rules_content_and_target() -> None:
    r = {
        "id": "x",
        "policy": asdict(policy(2)),
        "domain": "d",
        "platform": "p",
        "slice": "few_rule",
        "difficulty": "subtle",
        "injection": "",
        "hard_negative": "",
        "format": "a post",
        "content": "CONTENT",
        "violation": 1,
        "violated_rules": ["R2"],
        "rationale": "why",
    }
    out = hand_check_text([r], seed=0)
    assert "R2: T2: Def." in out and "CONTENT" in out and "target: violates R2" in out
