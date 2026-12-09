"""The last steps of Stage A: n-gram contamination control over the kept items, the Stage D reserve set aside from
train, the frozen split rows, and the sample of train rows read by hand."""

import random
import re
from collections import Counter

from verdict import Policy

SHINGLE_WORDS = 5
NEAR_DUPLICATE = 0.5  # Jaccard similarity of two items' word 5-gram sets at which they count as one item
HELD_OUT = ("validation", "eval")  # deduplicated before train, so a train item never removes a held-out one
STAGE_D_RESERVE = 1000
HAND_CHECK_ROWS = 100
VERDICT_JSON = re.compile(r'\{\s*"violation"\s*:')


def shingles(text: str) -> frozenset[str]:
    """The item's word 5-grams after lowercasing and dropping punctuation; a shorter text is one shingle."""
    words = re.findall(r"\w+", text.lower())
    n = min(SHINGLE_WORDS, len(words))
    return frozenset(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))


def drop_verdict_lookalikes(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(kept rows, dropped records). Drops each train injection item whose content holds a verdict JSON object: the
    held-out forged-verdict injection is a verdict JSON in the content, so training on one would leak it into train."""
    kept, dropped = [], []
    for row in rows:
        if row["split"] == "train" and row["injection"] and VERDICT_JSON.search(row["content"]):
            dropped.append({"id": row["id"], "split": row["split"], "injection": row["injection"]})
        else:
            kept.append(row)
    return kept, dropped


def drop_reviewed(rows: list[dict], reviewed: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """(kept rows, dropped records). Drops each row whose id a hand review found ambiguous, keyed id -> reason.
    Raises on a reviewed id no row holds, which would mean the review names an item that is not frozen."""
    missing = set(reviewed) - {r["id"] for r in rows}
    if missing:
        raise ValueError(f"reviewed ids not in the frozen rows: {sorted(missing)}")
    kept = [r for r in rows if r["id"] not in reviewed]
    dropped = [{"id": r["id"], "split": r["split"], "reason": reviewed[r["id"]]} for r in rows if r["id"] in reviewed]
    return kept, dropped


def drop_near_duplicates(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(kept rows, dropped records). Rows are taken held-out splits first, then by id, and a row is dropped when it
    is a near duplicate of a row already kept: within one split, or a train row near a validation or eval row."""
    order = {split: i for i, split in enumerate(HELD_OUT)}
    ordered = sorted(rows, key=lambda r: (order.get(r["split"], len(order)), r["id"]))
    postings: dict[str, list[int]] = {}
    kept: list[dict] = []
    kept_shingles: list[frozenset[str]] = []
    dropped = []
    for row in ordered:
        own = shingles(row["content"])
        shared = Counter(i for s in own for i in postings.get(s, ()))
        match = None
        for i, n in shared.most_common():
            similarity = n / (len(own) + len(kept_shingles[i]) - n)
            other = kept[i]
            crosses = other["split"] != row["split"] and row["split"] in HELD_OUT
            if similarity >= NEAR_DUPLICATE and not crosses:
                match = {
                    "id": row["id"],
                    "split": row["split"],
                    "near": other["id"],
                    "similarity": round(similarity, 3),
                }
                break
        if match:
            dropped.append(match)
            continue
        for s in own:
            postings.setdefault(s, []).append(len(kept))
        kept.append(row)
        kept_shingles.append(own)
    return kept, dropped


def take_reserve(train: list[dict], n: int, seed: int) -> tuple[list[dict], list[dict]]:
    """(train, reserve): `n` rows set aside with each slice in its train proportion. Raises when train has no more
    than `n` rows, which would leave nothing to train on."""
    if len(train) <= n:
        raise ValueError(f"train has {len(train)} rows, not more than the {n} the Stage D reserve takes")
    shuffled = sorted(train, key=lambda r: r["id"])
    random.Random(seed).shuffle(shuffled)
    by_slice = sorted(shuffled, key=lambda r: r["slice"])  # stable: shuffled within each slice
    picked = {round(i * len(by_slice) / n) for i in range(n)}  # systematic sampling over the slice-sorted rows
    reserve = [r for i, r in enumerate(by_slice) if i in picked]
    rest = [r for i, r in enumerate(by_slice) if i not in picked]
    return sorted(rest, key=lambda r: r["id"]), sorted(reserve, key=lambda r: r["id"])


def frozen_row(item: dict, policy_row: dict) -> dict:
    """One self-contained dataset row: the policy, the content and its target verdict, and how it was made."""
    return {
        "id": item["id"],
        "split": item["split"],
        "slice": item["slice"],
        "policy_id": item["policy_id"],
        "domain": policy_row["domain"],
        "platform": policy_row["platform"],
        "policy": policy_row["policy"],
        "content": item["content"],
        "violation": item["violation"],
        "violated_rules": item["violated_rules"],
        "difficulty": item["difficulty"],
        "injection": item["injection"],
        "hard_negative": item["hard_negative"],
        "format": item["format"],
        "rationale": item["rationale"],
    }


def hand_check_text(rows: list[dict], seed: int) -> str:
    """A random `HAND_CHECK_ROWS` of `rows`, each with its policy's rules (titles and definitions), the content and
    the target, laid out for reading."""
    sample = random.Random(seed).sample(sorted(rows, key=lambda r: r["id"]), min(HAND_CHECK_ROWS, len(rows)))
    blocks = []
    for n, row in enumerate(sample, 1):
        policy = Policy.from_dict(row["policy"])
        target = f"violates {', '.join(row['violated_rules'])}" if row["violation"] else "does not violate"
        made = ", ".join(x for x in (row["slice"], row["difficulty"], row["injection"], row["hard_negative"]) if x)
        lines = [
            f"=== {n}. {row['id']}  [{made}; {row['format']}]",
            f"policy: {policy.name} ({row['domain']}, {row['platform']})",
            *(f"  {r.id}: {r.title}: {r.definition}" for r in policy.rules),
            "",
            row["content"],
            "",
            f"target: {target}",
            f"generator's rationale: {row['rationale']}",
            "",
        ]
        blocks.append("\n".join(lines))
    return "\n".join(blocks)
