"""Stage C v2 SFT dataset builder: rebalanced (~50/50 violating/benign), frontier-teacher-distilled effort-conditioned
rows with uncompressed `high` effort and multi-effort (`low`/`medium`/`high`) general anchors.

Combines:
  - Prefill-verified frontier teacher traces (`low_concise`, `medium_structured`, `hard_rescue`)
  - Stage B base samples (downsampled easy, uncompressed `high` matching base median ~650 tokens)
  - Optional Firecrawl real-world policy train items + verified traces
  - General anchors across ALL 3 effort levels (`low`, `medium`, `high`)

Usage:
  python sft_rows_v2.py build \
    --items runs/stage-a/frozen/train.jsonl \
    --buckets runs/stage-b/buckets.jsonl \
    --samples runs/stage-b/samples.jsonl \
    --teacher-prefill runs/stage-c-v2/teacher_all_verified.jsonl \
    --anchors runs/stage-c/inputs/anchors.jsonl \
    --out runs/stage-c-v2/rows/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from client import read_jsonl
from gold_items import load_items
from sft_rows import (
    MAX_LENGTH,
    SEED,
    TOOL_CALL_LEAK,
    clean_reasoning,
    fits,
    item_row,
    make_row,
    samples_by_item,
    shortest,
    usable,
    write_jsonl,
)
from verdict import EFFORTS

logger = logging.getLogger(__name__)

TARGET_HIGH_MEDIAN = 650  # keep `high` effort close to base's ~650-token audit-trail depth


def uncompressed_high(samples: list[dict]) -> dict | None:
    """Pick a correct `high` sample closest to TARGET_HIGH_MEDIAN (not shortest!), preventing `high` shrinkage."""
    if not samples:
        return None
    return min(samples, key=lambda s: (abs(s["reasoning_tokens"] - TARGET_HIGH_MEDIAN), -s["reasoning_tokens"]))


def multi_effort_anchors(paths: list[Path], default_effort: str = "medium") -> list[dict]:
    """Load general anchor rows from one or more files, preserving each row's `effort` (low/medium/high)."""
    out = []
    for path in paths:
        for a in read_jsonl(path):
            thinking = clean_reasoning(a.get("reasoning") or "")
            content = (a.get("content") or "").strip()
            if a.get("finish_reason") != "stop" or not thinking or not content:
                continue
            if TOOL_CALL_LEAK in (a.get("reasoning") or "") + content:
                continue
            effort = a.get("effort") or default_effort
            if effort not in EFFORTS:
                continue
            out.append(
                make_row(
                    f"{a['id']}:{effort}",
                    [{"role": "user", "content": a["prompt"]}],
                    content,
                    thinking,
                    effort,
                    item_id=a["id"],
                    slice="anchor",
                    bucket="anchor",
                    source="anchor",
                    reasoning_tokens=a.get("reasoning_tokens", 0),
                )
            )
    return out


def build_v2_rows(
    items: dict[str, dict],
    buckets: dict[str, str],
    sample_rows: list[dict],
    verified_teachers: list[dict],
    anchors: list[dict],
    *,
    easy_keep_neg: int = 1000,
    easy_keep_pos: int = 1400,
    upsample_hard: int = 2,
    anchor_fraction: float = 0.15,
    seed: int = SEED,
) -> tuple[list[dict], Counter]:
    """Build balanced Stage C v2 SFT rows."""
    rng = random.Random(seed)
    by_item = samples_by_item(sample_rows)

    # Index prefill-verified teacher traces by (item_id, effort), keeping shortest for low/medium and longest for high
    teachers: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for t in verified_teachers:
        if t.get("kept"):
            teachers[(t["item_id"], t["effort"])].append(t)

    def best_teacher(item_id: str, effort: str) -> dict | None:
        pool = teachers.get((item_id, effort), [])
        if not pool:
            return None
        if effort == "high":
            return max(pool, key=lambda r: r["reasoning_tokens"])
        return min(pool, key=lambda r: r["reasoning_tokens"])

    # Partition items into priority (hard/borderline/many_rule/injection) vs easy_rest
    hard_border_ids = [iid for iid in sorted(items) if buckets.get(iid) in ("hard", "borderline")]
    easy_ids = [iid for iid in sorted(items) if buckets.get(iid, "easy") == "easy"]
    easy_pos = [iid for iid in easy_ids if items[iid]["violation"] == 1]
    easy_neg = [iid for iid in easy_ids if items[iid]["violation"] == 0]
    # Prioritize many_rule and injection inside easy pools
    for grp in (easy_pos, easy_neg):
        rng.shuffle(grp)
        grp.sort(key=lambda iid: 0 if items[iid]["slice"] in ("many_rule", "injection") else 1)

    selected_easy = easy_pos[:easy_keep_pos] + easy_neg[:easy_keep_neg]
    selected_ids = hard_border_ids + selected_easy

    task_rows: list[dict] = []
    stats: Counter = Counter()

    for iid in selected_ids:
        item = items[iid]
        bucket = buckets.get(iid, "easy")
        samples = by_item.get(iid, {})
        copies = upsample_hard if bucket == "hard" else 1

        for effort in EFFORTS:
            t_pick = best_teacher(iid, effort)
            usable_here = [s for s in samples.get(effort, []) if usable(s)]
            row = None

            if effort == "low":
                b_pick = shortest(usable_here)
                # Prefer ultra-concise verified teacher trace unless base sample is already <= 45 tokens
                if b_pick is not None and b_pick["reasoning_tokens"] <= 45:
                    row = item_row(item, effort, b_pick["reasoning"], b_pick["reasoning_tokens"], "base_short", bucket)
                elif t_pick is not None:
                    row = item_row(item, effort, t_pick["trace"], t_pick["reasoning_tokens"], "teacher_low", bucket)
                elif b_pick is not None:
                    row = item_row(
                        item, effort, b_pick["reasoning"], b_pick["reasoning_tokens"], "base_sample", bucket
                    )
            elif effort == "medium":
                if t_pick is not None:
                    row = item_row(item, effort, t_pick["trace"], t_pick["reasoning_tokens"], "teacher_med", bucket)
                else:
                    b_pick = shortest(usable_here)
                    if b_pick is not None:
                        row = item_row(
                            item, effort, b_pick["reasoning"], b_pick["reasoning_tokens"], "base_sample", bucket
                        )
            else:  # high: keep full uncompressed audit trail
                if bucket == "hard" and t_pick is not None:
                    row = item_row(item, effort, t_pick["trace"], t_pick["reasoning_tokens"], "teacher_high", bucket)
                else:
                    b_pick = uncompressed_high(usable_here)
                    if b_pick is not None:
                        row = item_row(
                            item, effort, b_pick["reasoning"], b_pick["reasoning_tokens"], "base_high", bucket
                        )
                    elif t_pick is not None:
                        row = item_row(
                            item, effort, t_pick["trace"], t_pick["reasoning_tokens"], "teacher_high", bucket
                        )

            if row is None:
                stats[f"missing:{effort}:{bucket}"] += 1
                continue
            if not fits(row, MAX_LENGTH):
                stats["dropped_too_long"] += 1
                continue

            for c in range(copies):
                r_copy = dict(row) if c == 0 else {**row, "id": f"{row['id']}:dup{c}"}
                task_rows.append(r_copy)
                stats[f"kept:{effort}"] += 1

    # Balance anchors across available efforts
    want_anchors = (
        round(anchor_fraction / (1 - anchor_fraction) * len(task_rows)) if anchors and anchor_fraction > 0 else 0
    )
    by_eff_anc: dict[str, list[dict]] = defaultdict(list)
    for a in anchors:
        if fits(a, MAX_LENGTH):
            by_eff_anc[a["reasoning_effort"]].append(a)
    for lst in by_eff_anc.values():
        rng.shuffle(lst)
    chosen_anchors: list[dict] = []
    per_eff = want_anchors // max(1, len(by_eff_anc))
    for eff in sorted(by_eff_anc):
        chosen_anchors.extend(by_eff_anc[eff][:per_eff])
    # Top up from remaining anchors if any effort had fewer than per_eff
    if len(chosen_anchors) < want_anchors:
        used_ids = {r["id"] for r in chosen_anchors}
        rem = [a for lst in by_eff_anc.values() for a in lst if a["id"] not in used_ids]
        rng.shuffle(rem)
        chosen_anchors.extend(rem[: want_anchors - len(chosen_anchors)])

    all_rows = task_rows + chosen_anchors
    rng.shuffle(all_rows)
    return all_rows, stats


def summarize_v2(rows: list[dict], stats: Counter) -> str:
    task = [r for r in rows if r["source"] != "anchor"]
    anc = [r for r in rows if r["source"] == "anchor"]
    viol = Counter(json.loads(r["messages"][-1]["content"])["violation"] for r in task)
    lines = [
        f"total rows: {len(rows)} (task={len(task)}, anchor={len(anc)})",
        f"task label balance: viol=1 {viol[1]} ({100 * viol[1] / max(1, len(task)):.1f}%), viol=0 {viol[0]} ({100 * viol[0] / max(1, len(task)):.1f}%)",
    ]
    for key in ("source", "reasoning_effort", "bucket", "slice"):
        c = Counter(r[key] for r in rows)
        lines.append(f"by {key}: " + ", ".join(f"{k}={v}" for k, v in sorted(c.items())))
    for eff in EFFORTS:
        toks = [r["reasoning_tokens"] for r in task if r["reasoning_effort"] == eff]
        if toks:
            lines.append(
                f"task reasoning tokens [{eff}]: med={statistics.median(toks):.0f}, mean={statistics.mean(toks):.0f}, p90={sorted(toks)[int(0.9 * (len(toks) - 1))]}"
            )
    lines.append("anchors by effort: " + str(dict(sorted(Counter(r["reasoning_effort"] for r in anc).items()))))
    lines += [f"stat {k}: {v}" for k, v in sorted(stats.items())]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--items", type=Path, action="append", required=True)
    b.add_argument("--buckets", type=Path, action="append", default=[])
    b.add_argument("--samples", type=Path, action="append", default=[])
    b.add_argument("--teacher-prefill", type=Path, action="append", default=[])
    b.add_argument("--anchors", type=Path, action="append", default=[])
    b.add_argument("--easy-keep-neg", type=int, default=1000)
    b.add_argument("--easy-keep-pos", type=int, default=1400)
    b.add_argument("--upsample-hard", type=int, default=2)
    b.add_argument("--anchor-fraction", type=float, default=0.15)
    b.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    items = {it["id"]: it for p in args.items for it in load_items(p, None)}
    buckets = {b["id"]: b["bucket"] for p in args.buckets for b in read_jsonl(p)}
    sample_rows = [r for p in args.samples for r in read_jsonl(p)]
    teachers = [r for p in args.teacher_prefill for r in read_jsonl(p)]
    anchors = multi_effort_anchors(args.anchors)

    rows, stats = build_v2_rows(
        items,
        buckets,
        sample_rows,
        teachers,
        anchors,
        easy_keep_neg=args.easy_keep_neg,
        easy_keep_pos=args.easy_keep_pos,
        upsample_hard=args.upsample_hard,
        anchor_fraction=args.anchor_fraction,
    )
    write_jsonl(args.out, rows)
    report = summarize_v2(rows, stats)
    args.out.with_suffix(".report.txt").write_text(report, encoding="utf-8")
    sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
