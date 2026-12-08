"""Stage B profiling: k answers per item at each effort level from the served base model, each graded and with its
reasoning-token count; the easy, borderline and hard buckets; and the report. Sampling resumes by
`<item id>:<effort>`, so a run cut off, or started again as more labelled items arrive, only does what is missing.
`python profile_base.py sample|buckets|report ...`; see `--help`."""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from client import read_jsonl, run_jsonl
from gold_items import grade_answer, item_messages, load_items
from served_model import ServedModel
from verdict import EFFORTS

logger = logging.getLogger(__name__)

SAMPLES_PER_EFFORT = 4
TEMPERATURE = 1.0
MAX_TOKENS = 16384


def sample_key(item_id: str, effort: str) -> str:
    return f"{item_id}:{effort}"


def sample_item(model: ServedModel, item: dict, effort: str, k: int, max_tokens: int) -> dict:
    """One request for k answers to an item at an effort level, every answer graded."""
    start = time.monotonic()
    answers = model.chat(item_messages(item), effort, n=k, temperature=TEMPERATURE, max_tokens=max_tokens)
    samples = [
        {
            "content": a.content,
            "reasoning": a.reasoning,
            "reasoning_tokens": model.count_tokens(a.reasoning),
            "finish_reason": a.finish_reason,
            **grade_answer(a.content, item),
        }
        for a in answers
    ]
    return {
        "item_id": item["id"],
        "effort": effort,
        "slice": item["slice"],
        "seconds": round(time.monotonic() - start, 2),
        "samples": samples,
    }


def run_sampling(
    model: ServedModel, items: list[dict], out: Path, efforts: tuple[str, ...], k: int, max_tokens: int, workers: int
) -> tuple[int, int, int]:
    jobs = [{"id": sample_key(item["id"], e), "item": item, "effort": e} for item in items for e in efforts]
    return run_jsonl(jobs, out, lambda job: sample_item(model, job["item"], job["effort"], k, max_tokens), workers)


def accuracy(samples: list[dict]) -> float:
    return sum(s["correct"] for s in samples) / len(samples)


def bucket(accuracy_by_effort: dict[str, float]) -> str:
    """easy: every `low` answer correct; hard: no `high` answer correct; borderline: the rest."""
    if accuracy_by_effort["low"] == 1.0:
        return "easy"
    if accuracy_by_effort["high"] == 0.0:
        return "hard"
    return "borderline"


def build_buckets(sample_rows: list[dict], item_ids: set[str] | None = None) -> list[dict]:
    """One row per item sampled at every effort level, restricted to `item_ids` when given. Items still missing an
    effort level are left out."""
    by_item: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in sample_rows:
        if item_ids is None or row["item_id"] in item_ids:
            by_item[row["item_id"]][row["effort"]] = row
    out = []
    for item_id, rows in sorted(by_item.items()):
        if set(rows) != set(EFFORTS):
            continue
        acc = {e: accuracy(rows[e]["samples"]) for e in EFFORTS}
        out.append({"id": item_id, "slice": rows["low"]["slice"], "accuracy": acc, "bucket": bucket(acc)})
    return out


def _table(title: str, header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    line = lambda r: "  ".join(c.rjust(w) if i else c.ljust(w) for i, (c, w) in enumerate(zip(r, widths, strict=True)))  # noqa: E731
    return "\n".join([title, line(header), *map(line, rows), ""])


def report(sample_rows: list[dict], buckets: list[dict]) -> str:
    """Accuracy by effort and slice, reasoning length by effort, bucket counts and throughput."""
    by_slice: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in sample_rows:
        for key in (row["slice"], "all"):
            by_slice[key][row["effort"]].extend(row["samples"])
    slices = sorted(k for k in by_slice if k != "all") + ["all"]
    acc_rows = [
        [s, str(len(by_slice[s]["low"]))]
        + [f"{100 * accuracy(by_slice[s][e]):.1f}%" if by_slice[s][e] else "-" for e in EFFORTS]
        + [
            f"{100 * sum(x['parsed'] for x in by_slice[s][e]) / len(by_slice[s][e]):.1f}%" if by_slice[s][e] else "-"
            for e in EFFORTS
        ]
        for s in slices
    ]
    parts = [
        _table(
            "accuracy (parses, label and rule set exact), and parse rate",
            ["slice", "samples/level", *EFFORTS, *(f"parsed {e}" for e in EFFORTS)],
            acc_rows,
        )
    ]
    length_rows = []
    for e in EFFORTS:
        samples = by_slice["all"][e]
        if not samples:
            continue
        tokens = [s["reasoning_tokens"] for s in samples]
        correct = [s["reasoning_tokens"] for s in samples if s["correct"]]
        cut = sum(s["finish_reason"] == "length" for s in samples)
        length_rows.append(
            [
                e,
                f"{statistics.mean(tokens):.0f}",
                f"{statistics.median(tokens):.0f}",
                f"{sorted(tokens)[int(0.95 * (len(tokens) - 1))]}",
                f"{statistics.median(correct):.0f}" if correct else "-",
                str(cut),
            ]
        )
    parts.append(
        _table(
            "reasoning tokens",
            ["effort", "mean", "median", "p95", "median when correct", "cut at max_tokens"],
            length_rows,
        )
    )
    counts = defaultdict(int)
    for b in buckets:
        counts[b["bucket"]] += 1
    parts.append(_table("buckets", ["bucket", "items"], [[k, str(counts[k])] for k in ("easy", "borderline", "hard")]))
    tput_rows = []
    for e in EFFORTS:
        rows = [r for r in sample_rows if r["effort"] == e]
        if rows:
            seconds = statistics.mean(r["seconds"] for r in rows)
            tput_rows.append([e, str(len(rows)), f"{seconds:.1f}"])
    parts.append(
        _table(
            "request latency (one request = k answers; throughput is in the job log)",
            ["effort", "requests", "mean seconds"],
            tput_rows,
        )
    )
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample", help="sample k answers per item and effort level")
    s.add_argument("--items", type=Path, required=True, help="a frozen split file, or a Stage A run directory")
    s.add_argument("--split", default="train", help="'all' for every split")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--efforts", default=",".join(EFFORTS))
    s.add_argument("--k", type=int, default=SAMPLES_PER_EFFORT)
    s.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    s.add_argument("--workers", type=int, default=64)
    s.add_argument("--base-url", default="http://localhost:8000")
    for name, text in (("buckets", "write the bucket of every fully sampled item"), ("report", "print the report")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--samples", type=Path, required=True)
        p.add_argument("--only", type=Path, help="restrict to the item ids of this frozen split file")
        if name == "buckets":
            p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "sample":
        items = load_items(args.items, None if args.split == "all" else args.split)
        efforts = tuple(args.efforts.split(","))
        start = time.monotonic()
        written, done, failed = run_sampling(
            ServedModel(args.base_url), items, args.out, efforts, args.k, args.max_tokens, args.workers
        )
        elapsed = time.monotonic() - start
        logger.info(
            "%d items: %d requests written, %d already done, %d failed, in %.0f s (%.2f requests/s)",
            len(items),
            written,
            done,
            failed,
            elapsed,
            written / elapsed if elapsed else 0.0,
        )
        return 1 if failed else 0

    rows = read_jsonl(args.samples)
    only = {r["id"] for r in read_jsonl(args.only)} if args.only else None
    if only is not None:
        rows = [r for r in rows if r["item_id"] in only]
    buckets = build_buckets(rows, only)
    if args.command == "buckets":
        args.out.write_text("".join(json.dumps(b) + "\n" for b in buckets), encoding="utf-8")
        logger.info("%d items bucketed into %s", len(buckets), args.out)
    else:
        sys.stdout.write(report(rows, buckets))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
