"""Stage C rows for effort-conditioned SFT, built from Stage B's graded samples and hinted traces. Each item gives up to
one row per effort level: `low` the shortest correct `low` sample (else the shortest correct sample of another level
that passes the prefill check at `low`), `medium` the shortest correct `medium` sample, `high` a typical-length correct
`high` sample kept whole; hard items take their verified hinted traces at `medium` and `high`. General anchor rows, the
base's own `medium` answers to general instructions (`anchors.py`), are mixed in at a set fraction.

`python sft_rows.py build|low-candidates|prefill-low|smoke ...`; see `--help`. `prefill-low` needs the served base
model, so it runs in an HF job; the rest run on the host."""

from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from client import read_jsonl, run_jsonl
from gold_items import gold_verdict, item_messages, load_items
from prefill import check_trace, verify_render
from served_model import ServedModel
from verdict import EFFORTS

logger = logging.getLogger(__name__)

# The reasoning parser drops the special tokens around the channel name, so every reasoning string Stage B collected
# starts with the bare word `analysis`. The template writes the channel itself; a row must not train the word.
CHANNEL_LEAK = "analysis"
# A general answer that wandered into a tool-call channel the template never offered; not behavior to keep.
TOOL_CALL_LEAK = "commentary to="
MAX_LENGTH = 8192  # the SFT config's max_length
CHARS_PER_TOKEN = 3.0  # a deliberately low estimate for prompt text, so a row near the limit is dropped, never cut
TEMPLATE_OVERHEAD = 64  # harmony preamble and turn markers, in tokens
LOW_CANDIDATES = 3  # the shortest correct samples of other levels tried at `low` for an item without one
ANCHOR_FRACTION = 0.12
SEED = 42


def clean_reasoning(text: str) -> str:
    """The reasoning without the channel name the parser leaves at its start."""
    return text[len(CHANNEL_LEAK) :] if text.startswith(CHANNEL_LEAK) else text


def usable(sample: dict) -> bool:
    """A sample a row can train on: correct, finished, with reasoning."""
    return sample["correct"] and sample["finish_reason"] == "stop" and bool(clean_reasoning(sample["reasoning"]))


def shortest(samples: list[dict]) -> dict | None:
    return min(samples, key=lambda s: s["reasoning_tokens"], default=None)


def typical(samples: list[dict]) -> dict | None:
    """The sample closest to the median length of `samples`, the shorter on a tie."""
    if not samples:
        return None
    median = statistics.median(s["reasoning_tokens"] for s in samples)
    return min(samples, key=lambda s: (abs(s["reasoning_tokens"] - median), s["reasoning_tokens"]))


def estimated_tokens(messages: list[dict], reasoning_tokens: int) -> int:
    chars = sum(len(m["content"]) for m in messages)
    return int(chars / CHARS_PER_TOKEN) + reasoning_tokens + TEMPLATE_OVERHEAD


def make_row(row_id: str, messages: list[dict], content: str, thinking: str, effort: str, **meta) -> dict:
    return {
        "id": row_id,
        "messages": [*messages, {"role": "assistant", "content": content, "thinking": thinking}],
        "reasoning_effort": effort,
        **meta,
    }


def item_row(item: dict, effort: str, trace: str, reasoning_tokens: int, source: str, bucket: str) -> dict:
    """A training row of an item: its prompt, the trace as the analysis channel and the gold verdict as the answer."""
    return make_row(
        f"{item['id']}:{effort}",
        item_messages(item),
        json.dumps(gold_verdict(item)),
        clean_reasoning(trace),
        effort,
        item_id=item["id"],
        slice=item["slice"],
        bucket=bucket,
        source=source,
        reasoning_tokens=reasoning_tokens,
    )


def samples_by_item(sample_rows: list[dict]) -> dict[str, dict[str, list[dict]]]:
    by_item: dict[str, dict[str, list[dict]]] = defaultdict(dict)
    for row in sample_rows:
        by_item[row["item_id"]][row["effort"]] = row["samples"]
    return by_item


def kept_traces(trace_rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """The verified hinted traces by (item id, effort), shaped like samples."""
    out: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in trace_rows:
        for c in row["candidates"]:
            if c["kept"]:
                out[row["item_id"], row["effort"]].append(
                    {"reasoning": c["trace"], "reasoning_tokens": c["reasoning_tokens"]}
                )
    return out


def low_candidates(samples: dict[str, list[dict]], k: int = LOW_CANDIDATES) -> list[dict]:
    """For an item with no usable `low` sample: the k shortest usable samples of the other levels, distinct traces."""
    pool = sorted(
        (s for e in EFFORTS if e != "low" for s in samples.get(e, []) if usable(s)),
        key=lambda s: s["reasoning_tokens"],
    )
    seen, out = set(), []
    for s in pool:
        trace = clean_reasoning(s["reasoning"])
        if trace not in seen:
            seen.add(trace)
            out.append({"trace": trace, "reasoning_tokens": s["reasoning_tokens"]})
        if len(out) == k:
            break
    return out


def build_item_rows(
    items: dict[str, dict],
    sample_rows: list[dict],
    buckets: dict[str, str],
    trace_rows: list[dict],
    low_prefill: dict[str, dict],
    trace_buckets: frozenset[str] = frozenset({"hard"}),
) -> tuple[list[dict], Counter]:
    """Up to one row per item and effort level, with a count of why each missing row is missing. Items in
    `trace_buckets` take their `medium` and `high` rows from verified hinted traces."""
    by_item = samples_by_item(sample_rows)
    traces = kept_traces(trace_rows)
    rows, missing = [], Counter()
    for item_id in sorted(by_item):
        item, bucket = items.get(item_id), buckets.get(item_id)
        if item is None or bucket is None:
            missing["item not in the item set or not bucketed"] += 1
            continue
        samples = by_item[item_id]
        for effort in EFFORTS:
            usable_here = [s for s in samples.get(effort, []) if usable(s)]
            if effort == "low":
                pick = shortest(usable_here)
                if pick is not None:
                    rows.append(item_row(item, effort, pick["reasoning"], pick["reasoning_tokens"], "sample", bucket))
                    continue
                checked = low_prefill.get(item_id)
                if checked is not None and checked.get("kept") is not None:
                    k = checked["kept"]
                    rows.append(item_row(item, effort, k["trace"], k["reasoning_tokens"], "low_fallback", bucket))
                else:
                    missing["low: no correct sample" + (", none passed prefill" if checked else ", not checked")] += 1
                continue
            if bucket in trace_buckets:
                choose = shortest if effort == "medium" else typical
                pick = choose(traces.get((item_id, effort), []))
                if pick is None:
                    missing[f"{effort}: {bucket} item without a verified trace"] += 1
                    continue
                rows.append(item_row(item, effort, pick["reasoning"], pick["reasoning_tokens"], "trace", bucket))
                continue
            pick = (shortest if effort == "medium" else typical)(usable_here)
            if pick is None:
                missing[f"{effort}: no correct sample"] += 1
                continue
            rows.append(item_row(item, effort, pick["reasoning"], pick["reasoning_tokens"], "sample", bucket))
    return rows, missing


def anchor_rows(anchors: list[dict]) -> list[dict]:
    """Rows from `anchors.py collect` output: the base's finished `medium` answers with a clean analysis channel."""
    out = []
    for a in anchors:
        thinking = clean_reasoning(a["reasoning"])
        if a["finish_reason"] != "stop" or not thinking or not a["content"].strip():
            continue
        if not a["reasoning"].startswith(CHANNEL_LEAK) or TOOL_CALL_LEAK in a["reasoning"] + a["content"]:
            continue
        out.append(
            make_row(
                a["id"],
                [{"role": "user", "content": a["prompt"]}],
                a["content"],
                thinking,
                "medium",
                item_id=a["id"],
                slice="anchor",
                bucket="anchor",
                source="anchor",
                reasoning_tokens=a["reasoning_tokens"],
            )
        )
    return out


def mix(task_rows: list[dict], anchors: list[dict], fraction: float, seed: int = SEED) -> list[dict]:
    """Task rows plus enough anchors to make `fraction` of the whole, shuffled."""
    rng = random.Random(seed)
    want = round(fraction / (1 - fraction) * len(task_rows)) if fraction > 0 else 0
    if want > len(anchors):
        logger.warning("anchor rows: want %d for %.0f%%, only %d usable", want, 100 * fraction, len(anchors))
    chosen = rng.sample(anchors, min(want, len(anchors)))
    rows = task_rows + chosen
    rng.shuffle(rows)
    return rows


def fits(row: dict, max_length: int = MAX_LENGTH) -> bool:
    return estimated_tokens(row["messages"], row["reasoning_tokens"]) <= max_length


def summary(rows: list[dict], missing: Counter, dropped_long: int) -> str:
    lines = [f"rows: {len(rows)}"]
    for key in ("source", "reasoning_effort", "bucket", "slice"):
        counts = Counter(r[key] for r in rows)
        lines.append(f"by {key}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    for effort in EFFORTS:
        tokens = [r["reasoning_tokens"] for r in rows if r["reasoning_effort"] == effort and r["source"] != "anchor"]
        if tokens:
            lines.append(f"reasoning tokens at {effort}: median {statistics.median(tokens):.0f}, max {max(tokens)}")
    lines.append(f"dropped as longer than {MAX_LENGTH} tokens (estimated): {dropped_long}")
    lines += [f"missing, {why}: {n}" for why, n in sorted(missing.items())]
    return "\n".join(lines) + "\n"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def load_set(args) -> tuple[dict[str, dict], list[dict], dict[str, str]]:
    items = {i["id"]: i for i in load_items(args.items, None if args.split == "all" else args.split)}
    exclude = {r["id"] for path in args.exclude for r in read_jsonl(path)}
    if args.only:
        only = {r["id"] for r in read_jsonl(args.only)}
        items = {k: v for k, v in items.items() if k in only}
    items = {k: v for k, v in items.items() if k not in exclude}
    sample_rows = [r for r in read_jsonl(args.samples) if r["item_id"] in items]
    buckets = {b["id"]: b["bucket"] for b in read_jsonl(args.buckets)}
    return items, sample_rows, buckets


def cmd_build(args) -> int:
    items, sample_rows, buckets = load_set(args)
    trace_rows = read_jsonl(args.traces) if args.traces else []
    low_prefill = {r["id"]: r for r in read_jsonl(args.low_prefill)} if args.low_prefill else {}
    task_rows, missing = build_item_rows(
        items, sample_rows, buckets, trace_rows, low_prefill, frozenset(args.trace_buckets.split(","))
    )
    anchors = [r for path in args.anchors for r in anchor_rows(read_jsonl(path))]
    rows = mix(task_rows, anchors, args.anchor_fraction if anchors else 0.0)
    kept = [r for r in rows if fits(r)]
    report = summary(kept, missing, len(rows) - len(kept))
    write_jsonl(args.out, kept)
    args.out.with_suffix(".report.txt").write_text(report, encoding="utf-8")
    sys.stdout.write(report)
    return 0


def cmd_low_candidates(args) -> int:
    """Items whose `low` row needs the prefill fallback, each with its policy and candidate traces, so the job reads
    nothing else."""
    items, sample_rows, _ = load_set(args)
    out = []
    for item_id, samples in sorted(samples_by_item(sample_rows).items()):
        if set(samples) != set(EFFORTS) or any(usable(s) for s in samples["low"]):
            continue
        candidates = low_candidates(samples)
        if candidates:
            out.append({"id": item_id, "item": items[item_id], "candidates": candidates})
    write_jsonl(args.out, out)
    logger.info(
        "%d items need the low fallback, %d candidate traces", len(out), sum(len(r["candidates"]) for r in out)
    )
    return 0


def cmd_prefill_low(args) -> int:
    rows = read_jsonl(args.candidates)
    if not rows:
        return 0
    model = ServedModel(args.base_url)
    verify_render(model, item_messages(rows[0]["item"]), "low")

    def check(row: dict) -> dict:
        tried = []
        for c in row["candidates"]:
            result = check_trace(model, row["item"], "low", c["trace"])
            tried.append(
                {"reasoning_tokens": c["reasoning_tokens"], "answer": result["answer"], "correct": result["correct"]}
            )
            if result["correct"]:
                return {"kept": c, "tried": tried}
        return {"kept": None, "tried": tried}

    written, done, failed = run_jsonl(rows, args.out, check, args.workers)
    kept = sum(r["kept"] is not None for r in read_jsonl(args.out))
    logger.info("low fallback: %d written, %d done, %d failed; %d items kept a trace", written, done, failed, kept)
    return 1 if failed else 0


def cmd_smoke(args) -> int:
    """A small row set covering every effort level, source and bucket present, for the SFT smoke test."""
    rng = random.Random(SEED)
    pool = [r for path in args.rows for r in read_jsonl(path)]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in pool:
        groups[r["source"], r["reasoning_effort"], r["bucket"]].append(r)
    chosen, seen = [], set()
    while len(chosen) < args.n and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(chosen) < args.n:
                r = groups[key].pop(rng.randrange(len(groups[key])))
                if r["id"] not in seen:
                    seen.add(r["id"])
                    chosen.append(r)
    rng.shuffle(chosen)
    write_jsonl(args.out, chosen)
    sys.stdout.write(summary(chosen, Counter(), 0))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("build", "write the SFT rows and their report"),
        ("low-candidates", "write the items whose low row needs the prefill fallback"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--items", type=Path, required=True, help="a frozen split file, or a Stage A run directory")
        p.add_argument("--split", default="train", help="'all' for every split")
        p.add_argument("--only", type=Path, help="restrict to the item ids of this file (the frozen train split)")
        p.add_argument("--exclude", type=Path, action="append", default=[], help="leave out these ids (the reserve)")
        p.add_argument("--samples", type=Path, required=True)
        p.add_argument("--buckets", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if name == "build":
            p.add_argument("--traces", type=Path)
            p.add_argument("--low-prefill", type=Path)
            p.add_argument("--trace-buckets", default="hard", help="buckets whose medium and high rows are traces")
            p.add_argument("--anchors", type=Path, action="append", default=[])
            p.add_argument("--anchor-fraction", type=float, default=ANCHOR_FRACTION)
    p = sub.add_parser("prefill-low", help="run the prefill check at low on the candidates (needs the server)")
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--base-url", default="http://localhost:8000")
    p = sub.add_parser("smoke", help="pick a small covering row set for the SFT smoke test")
    p.add_argument("--rows", type=Path, action="append", required=True)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return {
        "build": cmd_build,
        "low-candidates": cmd_low_candidates,
        "prefill-low": cmd_prefill_low,
        "smoke": cmd_smoke,
    }[args.command](args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
