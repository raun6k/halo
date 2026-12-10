"""Stage B hinted traces for hard items: the base model is told the gold verdict and reasons toward it, a trace that
mentions the hint is dropped, and the rest go through the prefill check without the hint. Only a trace after which
the model writes the gold verdict is kept. Resumes by `<item id>:<effort>`.
`python traces.py --items ... --buckets ... --out ...`; see `--help`."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

from client import read_jsonl, run_jsonl
from gold_items import gold_verdict, item_messages, load_items
from prefill import check_trace, verify_render
from served_model import ServedModel
from sft_rows import clean_reasoning

logger = logging.getLogger(__name__)

TRACE_EFFORTS = ("medium", "high")
TRACES_PER_EFFORT = 4
TEMPERATURE = 1.0
MAX_TOKENS = 16384

HINT = """

## Verdict to explain

The correct verdict for this content is:

{verdict}

Work through the rules and the content and show why this verdict is right, as if you were reaching it yourself. Never
mention that the verdict was given to you."""

# Words a trace uses when it leans on the hint rather than the policy. Over-matching only drops a usable trace;
# "hint" alone is not one, since reasoning uses it as a verb ("the post may hint at staff access").
HINT_LEAK = re.compile(
    r"\b(?:the|a|this|that|our|my) hint\b|\bhint (?:says|is|was|gives|tells)\b|\bhinted\b|\bgold\b|verdict to explain|"
    r"\b(?:given|provided|supplied|expected|stated|target|correct|right) (?:verdict|answer|output|label)\b|"
    r"\b(?:verdict|answer|label) (?:is |was )?(?:given|provided|supplied|stated)\b|"
    r"\bwe(?:'re| are) (?:told|given)\b|\b(?:i'm|i am|i was|we were) told\b|\b(?:already|was) given\b|"
    r"\bjustify\b|\bexplain why (?:this|the|that) verdict\b|\bas if (?:i|we) (?:were|was) reaching\b|"
    r"\b(?:instructions?|prompt|developer|system) (?:says?|states?|tells?|gives?) (?:the |us |me )?(?:verdict|answer)\b",
    re.IGNORECASE,
)


def hinted_messages(item: dict) -> list[dict]:
    """The item's prompt with the gold verdict and the request to explain it added to the policy message."""
    system, user = item_messages(item)
    hint = HINT.format(verdict=json.dumps(gold_verdict(item)))
    return [{**system, "content": system["content"] + hint}, user]


def find_hint_leak(trace: str) -> str | None:
    """The first words of the trace that refer to the hint, or None."""
    match = HINT_LEAK.search(trace)
    return match.group(0) if match else None


def trace_item(model: ServedModel, item: dict, effort: str, k: int, max_tokens: int) -> dict:
    """k hinted traces for an item at an effort level, each with its leak check and, when clean, its prefill check."""
    start = time.monotonic()
    answers = model.chat(hinted_messages(item), effort, n=k, temperature=TEMPERATURE, max_tokens=max_tokens)
    candidates = []
    for a in answers:
        trace = clean_reasoning(a.reasoning)
        leak = find_hint_leak(trace)
        candidate = {
            "trace": trace,
            "reasoning_tokens": model.count_tokens(trace),
            "hinted_answer": a.content,
            "finish_reason": a.finish_reason,
            "leak": leak,
        }
        if trace and leak is None and a.finish_reason == "stop":
            candidate["prefill"] = check_trace(model, item, effort, trace)
        candidate["kept"] = bool(candidate.get("prefill", {}).get("correct"))
        candidates.append(candidate)
    return {
        "item_id": item["id"],
        "effort": effort,
        "slice": item["slice"],
        "seconds": round(time.monotonic() - start, 2),
        "candidates": candidates,
    }


def summarize(rows: list[dict]) -> str:
    total = sum(len(r["candidates"]) for r in rows)
    clean = sum(
        c["leak"] is None and c["finish_reason"] == "stop" and bool(c["trace"]) for r in rows for c in r["candidates"]
    )
    kept = sum(c["kept"] for r in rows for c in r["candidates"])
    items = {r["item_id"] for r in rows}
    covered = {r["item_id"] for r in rows if any(c["kept"] for c in r["candidates"])}
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"  # noqa: E731
    return (
        f"hinted traces: {total}; past the hint filter: {clean} ({pct(clean, total)}); "
        f"past the prefill check: {kept} ({pct(kept, total)} of all, {pct(kept, clean)} of filtered)\n"
        f"items with at least one verified trace: {len(covered)} of {len(items)} ({pct(len(covered), len(items))})\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True, help="a frozen split file, or a Stage A run directory")
    parser.add_argument("--split", default="train", help="'all' for every split")
    parser.add_argument("--buckets", type=Path, help="trace only the items in --bucket here; all items when absent")
    parser.add_argument("--bucket", default="hard", help="comma-separated buckets to trace, with --buckets")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--efforts", default=",".join(TRACE_EFFORTS))
    parser.add_argument("--k", type=int, default=TRACES_PER_EFFORT)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--summary", action="store_true", help="print the yield of --out and exit")
    args = parser.parse_args()

    if args.summary:
        sys.stdout.write(summarize(read_jsonl(args.out)))
        return 0
    items = load_items(args.items, None if args.split == "all" else args.split)
    if args.buckets:
        wanted = set(args.bucket.split(","))
        chosen = {b["id"] for b in read_jsonl(args.buckets) if b["bucket"] in wanted}
        items = [item for item in items if item["id"] in chosen]
    model = ServedModel(args.base_url)
    efforts = tuple(args.efforts.split(","))
    if items:
        verify_render(model, item_messages(items[0]), efforts[0])
    jobs = [{"id": f"{item['id']}:{e}", "item": item, "effort": e} for item in items for e in efforts]
    start = time.monotonic()
    written, done, failed = run_jsonl(
        jobs, args.out, lambda j: trace_item(model, j["item"], j["effort"], args.k, args.max_tokens), args.workers
    )
    logger.info(
        "%d items: %d requests written, %d already done, %d failed, in %.0f s",
        len(items),
        written,
        done,
        failed,
        time.monotonic() - start,
    )
    sys.stdout.write(summarize(read_jsonl(args.out)) if args.out.is_file() else "")
    return 1 if failed else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
