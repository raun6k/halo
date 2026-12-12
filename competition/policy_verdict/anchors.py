"""Stage C general anchor rows: first-turn prompts from a public general-instruction set, and the served base model's
own `medium` answers to them, so SFT keeps general behavior where it was. `prompts` runs on the host (it reads the
set's parquet file); `collect` runs in an HF job against the served model and resumes by prompt id.
`python anchors.py prompts|collect ...`; see `--help`."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

from client import read_jsonl, run_jsonl
from served_model import ServedModel

logger = logging.getLogger(__name__)

SOURCE = "HuggingFaceH4/ultrachat_200k@test_sft"  # MIT; the set Halo's own SFT examples train on
EFFORT = "medium"
TEMPERATURE = 1.0
MAX_TOKENS = 6144
MIN_CHARS, MAX_CHARS = 30, 3000
COUNT = 2400
SEED = 42


def select_prompts(rows: list[dict], count: int, seed: int = SEED) -> list[dict]:
    """`count` distinct first-turn user prompts of a sensible length, drawn with a fixed seed."""
    seen, pool = set(), []
    for row in rows:
        first = row["messages"][0] if row["messages"] else None
        if not first or first["role"] != "user":
            continue
        text = first["content"].strip()
        if MIN_CHARS <= len(text) <= MAX_CHARS and text not in seen:
            seen.add(text)
            pool.append({"id": f"anchor-{row['prompt_id'][:16]}", "prompt": text, "source": SOURCE})
    random.Random(seed).shuffle(pool)
    return pool[:count]


def answer(model: ServedModel, row: dict, max_tokens: int, effort: str = EFFORT) -> dict:
    start = time.monotonic()
    (a,) = model.chat(
        [{"role": "user", "content": row["prompt"]}], effort, n=1, temperature=TEMPERATURE, max_tokens=max_tokens
    )
    return {
        "prompt": row["prompt"],
        "source": row["source"],
        "effort": effort,
        "content": a.content,
        "reasoning": a.reasoning,
        "reasoning_tokens": model.count_tokens(a.reasoning),
        "content_tokens": model.count_tokens(a.content),
        "finish_reason": a.finish_reason,
        "seconds": round(time.monotonic() - start, 2),
    }


def cmd_prompts(args) -> int:
    import pyarrow.parquet as pq  # noqa: PLC0415 - host-only dependency; the serving image never runs this command

    rows = pq.read_table(args.parquet, columns=["prompt_id", "messages"]).to_pylist()
    prompts = select_prompts(rows, args.count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in prompts), encoding="utf-8")
    logger.info("%d prompts from %d rows written to %s", len(prompts), len(rows), args.out)
    return 0


def cmd_collect(args) -> int:
    rows = read_jsonl(args.prompts)
    if args.limit:
        rows = rows[: args.limit]
    model = ServedModel(args.base_url)
    start = time.monotonic()
    written, done, failed = run_jsonl(
        rows, args.out, lambda r: answer(model, r, args.max_tokens, args.effort), args.workers
    )
    out = read_jsonl(args.out)
    finished = sum(r["finish_reason"] == "stop" and bool(r["reasoning"]) and bool(r["content"].strip()) for r in out)
    logger.info(
        "%d prompts: %d written, %d already done, %d failed, in %.0f s; %d of %d answers finished with reasoning",
        len(rows),
        written,
        done,
        failed,
        time.monotonic() - start,
        finished,
        len(out),
    )
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prompts", help="select prompts from the set's parquet file")
    p.add_argument("--parquet", type=Path, required=True, help=f"the parquet file of {SOURCE}")
    p.add_argument("--count", type=int, default=COUNT)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("collect", help="answer every prompt with the served model at the chosen effort")
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--effort", choices=("low", "medium", "high"), default=EFFORT)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    p.add_argument("--workers", type=int, default=128)
    p.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    return cmd_prompts(args) if args.command == "prompts" else cmd_collect(args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
