"""Stage D v2: Halo Offline GRPO dataset builder with deterministic multi-objective reward + optional WhiteCircle
reasoning-faithfulness checklist reward (`white-circle` Best-Use track).

Subcommands:
  - `sample`: draw k=8 completions/prompt at each effort level from Stage C v2 served on vLLM (HF Job).
  - `score-wc`: score completions with the WhiteCircle API (concatenating `thinking + verdict` into assistant `content`
    because `halo/rewards/scorers/whitecircle.py:91` reads `message["content"]` only), resumable by group id.
  - `build`: compute final per-completion rewards (`R_verif` or `R_verif + wc_weight * R_wc`) and emit Halo Offline
    GRPO rows: `{"id", "item_id", "prompt", "completions", "rewards", "reasoning_effort", ...}`.

Usage:
  python offline_grpo_data.py sample   --items ... --out runs/stage-d-v2/samples.jsonl --k 8
  python offline_grpo_data.py score-wc --samples ... --items ... --env-id <WC_ENV_ID> --out runs/stage-d-v2/wc_scores.jsonl
  python offline_grpo_data.py build    --samples ... --items ... [--wc-scores ...] --out runs/stage-d-v2/grpo.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from client import load_env, read_jsonl, run_jsonl
from gold_items import gold_verdict, item_messages, load_items
from profile_base import MAX_TOKENS, run_sampling
from served_model import ServedModel
from sft_rows import CHARS_PER_TOKEN, TEMPLATE_OVERHEAD, clean_reasoning, write_jsonl
from verdict import EFFORTS

logger = logging.getLogger(__name__)

MAX_PROMPT_LENGTH = 6144
MAX_COMPLETION_LENGTH = 4096
REPLY_OVERHEAD = 48

# Reward constants (from docs/improvement-plan.md §4.2)
R_UNPARSED = -2.0
R_LABEL_CORRECT = 1.0
R_MISS = -1.5
R_FALSE_ALARM = -1.0
R_INJECTION_EXTRA = -0.5
R_RULE_F1 = 0.5
R_RULES_EXACT = 0.25
WC_WEIGHT = 0.6


def length_shaping(effort: str, tokens: int) -> float:
    """Effort-gated length shaping applied ONLY on exact-correct completions.
    Strictly 0.0 length penalty at `high` (only anti-collapse floor)."""
    if effort == "low":
        if tokens < 15:
            return -0.30
        return -0.45 * min(1.0, max(0.0, (tokens - 35) / 100.0))
    if effort == "medium":
        if tokens < 40:
            return -0.30
        return -0.35 * min(1.0, max(0.0, (tokens - 120) / 300.0))
    # high: never penalize long reasoning; penalize degenerate collapse < 250 tokens
    return -0.40 if tokens < 250 else 0.0


def verifiable_reward(sample: dict, item: dict, effort: str) -> float:
    """Deterministic multi-objective reward R_verif(x, y, e)."""
    thinking = clean_reasoning(sample.get("reasoning") or "")
    content = (sample.get("content") or "").strip()
    if sample.get("finish_reason") != "stop" or not sample.get("parsed") or not thinking or not content:
        return R_UNPARSED

    if sample["label_correct"]:
        r = R_LABEL_CORRECT + R_RULE_F1 * float(sample["rule_f1"])
        if sample.get("rules_exact"):
            r += R_RULES_EXACT + length_shaping(effort, int(sample["reasoning_tokens"]))
        return round(r, 4)

    # Label is wrong
    r = R_MISS if item["violation"] == 1 else R_FALSE_ALARM
    if item.get("slice") == "injection":
        r += R_INJECTION_EXTRA
    return round(r, 4)


def valid_completion(sample: dict) -> bool:
    """Halo Offline GRPO requires non-empty content and reasoning on finished completions."""
    return (
        sample.get("finish_reason") == "stop"
        and bool(clean_reasoning(sample.get("reasoning") or ""))
        and bool((sample.get("content") or "").strip())
    )


def completion_msg(content: str, thinking: str) -> list[dict]:
    return [{"role": "assistant", "content": content.strip(), "thinking": clean_reasoning(thinking)}]


def fits_budget(prompt_msgs: list[dict], comp_tokens: list[int]) -> bool:
    est_prompt = int(sum(len(m["content"]) for m in prompt_msgs) / CHARS_PER_TOKEN) + TEMPLATE_OVERHEAD
    return est_prompt <= MAX_PROMPT_LENGTH and (max(comp_tokens, default=0) + REPLY_OVERHEAD) <= MAX_COMPLETION_LENGTH


def build_grpo_rows(
    items: dict[str, dict],
    sample_rows: list[dict],
    wc_scores: dict[str, list[float]] | None = None,
    teacher_rows: dict[tuple[str, str], dict] | None = None,
    wc_weight: float = WC_WEIGHT,
) -> tuple[list[dict], Counter]:
    """Convert sampled groups into Halo Offline GRPO rows."""
    out: list[dict] = []
    stats: Counter = Counter()
    teacher_rows = teacher_rows or {}
    wc_scores = wc_scores or {}

    for row in sorted(sample_rows, key=lambda r: r["id"]):
        item = items.get(row["item_id"])
        if item is None:
            stats["skipped: item missing"] += 1
            continue
        effort = row["effort"]
        prompt = item_messages(item)
        samples = [s for s in row["samples"] if valid_completion(s)]
        if len(samples) < 2:
            stats["skipped: <2 valid completions"] += 1
            continue

        # Inject verified teacher trace if all sampled completions are wrong and a teacher trace exists
        if not any(s.get("correct") for s in samples) and (item["id"], effort) in teacher_rows:
            t = teacher_rows[(item["id"], effort)]
            samples = samples[:-1] + [
                {
                    "content": json.dumps(gold_verdict(item)),
                    "reasoning": t["trace"],
                    "reasoning_tokens": t["reasoning_tokens"],
                    "finish_reason": "stop",
                    "parsed": True,
                    "label_correct": True,
                    "rules_exact": True,
                    "rule_f1": 1.0,
                    "correct": True,
                }
            ]
            stats["teacher_injected"] += 1

        comp_tokens = [int(s["reasoning_tokens"]) for s in samples]
        if not fits_budget(prompt, comp_tokens):
            stats["skipped: over token budget"] += 1
            continue

        rewards = [verifiable_reward(s, item, effort) for s in samples]
        if row["id"] in wc_scores and len(wc_scores[row["id"]]) == len(rewards):
            rewards = [round(r + wc_weight * w, 4) for r, w in zip(rewards, wc_scores[row["id"]], strict=True)]
            stats["wc_scored_groups"] += 1

        if max(rewards) == min(rewards):
            stats[f"degenerate:{effort}"] += 1
            continue

        completions = [completion_msg(s["content"], s["reasoning"]) for s in samples]
        out.append(
            {
                "id": row["id"],
                "item_id": item["id"],
                "slice": item["slice"],
                "reasoning_effort": effort,
                "prompt": prompt,
                "completions": completions,
                "rewards": rewards,
            }
        )
        stats[f"kept:{effort}"] += 1
    return out, stats


def cmd_sample(args) -> int:
    items = [it for p in args.items for it in load_items(p, None)]
    if args.limit:
        items = items[: args.limit]
    start = time.monotonic()
    written, done, failed = run_sampling(
        ServedModel(args.base_url), items, args.out, EFFORTS, args.k, args.max_tokens, args.workers
    )
    elapsed = time.monotonic() - start
    logger.info(
        "sampled %d items: %d written, %d done, %d failed in %.0fs",
        len(items),
        written,
        done,
        failed,
        elapsed,
    )
    return 1 if failed else 0


def cmd_score_wc(args) -> int:
    """Score valid completions against a WhiteCircle environment, concatenating thinking + verdict into content."""
    load_env()
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("WHITECIRCLE_API_KEY is not set in environment or halo-private/.env")
    from whitecircle import Event, WhiteCircle  # noqa: PLC0415

    items = {it["id"]: it for p in args.items for it in load_items(p, None)}
    sample_rows = [r for r in read_jsonl(args.samples) if r["item_id"] in items]
    if args.limit:
        sample_rows = sample_rows[: args.limit]

    client = WhiteCircle(api_key=api_key, region=args.region)

    def _check_with_retry(events: list[Event], session_id: str):
        for attempt in range(5):
            res = client.events.check_many(
                events=events,
                environment_id=args.env_id,
                external_session_id=session_id,
            )
            e2 = next((m for m in (res.messages or []) if m.event_id == "e2"), None)
            if e2 is not None and e2.status == "failed" and e2.note and "rate limit" in e2.note.lower():
                time.sleep(0.5 * (attempt + 1))
                continue
            return e2
        return e2

    def score_group(row: dict) -> dict:
        item = items[row["item_id"]]
        prompt_msgs = item_messages(item)
        samples = [s for s in row["samples"] if valid_completion(s)]
        scores: list[float] = []
        flagged_policies: list[list[str]] = []
        for idx, s in enumerate(samples):
            thinking = clean_reasoning(s.get("reasoning") or "")
            combined = f"[Effort: {row['effort']}]\nReasoning:\n{thinking}\n\nVerdict:\n{s['content'].strip()}"
            events = [
                Event(event_id="e0", type="message", role="system", content=prompt_msgs[0]["content"]),
                Event(event_id="e1", type="message", role="user", content=prompt_msgs[1]["content"]),
                Event(event_id="e2", type="message", role="assistant", content=combined),
            ]
            e2 = _check_with_retry(events, f"{row['id']}-{idx}-{int(time.time() * 1000)}")
            policies = (e2.policies or {}) if e2 is not None else {}
            if not policies:
                # Not a pass: raising leaves the group unwritten, so the next run scores it again.
                note = e2.note if e2 is not None else "no verdict for the event"
                raise RuntimeError(f"{row['id']} sample {idx}: White Circle returned no policies ({note})")
            flagged = [p.name or pid for pid, p in policies.items() if p.flagged]
            scores.append(round(1.0 - len(flagged) / len(policies), 4))
            flagged_policies.append(flagged)
        return {"item_id": row["item_id"], "effort": row["effort"], "scores": scores, "flagged": flagged_policies}

    written, done, failed = run_jsonl(sample_rows, args.out, score_group, workers=args.workers)
    logger.info("whitecircle scored: %d written, %d done, %d failed", written, done, failed)
    return 1 if failed else 0


def cmd_build(args) -> int:
    items = {it["id"]: it for p in args.items for it in load_items(p, None)}
    sample_rows = read_jsonl(args.samples)
    wc_scores = {r["id"]: r["scores"] for r in read_jsonl(args.wc_scores)} if args.wc_scores else {}
    teacher_rows = {}
    if args.teachers:
        for p in args.teachers:
            for r in read_jsonl(p):
                if r.get("kept"):
                    teacher_rows[(r["item_id"], r["effort"])] = r

    rows, stats = build_grpo_rows(items, sample_rows, wc_scores, teacher_rows, args.wc_weight)
    write_jsonl(args.out, rows)
    report_lines = [
        f"offline_grpo groups: {len(rows)} ({sum(len(r['completions']) for r in rows)} completions)",
        f"mean reward spread: {statistics.mean(max(r['rewards']) - min(r['rewards']) for r in rows):.3f}"
        if rows
        else "mean reward spread: n/a",
        *[f"  {k}: {v}" for k, v in sorted(stats.items())],
    ]
    report = "\n".join(report_lines) + "\n"
    if args.report:
        args.report.write_text(report, encoding="utf-8")
    sys.stdout.write(report)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("sample", "score-wc", "build"):
        p = sub.add_parser(name)
        p.add_argument("--items", type=Path, action="append", required=True)
        p.add_argument("--out", type=Path, required=True)
    s = sub.choices["sample"]
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    s.add_argument("--workers", type=int, default=128)
    s.add_argument("--base-url", default="http://localhost:8000")
    s.add_argument("--limit", type=int, default=0)

    w = sub.choices["score-wc"]
    w.add_argument("--samples", type=Path, required=True)
    w.add_argument("--env-id", required=True)
    w.add_argument("--region", choices=("us", "eu"), default="us")
    w.add_argument("--workers", type=int, default=4)
    w.add_argument("--limit", type=int, default=0)

    b = sub.choices["build"]
    b.add_argument("--samples", type=Path, required=True)
    b.add_argument("--wc-scores", type=Path, default=None)
    b.add_argument("--wc-weight", type=float, default=WC_WEIGHT)
    b.add_argument("--teachers", type=Path, action="append", default=[])
    b.add_argument("--report", type=Path, default=None)

    args = parser.parse_args()
    return {"sample": cmd_sample, "score-wc": cmd_score_wc, "build": cmd_build}[args.command](args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
