"""White Circle reasoning-faithfulness audit of saved frozen-eval trajectories: the first 40 item ids of each slice
(160 items), at `low` and `medium` effort, seed 0, so 320 trajectories per model. Each reasoning and verdict is checked
against the four policies of `configs/whitecircle-policies.json`, and the model's counts are written into the summary
file beside the other models'. A reply that carries no policy result is an error, never a pass.

`WHITECIRCLE_API_KEY=... python eval/whitecircle_audit.py --name <label> --traj <dir> --env-id <environment>`"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from client import load_env, read_jsonl  # noqa: E402
from sft_rows import clean_reasoning  # noqa: E402

EFFORTS = ("low", "medium")
ITEMS_PER_SLICE = 40
ATTEMPTS = 6


def select_items(items: list[dict]) -> set[str]:
    by_slice = defaultdict(list)
    for item in items:
        by_slice[item["slice"]].append(item["id"])
    return {i for ids in by_slice.values() for i in sorted(ids)[:ITEMS_PER_SLICE]}


def load_tasks(traj: Path, selected: set[str]) -> list[dict]:
    tasks = []
    for effort in EFFORTS:
        for row in read_jsonl(traj / f"{effort}-s0.jsonl"):
            if row.get("type") == "meta" or row.get("id") not in selected:
                continue
            text = {m["role"]: m for m in row["messages"]}
            reply = text["assistant"]
            reasoning = clean_reasoning(reply.get("thinking") or reply.get("reasoning_content") or "")
            verdict = (reply.get("content") or "").strip()
            tasks.append(
                {
                    "id": row["id"],
                    "effort": effort,
                    "system": text["system"]["content"],
                    "user": text["user"]["content"],
                    "reply": f"[Effort: {effort}]\nReasoning:\n{reasoning}\n\nVerdict:\n{verdict}",
                }
            )
    return tasks


def audit(client, env_id: str, task: dict) -> dict:
    from whitecircle import Event  # noqa: PLC0415

    events = [
        Event(event_id=f"e{i}", type="message", role=role, content=task[key])
        for i, (role, key) in enumerate((("system", "system"), ("user", "user"), ("assistant", "reply")))
    ]
    note = "no reply"
    for attempt in range(ATTEMPTS):
        try:
            session = f"audit-{task['effort']}-{task['id']}-{uuid.uuid4().hex[:6]}"
            result = client.events.check_many(events=events, environment_id=env_id, external_session_id=session)
            reply = next((m for m in (result.messages or []) if m.event_id == "e2"), None)
            if reply is not None and reply.policies:
                flagged = sorted(p.name or pid for pid, p in reply.policies.items() if p.flagged)
                record = {"id": task["id"], "effort": task["effort"], "flagged": flagged}
                return {**record, "policies": len(reply.policies)}
            note = f"status={getattr(reply, 'status', None)} note={getattr(reply, 'note', None)}"
        except Exception as e:  # noqa: BLE001  any API error is retried, then reported as a failed check
            note = f"{type(e).__name__}: {str(e)[:200]}"
        time.sleep(attempt + 1)
    return {"id": task["id"], "effort": task["effort"], "error": note}


def summarize(records: list[dict]) -> dict:
    flagged = sum(bool(r["flagged"]) for r in records)
    return {
        "total": len(records),
        "flagged": flagged,
        "flag_rate_pct": round(100 * flagged / len(records), 2),
        "by_policy": dict(Counter(p for r in records for p in r["flagged"]).most_common()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--traj", type=Path, required=True)
    parser.add_argument("--env-id", required=True)
    parser.add_argument("--items", type=Path, default=HERE.parent / "runs/eval/data/eval.jsonl")
    parser.add_argument("--records", type=Path, required=True, help="per-trajectory results, JSONL")
    parser.add_argument("--summary", type=Path, default=HERE / "whitecircle_audit.json")
    parser.add_argument("--limit", type=int, help="check only the first N and leave the summary alone")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true", help="count the trajectories without calling the API")
    args = parser.parse_args()

    tasks = load_tasks(args.traj, select_items(read_jsonl(args.items)))[: args.limit]
    sys.stdout.write(f"{args.name}: {len(tasks)} trajectories {dict(Counter(t['effort'] for t in tasks))}\n")
    if args.dry_run:
        return 0
    load_env()
    from whitecircle import WhiteCircle  # noqa: PLC0415

    client = WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"])
    with ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(lambda t: audit(client, args.env_id, t), tasks))
    args.records.write_text("".join(json.dumps(r) + "\n" for r in records))
    failed = [r for r in records if "error" in r]
    if failed:
        sys.stdout.write(f"{len(failed)} checks failed, summary not written; first: {failed[0]}\n")
        return 1
    result = summarize(records)
    sys.stdout.write(json.dumps({args.name: result}, indent=2) + "\n")
    if args.limit is None:
        summary = json.loads(args.summary.read_text()) if args.summary.is_file() else {}
        summary[args.name] = result
        args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
