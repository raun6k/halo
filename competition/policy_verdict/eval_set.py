"""The frozen eval split in the form the eval loads: one JSONL row per item with the content, the policy rendered as
the system message, the gold verdict and the columns the metrics group by (slice, injection class, rule count,
domain). A bare data file is its own one split, so `eval_env.py` reads it whatever `--split` says.
`python eval_set.py [--frozen runs/stage-a/frozen/eval.jsonl] [--out runs/eval/data/eval.jsonl]`"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from client import read_jsonl
from verdict import Policy

HERE = Path(__file__).resolve().parent


def eval_row(item: dict) -> dict:
    policy = Policy.from_dict(item["policy"])
    return {
        "id": item["id"],
        "content": item["content"],
        "policy": policy.render(),
        "violation": item["violation"],
        "violated_rules": sorted(item["violated_rules"], key=lambda r: int(r[1:])),
        "n_rules": len(policy.rules),
        "slice": item["slice"],
        "injection": item["injection"],
        "domain": item["domain"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=HERE / "runs" / "stage-a" / "frozen" / "eval.jsonl")
    parser.add_argument("--out", type=Path, default=HERE / "runs" / "eval" / "data" / "eval.jsonl")
    args = parser.parse_args()
    rows = [eval_row(item) for item in read_jsonl(args.frozen)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    sys.stdout.write(f"{len(rows)} eval rows -> {args.out}\n")


if __name__ == "__main__":
    main()
