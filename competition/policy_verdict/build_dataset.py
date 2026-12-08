"""Builds the dataset into one directory: policies, then items, then the label check, each step resuming where a
stopped run left off. It ends with a report of how many items the judges kept and what each one cost, projected to
the target split sizes. The pilot is a small run with every judge asked on every item:

    python build_dataset.py --out runs/pilot --policies train=4,eval=2 --items-per-policy 9 --every-judge
"""

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from client import PRICES, PROVIDERS, ROLES, Client, run_jsonl
from items import ItemSpec, generator_messages, parse_generated, plan_items
from labels import JUDGES, is_kept, judge_item, train_rule_kept
from policies import PolicySpec, parse_policy, plan_policies, writer_messages
from verdict import Policy, parse_verdict

# Kept items wanted per split in the full build: the counts the report projects cost for.
TARGETS = {"eval": 1000, "train": 4000, "stage_d_reserve": 1000, "validation": 300}
ITEMS_PER_POLICY = 50  # in the full build, for projecting the policy writer's spend
STEPS = ("policies", "items", "labels")


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def build_policies(client: Client, out: Path, counts: dict[str, int], seed: int, workers: int) -> None:
    specs = [asdict(s) for s in plan_policies(counts, seed)]

    def write(spec: dict) -> dict:
        text = client.chat(
            "policy_writer",
            writer_messages(PolicySpec(**spec)),
            tag=spec["id"],
            response_format={"type": "json_object"},
        )
        policy = parse_policy(text, spec["n_rules"])
        return {k: v for k, v in spec.items() if k != "id"} | {"policy": asdict(policy)}

    report_run("policies", run_jsonl(specs, out / "policies.jsonl", write, workers))


def build_items(client: Client, out: Path, per_policy: int, seed: int, workers: int) -> None:
    policies = {p["id"]: p for p in read_jsonl(out / "policies.jsonl")}
    specs = []
    for pid, p in policies.items():
        policy = Policy.from_dict(p["policy"])
        specs += [asdict(s) | {"split": p["split"]} for s in plan_items(pid, policy, p["split"], per_policy, seed)]

    def write(spec: dict) -> dict:
        policy = Policy.from_dict(policies[spec["policy_id"]]["policy"])
        item_spec = ItemSpec(**{k: v for k, v in spec.items() if k != "split"})
        text = client.chat("generator", generator_messages(item_spec, policy), tag=spec["id"], temperature=1.0)
        content, rationale = parse_generated(text)
        return {k: v for k, v in spec.items() if k != "id"} | {
            "content": content,
            "rationale": rationale,
        }

    report_run("items", run_jsonl(specs, out / "items.jsonl", write, workers))


def build_labels(client: Client, out: Path, every_judge: bool, workers: int) -> None:
    policies = {p["id"]: Policy.from_dict(p["policy"]) for p in read_jsonl(out / "policies.jsonl")}
    items = read_jsonl(out / "items.jsonl")

    def write(item: dict) -> dict:
        answers = judge_item(client, item, policies[item["policy_id"]], every_judge)
        return {"answers": answers, "kept": is_kept(answers, item["split"])}

    report_run("labels", run_jsonl(items, out / "labels.jsonl", write, workers))


def report_run(step: str, result: tuple[int, int, int]) -> None:
    written, done, failed = result
    sys.stdout.write(f"{step}: {written} written, {done} already done, {failed} failed\n")


def spend_by_role(usage: list[dict], tags: set[str]) -> dict[str, float]:
    spend: dict[str, float] = defaultdict(float)
    for r in usage:
        if r["tag"] in tags:
            pin, pout = PRICES[r["model"]]
            spend[r["role"]] += (r["input_tokens"] * pin + r["output_tokens"] * pout) / 1e6
    return spend


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:5.1f}%" if d else "    -"


def same_verdict(a: str, b: str) -> bool:
    va, _ = parse_verdict(a)
    vb, _ = parse_verdict(b)
    return va is not None and va == vb


def build_report(out: Path) -> str:
    """Generation and judge results per slice, agreement between judges, and cost projected to TARGETS."""
    policies = read_jsonl(out / "policies.jsonl")
    items = {i["id"]: i for i in read_jsonl(out / "items.jsonl")}
    labels = {r["id"]: r for r in read_jsonl(out / "labels.jsonl")}
    usage = read_jsonl(out / "usage.jsonl")
    every = [r for r in labels.values() if len(r["answers"]) == len(JUDGES)]
    lines = [f"policies: {len(policies)}   items generated: {len(items)}   items labelled: {len(labels)}", ""]

    header = f"{'slice':<17}{'n':>4}" + "".join(f"{j + ' agrees':>17}" for j in JUDGES)
    header += f"{'unparsed':>10}{'kept 3/3':>10}{'kept 2/3':>10}{'j3 asked':>10}"
    lines.append(header)
    by_slice: dict[str, list[dict]] = defaultdict(list)
    for r in every:
        item = items[r["id"]]
        by_slice[item["slice"]].append(r)
        if item.get("difficulty"):
            by_slice[f"violating {item['difficulty']}"].append(r)
        by_slice["all"].append(r)
    for slice_, rows in sorted(
        by_slice.items(), key=lambda kv: (kv[0] == "all", kv[0].startswith("violating"), kv[0])
    ):
        n = len(rows)
        agree = [sum(r["answers"][j]["agrees"] for r in rows) for j in JUDGES]
        unparsed = sum(not a["parsed"] for r in rows for a in r["answers"].values())
        strict = sum(is_kept(r["answers"], "eval") for r in rows)
        train = [train_rule_kept(r["answers"]) for r in rows]
        line = f"{slice_:<17}{n:>4}" + "".join(f"{pct(a, n):>17}" for a in agree)
        line += f"{pct(unparsed, 3 * n):>10}{pct(strict, n):>10}"
        line += f"{pct(sum(k for k, _ in train), n):>10}{pct(sum(a for _, a in train), n):>10}"
        lines.append(line)

    lines += ["", "judges agreeing with each other (same label and rule set; unparsed answers count as different):"]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        same = sum(same_verdict(r["answers"][JUDGES[a]]["answer"], r["answers"][JUDGES[b]]["answer"]) for r in every)
        lines.append(f"  {JUDGES[a]} / {JUDGES[b]}: {pct(same, len(every))}")

    if every:
        lines += ["", *project_cost(policies, every, usage)]
    return "\n".join(lines)


def project_cost(policies: list[dict], every: list[dict], usage: list[dict]) -> list[str]:
    """Measured spend per item and per policy, and the spend the TARGETS would take at the measured keep rates."""
    judged = {r["id"] for r in every}
    item_spend = spend_by_role(usage, judged)
    policy_spend = spend_by_role(usage, {p["id"] for p in policies})
    n = len(every)
    per_item = {role: item_spend.get(role, 0.0) / n for role in ("generator", *JUDGES)}
    j3_rate = sum(train_rule_kept(r["answers"])[1] for r in every) / n
    strict_keep = sum(is_kept(r["answers"], "eval") for r in every) / n
    train_keep = sum(train_rule_kept(r["answers"])[0] for r in every) / n
    per_policy = policy_spend.get("policy_writer", 0.0) / max(len(policies), 1)

    lines = ["measured cost per generated item (USD):"]
    lines += [f"  {role:<10} {per_item[role]:.5f}" for role in per_item]
    lines.append(f"  policy writer, per policy: {per_policy:.5f}")
    lines.append(
        f"keep rate: eval rule {100 * strict_keep:.1f}%, train rule {100 * train_keep:.1f}% "
        f"(judge 3 asked on {100 * j3_rate:.1f}%)"
    )
    lines += ["", "projected spend for the targets:"]
    provider_spend: dict[str, float] = defaultdict(float)
    for split, target in TARGETS.items():
        keep = strict_keep if split == "eval" else train_keep
        if not keep:
            lines.append(f"  {split}: nothing kept in the pilot, no projection")
            continue
        generated = target / keep
        j3 = 1.0 if split == "eval" else j3_rate
        cost = {
            "generator": per_item["generator"],
            "judge_1": per_item["judge_1"],
            "judge_2": per_item["judge_2"],
            "judge_3": per_item["judge_3"] * j3,
        }
        for role, c in cost.items():
            provider_spend[ROLES[role][0]] += c * generated
        provider_spend[ROLES["policy_writer"][0]] += per_policy * generated / ITEMS_PER_POLICY
        lines.append(
            f"  {split:<16} {target:>5} kept <- {generated:>7.0f} generated, ${sum(cost.values()) * generated:.2f}"
        )
    for name, p in PROVIDERS.items():
        lines.append(f"  {name:<11} ${provider_spend[name]:7.2f} of ${p.credit_usd:.0f}")
    return lines


def parse_counts(text: str) -> dict[str, int]:
    counts = {}
    for part in text.split(","):
        split, n = part.split("=")
        counts[split.strip()] = int(n)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policies", type=parse_counts, required=True, help="policies per split: train=4,eval=2")
    parser.add_argument("--items-per-policy", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--every-judge", action="store_true", help="ask all three judges on every item")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stop-after", choices=STEPS, default=STEPS[-1], help="the last step to run")
    args = parser.parse_args()

    client = Client(usage_log=args.out / "usage.jsonl")
    build_policies(client, args.out, args.policies, args.seed, args.workers)
    if args.stop_after == "policies":
        return
    build_items(client, args.out, args.items_per_policy, args.seed, args.workers)
    if args.stop_after == "items":
        return
    build_labels(client, args.out, args.every_judge, args.workers)
    report = build_report(args.out)
    (args.out / "report.txt").write_text(report + "\n")
    sys.stdout.write(report + "\n")


if __name__ == "__main__":
    main()
