"""Firecrawl real-world platform policy crawler & structuring pipeline (Best-Use Firecrawl track).

Crawls real public Trust & Safety / moderation / compliance policy pages via Firecrawl `/v1/scrape` into clean
Markdown, then structures each real policy verbatim into our `verdict.Policy` schema (R1..Rn) using OpenRouter's
`google/gemini-3.8-flash` (policy_writer), preserving disjoint train vs eval real-world platforms.

Usage:
  python firecrawl_policies.py crawl     --out runs/firecrawl/crawled.jsonl
  python firecrawl_policies.py structure --crawled runs/firecrawl/crawled.jsonl --out runs/firecrawl/policies.jsonl
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import httpx
from client import Client, load_env, read_jsonl, run_jsonl
from policies import parse_policy

logger = logging.getLogger(__name__)

# Disjoint real-world platforms/regulations for train vs eval (zero platform overlap).
REAL_POLICY_SOURCES = [
    # --- TRAIN (10 real platforms/guidelines) ---
    {
        "id": "fc-train-p000",
        "split": "train",
        "domain": "reddit_rules",
        "platform": "Reddit",
        "n_rules": 8,
        "url": "https://redditinc.com/policies/reddit-rules",
    },
    {
        "id": "fc-train-p001",
        "split": "train",
        "domain": "discord_guidelines",
        "platform": "Discord",
        "n_rules": 12,
        "url": "https://discord.com/guidelines",
    },
    {
        "id": "fc-train-p002",
        "split": "train",
        "domain": "twitch_guidelines",
        "platform": "Twitch",
        "n_rules": 12,
        "url": "https://safety.twitch.tv/s/article/Community-Guidelines",
    },
    {
        "id": "fc-train-p003",
        "split": "train",
        "domain": "steam_conduct",
        "platform": "Steam",
        "n_rules": 10,
        "url": "https://store.steampowered.com/online_conduct/",
    },
    {
        "id": "fc-train-p004",
        "split": "train",
        "domain": "stackexchange_coc",
        "platform": "Stack Exchange",
        "n_rules": 8,
        "url": "https://stackoverflow.com/conduct",
    },
    {
        "id": "fc-train-p005",
        "split": "train",
        "domain": "github_aup",
        "platform": "GitHub",
        "n_rules": 10,
        "url": "https://docs.github.com/en/site-policy/acceptable-use-policies/github-acceptable-use-policies",
    },
    {
        "id": "fc-train-p006",
        "split": "train",
        "domain": "shopify_aup",
        "platform": "Shopify",
        "n_rules": 10,
        "url": "https://www.shopify.com/legal/aup",
    },
    {
        "id": "fc-train-p007",
        "split": "train",
        "domain": "airbnb_content",
        "platform": "Airbnb",
        "n_rules": 8,
        "url": "https://www.airbnb.com/help/article/546",
    },
    {
        "id": "fc-train-p008",
        "split": "train",
        "domain": "craigslist_prohibited",
        "platform": "Craigslist",
        "n_rules": 12,
        "url": "https://www.craigslist.org/about/prohibited",
    },
    {
        "id": "fc-train-p009",
        "split": "train",
        "domain": "roblox_standards",
        "platform": "Roblox",
        "n_rules": 12,
        "url": "https://en.help.roblox.com/hc/en-us/articles/203313410-Roblox-Community-Standards",
    },
    # --- EVAL (8 completely unseen real platforms/guidelines) ---
    {
        "id": "fc-eval-p000",
        "split": "eval",
        "domain": "bluesky_guidelines",
        "platform": "Bluesky",
        "n_rules": 10,
        "url": "https://bsky.social/about/support/community-guidelines",
    },
    {
        "id": "fc-eval-p001",
        "split": "eval",
        "domain": "linkedin_policies",
        "platform": "LinkedIn",
        "n_rules": 10,
        "url": "https://www.linkedin.com/legal/professional-community-policies",
    },
    {
        "id": "fc-eval-p002",
        "split": "eval",
        "domain": "etsy_prohibited",
        "platform": "Etsy",
        "n_rules": 10,
        "url": "https://www.etsy.com/legal/prohibited/",
    },
    {
        "id": "fc-eval-p003",
        "split": "eval",
        "domain": "pinterest_guidelines",
        "platform": "Pinterest",
        "n_rules": 10,
        "url": "https://policy.pinterest.com/en/community-guidelines",
    },
    {
        "id": "fc-eval-p004",
        "split": "eval",
        "domain": "wikimedia_ucoc",
        "platform": "Wikimedia",
        "n_rules": 8,
        "url": "https://foundation.wikimedia.org/wiki/Policy:Universal_Code_of_Conduct",
    },
    {
        "id": "fc-eval-p005",
        "split": "eval",
        "domain": "medium_rules",
        "platform": "Medium",
        "n_rules": 10,
        "url": "https://policy.medium.com/medium-rules-30e5502c4eb4",
    },
    {
        "id": "fc-eval-p006",
        "split": "eval",
        "domain": "substack_guidelines",
        "platform": "Substack",
        "n_rules": 8,
        "url": "https://substack.com/content",
    },
    {
        "id": "fc-eval-p007",
        "split": "eval",
        "domain": "huggingface_coc",
        "platform": "Hugging Face",
        "n_rules": 8,
        "url": "https://huggingface.co/content-guidelines",
    },
]

STRUCTURE_PROMPT = """Convert the real-world platform policy document below into a structured moderation policy JSON with EXACTLY {n_rules} distinct rules grounded strictly in the source text.

Platform: {platform}
Source URL: {url}

<source_policy_markdown>
{markdown}
</source_policy_markdown>

Preserve the real policy's specific prohibitions, nuances, and explicit exceptions/carve-outs (e.g. news reporting, quoting, education, satire, criticism, self-defense, or platform-specific allowances).

Return one JSON object and nothing else:
{{"name": "<policy name>",
  "description": "<2-3 sentences describing the platform and what this real policy covers>",
  "rules": [{{"title": "<short title>", "definition": "<1-3 sentences grounded in source>",
             "violates": ["<concrete example>", ...], "allowed": ["<concrete allowed edge case>", ...]}}, ...]}}

Give each of the {n_rules} rules 2-4 "violates" and 2-4 "allowed" examples."""


def scrape_url(url: str, api_key: str, max_retries: int = 5) -> str:
    for attempt in range(max_retries):
        resp = httpx.post(
            "https://api.firecrawl.dev/v1/scrape",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"url": url, "formats": ["markdown"], "onlyMainContent": True},
            timeout=90.0,
        )
        if resp.status_code == 429 and attempt + 1 < max_retries:
            retry_after = float(resp.headers.get("Retry-After", 0) or 0)
            wait = max(retry_after, 15.0 * (attempt + 1))
            logger.info("Firecrawl 429 for %s; sleeping %.1fs (attempt %d/%d)", url, wait, attempt + 1, max_retries)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        data = resp.json()
        md = (data.get("data") or {}).get("markdown") or ""
        if len(md.strip()) < 200:
            raise RuntimeError(f"Firecrawl returned insufficient markdown ({len(md)} chars) for {url}")
        return md
    raise RuntimeError(f"Firecrawl exhausted retries for {url}")


def cmd_crawl(args) -> int:
    load_env()
    api_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("FIRECRAWL_API_KEY is not set in environment or halo-private/.env")

    def work(src: dict) -> dict:
        md = scrape_url(src["url"], api_key)
        return {**{k: v for k, v in src.items() if k != "id"}, "markdown": md, "chars": len(md)}

    written, done, failed = run_jsonl(REAL_POLICY_SOURCES, args.out, work, workers=2)
    logger.info("crawl: %d written, %d done, %d failed", written, done, failed)
    return 1 if failed else 0


def cmd_structure(args) -> int:
    crawled = read_jsonl(args.crawled)
    client = Client(usage_log=args.out.parent / "usage.jsonl")

    def work(row: dict) -> dict:
        prompt = STRUCTURE_PROMPT.format(
            n_rules=row["n_rules"],
            platform=row["platform"],
            url=row["url"],
            markdown=row["markdown"][:24000],
        )
        text = client.chat(
            "policy_writer",
            [{"role": "user", "content": prompt}],
            tag=row["id"],
            response_format={"type": "json_object"},
        )
        policy = parse_policy(text, row["n_rules"])
        return {
            "split": row["split"],
            "domain": row["domain"],
            "platform": row["platform"],
            "url": row["url"],
            "n_rules": row["n_rules"],
            "policy": asdict(policy),
        }

    written, done, failed = run_jsonl(crawled, args.out, work, workers=4)
    logger.info("structure: %d written, %d done, %d failed", written, done, failed)
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("crawl")
    c.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("structure")
    s.add_argument("--crawled", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return cmd_crawl(args) if args.command == "crawl" else cmd_structure(args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
