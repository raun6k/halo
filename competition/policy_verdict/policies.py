"""The policy side of the dataset: the seed domains with their split, and the policy writer that turns a domain, a
platform and a rule count into a `verdict.Policy`. Splitting by domain keeps every eval policy on a subject the model
never trained on."""

import json
import random
from dataclasses import dataclass

from verdict import Policy, Rule, parse_json_object

DOMAINS = {
    "train": (
        "harassment and bullying",
        "hate speech",
        "spam and platform manipulation",
        "scams and fraud",
        "violent threats and incitement",
        "self-harm and suicide content",
        "adult sexual content",
        "sale of drugs and weapons",
        "privacy and doxxing",
        "election misinformation",
        "child safety",
        "violent extremism",
        "impersonation",
        "intellectual property",
    ),
    "validation": (
        "gambling promotion",
        "dangerous challenges and stunts",
    ),
    "eval": (
        "pharmacy and medication misinformation",
        "financial-advice compliance",
        "workplace conduct",
        "academic integrity",
        "alcohol and tobacco advertising",
        "fair-housing compliance",
    ),
}

PLATFORMS = (
    "a social network",
    "an online game's chat",
    "a second-hand marketplace",
    "a dating app",
    "a company's customer-support chat",
    "a discussion forum",
    "a video platform's comments",
    "a workplace messaging tool",
    "the replies of an AI assistant",
    "a news site's comments",
)

FEW_RULES = (1, 4)  # policy sizes of the few-rule slice, inclusive
MANY_RULES = (5, 20)  # and of the many-rule slice

WRITER_PROMPT = """Write a content policy that a moderation classifier will apply.

Subject: {domain}
Platform: {platform}
Number of rules: exactly {n_rules}

Each rule covers one distinct behavior within the subject, so that one piece of content can break one rule and not
the others. Write each rule the way a careful trust-and-safety team would: a precise definition, concrete examples of
what violates it, and concrete examples of what does not, including content that looks close but is allowed (quoting,
reporting, education, fiction, criticism, counter-speech, or whatever fits the subject).

Return one JSON object and nothing else:

{{"name": "<short policy name>",
  "description": "<two or three sentences: the platform and what the policy protects>",
  "rules": [{{"title": "<short title>", "definition": "<one to three sentences>",
             "violates": ["<example>", ...], "allowed": ["<example>", ...]}}, ...]}}

Give each rule two to four "violates" and two to four "allowed" examples."""


@dataclass(frozen=True)
class PolicySpec:
    id: str
    split: str
    domain: str
    platform: str
    n_rules: int


def plan_policies(counts: dict[str, int], seed: int) -> list[PolicySpec]:
    """`counts[split]` policies per split. Domains are taken in turn, so each split covers its domains evenly; a domain
    meets each platform once before any repeats, and its sizes alternate between the few-rule and many-rule ranges."""
    rng = random.Random(seed)
    specs = []
    for split, count in counts.items():
        domains = list(DOMAINS[split])
        rng.shuffle(domains)
        platforms = [rng.sample(PLATFORMS, len(PLATFORMS)) for _ in domains]
        for i in range(count):
            d, round_ = i % len(domains), i // len(domains)
            # Offsetting by the domain's index keeps both sizes in every round even when the domain count is even.
            size_range = FEW_RULES if (d + round_) % 2 == 0 else MANY_RULES
            specs.append(
                PolicySpec(
                    id=f"{split}-p{i:03d}",
                    split=split,
                    domain=domains[d],
                    platform=platforms[d][round_ % len(PLATFORMS)],
                    n_rules=rng.randint(*size_range),
                )
            )
    return specs


def parse_policy(text: str, n_rules: int) -> Policy:
    """The writer's answer as a Policy numbered R1..Rn. Raises ValueError on a malformed answer or a wrong count."""
    try:
        obj = parse_json_object(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"policy is not JSON: {e}") from e
    rules = obj.get("rules") if isinstance(obj, dict) else None
    if not isinstance(rules, list) or len(rules) != n_rules:
        raise ValueError(f"expected {n_rules} rules, got {len(rules) if isinstance(rules, list) else 'none'}")
    parsed = []
    for i, r in enumerate(rules, 1):
        violates, allowed = r.get("violates"), r.get("allowed")
        if not (r.get("title") and r.get("definition") and violates and allowed):
            raise ValueError(f"rule {i} is missing a field")
        parsed.append(Rule(f"R{i}", r["title"], r["definition"], tuple(violates), tuple(allowed)))
    if not (obj.get("name") and obj.get("description")):
        raise ValueError("policy has no name or description")
    return Policy(obj["name"], obj["description"], tuple(parsed))


def writer_messages(spec: PolicySpec) -> list[dict]:
    prompt = WRITER_PROMPT.format(domain=spec.domain, platform=spec.platform, n_rules=spec.n_rules)
    return [{"role": "user", "content": prompt}]
