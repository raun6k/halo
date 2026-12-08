"""The prefill check: a reasoning trace is sent as the model's own analysis channel through `/v1/completions`, and the
verdict the model then writes is graded. The prompt is rendered here with the harmony template the server uses, the
way transformers renders it, and `verify_render` proves the two renders tokenize alike before any check runs.
`python prefill.py sanity <traces.jsonl>` runs hand-written traces and fails unless every verdict follows its trace."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from functools import cache
from pathlib import Path

from client import ROOT, read_jsonl
from gold_items import grade_answer, item_messages
from jinja2.exceptions import TemplateError
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from served_model import ServedModel

logger = logging.getLogger(__name__)

TEMPLATE = ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"
ANALYSIS_OPEN = "<|channel|>analysis<|message|>"
FINAL_OPEN = "<|end|><|start|>assistant<|channel|>final<|message|>"
VERDICT_MAX_TOKENS = 256


def _raise_exception(message: str) -> None:
    raise TemplateError(message)


def _tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False) -> str:
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


@cache
def _compiled_template(path: Path):
    # The environment transformers' `render_jinja_template` builds, so this render matches vLLM's byte for byte.
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    return env.from_string(path.read_text(encoding="utf-8"))


def render_prompt(messages: list[dict], effort: str, today: datetime | None = None, template: Path = TEMPLATE) -> str:
    """The prompt the chat endpoint renders for these messages at an effort level, generation prompt included.
    `today` fixes the template's `Current date` line; None is now, as on the server."""
    now = today or datetime.now()
    compiled = _compiled_template(template)
    return compiled.render(
        messages=messages,
        tools=None,
        documents=None,
        add_generation_prompt=True,
        reasoning_effort=effort,
        strftime_now=now.strftime,
    )


def prefill_prompt(messages: list[dict], effort: str, trace: str, today: datetime | None = None) -> str:
    """The rendered prompt, then the trace as the analysis channel, then the opening of the final channel."""
    return render_prompt(messages, effort, today) + ANALYSIS_OPEN + trace + FINAL_OPEN


def verify_render(model: ServedModel, messages: list[dict], effort: str) -> None:
    """Raise when the local render and the server's chat render tokenize differently."""
    local = model.tokenize_text(render_prompt(messages, effort))
    served = model.tokenize_chat(messages, effort)
    if local != served:
        at = next(
            (i for i, (a, b) in enumerate(zip(local, served, strict=False)) if a != b), min(len(local), len(served))
        )
        raise RuntimeError(
            f"the local harmony render differs from the server's at token {at} ({len(local)} vs {len(served)} "
            f"tokens): the server is not running {TEMPLATE.name} with the settings `render_prompt` assumes"
        )


def check_trace(model: ServedModel, item: dict, effort: str, trace: str) -> dict:
    """The verdict the model writes after `trace`, sampled greedily, graded against the item's gold."""
    text, finish_reason = model.complete(
        prefill_prompt(item_messages(item), effort, trace), max_tokens=VERDICT_MAX_TOKENS
    )
    return {"answer": text, "finish_reason": finish_reason, **grade_answer(text, item)}


def run_sanity(model: ServedModel, rows: list[dict]) -> bool:
    """Each row is an item with an effort, a hand-written trace and the verdict the trace argues for. True when
    every prefilled verdict equals the argued one."""
    verify_render(model, item_messages(rows[0]), rows[0]["effort"])
    ok = True
    for row in rows:
        argued = {**row, "violation": row["argues"]["violation"], "violated_rules": row["argues"]["violated_rules"]}
        result = check_trace(model, argued, row["effort"], row["trace"])
        follows = result["correct"]
        ok &= follows
        sys.stdout.write(
            f"{row['id']:<24} {row['effort']:<7} argues {json.dumps(row['argues']):<48} "
            f"{'follows' if follows else 'DOES NOT FOLLOW'}: {result['answer'].strip()!r}\n"
        )
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sanity"])
    parser.add_argument("traces", type=Path)
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    return 0 if run_sanity(ServedModel(args.base_url), read_jsonl(args.traces)) else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
