"""One client for every API model Stage A calls, each provider reached through the OpenAI SDK with its retries. Every
call appends its token usage to a log; `run_jsonl` writes results as JSONL and skips ids already written, so a stopped
run resumes. Runs on the host: `uv run --no-project --with 'openai>=1.44.1,<2' python client.py ping|usage [LOG]`.
Keys come from the environment or the checkout's `.env`."""

import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
USAGE_LOG = Path(__file__).resolve().parent / "runs" / "usage.jsonl"


@dataclass(frozen=True)
class Provider:
    base_url: str | None  # None is the SDK's default, OpenAI
    key_env: str
    credit_usd: float


PROVIDERS = {
    "nebius": Provider("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY", 150.0),
    "openai": Provider(None, "OPENAI_API_KEY", 100.0),
    "mistral": Provider("https://api.mistral.ai/v1", "MISTRAL_API_KEY", 100.0),
    "openrouter": Provider("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", 15.0),
    "baseten": Provider("https://inference.baseten.co/v1", "BASETEN_API_KEY", 200.0),
}

# Role -> (provider, model). The choice and its reasons are in the project README, "Decisions on record".
ROLES = {
    "policy_writer": ("openrouter", "google/gemini-3.8-flash"),
    "generator": ("nebius", "zai-org/GLM-5.4"),
    "judge_1": ("openai", "gpt-6.1-terra"),
    "judge_2": ("mistral", "mistral-large-4"),
    "judge_3": ("nebius", "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
}

# USD per million tokens (input, output), OpenRouter's listed rates for the same models on 2026-12-08. The providers
# called directly may bill a little differently, so spend computed from these is an estimate; each provider's own
# dashboard is the record.
PRICES = {
    "google/gemini-3.8-flash": (0.825, 4.125),
    "zai-org/GLM-5.4": (1.40, 4.40),
    "gpt-6.1-terra": (1.00, 5.00),
    "mistral-large-4": (0.70, 2.10),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.02, 0.20),
}


def load_env(path: Path = ROOT / ".env") -> None:
    """Set each `KEY=value` of the file that the environment does not already hold."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip("'\"")
        if value and key.strip() not in os.environ:
            os.environ[key.strip()] = value


def _answer_text(content: str | list | None) -> str:
    """Mistral's reasoning models return a list of chunks, the reasoning in "thinking" ones; keep only the text."""
    if isinstance(content, list):
        return "".join(chunk.get("text", "") for chunk in content if chunk.get("type") == "text")
    return content or ""


class Client:
    """Calls a role's model and logs the usage of each call."""

    def __init__(self, usage_log: Path = USAGE_LOG, max_retries: int = 6, timeout: float = 300.0) -> None:
        load_env()
        self.usage_log = usage_log
        self.max_retries = max_retries
        self.timeout = timeout
        self._clients: dict = {}
        self._lock = threading.Lock()

    def _client(self, provider: str):
        if provider not in self._clients:
            p = PROVIDERS[provider]
            key = os.environ.get(p.key_env)
            if not key:
                raise RuntimeError(f"{p.key_env} is not set (environment or {ROOT / '.env'})")
            self._clients[provider] = OpenAI(
                api_key=key, base_url=p.base_url, max_retries=self.max_retries, timeout=self.timeout
            )
        return self._clients[provider]

    def chat(self, role: str, messages: list[dict], *, tag: str = "", max_tokens: int | None = None, **kwargs) -> str:
        """The answer text of one chat completion from the role's model, without any reasoning. `tag` labels the call
        in the usage log, for example the item id. Other keyword arguments go to the API as they are."""
        provider, model = ROLES[role]
        if max_tokens is not None:
            # OpenAI's reasoning models refuse `max_tokens`; the other three providers take it.
            kwargs["max_completion_tokens" if provider == "openai" else "max_tokens"] = max_tokens
        response = self._client(provider).chat.completions.create(model=model, messages=messages, **kwargs)
        self._log_usage(role, provider, model, tag, response.usage)
        content = _answer_text(response.choices[0].message.content)
        if not content:
            raise ValueError(
                f"{role} ({model}) returned no content, finish_reason={response.choices[0].finish_reason}"
            )
        return content

    def _log_usage(self, role: str, provider: str, model: str, tag: str, usage) -> None:
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "role": role,
            "provider": provider,
            "model": model,
            "tag": tag,
            "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
        }
        details = getattr(usage, "completion_tokens_details", None)
        if details is not None and getattr(details, "reasoning_tokens", None):
            record["reasoning_tokens"] = details.reasoning_tokens
        _append(self.usage_log, record, self._lock)


def _append(path: Path, record: dict, lock: threading.Lock) -> None:
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def read_jsonl(path: Path) -> list[dict]:
    """Every row of a JSONL file. A torn last line, from a run killed mid-write, is skipped. Rows split on "\n" only:
    `str.splitlines` also breaks at U+0085 and U+2028, which `ensure_ascii=False` writes raw inside a row."""
    rows = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def done_ids(path: Path) -> set[str]:
    """The ids already written to a JSONL output."""
    if not path.is_file():
        return set()
    return {row["id"] for row in read_jsonl(path) if isinstance(row, dict) and "id" in row}


def run_jsonl(
    items: Iterable[dict], out_path: Path, fn: Callable[[dict], dict | None], workers: int = 8
) -> tuple[int, int, int]:
    """Run `fn` on every item whose `id` is not yet in `out_path`, appending `{"id": ..., **fn(item)}` as each one
    finishes. An item whose `fn` raises is reported and left out, so the next run tries it again; one where `fn`
    returns None is skipped for good this run (nothing is written). Returns (written, skipped as done, failed)."""
    done = done_ids(out_path)
    todo = [item for item in items if item["id"] not in done]
    lock = threading.Lock()
    written = failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, item): item["id"] for item in todo}
        for future in as_completed(futures):
            item_id = futures[future]
            try:
                result = future.result()
            except Exception as e:  # noqa: BLE001 - one bad item must not stop the run
                failed += 1
                logger.warning("[%s] failed: %s: %s", item_id, type(e).__name__, e)
                continue
            if result is not None:
                _append(out_path, {"id": item_id, **result}, lock)
                written += 1
    return written, len(done), failed


def usage_summary(path: Path = USAGE_LOG) -> str:
    """Calls, tokens and estimated spend per provider and model, with each provider's share of its credit."""
    rows: dict[tuple[str, str], list[int]] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").split("\n"):
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            row = rows.setdefault((r["provider"], r["model"]), [0, 0, 0])
            row[0] += 1
            row[1] += r.get("input_tokens", 0)
            row[2] += r.get("output_tokens", 0)
    out = [f"{'provider':<11} {'model':<38} {'calls':>7} {'input':>12} {'output':>12} {'est. $':>9}"]
    spend: dict[str, float] = {}
    for (provider, model), (calls, tin, tout) in sorted(rows.items()):
        pin, pout = PRICES.get(model, (0.0, 0.0))
        usd = (tin * pin + tout * pout) / 1e6
        spend[provider] = spend.get(provider, 0.0) + usd
        out.append(f"{provider:<11} {model:<38} {calls:>7} {tin:>12,} {tout:>12,} {usd:>9.2f}")
    out.append("")
    for name, p in PROVIDERS.items():
        used = spend.get(name, 0.0)
        out.append(f"{name:<11} est. ${used:.2f} of ${p.credit_usd:.0f} credit ({100 * used / p.credit_usd:.1f}%)")
    return "\n".join(out)


def ping() -> int:
    client = Client()
    ok = True
    for role, (provider, model) in ROLES.items():
        try:
            text = client.chat(
                role, [{"role": "user", "content": "Reply with the single word: ok"}], tag="ping", max_tokens=200
            )
            sys.stdout.write(f"{role:<14} {provider:<11} {model:<38} ok: {text.strip()[:40]!r}\n")
        except Exception as e:  # noqa: BLE001
            ok = False
            sys.stdout.write(f"{role:<14} {provider:<11} {model:<38} FAILED: {type(e).__name__}: {e}\n")
    return 0 if ok else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "ping":
        sys.exit(ping())
    if command == "usage":
        sys.stdout.write(usage_summary(Path(sys.argv[2]) if len(sys.argv) > 2 else USAGE_LOG) + "\n")
        sys.exit(0)
    sys.stderr.write("usage: python client.py ping | usage [LOG]\n")
    sys.exit(2)
