"""Checks for client.py, with no network. Run: pytest competition/policy_verdict"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import client  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_run_jsonl_resumes_and_retries_failures(tmp_path: Path) -> None:
    out = tmp_path / "out.jsonl"
    items = [{"id": f"i{n}", "x": n} for n in range(6)]
    calls: list[str] = []

    def flaky(item: dict) -> dict:
        calls.append(item["id"])
        if item["x"] % 2:
            raise RuntimeError("boom")
        return {"y": item["x"] * 10}

    assert client.run_jsonl(items, out, flaky, workers=3) == (3, 0, 3)
    assert {r["id"]: r["y"] for r in read_jsonl(out)} == {"i0": 0, "i2": 20, "i4": 40}

    calls.clear()
    assert client.run_jsonl(items, out, lambda item: {"y": -1}, workers=3) == (3, 3, 0)
    assert len(read_jsonl(out)) == 6
    assert calls == []  # the second fn never saw the done items: none of them was rewritten
    assert {r["id"]: r["y"] for r in read_jsonl(out)}["i0"] == 0


def test_run_jsonl_none_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "out.jsonl"
    assert client.run_jsonl([{"id": "a"}], out, lambda item: None) == (0, 0, 0)
    assert not out.exists()


def test_done_ids_ignores_torn_last_line(tmp_path: Path) -> None:
    out = tmp_path / "out.jsonl"
    out.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c", "y":')
    assert client.done_ids(out) == {"a", "b"}


def test_load_env_keeps_existing_and_skips_blank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("# comment\nAPOLLO_T_A=from_file\nAPOLLO_T_B='quoted'\nAPOLLO_T_C=\n")
    monkeypatch.setenv("APOLLO_T_A", "from_env")
    monkeypatch.delenv("APOLLO_T_B", raising=False)
    monkeypatch.delenv("APOLLO_T_C", raising=False)
    client.load_env(env)
    assert os.environ["APOLLO_T_A"] == "from_env"
    assert os.environ["APOLLO_T_B"] == "quoted"
    assert "APOLLO_T_C" not in os.environ


class FakeCompletions:
    def __init__(self, content: str | list | None) -> None:
        self.content = content
        self.kwargs: dict = {}

    def create(self, **kwargs) -> SimpleNamespace:
        self.kwargs = kwargs
        usage = SimpleNamespace(
            prompt_tokens=100, completion_tokens=40, completion_tokens_details=SimpleNamespace(reasoning_tokens=25)
        )
        choice = SimpleNamespace(message=SimpleNamespace(content=self.content), finish_reason="length")
        return SimpleNamespace(usage=usage, choices=[choice])


def fake_client(tmp_path: Path, content: str | list | None) -> tuple[client.Client, FakeCompletions]:
    c = client.Client(usage_log=tmp_path / "usage.jsonl")
    completions = FakeCompletions(content)
    for provider in client.PROVIDERS:
        c._clients[provider] = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return c, completions


def test_chat_logs_usage_and_routes_role(tmp_path: Path) -> None:
    c, completions = fake_client(tmp_path, "hello")
    assert c.chat("judge_2", [{"role": "user", "content": "q"}], tag="item-7", temperature=0.0) == "hello"
    assert completions.kwargs["model"] == "mistral-large-4" and completions.kwargs["temperature"] == 0.0
    [record] = read_jsonl(tmp_path / "usage.jsonl")
    assert record["provider"] == "mistral" and record["tag"] == "item-7"
    assert (record["input_tokens"], record["output_tokens"], record["reasoning_tokens"]) == (100, 40, 25)


def test_chat_empty_content_raises_but_still_logs(tmp_path: Path) -> None:
    c, _ = fake_client(tmp_path, None)
    with pytest.raises(ValueError, match="no content"):
        c.chat("generator", [{"role": "user", "content": "q"}])
    assert len(read_jsonl(tmp_path / "usage.jsonl")) == 1  # the tokens were billed either way


def test_chat_maps_max_tokens_per_provider(tmp_path: Path) -> None:
    c, completions = fake_client(tmp_path, "x")
    c.chat("judge_1", [], max_tokens=50)
    assert completions.kwargs["max_completion_tokens"] == 50 and "max_tokens" not in completions.kwargs
    c.chat("judge_2", [], max_tokens=50)
    assert completions.kwargs["max_tokens"] == 50 and "max_completion_tokens" not in completions.kwargs


def test_chat_keeps_only_text_chunks(tmp_path: Path) -> None:
    chunks = [{"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}]}, {"type": "text", "text": "ok"}]
    c, _ = fake_client(tmp_path, chunks)
    assert c.chat("judge_2", []) == "ok"


def test_usage_summary_prices_tokens(tmp_path: Path) -> None:
    log = tmp_path / "usage.jsonl"
    log.write_text(
        json.dumps(
            {"provider": "openai", "model": "gpt-6.1-terra", "input_tokens": 1_000_000, "output_tokens": 200_000}
        )
        + "\n"
    )
    text = client.usage_summary(log)
    assert "2.00" in text  # 1M input at $1 + 0.2M output at $5
    assert "openai      est. $2.00 of $100 credit (2.0%)" in text


def test_every_role_has_provider_and_price() -> None:
    for provider, model in client.ROLES.values():
        assert provider in client.PROVIDERS
        assert model in client.PRICES
