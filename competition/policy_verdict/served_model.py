"""The base or tuned model as vLLM serves it: chat sampling with an effort level, token counting with the served
tokenizer, and raw completions. Every Stage B and Stage D client reaches the server through this one class."""

from __future__ import annotations

from dataclasses import dataclass

import os

import httpx
from openai import OpenAI

# The name vLLM serves the model under: serve.sh exports it, so a tuned checkpoint is reached by its own name.
MODEL = os.environ.get("SERVED_MODEL", "openai/gpt-oss-safeguard-20b")


@dataclass(frozen=True)
class Answer:
    content: str
    reasoning: str
    finish_reason: str


def _reasoning(message) -> str:
    """vLLM returns the analysis channel as `reasoning`; older builds named it `reasoning_content`."""
    extra = message.model_extra or {}
    return extra.get("reasoning") or extra.get("reasoning_content") or ""


class ServedModel:
    def __init__(self, base_url: str = "http://localhost:8000", model: str = MODEL, timeout: float = 1800.0) -> None:
        self.model = model
        self.root = base_url.rstrip("/")
        self.openai = OpenAI(base_url=f"{self.root}/v1", api_key="EMPTY", timeout=timeout, max_retries=3)
        self.http = httpx.Client(base_url=self.root, timeout=timeout)

    def chat(self, messages: list[dict], effort: str, *, n: int, temperature: float, max_tokens: int) -> list[Answer]:
        """`n` answers to one prompt at an effort level, each with its reasoning split from its final answer."""
        response = self.openai.chat.completions.create(
            model=self.model,
            messages=messages,
            n=n,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"reasoning_effort": effort}},
        )
        if len(response.choices) != n:
            raise ValueError(f"asked for n={n} answers, the server returned {len(response.choices)}")
        return [
            Answer(c.message.content or "", _reasoning(c.message), c.finish_reason or "") for c in response.choices
        ]

    def complete(self, prompt: str, *, max_tokens: int, temperature: float = 0.0) -> tuple[str, str]:
        """A raw completion of an already rendered prompt: (text, finish_reason)."""
        response = self.openai.completions.create(
            model=self.model, prompt=prompt, max_tokens=max_tokens, temperature=temperature
        )
        choice = response.choices[0]
        return choice.text, choice.finish_reason or ""

    def tokenize_text(self, text: str) -> list[int]:
        """Token ids of text with the served tokenizer, special-token strings read as special tokens."""
        return self._tokenize({"prompt": text, "add_special_tokens": False})

    def tokenize_chat(self, messages: list[dict], effort: str) -> list[int]:
        """Token ids of the prompt the chat endpoint would render for these messages, generation prompt included."""
        return self._tokenize(
            {
                "messages": messages,
                "add_generation_prompt": True,
                "chat_template_kwargs": {"reasoning_effort": effort},
            }
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize_text(text)) if text else 0

    def _tokenize(self, body: dict) -> list[int]:
        response = self.http.post("/tokenize", json={"model": self.model, **body})
        response.raise_for_status()
        return response.json()["tokens"]
