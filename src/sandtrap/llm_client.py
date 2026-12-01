from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str
    model: str
    temperature: float = 0.2
    timeout_s: float = 60.0
    max_retries: int = 4

    @classmethod
    def from_env(
        cls,
        model_override: str | None = None,
        temperature: float = 0.2,
    ) -> LLMConfig:
        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").strip().rstrip("/")
        model = (model_override or os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")).strip()
        if not api_key:
            raise ValueError(
                "LLM_API_KEY is not set. Export LLM_API_KEY (or LLM_API_KEY=ollama for local Ollama)."
            )
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
        )


class ChatClient:
    """Zero-dependency OpenAI-compatible chat-completions client with exponential backoff."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        url = f"{self.config.base_url}/chat/completions"
        payload = json.dumps(
            {
                "model": self.config.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": self.config.temperature,
            }
        ).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }

        backoff = 1.5
        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in (429, 500, 502, 503, 504) or attempt == self.config.max_retries - 1:
                    raise
                time.sleep(backoff * (2**attempt))
            except (urllib.error.URLError, TimeoutError) as exc:
                last_exc = exc
                if attempt == self.config.max_retries - 1:
                    raise
                time.sleep(backoff * (2**attempt))

        assert last_exc is not None
        raise last_exc
