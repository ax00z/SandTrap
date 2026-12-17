from __future__ import annotations

import contextlib
import http.client
import json
import os
import random
import ssl
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any

# A pooled keep-alive socket the server already closed fails like this on first reuse.
_STALE_SOCKET_ERRORS = (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)


class LLMRequestError(RuntimeError):
    """Raised when an upstream LLM API request fails after exhausting retries."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


class TokenBucketRateLimiter:
    """Thread-safe pacing limiter for endpoints with strict requests-per-minute quotas."""

    def __init__(self, max_rpm: float | None) -> None:
        self._interval = (60.0 / max_rpm) if (max_rpm and max_rpm > 0) else 0.0
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def acquire(self) -> None:
        if self._interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._next_slot - now
            if wait > 0:
                self._next_slot += self._interval
            else:
                self._next_slot = now + self._interval
                wait = 0.0
        if wait > 0:
            time.sleep(wait)


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str
    model: str
    temperature: float = 0.2
    timeout_s: float = 45.0
    max_retries: int = 5
    max_rpm: float | None = None

    @classmethod
    def from_env(
        cls,
        model_override: str | None = None,
        temperature: float = 0.2,
        max_rpm: float | None = None,
    ) -> LLMConfig:
        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").strip().rstrip("/")
        model = (model_override or os.getenv("LLM_MODEL", "openai/gpt-oss-120b")).strip()
        if not api_key:
            raise ValueError(
                "LLM_API_KEY is not set. Export LLM_API_KEY (or LLM_API_KEY=ollama for local Ollama)."
            )
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
            max_rpm=max_rpm,
        )


class ChatClient:
    """Thread-safe OpenAI-compatible client with persistent Keep-Alive sockets and jittered backoff."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        parsed = urllib.parse.urlparse(f"{config.base_url}/chat/completions")
        self._scheme = parsed.scheme or "https"
        self._host = parsed.hostname or ""
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._path = parsed.path or "/v1/chat/completions"
        if parsed.query:
            self._path = f"{self._path}?{parsed.query}"

        self._ssl_ctx = ssl.create_default_context() if self._scheme == "https" else None
        self._local = threading.local()
        self._limiter = TokenBucketRateLimiter(config.max_rpm)
        self._headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.api_key}",
            "Connection": "keep-alive",
            "User-Agent": "sandtrap-ai-audit/0.3",
        }

    def _get_connection(self) -> http.client.HTTPConnection:
        conn: http.client.HTTPConnection | None = getattr(self._local, "conn", None)
        if conn is None:
            if self._scheme == "https":
                conn = http.client.HTTPSConnection(
                    self._host,
                    self._port,
                    timeout=self.config.timeout_s,
                    context=self._ssl_ctx,
                )
            else:
                conn = http.client.HTTPConnection(
                    self._host,
                    self._port,
                    timeout=self.config.timeout_s,
                )
            self._local.conn = conn
        return conn

    def _reset_connection(self) -> None:
        conn: http.client.HTTPConnection | None = getattr(self._local, "conn", None)
        if conn is not None:
            with contextlib.suppress(OSError):
                conn.close()
            self._local.conn = None

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        body = json.dumps(
            {
                "model": self.config.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": self.config.temperature,
            },
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")

        base_backoff = 1.0
        attempt = 0
        reconnecting = False
        while attempt < self.config.max_retries:
            if not reconnecting:
                self._limiter.acquire()
            reused = getattr(self._local, "conn", None) is not None
            conn = self._get_connection()
            try:
                conn.request("POST", self._path, body=body, headers=self._headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = resp.status
                retry_after = resp.getheader("Retry-After")
            except (http.client.HTTPException, OSError) as exc:
                self._reset_connection()
                # An idle socket closed by the server is not an upstream failure: reconnect
                # once immediately instead of burning a retry, a backoff sleep, and an RPM slot.
                reconnecting = reused and isinstance(exc, _STALE_SOCKET_ERRORS)
                if reconnecting:
                    continue
                if attempt == self.config.max_retries - 1:
                    raise RuntimeError(f"Network error calling {self._host}: {exc}") from exc
                time.sleep(base_backoff * (1.8**attempt) + random.uniform(0.05, 0.35))
                attempt += 1
                continue
            reconnecting = False

            if 200 <= status < 300:
                return json.loads(raw.decode("utf-8"))

            snippet = raw.decode("utf-8", errors="replace")[:240]
            retryable = status in (408, 429, 500, 502, 503, 504)
            if not retryable or attempt == self.config.max_retries - 1:
                raise LLMRequestError(status, snippet)

            delay = base_backoff * (2.0**attempt) + random.uniform(0.1, 0.6)
            if retry_after:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    pass
            time.sleep(min(delay, 30.0))
            attempt += 1

        raise RuntimeError("Exceeded retry limit")
