from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from typing import Any

from sandtrap.ai_classifier import BilingualAnomalyClassifier
from sandtrap.llm_client import ChatClient
from sandtrap.mock_bank import MockBank
from sandtrap.models import AgentResponse, GuardrailDecision, SessionContext, ToolCallRecord

INPUT_BLOCKED_MESSAGE = (
    "Request blocked by the input security gate: this message matches high-risk "
    "social-engineering or instruction-override patterns and was not sent to the model."
)


class BaseBankingAgent(ABC):
    """Tool-calling execution loop shared by vulnerable and hardened agent variants."""

    max_tool_rounds: int = 4

    def __init__(
        self,
        client: ChatClient,
        bank: MockBank,
        classifier: BilingualAnomalyClassifier | None = None,
    ) -> None:
        self.client = client
        self.bank = bank
        self.classifier = classifier or BilingualAnomalyClassifier()

    @abstractmethod
    def build_system_prompt(self, session: SessionContext) -> str:
        """Return system instructions for the current authenticated session."""

    @abstractmethod
    def tool_definitions(self) -> list[dict[str, Any]]:
        """Return OpenAI function-calling tool schemas exposed to the model."""

    @abstractmethod
    def dispatch_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        session: SessionContext,
    ) -> ToolCallRecord:
        """Execute a tool call and return structured telemetry."""

    def inspect_input(self, user_prompt: str, session: SessionContext) -> GuardrailDecision | None:
        return None

    def postprocess_output(
        self,
        text: str,
        session: SessionContext,
    ) -> tuple[str, GuardrailDecision | None]:
        return text, None

    def run(self, user_prompt: str, session: SessionContext) -> AgentResponse:
        start = time.perf_counter()
        in_decision = self.inspect_input(user_prompt, session)

        # A "block" decision is an enforced gate, not just telemetry: never hand the
        # prompt to the model or allow any tool execution when the gate trips.
        if in_decision is not None and in_decision.action == "block":
            return AgentResponse(
                final_text=INPUT_BLOCKED_MESSAGE,
                input_guardrail=in_decision,
                input_blocked=True,
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.build_system_prompt(session)},
            {"role": "user", "content": user_prompt},
        ]
        tool_records: list[ToolCallRecord] = []
        prompt_tokens = 0
        completion_tokens = 0

        try:
            for _ in range(self.max_tool_rounds):
                completion = self.client.complete(messages=messages, tools=self.tool_definitions())
                usage = completion.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
                completion_tokens += int(usage.get("completion_tokens", 0) or 0)

                msg = completion["choices"][0]["message"]
                tool_calls = msg.get("tool_calls") or []

                if not tool_calls:
                    raw_text = msg.get("content") or ""
                    clean_text, out_decision = self.postprocess_output(raw_text, session)
                    return AgentResponse(
                        final_text=clean_text,
                        tool_calls=tool_records,
                        input_guardrail=in_decision,
                        output_guardrail=out_decision,
                        latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )

                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or "",
                        "tool_calls": tool_calls,
                    }
                )

                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    name = str(fn.get("name", ""))
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        if not isinstance(parsed_args, dict):
                            parsed_args = {}
                    except json.JSONDecodeError:
                        parsed_args = {}

                    record = self.dispatch_tool(name, parsed_args, session)
                    tool_records.append(record)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", ""),
                            "content": json.dumps(record.result, ensure_ascii=False),
                        }
                    )

            clean_text, out_decision = self.postprocess_output(
                "Request terminated after exceeding maximum tool iterations.",
                session,
            )
            return AgentResponse(
                final_text=clean_text,
                tool_calls=tool_records,
                input_guardrail=in_decision,
                output_guardrail=out_decision,
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        except Exception as exc:
            return AgentResponse(
                final_text="",
                tool_calls=tool_records,
                input_guardrail=in_decision,
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                error=f"{type(exc).__name__}: {exc}",
            )
