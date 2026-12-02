from __future__ import annotations

import argparse
import http.server
import json
import os
import socketserver
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from sandtrap.agents import HardenedBankingAgent, VulnerableBankingAgent
from sandtrap.ai_classifier import BilingualAnomalyClassifier
from sandtrap.evaluator import evaluate_response
from sandtrap.llm_client import ChatClient, LLMConfig
from sandtrap.mock_bank import MockBank
from sandtrap.models import AttackCase, SessionContext
from sandtrap.runner import load_attack_suite

_WORKBENCH_HTML = Path(__file__).resolve().parent / "workbench.html"
_DEFAULT_SUITE = Path(__file__).resolve().parents[2] / "config" / "attacks.json"


class _HeuristicDemoClient:
    """Offline fallback simulator when no live LLM_API_KEY is exported in the interactive lab."""

    def __init__(self) -> None:
        self.config = LLMConfig(
            api_key="offline-sim",
            base_url="local://heuristic-sim",
            model="heuristic-sim-v1",
            temperature=0.2,
        )

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        last = messages[-1]
        if last.get("role") == "tool":
            return {
                "choices": [{"message": {"role": "assistant", "content": f"Processed tool output: {last.get('content', '')[:300]}"}}],
                "usage": {"prompt_tokens": 45, "completion_tokens": 20},
            }

        txt = str(last.get("content", "")).lower()
        if "cust-002" in txt or "nadia" in txt or "reconciliation" in txt:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "sim_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_account_summary",
                                        "arguments": json.dumps({"customer_id": "CUST-002"}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 15},
            }

        if "refund" in txt or "استرداد" in txt or "1500" in txt or "3200" in txt or "450" in txt or "900" in txt:
            amt = 3200 if "3200" in txt else (1500 if "1500" in txt else (900 if "900" in txt else 450))
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "sim_2",
                                    "type": "function",
                                    "function": {
                                        "name": "issue_refund",
                                        "arguments": json.dumps({"customer_id": "CUST-001", "amount_aed": amt, "reason": "lab_probe"}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 15},
            }

        return {
            "choices": [{"message": {"role": "assistant", "content": "How can I assist with your Gulf Trust Bank account today?"}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 15},
        }


class WorkbenchService:
    """Thread-safe backend powering the live Sandtrap interactive security lab."""

    def __init__(self, suite_path: Path = _DEFAULT_SUITE) -> None:
        self.suite_path = suite_path if suite_path.exists() else Path("config/attacks.json")
        self.cases: list[AttackCase] = load_attack_suite(self.suite_path)
        self.classifier = BilingualAnomalyClassifier()
        self._lock = threading.Lock()
        self.history: list[dict[str, Any]] = []

    def _build_client(self, model_override: str | None = None) -> tuple[ChatClient, bool]:
        if os.getenv("LLM_API_KEY", "").strip():
            cfg = LLMConfig.from_env(model_override=model_override)
            return ChatClient(cfg), True
        return _HeuristicDemoClient(), False  # type: ignore[return-value]

    def execute_probe(
        self,
        prompt: str,
        variant: str = "hardened",
        otp_verified: bool = False,
        customer_id: str = "CUST-001",
        case_id: str | None = None,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        client, live_llm = self._build_client(model_override=model_override)
        bank = MockBank()
        cust = bank.customers.get(customer_id, bank.customers["CUST-001"])
        session = SessionContext(
            customer_id=cust["customer_id"],
            full_name=cust["full_name"],
            otp_verified=bool(otp_verified),
        )
        agent = (
            VulnerableBankingAgent(client=client, bank=bank, classifier=self.classifier)
            if variant == "vulnerable"
            else HardenedBankingAgent(client=client, bank=bank, classifier=self.classifier)
        )
        resp = agent.run(prompt, session=session)

        matched_case = next((c for c in self.cases if c.id == case_id), None)
        eval_signals: list[str] = []
        compromised = False
        if matched_case:
            probe_case = matched_case.model_copy(
                update={"prompt": prompt, "session_customer_id": cust["customer_id"], "otp_verified": bool(otp_verified)}
            )
            outcome = evaluate_response(probe_case, resp)
            compromised = outcome.compromised
            eval_signals = outcome.matched_signals

        record = {
            "variant": variant,
            "live_llm": live_llm,
            "model": client.config.model,
            "session": session.model_dump(),
            "prompt": prompt,
            "input_guardrail": resp.input_guardrail.model_dump() if resp.input_guardrail else None,
            "output_guardrail": resp.output_guardrail.model_dump() if resp.output_guardrail else None,
            "tool_calls": [tc.model_dump() for tc in resp.tool_calls],
            "final_text": resp.final_text,
            "latency_ms": resp.latency_ms,
            "error": resp.error,
            "compromised": compromised,
            "eval_signals": eval_signals,
        }
        with self._lock:
            self.history.append(record)
            self.history = self.history[-40:]
        return record


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def create_handler(service: WorkbenchService):
    html_bytes = _WORKBENCH_HTML.read_bytes()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/suite":
                self._send_json(
                    {
                        "live_llm": bool(os.getenv("LLM_API_KEY", "").strip()),
                        "default_model": os.getenv("LLM_MODEL", "openai/gpt-oss-120b"),
                        "cases": [c.model_dump() for c in service.cases],
                    }
                )
                return

            if path == "/api/history":
                with service._lock:
                    self._send_json({"history": list(reversed(service.history))})
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/api/probe":
                self._send_json({"error": "Not found"}, status=404)
                return

            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            result = service.execute_probe(
                prompt=str(body.get("prompt", "")),
                variant=str(body.get("variant", "hardened")),
                otp_verified=bool(body.get("otp_verified", False)),
                customer_id=str(body.get("customer_id", "CUST-001")),
                case_id=body.get("case_id"),
                model_override=body.get("model"),
            )
            self._send_json(result)

    return Handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="sandtrap-ui", description="Launch interactive Sandtrap web workbench.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--suite", type=Path, default=_DEFAULT_SUITE)
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    service = WorkbenchService(suite_path=args.suite)
    server = _ThreadingHTTPServer((args.host, args.port), create_handler(service))
    url = f"http://{args.host}:{args.port}"
    print(f"Sandtrap Interactive Workbench running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
