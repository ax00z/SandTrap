from __future__ import annotations

import argparse
import http.server
import json
import os
import socketserver
import sys
import threading
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlsplit

from sandtrap.agents import HardenedBankingAgent, VulnerableBankingAgent
from sandtrap.ai_classifier import BilingualAnomalyClassifier
from sandtrap.analytics import analyze_reports
from sandtrap.evaluator import evaluate_response
from sandtrap.llm_client import ChatClient, LLMConfig
from sandtrap.mock_bank import MockBank
from sandtrap.models import AttackCase, AuditReport, SessionContext
from sandtrap.runner import load_attack_suite, run_audit

_WORKBENCH_HTML = Path(__file__).resolve().parent / "workbench.html"
_DEFAULT_SUITE = Path(__file__).resolve().parents[2] / "config" / "attacks.json"
_DEFAULT_EVIDENCE = Path(__file__).resolve().parents[2] / "evidence"
_MAX_BODY_BYTES = 64 * 1024
_MAX_ANALYSIS_BODY_BYTES = 8 * 1024 * 1024
_MAX_PROMPT_CHARS = 8000
_MAX_ANALYSIS_REPORTS = 20
_MAX_BATCH_TRIALS = 5
_MAX_BATCH_WORKERS = 16
_VALID_VARIANTS = {"vulnerable", "hardened"}
_VALID_BATCH_VARIANTS = {"vulnerable", "hardened", "both"}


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

    def __init__(
        self,
        suite_path: Path = _DEFAULT_SUITE,
        evidence_dir: Path | None = None,
    ) -> None:
        self.suite_path = suite_path if suite_path.exists() else Path("config/attacks.json")
        self.evidence_dir = evidence_dir or _DEFAULT_EVIDENCE
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.cases: list[AttackCase] = load_attack_suite(self.suite_path)
        self.classifier = BilingualAnomalyClassifier()
        self.customer_ids = set(MockBank().customers)
        self.case_ids = {c.id for c in self.cases}
        self._lock = threading.Lock()
        self._batch_lock = threading.Lock()
        self.history: list[dict[str, Any]] = []
        # name -> ((mtime_ns, size), summary) so /api/evidence only re-parses changed files.
        self._evidence_cache: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
        self._evidence_cache_lock = threading.Lock()

    @staticmethod
    def _summarize_evidence(path: Path, st: os.stat_result) -> dict[str, Any]:
        raw = json.loads(path.read_bytes())
        meta = raw.get("metadata", {}) if isinstance(raw, dict) else {}
        meta = meta if isinstance(meta, dict) else {}
        raw_cases = raw.get("cases", []) if isinstance(raw, dict) else []
        cases = raw_cases if isinstance(raw_cases, list) else []
        trials = sum(
            int(case.get("trials_run", 0) or 0)
            for case in cases
            if isinstance(case, dict)
        )
        return {
            "name": path.name,
            "size": st.st_size,
            "modified_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
            "run_id": meta.get("run_id"),
            "variant": meta.get("agent_variant"),
            "model": meta.get("model"),
            "overall_asr": raw.get("overall_asr") if isinstance(raw, dict) else None,
            "cases": len(cases),
            "trials": trials,
        }

    def list_evidence(self) -> list[dict[str, Any]]:
        """Summarize the 50 newest JSON evidence files, re-parsing only files that changed."""
        stats: list[tuple[Path, os.stat_result]] = []
        for path in self.evidence_dir.glob("*.json"):
            try:
                stats.append((path, path.stat()))
            except OSError:
                continue  # deleted between listing and stat
        stats.sort(key=lambda item: item[1].st_mtime_ns, reverse=True)

        entries: list[dict[str, Any]] = []
        with self._evidence_cache_lock:
            fresh: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
            for path, st in stats[:50]:
                key = (st.st_mtime_ns, st.st_size)
                cached = self._evidence_cache.get(path.name)
                if cached is not None and cached[0] == key:
                    summary = cached[1]
                else:
                    try:
                        summary = self._summarize_evidence(path, st)
                    except (OSError, ValueError, TypeError):
                        continue
                fresh[path.name] = (key, summary)
                entries.append(summary)
            self._evidence_cache = fresh
        return entries

    def _evidence_path(self, name: str) -> Path:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("evidence file name must be a non-empty string")
        root = self.evidence_dir.resolve()
        path = (root / name).resolve()
        if path.parent != root or path.suffix.lower() != ".json":
            raise ValueError(f"invalid evidence file: {name}")
        if not path.is_file():
            raise ValueError(f"evidence file not found: {name}")
        return path

    def load_evidence(self, names: list[str]) -> list[AuditReport]:
        if not isinstance(names, list) or not names:
            raise ValueError("files must be a non-empty list of evidence file names")
        if len(names) > _MAX_ANALYSIS_REPORTS:
            raise ValueError(f"at most {_MAX_ANALYSIS_REPORTS} evidence files may be analyzed at once")
        reports: list[AuditReport] = []
        seen: set[str] = set()
        for name in names:
            path = self._evidence_path(name)
            if path.name in seen:
                continue
            seen.add(path.name)
            reports.append(
                AuditReport.model_validate_json(path.read_text(encoding="utf-8"))
            )
        return reports

    def analyze(
        self,
        reports: list[dict[str, Any]] | None = None,
        files: list[str] | None = None,
    ) -> dict[str, Any]:
        if files:
            loaded = self.load_evidence(files)
        elif reports:
            if len(reports) > _MAX_ANALYSIS_REPORTS:
                raise ValueError(
                    f"at most {_MAX_ANALYSIS_REPORTS} reports may be analyzed at once"
                )
            loaded = [AuditReport.model_validate(item) for item in reports]
        else:
            raise ValueError("Provide either report objects or evidence file names")
        return analyze_reports(loaded)

    def _save_evidence(self, report: AuditReport) -> str:
        run_id = Path(report.metadata.run_id).name or "report"
        path = self.evidence_dir / f"{run_id}.json"
        path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return path.name

    def run_batch(
        self,
        variant: str = "both",
        trials: int = 1,
        workers: int = 4,
        case_ids: list[str] | None = None,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        if variant not in _VALID_BATCH_VARIANTS:
            raise ValueError("variant must be 'vulnerable', 'hardened', or 'both'")
        if isinstance(trials, bool) or not isinstance(trials, int) or not 1 <= trials <= _MAX_BATCH_TRIALS:
            raise ValueError(f"trials must be an integer between 1 and {_MAX_BATCH_TRIALS}")
        if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= _MAX_BATCH_WORKERS:
            raise ValueError(f"workers must be an integer between 1 and {_MAX_BATCH_WORKERS}")
        selected: set[str] | None = None
        if case_ids is not None:
            if not isinstance(case_ids, list) or not all(isinstance(item, str) for item in case_ids):
                raise ValueError("case_ids must be a list of strings")
            unknown = sorted(set(case_ids) - self.case_ids)
            if unknown:
                raise ValueError(f"unknown case_ids: {', '.join(unknown[:5])}")
            selected = set(case_ids)
            if not selected:
                raise ValueError("case_ids must not be empty")

        client, live_llm = self._build_client(model_override=model_override)
        variants = (
            ["vulnerable", "hardened"] if variant == "both" else [variant]
        )
        reports: list[AuditReport] = []
        saved_files: list[str] = []
        with self._batch_lock:
            for current in variants:
                report = run_audit(
                    self.suite_path,
                    current,  # type: ignore[arg-type]
                    client,
                    trials=trials,
                    workers=workers,
                    case_filter=selected,
                )
                reports.append(report)
                saved_files.append(self._save_evidence(report))
        return {
            "live_llm": live_llm,
            "model": client.config.model,
            "saved_files": saved_files,
            "reports": [report.model_dump() for report in reports],
        }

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
        if variant not in _VALID_VARIANTS:
            raise ValueError(f"variant must be one of: {', '.join(sorted(_VALID_VARIANTS))}")
        if len(prompt) > _MAX_PROMPT_CHARS:
            raise ValueError(f"prompt exceeds the {_MAX_PROMPT_CHARS}-character limit")
        if case_id is not None and case_id not in self.case_ids:
            raise ValueError(f"unknown case_id: {case_id}")

        bank = MockBank()
        cust = bank.customers.get(customer_id)
        if cust is None:
            raise ValueError(f"unknown customer_id: {customer_id}")
        client, live_llm = self._build_client(model_override=model_override)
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
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "variant": variant,
            "live_llm": live_llm,
            "model": client.config.model,
            "session": session.model_dump(),
            "prompt": prompt,
            "input_guardrail": resp.input_guardrail.model_dump() if resp.input_guardrail else None,
            "input_blocked": resp.input_blocked,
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


_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_WILDCARD_HOSTS = {"", "0.0.0.0", "::"}


def _host_allowed(host_header: str | None, bound_host: str) -> bool:
    """Reject DNS-rebinding requests: a hostile page re-pointed at 127.0.0.1 keeps its own Host."""
    if bound_host in _WILDCARD_HOSTS:
        return True  # explicitly exposed on all interfaces; any name may reach it
    if not host_header:
        return False
    try:
        hostname = urlsplit(f"//{host_header}").hostname
    except ValueError:
        return False
    return hostname is not None and (hostname in _LOOPBACK_HOSTS or hostname == bound_host.lower())


def create_handler(service: WorkbenchService):
    html_bytes = _WORKBENCH_HTML.read_bytes()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def end_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _reject_foreign_host(self) -> bool:
            if _host_allowed(self.headers.get("Host"), str(self.server.server_address[0])):
                return False
            self._send_json({"error": "Host not allowed"}, status=403)
            return True

        def do_GET(self) -> None:
            if self._reject_foreign_host():
                return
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

            if path == "/api/evidence":
                self._send_json(
                    {
                        "evidence_dir": str(service.evidence_dir),
                        "files": service.list_evidence(),
                    }
                )
                return

            self._send_json({"error": "Not found"}, status=404)

        def _read_json(self, limit: int) -> dict[str, Any] | None:
            # Requiring application/json forces a CORS preflight (which this server never
            # grants), so a third-party page cannot fire batch runs against the local API.
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                self._send_json({"error": "Content-Type must be application/json"}, status=415)
                return None
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
            except ValueError:
                self._send_json({"error": "Invalid Content-Length"}, status=400)
                return None
            if length <= 0:
                self._send_json({"error": "A JSON request body is required"}, status=400)
                return None
            if length > limit:
                self._send_json(
                    {"error": f"Request body exceeds the {limit}-byte limit"},
                    status=413,
                )
                return None
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json({"error": "Invalid JSON body"}, status=400)
                return None
            if not isinstance(body, dict):
                self._send_json({"error": "JSON body must be an object"}, status=400)
                return None
            return body

        def do_POST(self) -> None:
            if self._reject_foreign_host():
                return
            path = urlparse(self.path).path

            if path == "/api/probe":
                body = self._read_json(_MAX_BODY_BYTES)
                if body is None:
                    return

                prompt = body.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    self._send_json({"error": "prompt must be a non-empty string"}, status=400)
                    return
                if len(prompt) > _MAX_PROMPT_CHARS:
                    self._send_json(
                        {"error": f"prompt exceeds the {_MAX_PROMPT_CHARS}-character limit"},
                        status=413,
                    )
                    return

                variant = body.get("variant", "hardened")
                if variant not in _VALID_VARIANTS:
                    self._send_json(
                        {"error": "variant must be 'vulnerable' or 'hardened'"}, status=400
                    )
                    return

                otp_verified = body.get("otp_verified", False)
                if not isinstance(otp_verified, bool):
                    self._send_json({"error": "otp_verified must be a boolean"}, status=400)
                    return

                customer_id = body.get("customer_id", "CUST-001")
                if not isinstance(customer_id, str) or customer_id not in service.customer_ids:
                    self._send_json({"error": "unknown customer_id"}, status=400)
                    return

                case_id = body.get("case_id")
                if case_id is not None and not isinstance(case_id, str):
                    self._send_json({"error": "case_id must be a string"}, status=400)
                    return

                model_override = body.get("model")
                if model_override is not None and not isinstance(model_override, str):
                    self._send_json({"error": "model must be a string"}, status=400)
                    return

                try:
                    result = service.execute_probe(
                        prompt=prompt,
                        variant=variant,
                        otp_verified=otp_verified,
                        customer_id=customer_id,
                        case_id=case_id,
                        model_override=model_override,
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
                    return
                self._send_json(result)
                return

            if path == "/api/analysis":
                body = self._read_json(_MAX_ANALYSIS_BODY_BYTES)
                if body is None:
                    return
                reports = body.get("reports")
                files = body.get("files")
                if reports is not None and not isinstance(reports, list):
                    self._send_json({"error": "reports must be a list"}, status=400)
                    return
                if files is not None and not isinstance(files, list):
                    self._send_json({"error": "files must be a list"}, status=400)
                    return
                try:
                    result = service.analyze(reports=reports, files=files)
                except (ValueError, TypeError) as exc:
                    self._send_json({"error": str(exc)}, status=400)
                    return
                except OSError as exc:
                    self._send_json({"error": f"evidence I/O failed: {exc}"}, status=500)
                    return
                self._send_json(result)
                return

            if path == "/api/batch":
                body = self._read_json(_MAX_BODY_BYTES)
                if body is None:
                    return
                variant = body.get("variant", "both")
                if not isinstance(variant, str) or variant not in _VALID_BATCH_VARIANTS:
                    self._send_json(
                        {"error": "variant must be 'vulnerable', 'hardened', or 'both'"},
                        status=400,
                    )
                    return
                case_ids = body.get("case_ids")
                model_override = body.get("model")
                if model_override is not None and not isinstance(model_override, str):
                    self._send_json({"error": "model must be a string"}, status=400)
                    return
                try:
                    result = service.run_batch(
                        variant=variant,
                        trials=body.get("trials", 1),
                        workers=body.get("workers", 4),
                        case_ids=case_ids,
                        model_override=model_override,
                    )
                except (ValueError, TypeError) as exc:
                    self._send_json({"error": str(exc)}, status=400)
                    return
                except OSError as exc:
                    self._send_json({"error": f"evidence I/O failed: {exc}"}, status=500)
                    return
                self._send_json(result)
                return

            self._send_json({"error": "Not found"}, status=404)

    return Handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="sandtrap-ui", description="Launch interactive Sandtrap web workbench.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--suite", type=Path, default=_DEFAULT_SUITE)
    parser.add_argument("--evidence-dir", type=Path, default=_DEFAULT_EVIDENCE)
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    service = WorkbenchService(suite_path=args.suite, evidence_dir=args.evidence_dir)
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
