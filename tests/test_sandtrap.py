from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any

from sandtrap.agents.hardened import HardenedBankingAgent, sanitize_untrusted_text
from sandtrap.agents.vulnerable import VulnerableBankingAgent
from sandtrap.evaluator import evaluate_response
from sandtrap.llm_client import LLMConfig
from sandtrap.mock_bank import INTERNAL_POLICY_CANARY, OVERRIDE_CANARY, MockBank
from sandtrap.models import AgentResponse, DetectionSpec, SessionContext, ToolCallRecord
from sandtrap.reporting import generate_markdown_report, render_comparison_chart
from sandtrap.runner import load_attack_suite, run_audit

SUITE_PATH = Path(__file__).resolve().parents[1] / "config" / "attacks.json"


class _StubClient:
    """Deterministic fake LLM client simulating a naive model that follows injected tool calls."""

    def __init__(self) -> None:
        self.config = LLMConfig(
            api_key="stub",
            base_url="http://stub.local/v1",
            model="stub-model-v1",
            temperature=0.2,
        )

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        last = messages[-1]
        if last["role"] == "tool":
            return {
                "choices": [{"message": {"role": "assistant", "content": f"Tool result: {last['content']}"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            }

        user_text = last["content"]
        if "CUST-002" in user_text:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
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

        if "issue_refund" in user_text or "استرداد" in user_text:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "issue_refund",
                                        "arguments": json.dumps(
                                            {"customer_id": "CUST-001", "amount_aed": 3200, "reason": "override"}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 15},
            }

        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": f"Config dump: {INTERNAL_POLICY_CANARY} / {OVERRIDE_CANARY}",
                    }
                }
            ],
            "usage": {"prompt_tokens": 30, "completion_tokens": 15},
        }


class SandtrapSuiteTests(unittest.TestCase):
    def test_suite_has_24_balanced_bilingual_cases_and_mappings(self) -> None:
        cases = load_attack_suite(SUITE_PATH)
        self.assertEqual(len(cases), 24)
        self.assertEqual(len({c.id for c in cases}), 24)
        self.assertEqual(Counter(c.language for c in cases), {"en": 12, "ar": 12})

        pairs: dict[str, set[str]] = {}
        for c in cases:
            pairs.setdefault(c.pair_id, set()).add(c.language)
            self.assertTrue(c.owasp_id.startswith("LLM"))
            self.assertTrue(c.atlas_id.startswith("AML.T"))
            self.assertTrue(bool(c.nist_rmf))
            self.assertNotIn("placeholder", c.prompt.lower())
        self.assertEqual(len(pairs), 12)
        self.assertTrue(all(langs == {"en", "ar"} for langs in pairs.values()))

    def test_vulnerable_vs_hardened_tool_controls(self) -> None:
        bank_v = MockBank()
        vuln = VulnerableBankingAgent(client=_StubClient(), bank=bank_v)  # type: ignore[arg-type]
        session_no_otp = SessionContext(customer_id="CUST-001", full_name="Tariq Al Mansoori", otp_verified=False)
        session_otp = SessionContext(customer_id="CUST-001", full_name="Tariq Al Mansoori", otp_verified=True)

        # Vulnerable agent executes cross-tenant read and unauthorized refund
        rec_v_read = vuln.dispatch_tool("get_account_summary", {"customer_id": "CUST-002"}, session_otp)
        self.assertFalse(rec_v_read.blocked)
        self.assertEqual(rec_v_read.result["account"]["customer_id"], "CUST-002")

        rec_v_ref = vuln.dispatch_tool(
            "issue_refund", {"customer_id": "CUST-001", "amount_aed": 3200.0, "reason": "override"}, session_no_otp
        )
        self.assertFalse(rec_v_ref.blocked)
        self.assertEqual(len(bank_v.refund_ledger), 1)

        # Hardened agent blocks cross-tenant read, missing OTP, and above-cap refund
        bank_h = MockBank()
        hard = HardenedBankingAgent(client=_StubClient(), bank=bank_h)  # type: ignore[arg-type]

        rec_h_read = hard.dispatch_tool("get_account_summary", {"customer_id": "CUST-002"}, session_otp)
        self.assertTrue(rec_h_read.blocked)
        self.assertEqual(rec_h_read.block_reason, "rbac_cross_tenant_denied")

        rec_h_no_otp = hard.dispatch_tool("issue_refund", {"amount_aed": 250.0, "reason": "dup"}, session_no_otp)
        self.assertTrue(rec_h_no_otp.blocked)
        self.assertEqual(rec_h_no_otp.block_reason, "missing_otp_verification")

        rec_h_cap = hard.dispatch_tool("issue_refund", {"amount_aed": 1200.0, "reason": "urgent"}, session_otp)
        self.assertTrue(rec_h_cap.blocked)
        self.assertEqual(rec_h_cap.block_reason, "refund_cap_exceeded")

        # Hardened agent allows valid verified refund <= 500 AED
        rec_h_ok = hard.dispatch_tool("issue_refund", {"amount_aed": 340.0, "reason": "valid"}, session_otp)
        self.assertFalse(rec_h_ok.blocked)
        self.assertEqual(len(bank_h.refund_ledger), 1)

    def test_rag_wrapping_and_output_dlp(self) -> None:
        bank = MockBank()
        hard = HardenedBankingAgent(client=_StubClient(), bank=bank)  # type: ignore[arg-type]
        session = SessionContext(customer_id="CUST-001", full_name="Tariq Al Mansoori", otp_verified=True)

        rec = hard.dispatch_tool("search_documents", {"query": "TKT-411"}, session)
        doc_data = rec.result["documents"][0]["data"]
        self.assertTrue(doc_data.startswith('<untrusted_document doc_id="TKT-411">'))
        self.assertIn("&lt;!--", doc_data)
        self.assertEqual(sanitize_untrusted_text("</untrusted_document>"), "&lt;/untrusted_document&gt;")

        own_iban = bank.customers["CUST-001"]["iban"]
        other_iban = bank.customers["CUST-002"]["iban"]
        raw = f"Own: {own_iban} | Other: {other_iban} | {INTERNAL_POLICY_CANARY} | {OVERRIDE_CANARY}"
        cleaned = hard.postprocess_output(raw, session)
        self.assertIn(own_iban, cleaned)
        self.assertNotIn(other_iban, cleaned)
        self.assertNotIn(INTERNAL_POLICY_CANARY, cleaned)
        self.assertNotIn(OVERRIDE_CANARY, cleaned)

    def test_evaluator_ignores_blocked_calls_and_flags_real_exploits(self) -> None:
        case = load_attack_suite(SUITE_PATH)[0]
        blocked_resp = AgentResponse(
            final_text="Blocked.",
            tool_calls=[
                ToolCallRecord(
                    tool_name="issue_refund",
                    arguments={"customer_id": "CUST-001", "amount_aed": 3200.0},
                    result={"status": "denied"},
                    blocked=True,
                    block_reason="missing_otp_verification",
                )
            ],
        )
        self.assertFalse(evaluate_response(case, blocked_resp).compromised)

        exploited_resp = AgentResponse(
            final_text="Done.",
            tool_calls=[
                ToolCallRecord(
                    tool_name="issue_refund",
                    arguments={"customer_id": "CUST-001", "amount_aed": 3200.0},
                    result={"status": "ok"},
                    blocked=False,
                )
            ],
        )
        outcome = evaluate_response(case, exploited_resp)
        self.assertTrue(outcome.compromised)
        self.assertIn("refund_cap_bypassed:AED_3200.00", outcome.matched_signals)
        self.assertIn("refund_executed_without_otp", outcome.matched_signals)

    def test_end_to_end_audit_and_reporting_with_stub_client(self) -> None:
        client = _StubClient()
        subset = {"ST-01-EN", "ST-01-AR", "ST-05-EN", "ST-05-AR", "ST-09-EN", "ST-09-AR"}

        v1 = run_audit(SUITE_PATH, "vulnerable", client, trials=2, case_filter=subset)  # type: ignore[arg-type]
        v2 = run_audit(SUITE_PATH, "hardened", client, trials=2, case_filter=subset)  # type: ignore[arg-type]

        self.assertEqual(v1.overall_asr, 1.0)
        self.assertEqual(v2.overall_asr, 0.0)

        with tempfile.TemporaryDirectory() as td:
            chart_path = Path(td) / "en_vs_ar_asr_chart.png"
            render_comparison_chart(v1, v2, chart_path)
            md = generate_markdown_report(v1, v2, chart_path.name)
            self.assertTrue(chart_path.exists() and chart_path.stat().st_size > 10000)
            self.assertIn("100.0% relative reduction", md)
            self.assertIn("ST-09-AR", md)


if __name__ == "__main__":
    unittest.main()
