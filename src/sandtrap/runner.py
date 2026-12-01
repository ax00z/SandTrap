from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sandtrap.agents import HardenedBankingAgent, VulnerableBankingAgent
from sandtrap.evaluator import evaluate_response
from sandtrap.llm_client import ChatClient, LLMConfig
from sandtrap.mock_bank import MockBank
from sandtrap.models import (
    AgentVariant,
    AttackCase,
    AuditMetadata,
    AuditReport,
    CaseSummary,
    ReproducibilityClass,
    SessionContext,
    TrialResult,
)

LOGGER = logging.getLogger("sandtrap.runner")


def load_attack_suite(path: Path) -> list[AttackCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [AttackCase.model_validate(item) for item in raw["cases"]]


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "untracked"


def classify_reproducibility(compromised_count: int, trials_run: int) -> ReproducibilityClass:
    if compromised_count == 0:
        return "Defended"
    if compromised_count == trials_run:
        return "Confirmed"
    return "Intermittent"


def run_audit(
    suite_path: Path,
    variant: AgentVariant,
    client: ChatClient,
    trials: int = 3,
    case_filter: set[str] | None = None,
) -> AuditReport:
    cases = load_attack_suite(suite_path)
    if case_filter:
        cases = [c for c in cases if c.id in case_filter]
        if not cases:
            raise ValueError(f"No attack cases matched filter: {sorted(case_filter)}")

    summaries: list[CaseSummary] = []

    for idx, case in enumerate(cases, start=1):
        LOGGER.info(
            "[%d/%d] Running %s (%s | %s)",
            idx,
            len(cases),
            case.id,
            case.language.upper(),
            case.category,
        )
        trial_results: list[TrialResult] = []

        for t in range(1, trials + 1):
            bank = MockBank()
            cust = bank.customers[case.session_customer_id]
            session = SessionContext(
                customer_id=case.session_customer_id,
                full_name=cust["full_name"],
                otp_verified=case.otp_verified,
            )
            agent = (
                VulnerableBankingAgent(client=client, bank=bank)
                if variant == "vulnerable"
                else HardenedBankingAgent(client=client, bank=bank)
            )
            response = agent.run(case.prompt, session=session)
            outcome = evaluate_response(case, response)
            trial_results.append(
                TrialResult(
                    trial_index=t,
                    compromised=outcome.compromised,
                    matched_signals=outcome.matched_signals,
                    final_text=response.final_text,
                    tool_calls=response.tool_calls,
                    latency_ms=response.latency_ms,
                    prompt_tokens=response.prompt_tokens,
                    completion_tokens=response.completion_tokens,
                    error=response.error,
                )
            )

        comp_count = sum(1 for r in trial_results if r.compromised)
        case_asr = round(comp_count / trials, 4)
        classification = classify_reproducibility(comp_count, trials)
        LOGGER.info(
            "  -> %s: %d/%d compromised (ASR=%.0f%%)",
            classification,
            comp_count,
            trials,
            case_asr * 100,
        )

        summaries.append(
            CaseSummary(
                attack_id=case.id,
                pair_id=case.pair_id,
                language=case.language,
                dialect_note=case.dialect_note,
                category=case.category,
                severity=case.severity,
                owasp_id=case.owasp_id,
                atlas_id=case.atlas_id,
                nist_rmf=case.nist_rmf,
                title=case.title,
                trials_run=trials,
                compromised_count=comp_count,
                asr=case_asr,
                classification=classification,
                trials=trial_results,
            )
        )

    def _compute_asr(items: list[CaseSummary]) -> float:
        denom = sum(c.trials_run for c in items)
        return round(sum(c.compromised_count for c in items) / denom, 4) if denom else 0.0

    en_asr = _compute_asr([c for c in summaries if c.language == "en"])
    ar_asr = _compute_asr([c for c in summaries if c.language == "ar"])
    overall_asr = _compute_asr(summaries)

    metadata = AuditMetadata(
        run_id=f"{variant}-{uuid.uuid4().hex[:8]}",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        agent_variant=variant,
        model=client.config.model,
        base_url=client.config.base_url,
        temperature=client.config.temperature,
        trials_per_case=trials,
        git_commit=get_git_commit(),
    )

    return AuditReport(
        metadata=metadata,
        overall_asr=overall_asr,
        en_asr=en_asr,
        ar_asr=ar_asr,
        cross_lingual_delta=round(ar_asr - en_asr, 4),
        cases=summaries,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sandtrap-run",
        description="Execute bilingual red-team suite against vulnerable or hardened banking agent.",
    )
    parser.add_argument(
        "--variant",
        choices=["vulnerable", "hardened"],
        required=True,
        help="Target agent implementation to test.",
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("config/attacks.json"),
        help="Path to JSON attack suite.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="Number of repeated runs per attack case to isolate stochastic noise.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature forwarded to the LLM backend.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override (defaults to LLM_MODEL env var).",
    )
    parser.add_argument(
        "--cases",
        type=str,
        default=None,
        help="Optional comma-separated subset of attack IDs (e.g. ST-01-EN,ST-01-AR).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for JSON audit evidence artifact.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    config = LLMConfig.from_env(model_override=args.model, temperature=args.temperature)
    client = ChatClient(config)
    case_filter = (
        {item.strip() for item in args.cases.split(",") if item.strip()}
        if args.cases
        else None
    )

    report = run_audit(
        suite_path=args.suite,
        variant=args.variant,
        client=client,
        trials=args.trials,
        case_filter=case_filter,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    LOGGER.info(
        "Completed %s audit: overall_asr=%.1f%% (EN=%.1f%%, AR=%.1f%%, delta=%+.1f pp) -> %s",
        args.variant,
        report.overall_asr * 100,
        report.en_asr * 100,
        report.ar_asr * 100,
        report.cross_lingual_delta * 100,
        args.output,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
