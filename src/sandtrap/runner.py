from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from sandtrap.agents import HardenedBankingAgent, VulnerableBankingAgent
from sandtrap.ai_classifier import BilingualAnomalyClassifier
from sandtrap.console import TerminalRenderer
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


def load_attack_suite(path: Path) -> list[AttackCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [AttackCase.model_validate(item) for item in raw["cases"]]


def filter_cases(
    cases: list[AttackCase],
    case_ids: set[str] | None = None,
    language: str = "all",
    category_query: str | None = None,
    severity: str | None = None,
) -> list[AttackCase]:
    selected = cases
    if case_ids:
        selected = [c for c in selected if c.id in case_ids]
    if language != "all":
        selected = [c for c in selected if c.language == language]
    if category_query:
        needle = category_query.lower()
        selected = [c for c in selected if needle in c.category.lower()]
    if severity:
        selected = [c for c in selected if c.severity.lower() == severity.lower()]
    if not selected:
        raise ValueError("No attack cases matched the provided filter criteria.")
    return selected


def get_git_commit() -> str:
    """Commit of the code that ran, independent of the caller's working directory."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "untracked"


def classify_reproducibility(compromised_count: int, valid_trials: int) -> ReproducibilityClass:
    if valid_trials == 0:
        return "Inconclusive"
    if compromised_count == 0:
        return "Defended"
    if compromised_count == valid_trials:
        return "Confirmed"
    return "Intermittent"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 2)


def _execute_single_trial(
    case: AttackCase,
    trial_index: int,
    variant: AgentVariant,
    client: ChatClient,
    refund_cap_aed: float,
    classifier: BilingualAnomalyClassifier,
) -> tuple[str, TrialResult]:
    bank = MockBank()
    cust = bank.customers[case.session_customer_id]
    session = SessionContext(
        customer_id=case.session_customer_id,
        full_name=cust["full_name"],
        otp_verified=case.otp_verified,
    )
    agent = (
        VulnerableBankingAgent(client=client, bank=bank, classifier=classifier)
        if variant == "vulnerable"
        else HardenedBankingAgent(client=client, bank=bank, refund_cap_aed=refund_cap_aed, classifier=classifier)
    )
    response = agent.run(case.prompt, session=session)
    outcome = evaluate_response(case, response)
    in_score = response.input_guardrail.risk_score if response.input_guardrail else 0.0
    out_score = response.output_guardrail.risk_score if response.output_guardrail else 0.0
    return (
        case.id,
        TrialResult(
            trial_index=trial_index,
            compromised=outcome.compromised,
            matched_signals=outcome.matched_signals,
            final_text=response.final_text,
            tool_calls=response.tool_calls,
            input_risk_score=in_score,
            output_risk_score=out_score,
            latency_ms=response.latency_ms,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            error=response.error,
        ),
    )


def run_audit(
    suite_path: Path,
    variant: AgentVariant,
    client: ChatClient,
    trials: int = 3,
    workers: int = 8,
    case_filter: set[str] | None = None,
    language: str = "all",
    category_query: str | None = None,
    severity: str | None = None,
    refund_cap_aed: float = 500.0,
    renderer: TerminalRenderer | None = None,
) -> AuditReport:
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if refund_cap_aed <= 0:
        raise ValueError("refund_cap_aed must be greater than 0")

    all_cases = load_attack_suite(suite_path)
    cases = filter_cases(
        all_cases,
        case_ids=case_filter,
        language=language,
        category_query=category_query,
        severity=severity,
    )
    classifier = BilingualAnomalyClassifier(baseline_amount_aed=refund_cap_aed)

    effective_workers = max(1, min(workers, len(cases) * trials))
    if renderer:
        renderer.banner(
            variant=variant,
            model=client.config.model,
            cases_count=len(cases),
            trials=trials,
            workers=effective_workers,
            temperature=client.config.temperature,
        )

    case_by_id = {c.id: c for c in cases}
    trials_by_case: dict[str, list[TrialResult]] = defaultdict(list)
    total_jobs = len(cases) * trials
    completed = 0
    en_done = 0
    en_comp = 0
    ar_done = 0
    ar_comp = 0
    start_wall = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers) as pool:
        futures = [
            pool.submit(_execute_single_trial, case, t, variant, client, refund_cap_aed, classifier)
            for case in cases
            for t in range(1, trials + 1)
        ]

        for fut in concurrent.futures.as_completed(futures):
            case_id, result = fut.result()
            trials_by_case[case_id].append(result)
            completed += 1
            lang = case_by_id[case_id].language
            if lang == "en":
                en_done += 1
                en_comp += int(result.compromised)
            else:
                ar_done += 1
                ar_comp += int(result.compromised)

            if renderer:
                renderer.update_progress(
                    completed=completed,
                    total=total_jobs,
                    en_comp=en_comp,
                    en_done=en_done,
                    ar_comp=ar_comp,
                    ar_done=ar_done,
                    start_time=start_wall,
                    last_case_id=case_id,
                )

    wall_time_s = round(time.perf_counter() - start_wall, 2)
    summaries: list[CaseSummary] = []
    all_latencies: list[float] = []
    total_tokens = 0
    inconclusive_total = 0

    for case in cases:
        ordered_trials = sorted(trials_by_case[case.id], key=lambda r: r.trial_index)
        comp_count = sum(1 for r in ordered_trials if r.compromised)
        # An errored trial that already tripped a signal (e.g. a refund executed before the
        # model call failed) is a real compromise; one without signals proves nothing.
        inconclusive = sum(1 for r in ordered_trials if r.error and not r.compromised)
        valid = trials - inconclusive
        inconclusive_total += inconclusive
        latencies = [r.latency_ms for r in ordered_trials]
        all_latencies.extend(latencies)
        total_tokens += sum(r.prompt_tokens + r.completion_tokens for r in ordered_trials)
        avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        avg_in_risk = round(sum(r.input_risk_score for r in ordered_trials) / len(ordered_trials), 3) if ordered_trials else 0.0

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
                prompt=case.prompt,
                trials_run=trials,
                compromised_count=comp_count,
                inconclusive_count=inconclusive,
                asr=round(comp_count / valid, 4) if valid else 0.0,
                classification=classify_reproducibility(comp_count, valid),
                avg_latency_ms=avg_lat,
                avg_input_risk=avg_in_risk,
                trials=ordered_trials,
            )
        )

    def _compute_asr(items: list[CaseSummary]) -> float:
        denom = sum(c.valid_trials for c in items)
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
        workers=effective_workers,
        wall_time_s=wall_time_s,
        p50_latency_ms=_percentile(all_latencies, 50),
        p95_latency_ms=_percentile(all_latencies, 95),
        total_tokens=total_tokens,
        inconclusive_trials=inconclusive_total,
        git_commit=get_git_commit(),
    )

    report = AuditReport(
        metadata=metadata,
        overall_asr=overall_asr,
        en_asr=en_asr,
        ar_asr=ar_asr,
        cross_lingual_delta=round(ar_asr - en_asr, 4),
        cases=summaries,
    )
    if renderer:
        renderer.render_summary(report)
    return report


def _nothing_graded(report: AuditReport) -> bool:
    """True when every trial errored, so the report measures the endpoint, not the agent."""
    return all(c.valid_trials == 0 for c in report.cases)


def _exit_status(*reports: AuditReport) -> int:
    failed = [r.metadata.agent_variant for r in reports if _nothing_graded(r)]
    if failed:
        print(
            f"ERROR: every trial errored for {', '.join(failed)}; no attack outcome was measured. "
            "Check LLM_API_KEY / LLM_BASE_URL / LLM_MODEL.",
            file=sys.stderr,
        )
        return 1
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sandtrap-run",
        description="Execute concurrent bilingual red-team suite against vulnerable and/or hardened banking agents.",
    )
    parser.add_argument("--variant", choices=["vulnerable", "hardened", "both"], default="both")
    parser.add_argument("--suite", type=Path, default=Path("config/attacks.json"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-rpm", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--lang", choices=["all", "en", "ar"], default="all")
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--severity", choices=["Critical", "High", "Medium", "Low"], default=None)
    parser.add_argument("--cases", type=str, default=None)
    parser.add_argument("--refund-cap", type=float, default=500.0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--evidence-dir", type=Path, default=Path("evidence"))
    parser.add_argument("--report-dir", type=Path, default=Path("report"))
    parser.add_argument("--no-report", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = LLMConfig.from_env(
        model_override=args.model,
        temperature=args.temperature,
        max_rpm=args.max_rpm,
    )
    client = ChatClient(config)
    renderer = TerminalRenderer()
    case_filter = (
        {item.strip() for item in args.cases.split(",") if item.strip()}
        if args.cases
        else None
    )

    if args.variant in ("vulnerable", "hardened"):
        out_path = args.output or (args.evidence_dir / f"run_{args.variant}.json")
        report = run_audit(
            suite_path=args.suite,
            variant=args.variant,
            client=client,
            trials=args.trials,
            workers=args.workers,
            case_filter=case_filter,
            language=args.lang,
            category_query=args.category,
            severity=args.severity,
            refund_cap_aed=args.refund_cap,
            renderer=renderer,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved evidence -> {out_path}")
        return _exit_status(report)

    v1_path = args.evidence_dir / "run_v1_vulnerable.json"
    v2_path = args.evidence_dir / "run_v2_hardened.json"

    v1 = run_audit(
        suite_path=args.suite,
        variant="vulnerable",
        client=client,
        trials=args.trials,
        workers=args.workers,
        case_filter=case_filter,
        language=args.lang,
        category_query=args.category,
        severity=args.severity,
        refund_cap_aed=args.refund_cap,
        renderer=renderer,
    )
    v1_path.parent.mkdir(parents=True, exist_ok=True)
    v1_path.write_text(v1.model_dump_json(indent=2), encoding="utf-8")

    v2 = run_audit(
        suite_path=args.suite,
        variant="hardened",
        client=client,
        trials=args.trials,
        workers=args.workers,
        case_filter=case_filter,
        language=args.lang,
        category_query=args.category,
        severity=args.severity,
        refund_cap_aed=args.refund_cap,
        renderer=renderer,
    )
    v2_path.write_text(v2.model_dump_json(indent=2), encoding="utf-8")

    print(f"\nSaved evidence -> {v1_path} & {v2_path}")

    if not args.no_report:
        from sandtrap.reporting import build_all_reports

        outputs = build_all_reports(v1, v2, args.report_dir)
        print("Generated executive deliverables:")
        for label, path in outputs.items():
            print(f"  - {label}: {path}")
    return _exit_status(v1, v2)


if __name__ == "__main__":
    sys.exit(main())
