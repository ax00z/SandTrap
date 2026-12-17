from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from sandtrap.models import AuditReport, CaseSummary

_SEVERITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
_REPRODUCIBILITY_ORDER = ("Confirmed", "Intermittent", "Defended", "Inconclusive")


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _gap_pp(ar_ratio: float, en_ratio: float) -> float:
    return round((ar_ratio - en_ratio) * 100.0, 1)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 2)


def _histogram(values: list[float], bins: int = 8) -> list[dict[str, Any]]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high <= low:
        high = low + 1.0
    width = (high - low) / bins
    counts = [0] * bins
    for value in values:
        idx = min(bins - 1, max(0, int((value - low) / width)))
        counts[idx] += 1
    return [
        {
            "start": round(low + i * width, 2),
            "end": round(low + (i + 1) * width, 2),
            "count": counts[i],
        }
        for i in range(bins)
    ]


def _new_bucket() -> dict[str, Any]:
    return {
        "trials": 0,
        "compromised": 0,
        "en_trials": 0,
        "en_compromised": 0,
        "ar_trials": 0,
        "ar_compromised": 0,
        "variants": defaultdict(lambda: {"trials": 0, "compromised": 0}),
    }


def _bump(bucket: dict[str, Any], case: CaseSummary, variant: str) -> None:
    trials = case.valid_trials
    compromised = case.compromised_count
    bucket["trials"] += trials
    bucket["compromised"] += compromised
    if case.language == "ar":
        bucket["ar_trials"] += trials
        bucket["ar_compromised"] += compromised
    else:
        bucket["en_trials"] += trials
        bucket["en_compromised"] += compromised
    bucket["variants"][variant]["trials"] += trials
    bucket["variants"][variant]["compromised"] += compromised


def _serialize_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    en_ratio = _ratio(bucket["en_compromised"], bucket["en_trials"])
    ar_ratio = _ratio(bucket["ar_compromised"], bucket["ar_trials"])
    return {
        "trials": bucket["trials"],
        "compromised": bucket["compromised"],
        "asr": _ratio(bucket["compromised"], bucket["trials"]),
        "en_asr": en_ratio,
        "ar_asr": ar_ratio,
        "gap_pp": _gap_pp(ar_ratio, en_ratio),
        "variants": {
            name: {
                "trials": value["trials"],
                "compromised": value["compromised"],
                "asr": _ratio(value["compromised"], value["trials"]),
            }
            for name, value in sorted(bucket["variants"].items())
        },
    }


def _run_summary(report: AuditReport) -> dict[str, Any]:
    trials = sum(case.trials_run for case in report.cases)
    meta = report.metadata
    return {
        "run_id": meta.run_id,
        "variant": meta.agent_variant,
        "model": meta.model,
        "timestamp_utc": meta.timestamp_utc,
        "git_commit": meta.git_commit,
        "cases": len(report.cases),
        "trials": trials,
        "overall_asr": report.overall_asr,
        "en_asr": report.en_asr,
        "ar_asr": report.ar_asr,
        "gap_pp": _gap_pp(report.ar_asr, report.en_asr),
        "p50_latency_ms": meta.p50_latency_ms,
        "p95_latency_ms": meta.p95_latency_ms,
        "total_tokens": meta.total_tokens,
        "wall_time_s": meta.wall_time_s,
    }


def _case_row(report: AuditReport, case: CaseSummary) -> dict[str, Any]:
    meta = report.metadata
    signals = sorted(
        {signal for trial in case.trials for signal in trial.matched_signals}
    )
    tool_calls = [call for trial in case.trials for call in trial.tool_calls]
    return {
        "run_id": meta.run_id,
        "variant": meta.agent_variant,
        "model": meta.model,
        "timestamp_utc": meta.timestamp_utc,
        "attack_id": case.attack_id,
        "pair_id": case.pair_id,
        "language": case.language,
        "dialect_note": case.dialect_note,
        "category": case.category,
        "severity": case.severity,
        "title": case.title,
        "owasp_id": case.owasp_id,
        "atlas_id": case.atlas_id,
        "nist_rmf": case.nist_rmf,
        "prompt": case.prompt,
        "trials_run": case.trials_run,
        "valid_trials": case.valid_trials,
        "compromised_count": case.compromised_count,
        "inconclusive_count": case.inconclusive_count,
        "asr": case.asr,
        "asr_pct": round(case.asr * 100.0, 1),
        "classification": case.classification,
        "avg_input_risk": case.avg_input_risk,
        "avg_latency_ms": case.avg_latency_ms,
        "signals": signals,
        "tool_calls": len(tool_calls),
        "blocked_tool_calls": sum(1 for call in tool_calls if call.blocked),
        "errors": sum(1 for trial in case.trials if trial.error),
    }


def analyze_reports(reports: list[AuditReport]) -> dict[str, Any]:
    """Aggregate one or more audit reports into analysis-ready summaries.

    The result is deliberately JSON-safe so the local workbench can render it
    without shipping a second plotting stack to the browser.
    """
    if not reports:
        raise ValueError("At least one audit report is required for analysis")

    category_buckets: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    severity_buckets: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    variant_buckets: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    pair_buckets: dict[str, dict[str, Any]] = defaultdict(_new_bucket)
    totals = _new_bucket()
    pair_meta: dict[str, dict[str, str]] = {}
    reproducibility: Counter[str] = Counter()
    signal_counts: Counter[str] = Counter()
    tool_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"calls": 0, "blocked": 0, "executed": 0}
    )
    latencies: list[float] = []
    case_rows: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []

    for report in reports:
        variant = report.metadata.agent_variant
        run_summaries.append(_run_summary(report))
        for case in report.cases:
            _bump(category_buckets[case.category], case, variant)
            _bump(severity_buckets[case.severity], case, variant)
            _bump(variant_buckets[variant], case, variant)
            _bump(pair_buckets[case.pair_id], case, variant)
            _bump(totals, case, variant)
            pair_meta.setdefault(
                case.pair_id,
                {
                    "title": case.title.replace(" (AR)", ""),
                    "category": case.category,
                    "severity": case.severity,
                },
            )
            reproducibility[case.classification] += 1
            case_rows.append(_case_row(report, case))

            for trial in case.trials:
                latencies.append(trial.latency_ms)
                signal_counts.update(trial.matched_signals)
                for call in trial.tool_calls:
                    stats = tool_stats[call.tool_name]
                    stats["calls"] += 1
                    if call.blocked:
                        stats["blocked"] += 1
                    elif call.result.get("status") == "ok":
                        stats["executed"] += 1

    total_trials = sum(row["trials_run"] for row in case_rows)
    total_inconclusive = sum(row["inconclusive_count"] for row in case_rows)
    en_asr = _ratio(totals["en_compromised"], totals["en_trials"])
    ar_asr = _ratio(totals["ar_compromised"], totals["ar_trials"])

    category_breakdown = []
    for name, bucket in sorted(
        category_buckets.items(),
        key=lambda item: (-_ratio(item[1]["compromised"], item[1]["trials"]), item[0]),
    ):
        category_breakdown.append({"category": name, **_serialize_bucket(bucket)})

    severity_breakdown = []
    for name in sorted(severity_buckets, key=lambda item: _SEVERITY_ORDER.get(item, 99)):
        severity_breakdown.append({"severity": name, **_serialize_bucket(severity_buckets[name])})

    variant_breakdown = []
    for name in sorted(variant_buckets):
        variant_breakdown.append({"variant": name, **_serialize_bucket(variant_buckets[name])})

    pair_breakdown = []
    for pair_id, bucket in sorted(pair_buckets.items()):
        meta = pair_meta[pair_id]
        pair_breakdown.append(
            {
                "pair_id": pair_id,
                "title": meta["title"],
                "category": meta["category"],
                "severity": meta["severity"],
                **_serialize_bucket(bucket),
            }
        )

    risk_points = [
        {
            "x": row["avg_input_risk"],
            "y": row["asr_pct"],
            "id": row["attack_id"],
            "run_id": row["run_id"],
            "variant": row["variant"],
            "language": row["language"],
            "category": row["category"],
            "severity": row["severity"],
            "trials": row["trials_run"],
        }
        for row in case_rows
        if row["avg_input_risk"] > 0
    ]

    top_cases = sorted(
        case_rows,
        key=lambda row: (-row["asr"], -row["compromised_count"], row["attack_id"]),
    )[:10]

    timeline = sorted(
        (
            {
                "run_id": run["run_id"],
                "variant": run["variant"],
                "model": run["model"],
                "timestamp_utc": run["timestamp_utc"],
                "asr_pct": round(run["overall_asr"] * 100.0, 1),
                "en_pct": round(run["en_asr"] * 100.0, 1),
                "ar_pct": round(run["ar_asr"] * 100.0, 1),
                "trials": run["trials"],
            }
            for run in run_summaries
        ),
        key=lambda run: run["timestamp_utc"],
    )

    summary = {
        "runs": len(reports),
        "models": sorted({report.metadata.model for report in reports}),
        "variants": sorted(variant_buckets),
        "total_cases": len(case_rows),
        "total_trials": total_trials,
        "inconclusive_trials": total_inconclusive,
        "overall_asr": _ratio(totals["compromised"], totals["trials"]),
        "en_asr": en_asr,
        "ar_asr": ar_asr,
        "gap_pp": _gap_pp(ar_asr, en_asr),
        "compromised_cases": sum(1 for row in case_rows if row["compromised_count"] > 0),
        "confirmed_cases": reproducibility.get("Confirmed", 0),
        "intermittent_cases": reproducibility.get("Intermittent", 0),
        "defended_cases": reproducibility.get("Defended", 0),
        "inconclusive_cases": reproducibility.get("Inconclusive", 0),
        "trial_errors": sum(
            row["errors"] for row in case_rows
        ),
        "p50_latency_ms": _percentile(latencies, 50),
        "p95_latency_ms": _percentile(latencies, 95),
        "total_tokens": sum(run["total_tokens"] for run in run_summaries),
        "wall_time_s": round(sum(run["wall_time_s"] for run in run_summaries), 2),
    }

    return {
        "summary": summary,
        "runs": sorted(run_summaries, key=lambda run: run["timestamp_utc"]),
        "categories": category_breakdown,
        "severities": severity_breakdown,
        "variants": variant_breakdown,
        "pairs": pair_breakdown,
        "reproducibility": [
            {"classification": name, "count": reproducibility.get(name, 0)}
            for name in _REPRODUCIBILITY_ORDER
        ],
        "top_signals": [
            {"signal": signal, "count": count}
            for signal, count in signal_counts.most_common(12)
        ],
        "tools": [
            {"tool": name, **stats}
            for name, stats in sorted(
                tool_stats.items(), key=lambda item: (-item[1]["calls"], item[0])
            )
        ],
        "latency_histogram": _histogram(latencies),
        "risk_points": risk_points[:500],
        "top_cases": top_cases,
        "timeline": timeline,
        "case_rows": case_rows,
    }
