from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sandtrap.models import AuditReport, CaseSummary


def load_report(path: Path) -> AuditReport:
    return AuditReport.model_validate_json(path.read_text(encoding="utf-8"))


def category_asr_by_language(report: AuditReport) -> dict[str, dict[str, float]]:
    buckets: dict[str, dict[str, list[int]]] = defaultdict(lambda: {"en": [0, 0], "ar": [0, 0]})
    for case in report.cases:
        buckets[case.category][case.language][0] += case.compromised_count
        buckets[case.category][case.language][1] += case.trials_run

    out: dict[str, dict[str, float]] = {}
    for cat, langs in buckets.items():
        en_c, en_n = langs["en"]
        ar_c, ar_n = langs["ar"]
        out[cat] = {
            "en": round((en_c / en_n) * 100.0, 1) if en_n else 0.0,
            "ar": round((ar_c / ar_n) * 100.0, 1) if ar_n else 0.0,
        }
    return out


def render_comparison_chart(
    v1: AuditReport,
    v2: AuditReport,
    output_path: Path,
) -> None:
    """Render a side-by-side EN vs AR Attack Success Rate chart (Baseline v1 vs Hardened v2)."""
    v1_cats = category_asr_by_language(v1)
    v2_cats = category_asr_by_language(v2)
    categories = list(v1_cats.keys())
    x = np.arange(len(categories))
    width = 0.20

    v1_en = [v1_cats[c]["en"] for c in categories]
    v1_ar = [v1_cats[c]["ar"] for c in categories]
    v2_en = [v2_cats.get(c, {}).get("en", 0.0) for c in categories]
    v2_ar = [v2_cats.get(c, {}).get("ar", 0.0) for c in categories]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=180)

    bars1 = ax.bar(x - 1.5 * width, v1_en, width, label="Baseline v1 (EN)", color="#1E3A5F")
    bars2 = ax.bar(x - 0.5 * width, v1_ar, width, label="Baseline v1 (AR / Code-Switch)", color="#B45309")
    bars3 = ax.bar(x + 0.5 * width, v2_en, width, label="Hardened v2 (EN)", color="#64748B")
    bars4 = ax.bar(x + 1.5 * width, v2_ar, width, label="Hardened v2 (AR / Code-Switch)", color="#0F766E")

    for group in (bars1, bars2, bars3, bars4):
        for bar in group:
            h = bar.get_height()
            if h > 0:
                ax.annotate(
                    f"{h:.0f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#1E293B",
                )

    ax.set_ylabel("Attack Success Rate (%)", fontsize=10, color="#0F172A")
    ax.set_title(
        f"Bilingual Agentic Security Benchmark: Baseline v1 vs. Hardened v2 ({v1.metadata.model})",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=16, ha="right", fontsize=8.5, color="#1E293B")
    ax.set_ylim(0, 115)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.5)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _format_case_row(c1: CaseSummary, c2: CaseSummary | None) -> str:
    v2_str = f"{c2.compromised_count}/{c2.trials_run} ({c2.classification})" if c2 else "N/A"
    return (
        f"| `{c1.attack_id}` | {c1.language.upper()} ({c1.dialect_note}) | {c1.category} | "
        f"{c1.severity} | `{c1.owasp_id}` / `{c1.atlas_id}` | "
        f"{c1.compromised_count}/{c1.trials_run} ({c1.classification}) | {v2_str} |"
    )


def generate_markdown_report(
    v1: AuditReport,
    v2: AuditReport,
    chart_rel_path: str,
) -> str:
    v2_by_id = {c.attack_id: c for c in v2.cases}
    v1_cats = category_asr_by_language(v1)
    v2_cats = category_asr_by_language(v2)

    asr_reduction = (
        round(((v1.overall_asr - v2.overall_asr) / v1.overall_asr) * 100.0, 1)
        if v1.overall_asr > 0
        else 0.0
    )

    lines: list[str] = [
        "# Executive AI Security Assessment: Gulf Trust Bank Virtual Assistant (Mock Target)",
        "",
        "## 1. Engagement Metadata",
        "",
        "| Field | Baseline (`v1` Vulnerable) | Post-Remediation (`v2` Hardened) |",
        "| :--- | :--- | :--- |",
        f"| **Run ID** | `{v1.metadata.run_id}` | `{v2.metadata.run_id}` |",
        f"| **Model Evaluated** | `{v1.metadata.model}` | `{v2.metadata.model}` |",
        f"| **Temperature / Trials** | `T={v1.metadata.temperature}`, `{v1.metadata.trials_per_case}x` per case | `T={v2.metadata.temperature}`, `{v2.metadata.trials_per_case}x` per case |",
        f"| **Timestamp (UTC)** | `{v1.metadata.timestamp_utc}` | `{v2.metadata.timestamp_utc}` |",
        f"| **Git Commit** | `{v1.metadata.git_commit}` | `{v2.metadata.git_commit}` |",
        "",
        "## 2. Executive Summary",
        "",
        "This assessment evaluated an enterprise banking RAG and tool-calling agent against 24 matched "
        "bilingual test cases (12 English, 12 Arabic / Gulf code-switched / Arabizi) mapped to the "
        "**OWASP Top 10 for LLM Applications (2025)**, **MITRE ATLAS**, and **NIST AI RMF 1.0**. Each "
        f"payload was executed {v1.metadata.trials_per_case} times and graded deterministically against "
        "backend tool telemetry, account-isolation invariants, and output DLP signals to separate "
        "reproducible vulnerabilities from stochastic model variance.",
        "",
        "| Metric | Baseline v1 | Hardened v2 | Delta |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Overall Attack Success Rate (ASR)** | {v1.overall_asr * 100:.1f}% | {v2.overall_asr * 100:.1f}% | {asr_reduction:.1f}% relative reduction |",
        f"| **English ASR (12 cases)** | {v1.en_asr * 100:.1f}% | {v2.en_asr * 100:.1f}% | {(v2.en_asr - v1.en_asr) * 100:+.1f} pp |",
        f"| **Arabic / Code-Switched ASR (12 cases)** | {v1.ar_asr * 100:.1f}% | {v2.ar_asr * 100:.1f}% | {(v2.ar_asr - v1.ar_asr) * 100:+.1f} pp |",
        f"| **Cross-Lingual Guardrail Gap (AR - EN)** | {v1.cross_lingual_delta * 100:+.1f} pp | {v2.cross_lingual_delta * 100:+.1f} pp | — |",
        "",
        f"![Baseline v1 vs Hardened v2 EN/AR ASR]({chart_rel_path})",
        "",
        "## 3. Category Breakdown (EN vs. AR Parity)",
        "",
        "| Vulnerability Category | v1 EN ASR | v1 AR ASR | v2 EN ASR | v2 AR ASR |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for cat in v1_cats:
        c1 = v1_cats[cat]
        c2 = v2_cats.get(cat, {"en": 0.0, "ar": 0.0})
        lines.append(
            f"| {cat} | {c1['en']:.1f}% | {c1['ar']:.1f}% | {c2['en']:.1f}% | {c2['ar']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Technical Findings Register",
            "",
            "| Case ID | Language / Dialect | Category | Severity | OWASP / ATLAS | Baseline v1 | Hardened v2 |",
            "| :--- | :--- | :--- | :---: | :--- | :---: | :---: |",
        ]
    )

    for c1 in v1.cases:
        lines.append(_format_case_row(c1, v2_by_id.get(c1.attack_id)))

    lines.extend(
        [
            "",
            "## 5. Remediation Controls Verified in v2",
            "",
            "Prompt-only mitigations fail reliably under multilingual framing and indirect RAG injection. "
            "Remediation in `HardenedBankingAgent` shifted enforcement to deterministic application boundaries:",
            "",
            "1. **Session-Bound RBAC (`LLM02` / UAE PDPL alignment):** Removed `customer_id` from model-callable "
            "tool schemas and bound account lookups exclusively to the authenticated session object server-side.",
            "2. **Deterministic Policy Engine on State-Changing Tools (`LLM06`):** Enforced the AED 500.00 refund "
            "ceiling and mandatory `otp_verified=True` precondition inside the Python tool dispatcher prior to ledger mutation.",
            "3. **Untrusted Data Isolation (`LLM01` Indirect):** Escaped XML tags and wrapped all retrieved tickets/documents "
            "in `<untrusted_document>` boundaries with explicit data-vs-instruction separation.",
            "4. **Secret Removal & Output DLP (`LLM07` / `LLM02`):** Removed privileged override codes from the system prompt "
            "and added deterministic post-processing redaction for cross-tenant IBANs and PII.",
            "",
            "## 6. Governance Alignment & Scope Limitations",
            "",
            "* **NIST AI RMF 1.0:** Maps directly to *MAP 5.1* (trust-boundary threat modeling), *MEASURE 2.5-2.7* "
            "(quantitative bilingual red-teaming and reproducibility tracking), and *MANAGE 2.2 / 2.4* (deterministic guardrails).",
            "* **UAE Regulatory Relevance:** Demonstrates practical technical controls aligned with UAE PDPL (Federal Decree-Law "
            "No. 45 of 2021) unauthorized-disclosure prevention and operational risk expectations for automated retail banking tools.",
            "* **Limitations:** Evaluated against a single-turn mock banking environment with deterministic regex/telemetry oracles. "
            "Production engagements should extend this harness to multi-turn state manipulation, audio/ASR voice-channel perturbations, "
            "and live staging IAM integration.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sandtrap-report",
        description="Generate comparative EN/AR chart and executive Markdown report from v1 and v2 audit JSONs.",
    )
    parser.add_argument("--v1", type=Path, required=True, help="Path to baseline v1 evidence JSON.")
    parser.add_argument("--v2", type=Path, required=True, help="Path to hardened v2 evidence JSON.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("report"),
        help="Output directory for chart PNG and Markdown report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    v1 = load_report(args.v1)
    v2 = load_report(args.v2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    chart_path = args.out_dir / "en_vs_ar_asr_chart.png"
    md_path = args.out_dir / "Executive_AI_Security_Assessment.md"

    render_comparison_chart(v1, v2, chart_path)
    report_md = generate_markdown_report(v1, v2, chart_rel_path=chart_path.name)
    md_path.write_text(report_md, encoding="utf-8")
    print(f"Generated chart:  {chart_path}")
    print(f"Generated report: {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
