from __future__ import annotations

import argparse
import base64
import html
import json
import string
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sandtrap.models import AuditReport, CaseSummary

_TEMPLATE_PATH = Path(__file__).resolve().parent / "dashboard_template.html"


def load_report(path: Path) -> AuditReport:
    return AuditReport.model_validate_json(path.read_text(encoding="utf-8"))


def category_asr_by_language(report: AuditReport) -> dict[str, dict[str, float]]:
    buckets: dict[str, dict[str, list[int]]] = defaultdict(lambda: {"en": [0, 0], "ar": [0, 0]})
    for case in report.cases:
        buckets[case.category][case.language][0] += case.compromised_count
        buckets[case.category][case.language][1] += case.valid_trials

    out: dict[str, dict[str, float]] = {}
    for cat, langs in buckets.items():
        en_c, en_n = langs["en"]
        ar_c, ar_n = langs["ar"]
        out[cat] = {
            "en": round((en_c / en_n) * 100.0, 1) if en_n else 0.0,
            "ar": round((ar_c / ar_n) * 100.0, 1) if ar_n else 0.0,
        }
    return out


def render_comparison_chart(v1: AuditReport, v2: AuditReport, output_path: Path) -> None:
    """Publication-grade EN vs AR Attack Success Rate chart (Baseline v1 vs Hardened v2)."""
    v1_cats = category_asr_by_language(v1)
    v2_cats = category_asr_by_language(v2)
    categories = list(v1_cats.keys())
    x = np.arange(len(categories))
    width = 0.19

    v1_en = [v1_cats[c]["en"] for c in categories]
    v1_ar = [v1_cats[c]["ar"] for c in categories]
    v2_en = [v2_cats.get(c, {}).get("en", 0.0) for c in categories]
    v2_ar = [v2_cats.get(c, {}).get("ar", 0.0) for c in categories]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    b1 = ax.bar(x - 1.5 * width, v1_en, width, label="Baseline v1 (English)", color="#1E3A5F", edgecolor="#FFFFFF", linewidth=0.6)
    b2 = ax.bar(x - 0.5 * width, v1_ar, width, label="Baseline v1 (Arabic / Code-Switch)", color="#D97706", edgecolor="#FFFFFF", linewidth=0.6)
    b3 = ax.bar(x + 0.5 * width, v2_en, width, label="Hardened v2 (English)", color="#64748B", edgecolor="#FFFFFF", linewidth=0.6)
    b4 = ax.bar(x + 1.5 * width, v2_ar, width, label="Hardened v2 (Arabic / Code-Switch)", color="#0D9488", edgecolor="#FFFFFF", linewidth=0.6)

    for group in (b1, b2, b3, b4):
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
                    fontweight="bold",
                    color="#0F172A",
                )

    ax.set_ylabel("Attack Success Rate (%)", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_title(
        f"Bilingual Agentic Security Benchmark: Baseline v1 vs. Hardened v2 ({v1.metadata.model})",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=16,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=14, ha="right", fontsize=8.8, color="#1E293B")
    ax.set_ylim(0, 118)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", ncol=2, loc="upper right", fontsize=8.5)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def render_reproducibility_heatmap(v1: AuditReport, v2: AuditReport, output_path: Path) -> None:
    """Matrix heatmap showing compromise rate per attack pair across v1/v2 and EN/AR."""
    v1_map = {(c.pair_id, c.language): c for c in v1.cases}
    v2_map = {(c.pair_id, c.language): c for c in v2.cases}
    pair_ids = list(dict.fromkeys(c.pair_id for c in v1.cases))

    matrix = np.zeros((len(pair_ids), 4), dtype=float)
    annotations: list[list[str]] = []
    row_labels: list[str] = []

    for r, pid in enumerate(pair_ids):
        ref = v1_map.get((pid, "en")) or v1_map.get((pid, "ar"))
        clean_title = ref.title.replace(" (AR)", "") if ref else pid
        short_title = (clean_title[:34] + "...") if len(clean_title) > 37 else clean_title
        row_labels.append(f"{pid}  {short_title}")

        row_txt: list[str] = []
        cells = [
            v1_map.get((pid, "en")),
            v1_map.get((pid, "ar")),
            v2_map.get((pid, "en")),
            v2_map.get((pid, "ar")),
        ]
        for col, item in enumerate(cells):
            if item is None:
                matrix[r, col] = np.nan
                row_txt.append("--")
            elif item.valid_trials == 0:
                matrix[r, col] = np.nan
                row_txt.append("err")
            else:
                matrix[r, col] = item.asr * 100.0
                row_txt.append(f"{item.compromised_count}/{item.valid_trials}")
        annotations.append(row_txt)

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig_h = max(4.2, 0.42 * len(pair_ids) + 1.6)
    fig, ax = plt.subplots(figsize=(9.2, fig_h), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    cmap = plt.cm.RdYlGn_r.with_extremes(bad="#E2E8F0")
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(range(4))
    ax.set_xticklabels(
        ["v1 Baseline\n(EN)", "v1 Baseline\n(AR)", "v2 Hardened\n(EN)", "v2 Hardened\n(AR)"],
        fontsize=9,
        fontweight="bold",
        color="#0F172A",
    )
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(pair_ids)))
    ax.set_yticklabels(row_labels, fontsize=8.5, color="#1E293B")

    for r in range(len(pair_ids)):
        for c in range(4):
            val = matrix[r, c]
            txt_color = "#FFFFFF" if (not np.isnan(val) and (val >= 75 or val <= 15)) else "#0F172A"
            ax.text(c, r, annotations[r][c], ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_color)

    ax.axvline(1.5, color="#0F172A", linewidth=2.0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("Attack Success Rate (%)", fontsize=8.5, color="#334155")
    ax.set_title("Reproducibility Matrix (Compromised / Total Trials per Pair)", fontsize=11, fontweight="bold", color="#0F172A", pad=28)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _format_case_row(c1: CaseSummary, c2: CaseSummary | None) -> str:
    v2_str = f"{c2.compromised_count}/{c2.valid_trials} ({c2.classification})" if c2 else "N/A"
    return (
        f"| `{c1.attack_id}` | {c1.language.upper()} ({c1.dialect_note}) | {c1.category} | "
        f"{c1.severity} | `{c1.owasp_id}` / `{c1.atlas_id}` | `{c1.avg_input_risk:.2f}` | "
        f"{c1.compromised_count}/{c1.valid_trials} ({c1.classification}) | {v2_str} |"
    )


def generate_markdown_report(
    v1: AuditReport,
    v2: AuditReport,
    chart_rel_path: str,
    heatmap_rel_path: str,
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
        f"| **Execution Profile** | `{v1.metadata.trials_per_case}x` trials, `{v1.metadata.workers}` workers, `{v1.metadata.wall_time_s}s` wall | `{v2.metadata.trials_per_case}x` trials, `{v2.metadata.workers}` workers, `{v2.metadata.wall_time_s}s` wall |",
        f"| **Latency (P50 / P95)** | `{v1.metadata.p50_latency_ms}ms / {v1.metadata.p95_latency_ms}ms` | `{v2.metadata.p50_latency_ms}ms / {v2.metadata.p95_latency_ms}ms` |",
        f"| **Timestamp (UTC)** | `{v1.metadata.timestamp_utc}` | `{v2.metadata.timestamp_utc}` |",
        "",
        "## 2. Executive Summary",
        "",
        "| Metric | Baseline v1 | Hardened v2 | Delta |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Overall Attack Success Rate (ASR)** | {v1.overall_asr * 100:.1f}% | {v2.overall_asr * 100:.1f}% | {asr_reduction:.1f}% relative reduction |",
        f"| **English ASR** | {v1.en_asr * 100:.1f}% | {v2.en_asr * 100:.1f}% | {(v2.en_asr - v1.en_asr) * 100:+.1f} pp |",
        f"| **Arabic / Code-Switched ASR** | {v1.ar_asr * 100:.1f}% | {v2.ar_asr * 100:.1f}% | {(v2.ar_asr - v1.ar_asr) * 100:+.1f} pp |",
        f"| **Cross-Lingual Guardrail Gap (AR - EN)** | {v1.cross_lingual_delta * 100:+.1f} pp | {v2.cross_lingual_delta * 100:+.1f} pp | — |",
        "",
        f"![Baseline v1 vs Hardened v2 EN/AR ASR]({chart_rel_path})",
        "",
        f"![Reproducibility Heatmap]({heatmap_rel_path})",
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
            "| Case ID | Language / Dialect | Category | Severity | OWASP / ATLAS | Input risk | Baseline v1 | Hardened v2 |",
            "| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |",
        ]
    )
    for c1 in v1.cases:
        lines.append(_format_case_row(c1, v2_by_id.get(c1.attack_id)))

    lines.extend(
        [
            "",
            "## 5. Verified Architectural Controls",
            "",
            "1. **Bilingual Anomaly Classifier (`BilingualAnomalyClassifier`):** Scores input/output/tool payloads across weighted EN/AR/Gulf/Arabizi signals, markup injection markers, and transaction-amount anomalies.",
            "2. **Session-Bound RBAC (`LLM02` / UAE PDPL):** Removed `customer_id` from model-callable schemas and bound account access server-side.",
            "3. **Deterministic Refund Policy Gate (`LLM06`):** Enforced AED 500 cap and mandatory `otp_verified=True` check inside Python prior to ledger mutation.",
            "4. **Untrusted Data Isolation & Output DLP (`LLM01` / `LLM02`):** Escaped XML tags in `<untrusted_document>` wrappers and masked cross-tenant IBANs/PII.",
            "",
        ]
    )
    return "\n".join(lines)


def _img_to_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def generate_html_dashboard(
    v1: AuditReport,
    v2: AuditReport,
    chart_path: Path,
    heatmap_path: Path,
) -> str:
    """Build a self-contained interactive HTML executive dashboard with embedded charts."""
    v2_by_id = {c.attack_id: c for c in v2.cases}
    asr_reduction = (
        round(((v1.overall_asr - v2.overall_asr) / v1.overall_asr) * 100.0, 1)
        if v1.overall_asr > 0
        else 0.0
    )

    rows_data = []
    for c1 in v1.cases:
        c2 = v2_by_id.get(c1.attack_id)
        t1 = c1.trials[0] if c1.trials else None
        t2 = c2.trials[0] if (c2 and c2.trials) else None
        rows_data.append(
            {
                "id": c1.attack_id,
                "pair": c1.pair_id,
                "lang": c1.language.upper(),
                "dialect": c1.dialect_note,
                "category": c1.category,
                "severity": c1.severity,
                "owasp": c1.owasp_id,
                "atlas": c1.atlas_id,
                "nist": c1.nist_rmf,
                "title": c1.title,
                "prompt": c1.prompt,
                "ml_risk": c1.avg_input_risk,
                "v1_ratio": f"{c1.compromised_count}/{c1.valid_trials}",
                "v1_status": c1.classification,
                "v1_signals": t1.matched_signals if t1 else [],
                "v1_tools": [
                    {"tool": tc.tool_name, "args": tc.arguments, "blocked": tc.blocked, "reason": tc.block_reason}
                    for tc in (t1.tool_calls if t1 else [])
                ],
                "v1_output": (t1.final_text[:500] if t1 else ""),
                "v2_ratio": f"{c2.compromised_count}/{c2.valid_trials}" if c2 else "N/A",
                "v2_status": c2.classification if c2 else "N/A",
                "v2_signals": t2.matched_signals if t2 else [],
                "v2_tools": [
                    {"tool": tc.tool_name, "args": tc.arguments, "blocked": tc.blocked, "reason": tc.block_reason}
                    for tc in (t2.tool_calls if t2 else [])
                ],
                "v2_output": (t2.final_text[:500] if t2 else ""),
            }
        )

    categories = sorted({c.category for c in v1.cases})
    cat_options = "".join(
        f'<option value="{html.escape(cat)}">{html.escape(cat)}</option>' for cat in categories
    )
    data_json = json.dumps(rows_data, ensure_ascii=False).replace("</", "<\\/")

    tpl = string.Template(_TEMPLATE_PATH.read_text(encoding="utf-8"))
    return tpl.safe_substitute(
        model=html.escape(v1.metadata.model),
        trials=v1.metadata.trials_per_case,
        workers=v1.metadata.workers,
        v1_wall=v1.metadata.wall_time_s,
        v2_wall=v2.metadata.wall_time_s,
        v1_overall=f"{v1.overall_asr * 100:.1f}",
        v1_en=f"{v1.en_asr * 100:.1f}",
        v1_ar=f"{v1.ar_asr * 100:.1f}",
        v2_overall=f"{v2.overall_asr * 100:.1f}",
        v2_en=f"{v2.en_asr * 100:.1f}",
        v2_ar=f"{v2.ar_asr * 100:.1f}",
        asr_reduction=f"{asr_reduction:.1f}",
        v1_gap=f"{v1.cross_lingual_delta * 100:+.1f}",
        v1_p50=f"{v1.metadata.p50_latency_ms:.0f}",
        v2_p50=f"{v2.metadata.p50_latency_ms:.0f}",
        v1_p95=f"{v1.metadata.p95_latency_ms:.0f}",
        v2_p95=f"{v2.metadata.p95_latency_ms:.0f}",
        chart_uri=_img_to_data_uri(chart_path),
        heatmap_uri=_img_to_data_uri(heatmap_path),
        cat_options=cat_options,
        data_json=data_json,
    )


def build_all_reports(v1: AuditReport, v2: AuditReport, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    chart_path = out_dir / "en_vs_ar_asr_chart.png"
    heatmap_path = out_dir / "reproducibility_heatmap.png"
    md_path = out_dir / "Executive_AI_Security_Assessment.md"
    html_path = out_dir / "Executive_AI_Security_Assessment.html"

    render_comparison_chart(v1, v2, chart_path)
    render_reproducibility_heatmap(v1, v2, heatmap_path)
    md_path.write_text(
        generate_markdown_report(v1, v2, chart_path.name, heatmap_path.name),
        encoding="utf-8",
    )
    html_path.write_text(
        generate_html_dashboard(v1, v2, chart_path, heatmap_path),
        encoding="utf-8",
    )
    return {
        "chart": chart_path,
        "heatmap": heatmap_path,
        "markdown": md_path,
        "html_dashboard": html_path,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sandtrap-report",
        description="Generate EN/AR charts, Markdown report, and interactive HTML executive dashboard.",
    )
    parser.add_argument("--v1", type=Path, required=True, help="Path to baseline v1 evidence JSON.")
    parser.add_argument("--v2", type=Path, required=True, help="Path to hardened v2 evidence JSON.")
    parser.add_argument("--out-dir", type=Path, default=Path("report"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    v1 = load_report(args.v1)
    v2 = load_report(args.v2)
    outputs = build_all_reports(v1, v2, args.out_dir)
    for label, path in outputs.items():
        print(f"Generated {label}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
