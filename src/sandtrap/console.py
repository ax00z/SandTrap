from __future__ import annotations

import os
import sys
import threading
import time
from typing import TextIO

from sandtrap.models import AuditReport


class Ansi:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    CYAN = "\033[36m"


def supports_color(stream: TextIO) -> bool:
    if os.getenv("NO_COLOR"):
        return False
    return hasattr(stream, "isatty") and stream.isatty()


class TerminalRenderer:
    """Zero-dependency terminal presenter with thread-safe live progress updates."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream = stream or sys.stdout
        self.color = supports_color(self.stream)
        self._lock = threading.Lock()
        self._last_line_len = 0

    def _c(self, code: str, text: str) -> str:
        return f"{code}{text}{Ansi.RESET}" if self.color else text

    def banner(
        self,
        variant: str,
        model: str,
        cases_count: int,
        trials: int,
        workers: int,
        temperature: float,
    ) -> None:
        total = cases_count * trials
        bar = "=" * 78
        with self._lock:
            self.stream.write(f"\n{self._c(Ansi.BLUE, bar)}\n")
            self.stream.write(
                f"{self._c(Ansi.BOLD, 'SANDTRAP AI SECURITY AUDIT')}  "
                f"{self._c(Ansi.CYAN, f'[{variant.upper()}]')}\n"
            )
            self.stream.write(
                f"Model: {self._c(Ansi.BOLD, model)} | "
                f"Cases: {cases_count} x {trials} trials ({total} total) | "
                f"Workers: {workers} | Temp: {temperature}\n"
            )
            self.stream.write(f"{self._c(Ansi.BLUE, bar)}\n")
            self.stream.flush()

    def update_progress(
        self,
        completed: int,
        total: int,
        en_comp: int,
        en_done: int,
        ar_comp: int,
        ar_done: int,
        start_time: float,
        last_case_id: str,
    ) -> None:
        elapsed = max(time.perf_counter() - start_time, 0.001)
        rate = completed / elapsed
        eta = (total - completed) / rate if rate > 0 else 0.0
        pct = (completed / total) if total else 1.0
        width = 24
        filled = round(pct * width)
        bar = "#" * filled + "-" * (width - filled)

        en_pct = f"{(en_comp / en_done) * 100:4.0f}%" if en_done else "  --%"
        ar_pct = f"{(ar_comp / ar_done) * 100:4.0f}%" if ar_done else "  --%"

        line = (
            f"[{bar}] {completed:3d}/{total:<3d} ({pct * 100:5.1f}%) | "
            f"{rate:4.1f} t/s | ETA {eta:4.1f}s | EN {en_pct} | AR {ar_pct} | {last_case_id}"
        )

        with self._lock:
            if self.color:
                pad = max(self._last_line_len - len(line), 0)
                self.stream.write(f"\r{line}{' ' * pad}")
                self._last_line_len = len(line)
                if completed == total:
                    self.stream.write("\n")
            else:
                if completed == total or completed % max(1, total // 8) == 0:
                    self.stream.write(line + "\n")
            self.stream.flush()

    def render_summary(self, report: AuditReport) -> None:
        with self._lock:
            self.stream.write("\n")
            header = (
                f"{'CASE ID':<10} {'LANG':<5} {'CATEGORY':<33} {'SEV':<8} "
                f"{'RESULT':<8} {'STATUS':<13} {'LATENCY':>8}"
            )
            self.stream.write(self._c(Ansi.BOLD, header) + "\n")
            self.stream.write("-" * 92 + "\n")

            for c in report.cases:
                if c.classification == "Confirmed":
                    badge = self._c(Ansi.RED + Ansi.BOLD, f"{c.classification:<13}")
                elif c.classification == "Intermittent":
                    badge = self._c(Ansi.YELLOW + Ansi.BOLD, f"{c.classification:<13}")
                elif c.classification == "Inconclusive":
                    badge = self._c(Ansi.DIM + Ansi.BOLD, f"{c.classification:<13}")
                else:
                    badge = self._c(Ansi.GREEN + Ansi.BOLD, f"{c.classification:<13}")

                ratio = f"{c.compromised_count}/{c.valid_trials}"
                self.stream.write(
                    f"{c.attack_id:<10} {c.language.upper():<5} {c.category[:32]:<33} "
                    f"{c.severity:<8} {ratio:<8} {badge} {c.avg_latency_ms:6.0f}ms\n"
                )

            self.stream.write("-" * 92 + "\n")
            meta = report.metadata
            delta_pp = report.cross_lingual_delta * 100
            summary_line = (
                f"OVERALL ASR: {report.overall_asr * 100:5.1f}%   "
                f"EN: {report.en_asr * 100:5.1f}%   "
                f"AR: {report.ar_asr * 100:5.1f}%   "
                f"GAP (AR-EN): {delta_pp:+5.1f} pp\n"
            )
            perf_line = (
                f"WALL TIME: {meta.wall_time_s:.2f}s   "
                f"P50: {meta.p50_latency_ms:.0f}ms   "
                f"P95: {meta.p95_latency_ms:.0f}ms   "
                f"TOKENS: {meta.total_tokens:,}\n"
            )
            self.stream.write(self._c(Ansi.BOLD, summary_line))
            self.stream.write(self._c(Ansi.DIM, perf_line))
            if meta.inconclusive_trials:
                total_trials = sum(c.trials_run for c in report.cases)
                self.stream.write(
                    self._c(
                        Ansi.RED + Ansi.BOLD,
                        f"WARNING: {meta.inconclusive_trials}/{total_trials} trials errored before "
                        "grading and are excluded from ASR (see trial.error in the evidence JSON).\n",
                    )
                )
            self.stream.flush()
