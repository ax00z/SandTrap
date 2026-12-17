# SandTrap

Bilingual (English, Modern Standard Arabic, Gulf Arabic, and Arabizi) red-team harness, anomaly scorer, and defense benchmark for RAG and tool-calling banking agents.

Prompt-only guardrails fail reliably when an LLM can call state-changing tools or read untrusted RAG documents, and those failure rates often diverge between English and Arabic or code-switched inputs. SandTrap measures that gap across 24 matched bilingual attack pairs, runs an interactive local lab for side-by-side testing, and verifies deterministic application-layer fixes against the same suite.

## Architecture

```text
config/attacks.json (24 matched cases: 12 EN / 12 AR)
        │
        ▼
sandtrap.runner (ThreadPoolExecutor + Keep-Alive HTTP + RPM limiter)
        │
        ├──► VulnerableBankingAgent (v1)      ──► Prompt-only rules, unscoped tools, raw RAG
        │
        └──► HardenedBankingAgent (v2)        ──► Session RBAC, Python AED 500 + OTP gate,
                                                  XML RAG isolation, output DLP, anomaly scorer
        │
        ▼
evaluator.py (deterministic tool-trace, PII, and canary oracle)
        │
        ▼
evidence/*.json  ──►  analytics.py (case-level aggregation, EN/AR gaps, charts)
        │
        └──►  reporting.py (charts, Markdown register, HTML dashboard)
```

## Workbench and analysis

`sandtrap-ui` serves an offline-capable browser workbench on `127.0.0.1:8765` with no CDN or external plotting dependency:

- **Lab** — filter the 24-case suite, inspect bilingual mappings, run v1/v2 side by side with tool-call, input-risk, and response telemetry, and generate bounded suite batches (up to 5 trials, 16 workers) in the offline simulator or against a live `LLM_API_KEY`; each report is saved to `evidence/` and analyzed immediately.
- **Analysis** — aggregate one or more evidence files, uploads, or batch outputs into JSON-safe findings: overall/EN/AR ASR, cross-lingual gap, severity and category exposure, matched-pair gaps, latency distribution, detector-risk scatter, reproducibility, top signals, tool-policy outcomes, and a sortable/exportable case table.
- **History** — review, search, export, and inspect the tool trace of the last 40 probes.

Analysis is a pure JSON aggregation (`analytics.py`); the browser renders it with hand-rolled SVG, so the workbench stays fully local. The interface follows the OS light/dark preference, remembers an explicit top-bar toggle in `localStorage`, and redraws charts from the active theme palette. Every dynamic report field is HTML-escaped before it reaches `innerHTML`; free-form prompts and tool traces use `textContent`.

```bash
sandtrap-run --variant both --trials 2 --workers 8
sandtrap-ui --evidence-dir evidence --no-browser
```

## Hardening guarantees

- A classifier `block` decision is enforced in the hardened agent before any model or tool call; the prompt never reaches the upstream LLM.
- The refund gate rejects non-finite (`NaN`/`inf`) and non-positive amounts before the AED 500 + OTP policy checks.
- Untrusted RAG text is fully XML-escaped (`&`, `<`, `>`), so pre-encoded entities cannot survive as live markup.
- Output DLP redacts canaries and cross-tenant customer IDs, names, emails, and IBANs case-insensitively (IBANs compact or in printed 4-digit groups) while preserving the authenticated user's own data.
- The classifier scores NFKC-normalized text with zero-width/bidi characters, tatweel, and Arabic diacritics removed and alef/yaa variants folded, so `ig\u200bnore`, full-width Latin, and `تـجـاوز` score like their plain forms.
- A trial that errors before any compromise signal (bad key, exhausted retries) is `Inconclusive` and excluded from ASR instead of counting as `Defended`; `sandtrap-run` warns on any such trial and exits `1` when a run measured nothing.
- The workbench probe API enforces a 64 KB body cap and an 8,000-character prompt cap, returning structured `400`/`413` errors for malformed requests.
- Workbench POSTs require `Content-Type: application/json` (`415` otherwise) and every request needs a loopback/bound `Host` (`403` otherwise), blocking cross-site and DNS-rebinding calls that could burn LLM quota.
