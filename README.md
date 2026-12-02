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
evidence/*.json  ──►  reporting.py (charts, Markdown register, HTML dashboard)
