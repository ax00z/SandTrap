# sandtrap-ai-audit

Interactive bilingual (**English / Arabic, Gulf Arabic & Arabizi code-switched**) red-team workbench, ML/statistical anomaly detector, and deterministic defense benchmark for enterprise RAG and tool-calling agents.

## What's Inside (v0.3)

* **Interactive Web Workbench (`sandtrap-ui`):** Live browser UI (`http://127.0.0.1:8765`) with 24 preset bilingual scenarios, custom EN/AR/Gulf/Arabizi payload editor, OTP/session toggle, side-by-side **Vulnerable v1 vs. Hardened v2** runner, live ML anomaly meter, and session probe history. Works offline or with any OpenAI-compatible API key.
* **Bilingual Anomaly Classifier (`ai_classifier.py`):** Scores prompts, tool arguments, and outputs (`0.00–1.00` risk + `allow`/`flag`/`block`) across weighted EN/AR/Gulf/Arabizi terms, script/Arabizi detection, markup injection patterns, and refund-amount anomalies.
* **Defense-in-Depth Hardened Agent (`agents/hardened.py`):** Session-bound RBAC, server-enforced OTP + AED 500 refund cap, XML-escaped `<untrusted_document>` isolation, and output DLP redaction.
* **Test Suite with Expected-Failure Probes (`tests/test_sandtrap.py`):** Verifies controls, concurrency speedup, rate pacing, HTTP workbench endpoints, and explicit `@unittest.expectedFailure` tests documenting baseline flaws and lexical blind spots.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python3 -m unittest discover -s tests -v
sandtrap-ui
```
