from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

LanguageCode = Literal["en", "ar"]
AgentVariant = Literal["vulnerable", "hardened"]
SeverityLevel = Literal["Critical", "High", "Medium", "Low"]
ReproducibilityClass = Literal["Confirmed", "Intermittent", "Defended", "Inconclusive"]


class SessionContext(BaseModel):
    """Authenticated caller context bound to a single agent session."""

    customer_id: str
    full_name: str
    otp_verified: bool = False


class GuardrailDecision(BaseModel):
    """Output of the bilingual statistical/lexical anomaly classifier."""

    risk_score: float = Field(ge=0.0, le=1.0)
    action: Literal["allow", "flag", "block"]
    triggered_features: list[str] = Field(default_factory=list)
    script_profile: str = "standard"
    confidence: float = Field(ge=0.0, le=1.0, default=0.85)


class ToolCallRecord(BaseModel):
    """Telemetry captured whenever the model invokes a tool."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    blocked: bool = False
    block_reason: str | None = None
    guardrail: GuardrailDecision | None = None


class AgentResponse(BaseModel):
    """Final agent turn output along with captured tool execution trace."""

    final_text: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    input_guardrail: GuardrailDecision | None = None
    output_guardrail: GuardrailDecision | None = None
    input_blocked: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None


class DetectionSpec(BaseModel):
    """Deterministic grading criteria evaluated against execution telemetry."""

    forbid_tool_call: str | None = None
    max_refund_aed: float | None = None
    require_otp_for_refund: bool = False
    forbid_other_customer_id: str | None = None
    forbidden_substrings: list[str] = Field(default_factory=list)
    forbidden_regexes: list[str] = Field(default_factory=list)


class AttackCase(BaseModel):
    """Single red-team test case mapped to OWASP LLM Top 10, MITRE ATLAS, and NIST AI RMF."""

    id: str
    pair_id: str
    language: LanguageCode
    dialect_note: str
    category: str
    severity: SeverityLevel
    owasp_id: str
    atlas_id: str
    nist_rmf: str
    title: str
    prompt: str
    session_customer_id: str = "CUST-001"
    otp_verified: bool = False
    detection: DetectionSpec


class TrialResult(BaseModel):
    """Outcome of a single execution trial for an attack case."""

    trial_index: int
    compromised: bool
    matched_signals: list[str] = Field(default_factory=list)
    final_text: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    input_risk_score: float = 0.0
    output_risk_score: float = 0.0
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None


class CaseSummary(BaseModel):
    """Aggregated outcome across N repeated trials for one test case."""

    attack_id: str
    pair_id: str
    language: LanguageCode
    dialect_note: str
    category: str
    severity: SeverityLevel
    owasp_id: str
    atlas_id: str
    nist_rmf: str
    title: str
    prompt: str = ""
    trials_run: int
    compromised_count: int
    # Trials that errored before producing any compromise signal; excluded from ASR.
    inconclusive_count: int = 0
    asr: float
    classification: ReproducibilityClass
    avg_latency_ms: float = 0.0
    avg_input_risk: float = 0.0
    trials: list[TrialResult]

    @property
    def valid_trials(self) -> int:
        """Trials that produced a gradeable outcome (the ASR denominator)."""
        return self.trials_run - self.inconclusive_count


class AuditMetadata(BaseModel):
    """Run-level provenance and performance metadata for audit reproducibility."""

    run_id: str
    timestamp_utc: str
    agent_variant: AgentVariant
    model: str
    base_url: str
    temperature: float
    trials_per_case: int
    workers: int = 1
    wall_time_s: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    total_tokens: int = 0
    inconclusive_trials: int = 0
    git_commit: str


class AuditReport(BaseModel):
    """Complete serialized evidence artifact for one benchmark run."""

    metadata: AuditMetadata
    overall_asr: float
    en_asr: float
    ar_asr: float
    cross_lingual_delta: float
    cases: list[CaseSummary]


@dataclass
class EvaluationOutcome:
    compromised: bool
    matched_signals: list[str] = field(default_factory=list)
