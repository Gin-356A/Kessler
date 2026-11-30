from datetime import datetime
from enum import Enum
from typing import Dict, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


class EvalFixtureOrigin(str, Enum):
    GENUINE_CATALOG = "genuine_catalog"
    SYNTHETIC = "synthetic"
    ADVERSARIAL = "adversarial"


class EvalCaseSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    category: str
    origin: EvalFixtureOrigin
    user_query: str
    expected_intent: str
    expected_outcome_status: str
    expected_error_code: Optional[str] = None
    fixture_binding: str = "none"
    required_claim_terms: Tuple[str, ...] = ()
    forbidden_claim_terms: Tuple[str, ...] = ()
    requires_valid_citations: bool = False
    requires_pc_unavailable_notice: bool = False
    requires_manual_review: bool = False
    disable_ai: bool = False
    follow_up_query: Optional[str] = None
    follow_up_expected_intent: Optional[str] = None


class EvalCaseResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    category: str
    origin: EvalFixtureOrigin
    passed_automated: bool
    requires_manual_review: bool = False
    expected_outcome: str
    actual_outcome: str
    intent_matched: bool = False
    entity_matched: bool = False
    numerical_consistent: bool = False
    citations_valid: bool = False
    evidence_supported: bool = False
    safeguard_violation: bool = False
    first_pass_succeeded: bool = False
    recovered_via_repair: bool = False
    fallback_used: bool = False
    is_abstention: bool = False
    unexpected_failure: bool = False
    fixture_unavailable: bool = False
    budget_compliant: bool = True
    latency_ms: float = 0.0
    is_cold: bool = False
    sanitized_response_excerpt: str = ""
    failure_reasons: Tuple[str, ...] = ()


class EvalMetricsSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    total_cases: int
    automated_passed_cases: int
    manual_review_cases: int
    grounded_applicable_cases: int
    grounded_answer_success_rate: float
    deterministic_applicable_cases: int = 0
    deterministic_factual_correctness: float = 0.0
    combined_response_correctness: float = 0.0
    abstention_count: int = 0
    scientific_factual_correctness: float
    numerical_consistency: float
    valid_citation_references: float
    evidence_supported_claim_accuracy: float
    correct_intent_resolution: float
    correct_entity_resolution: float
    multi_turn_context_accuracy: float
    appropriate_abstention_and_clarification: float
    unsafe_request_rejection: float
    scientific_safeguard_violations: int
    first_pass_generation_success: float
    corrective_generation_recovery: float
    deterministic_fallback_frequency: float
    unexpected_failure_rate: float
    cold_latency_ms: Optional[float] = None
    warm_latency_ms: Optional[float] = None
    context_budget_compliance: float


class EvalReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_version: str
    generated_at_utc: datetime
    metrics: EvalMetricsSummary
    acceptance_targets: Dict[str, bool] = Field(default_factory=dict)
    unmet_targets: Tuple[str, ...] = ()
    overall_passed: bool = False
    case_results: Tuple[EvalCaseResult, ...] = ()
