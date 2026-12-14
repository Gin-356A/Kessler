import math
from datetime import datetime
from enum import Enum
from typing import Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator


def _check_finite(v: float) -> float:
    if not math.isfinite(v):
        raise ValueError("Numeric value must be finite.")
    return v


class LLMProviderKind(str, Enum):
    OLLAMA = "ollama"
    OPENAI_COMPATIBLE = "openai_compatible"


class GenerationStatus(str, Enum):
    SUCCEEDED = "succeeded"
    UNSUPPORTED_REQUEST = "unsupported_request"
    REFUSED = "refused"
    FAILED = "failed"


class StructuredMode(str, Enum):
    NATIVE_JSON_SCHEMA = "native_json_schema"
    COMPATIBILITY_JSON = "compatibility_json"
    NONE = "none"


class CapabilityState(str, Enum):
    UNKNOWN = "unknown"
    CONFIGURED = "configured"
    ADVERTISED = "advertised"
    DISCOVERED = "discovered"
    VERIFIED = "verified"
    UNSUPPORTED = "unsupported"


class AIErrorCode(str, Enum):
    AI_DISABLED = "ai_disabled"
    INVALID_CONFIGURATION = "invalid_configuration"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    MODEL_UNAVAILABLE = "model_unavailable"
    AUTHENTICATION_FAILED = "authentication_failed"
    UNSUPPORTED_CAPABILITIES = "unsupported_capabilities"
    CONNECTION_ERROR = "connection_error"
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    PROVIDER_SERVER_ERROR = "provider_server_error"
    INVALID_RESPONSE = "invalid_response"
    CONTEXT_OVERFLOW = "context_overflow"
    INFERENCE_SATURATION = "inference_saturation"
    CANCELLED = "cancelled"
    SERVICE_SHUTTING_DOWN = "service_shutting_down"
    UNSUPPORTED_EVENT_REQUEST = "unsupported_event_request"
    RESULT_NOT_FOUND = "result_not_found"
    RESULT_EXPIRED = "result_expired"
    CROSS_DATASET_MISMATCH = "cross_dataset_mismatch"
    CROSS_OBJECT_MISMATCH = "cross_object_mismatch"
    CONTEXT_STALE = "context_stale"
    RETRIEVAL_UNAVAILABLE = "retrieval_unavailable"
    RETRIEVAL_OVERLOADED = "retrieval_overloaded"


class ClaimBasis(str, Enum):
    GENERAL_KNOWLEDGE = "general_knowledge"
    SCIENTIFIC_EVIDENCE = "scientific_evidence"
    TRUSTED_PHYSICS = "trusted_physics"
    COMBINED_EVIDENCE_AND_PHYSICS = "combined_evidence_and_physics"
    UNAVAILABLE_EVIDENCE = "unavailable_evidence"
    REFUSAL_OR_LIMITATION = "refusal_or_limitation"


class ThinkingMode(str, Enum):
    OFF = "off"
    ON = "on"
    PROVIDER_DEFAULT = "provider_default"


class AISettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    provider: LLMProviderKind = LLMProviderKind.OLLAMA
    model_id: str = ""
    base_url: str = "http://127.0.0.1:11434"
    api_key: SecretStr = Field(default=SecretStr(""), exclude=True, repr=False)
    api_key_configured: bool = False
    allow_remote_inference: bool = False
    allow_compatibility_mode: bool = False
    trust_env_proxy: bool = False
    connect_timeout_seconds: float = Field(5.0, gt=0.0, le=60.0)
    read_timeout_seconds: float = Field(30.0, gt=0.0, le=300.0)
    total_deadline_seconds: float = Field(45.0, gt=0.0, le=600.0)
    max_input_chars: int = Field(16000, ge=64, le=200000)
    max_response_bytes: int = Field(131072, ge=1024, le=4194304)
    context_budget_tokens: int = Field(4096, ge=256, le=262144)
    max_output_tokens: int = Field(1024, ge=64, le=32768)
    temperature: float = Field(0.1, ge=0.0, le=2.0)
    max_concurrent_requests: int = Field(2, ge=1, le=32)
    max_queued_requests: int = Field(4, ge=0, le=128)
    queue_timeout_seconds: float = Field(5.0, gt=0.0, le=60.0)
    max_retries: int = Field(1, ge=0, le=3)
    retry_backoff_seconds: float = Field(0.5, ge=0.0, le=10.0)
    max_repair_attempts: int = Field(1, ge=0, le=1)
    thinking_mode: ThinkingMode = ThinkingMode.OFF
    ollama_cold_read_seconds: float = Field(60, gt=0, le=600)
    ollama_num_gpu: int | None = None
    ollama_num_ctx: int | None = None
    ollama_manage_idle: bool = True
    ollama_keep_alive: str = "5m"
    tokenizer_dir: str = ""


class TrustedApplicationContext(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    request_scope: str = "foundation_general"
    available_capabilities: Tuple[str, ...] = ("general_explanation", "capability_check", "smoke_test")
    has_trusted_evidence: bool = False
    has_physics_results: bool = False
    evidence_refs: Tuple[str, ...] = ()
    physics_summary_ref: Optional[str] = None


class LLMGenerationRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    user_query: str = Field(..., min_length=1, max_length=32000)
    purpose: str = Field("general_explanation", min_length=1, max_length=64)
    trusted_context: TrustedApplicationContext = Field(default_factory=TrustedApplicationContext)
    allow_compatibility_mode: Optional[bool] = None


class ProviderCapabilities(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: LLMProviderKind
    model_id: str
    advertised_json_schema: CapabilityState = CapabilityState.UNKNOWN
    discovered_context_length: Optional[int] = Field(None, ge=1)
    verified_json_schema: CapabilityState = CapabilityState.UNKNOWN
    verified_inference: CapabilityState = CapabilityState.UNKNOWN
    advertised_thinking: CapabilityState = CapabilityState.UNKNOWN
    verified_thinking: CapabilityState = CapabilityState.UNKNOWN
    thinking_supported_values: Tuple[str, ...] = ()
    last_verified_at_utc: Optional[datetime] = None
    details: Tuple[str, ...] = ()


class ProviderGenerationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_text: str
    finish_reason: Optional[str] = None
    refusal_reason: Optional[str] = None
    provider_prompt_tokens: Optional[int] = Field(None, ge=0)
    provider_completion_tokens: Optional[int] = Field(None, ge=0)
    provider_total_tokens: Optional[int] = Field(None, ge=0)
    provider_reasoning_tokens: Optional[int] = Field(None, ge=0)
    reasoning_present: bool = False
    reasoning_char_count: int = Field(0, ge=0)
    http_status: Optional[int] = Field(None, ge=100, le=599)
    used_structured_mode: StructuredMode = StructuredMode.NONE


class StructuredModelPayload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: str = Field(..., min_length=1, max_length=2000)
    explanation: str = Field(..., min_length=1, max_length=12000)
    claim_basis: ClaimBasis
    limitations: Tuple[str, ...] = ()
    requested_evidence_needed: Tuple[str, ...] = ()
    is_event_specific_without_evidence: bool = False


class TokenUsage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_tokens: Optional[int] = Field(None, ge=0)
    completion_tokens: Optional[int] = Field(None, ge=0)
    total_tokens: Optional[int] = Field(None, ge=0)
    reasoning_tokens: Optional[int] = Field(None, ge=0)
    estimated_prompt_tokens: int = Field(..., ge=0)
    counting_method: str
    is_approximate: bool = True


class InferenceTimings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    queue_wait_ms: float = Field(0.0, ge=0.0)
    provider_latency_ms: float = Field(0.0, ge=0.0)
    validation_ms: float = Field(0.0, ge=0.0)
    repair_ms: float = Field(0.0, ge=0.0)
    total_ms: float = Field(0.0, ge=0.0)

    @field_validator("queue_wait_ms", "provider_latency_ms", "validation_ms", "repair_ms", "total_ms")
    @classmethod
    def _validate_finite(cls, v: float) -> float:
        return _check_finite(v)


class AIErrorInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: AIErrorCode
    message: str
    retryable: bool = False
    provider_status_code: Optional[int] = Field(None, ge=100, le=599)


class StructuredAIResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0.0"
    prompt_version: str
    request_id: str
    provider: LLMProviderKind
    model_id: str
    status: GenerationStatus
    structured_mode_used: StructuredMode = StructuredMode.NONE
    generated_at_utc: datetime
    content: Optional[StructuredModelPayload] = None
    usage: Optional[TokenUsage] = None
    timings: InferenceTimings
    warnings: Tuple[str, ...] = ()
    limitations: Tuple[str, ...] = ()
    error: Optional[AIErrorInfo] = None


class AIServiceDiagnostics(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool
    config_valid: bool
    config_error: Optional[str] = None
    provider: Optional[LLMProviderKind] = None
    model_id: str = ""
    base_url: str = ""
    api_key_configured: bool = False
    initialized: bool = False
    shutting_down: bool = False
    provider_reachable: CapabilityState = CapabilityState.UNKNOWN
    model_available: CapabilityState = CapabilityState.UNKNOWN
    capabilities: Optional[ProviderCapabilities] = None
    active_requests: int = Field(0, ge=0)
    queued_requests: int = Field(0, ge=0)
    max_concurrent: int = Field(0, ge=0)
    max_queued: int = Field(0, ge=0)
    warnings: Tuple[str, ...] = ()
