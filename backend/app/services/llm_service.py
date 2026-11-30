import asyncio
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence, Tuple

import httpx
from pydantic import ValidationError

from app.models.llm import (
    AIErrorCode,
    AIErrorInfo,
    AIServiceDiagnostics,
    AISettings,
    CapabilityState,
    GenerationStatus,
    InferenceTimings,
    LLMGenerationRequest,
    LLMProviderKind,
    ProviderCapabilities,
    ProviderGenerationResult,
    StructuredAIResponse,
    StructuredMode,
    StructuredModelPayload,
    ThinkingMode,
    TokenUsage,
)
from app.services import llm_config_service, llm_prompt_service, llm_provider_service

_state_lock = threading.RLock()
_shutdown_flag = threading.Event()
_initialized = False
_init_error: Optional[str] = None
_cached_settings: Optional[AISettings] = None
_cached_client: Optional[httpx.AsyncClient] = None
_client_loop: Optional[asyncio.AbstractEventLoop] = None
_verified_caps: Optional[ProviderCapabilities] = None

_queue_lock = threading.Lock()
_active_requests = 0
_queued_requests = 0


def _build_http_client(settings: AISettings) -> httpx.AsyncClient:
    max_conns = max(4, settings.max_concurrent_requests + settings.max_queued_requests + 2)
    return httpx.AsyncClient(
        limits=httpx.Limits(max_connections=max_conns, max_keepalive_connections=settings.max_concurrent_requests),
        follow_redirects=False,
        trust_env=settings.trust_env_proxy,
        verify=True,
    )


def initialize_llm_service(
    settings_override: Optional[AISettings] = None,
    allow_invalid_startup: bool = False,
) -> Optional[AISettings]:
    global _initialized, _init_error, _cached_settings
    with _state_lock:
        _shutdown_flag.clear()
        try:
            settings = settings_override if settings_override is not None else llm_config_service.build_and_validate_ai_settings()
        except llm_config_service.AIConfigurationError as exc:
            _cached_settings = None
            _init_error = str(exc)
            _initialized = False
            if allow_invalid_startup:
                return None
            raise
        _cached_settings = settings
        _init_error = None
        _initialized = True
        return settings


async def shutdown_llm_service() -> None:
    global _initialized, _cached_client, _client_loop, _verified_caps
    _shutdown_flag.set()
    with _state_lock:
        client = _cached_client
        loop = _client_loop
        _cached_client = None
        _client_loop = None
        _initialized = False
        _verified_caps = None
    if client is not None and not client.is_closed:
        try:
            cur_loop = asyncio.get_running_loop()
            if loop is None or loop is cur_loop:
                await client.aclose()
        except RuntimeError:
            pass


def reset_llm_service_state() -> None:
    global _initialized, _init_error, _cached_settings, _cached_client, _client_loop, _verified_caps
    global _active_requests, _queued_requests
    _shutdown_flag.clear()
    with _state_lock:
        _initialized = False
        _init_error = None
        _cached_settings = None
        _cached_client = None
        _client_loop = None
        _verified_caps = None
    with _queue_lock:
        _active_requests = 0
        _queued_requests = 0


def _get_or_create_client(settings: AISettings) -> Tuple[httpx.AsyncClient, bool]:
    global _cached_client, _client_loop
    cur_loop = asyncio.get_running_loop()
    with _state_lock:
        if _shutdown_flag.is_set():
            raise llm_provider_service.LLMProviderError(
                AIErrorCode.SERVICE_SHUTTING_DOWN,
                "AI service is shutting down.",
            )
        if _cached_client is not None and not _cached_client.is_closed and _client_loop is cur_loop:
            return _cached_client, False
        _cached_client = _build_http_client(settings)
        _client_loop = cur_loop
        return _cached_client, False


async def _acquire_permit(settings: AISettings, deadline_mono: float) -> float:
    global _active_requests, _queued_requests
    t0 = time.monotonic()
    q_deadline = min(deadline_mono, t0 + settings.queue_timeout_seconds)

    with _queue_lock:
        if _shutdown_flag.is_set():
            raise llm_provider_service.LLMProviderError(
                AIErrorCode.SERVICE_SHUTTING_DOWN,
                "AI service is shutting down.",
            )
        if _active_requests < settings.max_concurrent_requests:
            _active_requests += 1
            return 0.0
        if _queued_requests >= settings.max_queued_requests:
            raise llm_provider_service.LLMProviderError(
                AIErrorCode.INFERENCE_SATURATION,
                "AI inference queue is saturated; try again shortly.",
            )
        _queued_requests += 1

    try:
        while True:
            await asyncio.sleep(0.01)
            with _queue_lock:
                if _shutdown_flag.is_set():
                    _queued_requests -= 1
                    raise llm_provider_service.LLMProviderError(
                        AIErrorCode.SERVICE_SHUTTING_DOWN,
                        "AI service is shutting down.",
                    )
                if _active_requests < settings.max_concurrent_requests:
                    _queued_requests -= 1
                    _active_requests += 1
                    return (time.monotonic() - t0) * 1000.0
                now = time.monotonic()
                if now >= deadline_mono:
                    _queued_requests -= 1
                    raise llm_provider_service.LLMProviderError(
                        AIErrorCode.TIMEOUT,
                        "Request deadline exceeded while waiting for AI inference slot.",
                    )
                if now >= q_deadline:
                    _queued_requests -= 1
                    raise llm_provider_service.LLMProviderError(
                        AIErrorCode.INFERENCE_SATURATION,
                        "Timed out waiting in AI inference queue.",
                    )
    except asyncio.CancelledError:
        with _queue_lock:
            if _queued_requests > 0:
                _queued_requests -= 1
        raise


def _release_permit() -> None:
    global _active_requests
    with _queue_lock:
        if _active_requests > 0:
            _active_requests -= 1


def _remaining_seconds(deadline_mono: float) -> float:
    return deadline_mono - time.monotonic()


def _error_response(
    request_id: str,
    provider: LLMProviderKind,
    model_id: str,
    status: GenerationStatus,
    code: AIErrorCode,
    message: str,
    t_total0: float,
    queue_wait_ms: float = 0.0,
    provider_latency_ms: float = 0.0,
    validation_ms: float = 0.0,
    repair_ms: float = 0.0,
    retryable: bool = False,
    provider_status_code: Optional[int] = None,
    structured_mode: StructuredMode = StructuredMode.NONE,
    usage: Optional[TokenUsage] = None,
    limitations: Tuple[str, ...] = (),
    warnings: Tuple[str, ...] = (),
) -> StructuredAIResponse:
    total_ms = max(0.0, (time.monotonic() - t_total0) * 1000.0)
    return StructuredAIResponse(
        schema_version="1.0.0",
        prompt_version=llm_prompt_service.PROMPT_VERSION,
        request_id=request_id,
        provider=provider,
        model_id=model_id,
        status=status,
        structured_mode_used=structured_mode,
        generated_at_utc=datetime.now(timezone.utc),
        content=None,
        usage=usage,
        timings=InferenceTimings(
            queue_wait_ms=queue_wait_ms,
            provider_latency_ms=provider_latency_ms,
            validation_ms=validation_ms,
            repair_ms=repair_ms,
            total_ms=total_ms,
        ),
        warnings=warnings,
        limitations=limitations,
        error=AIErrorInfo(
            code=code,
            message=message,
            retryable=retryable,
            provider_status_code=provider_status_code,
        ),
    )


async def _call_adapter_with_retry(
    adapter: llm_provider_service.BaseLLMProviderAdapter,
    client: httpx.AsyncClient,
    settings: AISettings,
    messages: Sequence[Dict[str, str]],
    json_schema: Dict[str, Any],
    structured_mode: StructuredMode,
    deadline_mono: float,
    think_override: Optional[bool] = None,
    omit_think: bool = False,
) -> ProviderGenerationResult:
    attempt = 0
    while True:
        rem = _remaining_seconds(deadline_mono)
        if rem <= 0.05:
            raise llm_provider_service.LLMProviderError(
                AIErrorCode.TIMEOUT,
                "Total request deadline exceeded before provider call.",
            )
        try:
            return await adapter.generate(
                client=client,
                settings=settings,
                messages=messages,
                json_schema=json_schema,
                structured_mode=structured_mode,
                remaining_s=rem,
                think_override=think_override,
                omit_think=omit_think,
            )
        except llm_provider_service.LLMProviderError as exc:
            if not exc.retryable or attempt >= settings.max_retries:
                raise
            delay = exc.retry_after_seconds if exc.retry_after_seconds is not None else (
                settings.retry_backoff_seconds * (2**attempt)
            )
            rem_after = _remaining_seconds(deadline_mono)
            if rem_after - delay <= 0.1:
                raise
            attempt += 1
            if delay > 0.0:
                await asyncio.sleep(delay)


def _validate_provider_output(
    gen_res: ProviderGenerationResult,
) -> Tuple[Optional[StructuredModelPayload], Optional[AIErrorCode], Optional[str], bool, Tuple[str, ...]]:
    diag_warns: list[str] = []
    if gen_res.reasoning_present:
        diag_warns.append("REASONING_TRACE_PRESENT_REDACTED")
    if gen_res.refusal_reason:
        return None, AIErrorCode.INVALID_RESPONSE, f"Provider refused request: {gen_res.refusal_reason}", True, tuple(diag_warns)
    if gen_res.finish_reason == "content_filter":
        return None, AIErrorCode.INVALID_RESPONSE, "Provider filtered response content.", True, tuple(diag_warns)
    if gen_res.finish_reason in ("length", "incomplete"):
        if gen_res.reasoning_present and not gen_res.raw_text.strip():
            diag_warns.append("REASONING_EXHAUSTED_OUTPUT_BUDGET")
            return (
                None,
                AIErrorCode.INVALID_RESPONSE,
                f"Provider exhausted output budget during reasoning (finish_reason={gen_res.finish_reason}, final content empty).",
                False,
                tuple(diag_warns),
            )
        diag_warns.append("OUTPUT_TRUNCATED")
        return None, AIErrorCode.INVALID_RESPONSE, f"Provider output was truncated (finish_reason={gen_res.finish_reason}).", False, tuple(diag_warns)

    raw = gen_res.raw_text.strip()
    if not raw:
        if gen_res.reasoning_present:
            diag_warns.append("REASONING_ONLY_EMPTY_CONTENT")
            return None, AIErrorCode.INVALID_RESPONSE, "Provider returned reasoning without final answer content.", False, tuple(diag_warns)
        diag_warns.append("EMPTY_FINAL_CONTENT")
        return None, AIErrorCode.INVALID_RESPONSE, "Provider returned empty response.", False, tuple(diag_warns)

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, AIErrorCode.INVALID_RESPONSE, f"Model output is not valid JSON: {exc}", False, tuple(diag_warns)

    if not isinstance(parsed, dict):
        return None, AIErrorCode.INVALID_RESPONSE, f"Model JSON root must be an object, got {type(parsed).__name__}.", False, tuple(diag_warns)

    try:
        payload = StructuredModelPayload.model_validate(parsed)
    except ValidationError as exc:
        return None, AIErrorCode.INVALID_RESPONSE, f"Model output failed schema validation: {exc}", False, tuple(diag_warns)

    return payload, None, None, False, tuple(diag_warns)


async def generate_structured(
    request: LLMGenerationRequest,
    settings_override: Optional[AISettings] = None,
    adapter_override: Optional[llm_provider_service.BaseLLMProviderAdapter] = None,
    client_override: Optional[httpx.AsyncClient] = None,
) -> StructuredAIResponse:
    global _verified_caps
    t_total0 = time.monotonic()
    request_id = uuid.uuid4().hex[:16]

    if _shutdown_flag.is_set():
        return _error_response(
            request_id=request_id,
            provider=LLMProviderKind.OLLAMA,
            model_id="",
            status=GenerationStatus.FAILED,
            code=AIErrorCode.SERVICE_SHUTTING_DOWN,
            message="AI service is shutting down.",
            t_total0=t_total0,
        )

    try:
        settings = settings_override if settings_override is not None else llm_config_service.build_and_validate_ai_settings()
    except llm_config_service.AIConfigurationError as exc:
        return _error_response(
            request_id=request_id,
            provider=LLMProviderKind.OLLAMA,
            model_id="",
            status=GenerationStatus.FAILED,
            code=AIErrorCode.INVALID_CONFIGURATION,
            message=str(exc),
            t_total0=t_total0,
        )

    if not settings.enabled:
        return _error_response(
            request_id=request_id,
            provider=settings.provider,
            model_id=settings.model_id,
            status=GenerationStatus.FAILED,
            code=AIErrorCode.AI_DISABLED,
            message="AI functionality is disabled (AI_ENABLED=0).",
            t_total0=t_total0,
        )

    if len(request.user_query) > settings.max_input_chars:
        return _error_response(
            request_id=request_id,
            provider=settings.provider,
            model_id=settings.model_id,
            status=GenerationStatus.FAILED,
            code=AIErrorCode.CONTEXT_OVERFLOW,
            message=f"User query length ({len(request.user_query)}) exceeds AI_MAX_INPUT_CHARS ({settings.max_input_chars}).",
            t_total0=t_total0,
        )

    is_unsup, unsup_reason = llm_prompt_service.is_unsupported_event_specific_request(request)
    if is_unsup:
        return _error_response(
            request_id=request_id,
            provider=settings.provider,
            model_id=settings.model_id,
            status=GenerationStatus.UNSUPPORTED_REQUEST,
            code=AIErrorCode.UNSUPPORTED_EVENT_REQUEST,
            message=unsup_reason or "Event-specific request cannot be answered without trusted backend evidence.",
            t_total0=t_total0,
            limitations=(unsup_reason or "Trusted physics and scientific evidence are required.",),
        )

    schema_dict = llm_prompt_service.get_structured_payload_json_schema()
    allow_compat = (
        request.allow_compatibility_mode
        if request.allow_compatibility_mode is not None
        else settings.allow_compatibility_mode
    )

    matching_caps = (
        _verified_caps
        if (
            _verified_caps is not None
            and _verified_caps.provider == settings.provider
            and _verified_caps.model_id == settings.model_id
        )
        else None
    )
    discovered_ctx = matching_caps.discovered_context_length if matching_caps is not None else None

    think_override: Optional[bool] = None
    omit_think = False
    pre_warnings: list[str] = []
    if settings.provider == LLMProviderKind.OLLAMA:
        if matching_caps is not None and matching_caps.advertised_thinking == CapabilityState.UNSUPPORTED:
            if settings.thinking_mode == ThinkingMode.ON:
                return _error_response(
                    request_id=request_id,
                    provider=settings.provider,
                    model_id=settings.model_id,
                    status=GenerationStatus.FAILED,
                    code=AIErrorCode.UNSUPPORTED_CAPABILITIES,
                    message="Model does not advertise thinking capability; cannot enable AI_THINKING_MODE=on.",
                    t_total0=t_total0,
                )
            if settings.thinking_mode == ThinkingMode.OFF:
                think_override = None
                omit_think = True
                pre_warnings.append("NON_THINKING_MODEL_THINK_OMITTED")
        elif settings.thinking_mode == ThinkingMode.OFF:
            think_override = False
        elif settings.thinking_mode == ThinkingMode.ON:
            think_override = True

    active_mode = StructuredMode.NATIVE_JSON_SCHEMA
    messages = llm_prompt_service.build_structured_messages(
        request,
        include_schema_in_prompt=False,
        schema_dict=schema_dict,
    )
    try:
        budget = llm_prompt_service.estimate_and_check_context_budget(
            messages,
            settings,
            schema_dict=schema_dict,
            discovered_context_length=discovered_ctx,
        )
    except llm_prompt_service.ContextBudgetExceededError as exc:
        return _error_response(
            request_id=request_id,
            provider=settings.provider,
            model_id=settings.model_id,
            status=GenerationStatus.FAILED,
            code=AIErrorCode.CONTEXT_OVERFLOW,
            message=str(exc),
            t_total0=t_total0,
        )

    deadline_mono = t_total0 + settings.total_deadline_seconds
    queue_wait_ms = 0.0
    provider_latency_ms = 0.0
    validation_ms = 0.0
    repair_ms = 0.0
    permit_held = False

    try:
        queue_wait_ms = await _acquire_permit(settings, deadline_mono)
        permit_held = True

        adapter = adapter_override if adapter_override is not None else llm_provider_service.get_provider_adapter(settings.provider)
        if client_override is not None:
            client = client_override
        else:
            client, _ = _get_or_create_client(settings)

        t_prov0 = time.monotonic()
        try:
            gen_res = await _call_adapter_with_retry(
                adapter,
                client,
                settings,
                messages,
                schema_dict,
                active_mode,
                deadline_mono,
                think_override=think_override,
                omit_think=omit_think,
            )
        except llm_provider_service.LLMProviderError as exc:
            if (
                exc.code == AIErrorCode.UNSUPPORTED_CAPABILITIES
                and allow_compat
                and "thinking" not in str(exc).lower()
            ):
                active_mode = StructuredMode.COMPATIBILITY_JSON
                messages = llm_prompt_service.build_structured_messages(
                    request,
                    include_schema_in_prompt=True,
                    schema_dict=schema_dict,
                )
                try:
                    budget = llm_prompt_service.estimate_and_check_context_budget(
                        messages,
                        settings,
                        schema_dict=schema_dict,
                        discovered_context_length=discovered_ctx,
                    )
                except llm_prompt_service.ContextBudgetExceededError as b_exc:
                    return _error_response(
                        request_id=request_id,
                        provider=settings.provider,
                        model_id=settings.model_id,
                        status=GenerationStatus.FAILED,
                        code=AIErrorCode.CONTEXT_OVERFLOW,
                        message=str(b_exc),
                        t_total0=t_total0,
                        queue_wait_ms=queue_wait_ms,
                    )
                gen_res = await _call_adapter_with_retry(
                    adapter,
                    client,
                    settings,
                    messages,
                    schema_dict,
                    active_mode,
                    deadline_mono,
                    think_override=think_override,
                )
            else:
                raise
        provider_latency_ms = (time.monotonic() - t_prov0) * 1000.0

        t_val0 = time.monotonic()
        payload, err_code, err_msg, is_refusal, val_warns = _validate_provider_output(gen_res)
        validation_ms += (time.monotonic() - t_val0) * 1000.0

        warnings: list[str] = list(pre_warnings)
        warnings.extend(val_warns)
        if active_mode == StructuredMode.COMPATIBILITY_JSON:
            warnings.append("COMPATIBILITY_JSON_MODE_USED")

        if is_refusal:
            usage = TokenUsage(
                prompt_tokens=gen_res.provider_prompt_tokens,
                completion_tokens=gen_res.provider_completion_tokens,
                total_tokens=gen_res.provider_total_tokens,
                reasoning_tokens=gen_res.provider_reasoning_tokens,
                estimated_prompt_tokens=budget.estimated_prompt_tokens,
                counting_method=budget.counting_method,
                is_approximate=budget.is_approximate,
            )
            return _error_response(
                request_id=request_id,
                provider=settings.provider,
                model_id=settings.model_id,
                status=GenerationStatus.REFUSED,
                code=err_code or AIErrorCode.INVALID_RESPONSE,
                message=err_msg or "Provider refused request.",
                t_total0=t_total0,
                queue_wait_ms=queue_wait_ms,
                provider_latency_ms=provider_latency_ms,
                validation_ms=validation_ms,
                structured_mode=active_mode,
                usage=usage,
                provider_status_code=gen_res.http_status,
                warnings=tuple(dict.fromkeys(warnings)),
            )

        if (
            payload is None
            and settings.max_repair_attempts >= 1
            and gen_res.raw_text.strip()
            and gen_res.finish_reason not in ("length", "incomplete")
            and _remaining_seconds(deadline_mono) > 0.5
        ):
            t_rep0 = time.monotonic()
            repair_msgs = llm_prompt_service.build_repair_messages(
                messages,
                gen_res.raw_text,
                err_msg or "Validation error",
                schema_dict,
            )
            try:
                llm_prompt_service.estimate_and_check_context_budget(
                    repair_msgs,
                    settings,
                    schema_dict=schema_dict,
                    discovered_context_length=discovered_ctx,
                )
            except llm_prompt_service.ContextBudgetExceededError as b_exc:
                repair_ms = (time.monotonic() - t_rep0) * 1000.0
                return _error_response(
                    request_id=request_id,
                    provider=settings.provider,
                    model_id=settings.model_id,
                    status=GenerationStatus.FAILED,
                    code=AIErrorCode.CONTEXT_OVERFLOW,
                    message=str(b_exc),
                    t_total0=t_total0,
                    queue_wait_ms=queue_wait_ms,
                    provider_latency_ms=provider_latency_ms,
                    validation_ms=validation_ms,
                    repair_ms=repair_ms,
                    structured_mode=active_mode,
                    warnings=tuple(dict.fromkeys(warnings)),
                )
            rep_res = await _call_adapter_with_retry(
                adapter,
                client,
                settings,
                repair_msgs,
                schema_dict,
                active_mode,
                deadline_mono,
                think_override=think_override,
            )
            t_val1 = time.monotonic()
            payload, err_code, err_msg, is_refusal, rep_warns = _validate_provider_output(rep_res)
            validation_ms += (time.monotonic() - t_val1) * 1000.0
            repair_ms = (time.monotonic() - t_rep0) * 1000.0
            gen_res = rep_res
            warnings.append("BOUNDED_SCHEMA_REPAIR_ATTEMPTED")
            warnings.extend(rep_warns)
            if is_refusal:
                return _error_response(
                    request_id=request_id,
                    provider=settings.provider,
                    model_id=settings.model_id,
                    status=GenerationStatus.REFUSED,
                    code=err_code or AIErrorCode.INVALID_RESPONSE,
                    message=err_msg or "Provider refused repair request.",
                    t_total0=t_total0,
                    queue_wait_ms=queue_wait_ms,
                    provider_latency_ms=provider_latency_ms,
                    validation_ms=validation_ms,
                    repair_ms=repair_ms,
                    structured_mode=active_mode,
                    warnings=tuple(dict.fromkeys(warnings)),
                )

        usage = TokenUsage(
            prompt_tokens=gen_res.provider_prompt_tokens,
            completion_tokens=gen_res.provider_completion_tokens,
            total_tokens=gen_res.provider_total_tokens,
            reasoning_tokens=gen_res.provider_reasoning_tokens,
            estimated_prompt_tokens=budget.estimated_prompt_tokens,
            counting_method=budget.counting_method,
            is_approximate=budget.is_approximate,
        )

        if payload is None:
            return _error_response(
                request_id=request_id,
                provider=settings.provider,
                model_id=settings.model_id,
                status=GenerationStatus.FAILED,
                code=err_code or AIErrorCode.INVALID_RESPONSE,
                message=err_msg or "Structured validation failed.",
                t_total0=t_total0,
                queue_wait_ms=queue_wait_ms,
                provider_latency_ms=provider_latency_ms,
                validation_ms=validation_ms,
                repair_ms=repair_ms,
                structured_mode=active_mode,
                usage=usage,
                provider_status_code=gen_res.http_status,
                warnings=tuple(dict.fromkeys(warnings)),
            )

        now_utc = datetime.now(timezone.utc)
        with _state_lock:
            _verified_caps = ProviderCapabilities(
                provider=settings.provider,
                model_id=settings.model_id,
                advertised_json_schema=_verified_caps.advertised_json_schema if _verified_caps else CapabilityState.UNKNOWN,
                discovered_context_length=discovered_ctx,
                verified_json_schema=(
                    CapabilityState.VERIFIED
                    if active_mode == StructuredMode.NATIVE_JSON_SCHEMA
                    else CapabilityState.UNSUPPORTED
                ),
                verified_inference=CapabilityState.VERIFIED,
                advertised_thinking=_verified_caps.advertised_thinking if _verified_caps else CapabilityState.UNKNOWN,
                verified_thinking=(
                    CapabilityState.VERIFIED
                    if think_override is not None
                    else (_verified_caps.verified_thinking if _verified_caps else CapabilityState.UNKNOWN)
                ),
                thinking_supported_values=_verified_caps.thinking_supported_values if _verified_caps else (),
                last_verified_at_utc=now_utc,
            )

        base_lims = [
            "Foundation mode only: no live telemetry, deterministic physics execution, or RAG evidence attached."
        ]
        if budget.is_approximate:
            base_lims.append("Prompt token budget used conservative character approximation.")

        return StructuredAIResponse(
            schema_version="1.0.0",
            prompt_version=llm_prompt_service.PROMPT_VERSION,
            request_id=request_id,
            provider=settings.provider,
            model_id=settings.model_id,
            status=GenerationStatus.SUCCEEDED,
            structured_mode_used=active_mode,
            generated_at_utc=now_utc,
            content=payload,
            usage=usage,
            timings=InferenceTimings(
                queue_wait_ms=queue_wait_ms,
                provider_latency_ms=provider_latency_ms,
                validation_ms=validation_ms,
                repair_ms=repair_ms,
                total_ms=max(0.0, (time.monotonic() - t_total0) * 1000.0),
            ),
            warnings=tuple(warnings),
            limitations=tuple(base_lims),
            error=None,
        )
    except asyncio.CancelledError:
        return _error_response(
            request_id=request_id,
            provider=settings.provider,
            model_id=settings.model_id,
            status=GenerationStatus.FAILED,
            code=AIErrorCode.CANCELLED,
            message="LLM request was cancelled.",
            t_total0=t_total0,
            queue_wait_ms=queue_wait_ms,
            provider_latency_ms=provider_latency_ms,
            validation_ms=validation_ms,
            repair_ms=repair_ms,
            structured_mode=active_mode,
        )
    except llm_provider_service.LLMProviderError as exc:
        return _error_response(
            request_id=request_id,
            provider=settings.provider,
            model_id=settings.model_id,
            status=GenerationStatus.FAILED,
            code=exc.code,
            message=str(exc),
            t_total0=t_total0,
            queue_wait_ms=queue_wait_ms,
            provider_latency_ms=provider_latency_ms,
            validation_ms=validation_ms,
            repair_ms=repair_ms,
            retryable=exc.retryable,
            provider_status_code=exc.status_code,
            structured_mode=active_mode,
        )
    finally:
        if permit_held:
            _release_permit()


async def get_llm_diagnostics(
    probe_provider: bool = False,
    settings_override: Optional[AISettings] = None,
    adapter_override: Optional[llm_provider_service.BaseLLMProviderAdapter] = None,
    client_override: Optional[httpx.AsyncClient] = None,
) -> AIServiceDiagnostics:
    try:
        settings = settings_override if settings_override is not None else llm_config_service.build_and_validate_ai_settings()
    except llm_config_service.AIConfigurationError as exc:
        with _queue_lock:
            act, qd = _active_requests, _queued_requests
        return AIServiceDiagnostics(
            enabled=False,
            config_valid=False,
            config_error=str(exc),
            initialized=_initialized,
            shutting_down=_shutdown_flag.is_set(),
            active_requests=act,
            queued_requests=qd,
        )

    with _queue_lock:
        act, qd = _active_requests, _queued_requests
    with _state_lock:
        v_caps = _verified_caps
        is_init = _initialized

    if not settings.enabled:
        return AIServiceDiagnostics(
            enabled=False,
            config_valid=True,
            provider=settings.provider,
            model_id=settings.model_id,
            base_url=settings.base_url,
            api_key_configured=settings.api_key_configured,
            initialized=is_init,
            shutting_down=_shutdown_flag.is_set(),
            active_requests=act,
            queued_requests=qd,
            max_concurrent=settings.max_concurrent_requests,
            max_queued=settings.max_queued_requests,
        )

    reach_state = CapabilityState.UNKNOWN
    model_state = CapabilityState.UNKNOWN
    caps = v_caps
    warns: list[str] = []

    if probe_provider and not _shutdown_flag.is_set():
        adapter = adapter_override if adapter_override is not None else llm_provider_service.get_provider_adapter(settings.provider)
        close_temp = False
        if client_override is not None:
            client = client_override
        else:
            client = _build_http_client(settings)
            close_temp = True
        try:
            reach_state, model_state, probed_caps = await adapter.probe_capabilities(
                client, settings, remaining_s=settings.connect_timeout_seconds + settings.read_timeout_seconds
            )
            if v_caps is not None and v_caps.provider == settings.provider and v_caps.model_id == settings.model_id:
                caps = probed_caps.model_copy(
                    update={
                        "verified_json_schema": v_caps.verified_json_schema,
                        "verified_inference": v_caps.verified_inference,
                        "verified_thinking": v_caps.verified_thinking,
                        "last_verified_at_utc": v_caps.last_verified_at_utc,
                    }
                )
            else:
                caps = probed_caps
        except llm_provider_service.LLMProviderError as exc:
            reach_state = CapabilityState.UNSUPPORTED if exc.code == AIErrorCode.CONNECTION_ERROR else CapabilityState.UNKNOWN
            warns.append(f"PROBE_ERROR:{exc.code.value}:{exc}")
        finally:
            if close_temp:
                await client.aclose()

    return AIServiceDiagnostics(
        enabled=settings.enabled,
        config_valid=True,
        provider=settings.provider,
        model_id=settings.model_id,
        base_url=settings.base_url,
        api_key_configured=settings.api_key_configured,
        initialized=is_init,
        shutting_down=_shutdown_flag.is_set(),
        provider_reachable=reach_state,
        model_available=model_state,
        capabilities=caps,
        active_requests=act,
        queued_requests=qd,
        max_concurrent=settings.max_concurrent_requests,
        max_queued=settings.max_queued_requests,
        warnings=tuple(warns),
    )
