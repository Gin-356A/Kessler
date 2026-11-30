import asyncio
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from pydantic import ValidationError

from app.models.grounded_ai import (
    ContextBudgetSummary,
    ContextProvenance,
    DataOriginKind,
    GroundedAIResponse,
    GroundedEvidenceRecord,
    GroundedFallbackPayload,
    GroundedGenerationRequest,
    GroundedModelPayload,
    GroundedValidationReport,
    PhysicsCompletenessState,
    TrustedFact,
    ValidationStatus,
)
from app.models.knowledge_base_retrieval import (
    CitationRecord,
    EvidenceSufficiencyState,
    KnowledgeRetrievalRequest,
    KnowledgeRetrievalResponse,
)
from app.models.llm import (
    AIErrorCode,
    AIErrorInfo,
    AISettings,
    CapabilityState,
    ClaimBasis,
    GenerationStatus,
    InferenceTimings,
    LLMProviderKind,
    ProviderGenerationResult,
    StructuredMode,
    ThinkingMode,
    TokenUsage,
)
from app.services import (
    grounded_context_service,
    grounded_validation_service,
    llm_config_service,
    llm_prompt_service,
    llm_provider_service,
    llm_service,
)


def _validate_grounded_json(
    gen_res: ProviderGenerationResult,
    facts: Tuple[TrustedFact, ...],
    selected_evidence: Tuple[GroundedEvidenceRecord, ...],
    authoritative_summary: Dict[str, Any],
    physics_completeness: PhysicsCompletenessState,
    evidence_sufficiency: EvidenceSufficiencyState,
    user_query: str = "",
) -> Tuple[Optional[GroundedModelPayload], Optional[GroundedValidationReport], Optional[AIErrorCode], Optional[str], bool, Tuple[str, ...]]:
    warns: List[str] = []
    if gen_res.reasoning_present:
        warns.append("REASONING_TRACE_PRESENT_REDACTED")
    if gen_res.refusal_reason:
        return None, None, AIErrorCode.INVALID_RESPONSE, f"Provider refused request: {gen_res.refusal_reason}", True, tuple(warns)
    if gen_res.finish_reason == "content_filter":
        return None, None, AIErrorCode.INVALID_RESPONSE, "Provider filtered response content.", True, tuple(warns)
    if gen_res.finish_reason in ("length", "incomplete"):
        warns.append("REASONING_EXHAUSTED_OUTPUT_BUDGET" if gen_res.reasoning_present and not gen_res.raw_text.strip() else "OUTPUT_TRUNCATED")
        return None, None, AIErrorCode.INVALID_RESPONSE, f"Provider output was truncated (finish_reason={gen_res.finish_reason}).", False, tuple(warns)

    raw = gen_res.raw_text.strip()
    if not raw:
        warns.append("REASONING_ONLY_EMPTY_CONTENT" if gen_res.reasoning_present else "EMPTY_FINAL_CONTENT")
        return None, None, AIErrorCode.INVALID_RESPONSE, "Provider returned empty response.", False, tuple(warns)

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, None, AIErrorCode.INVALID_RESPONSE, f"Model output is not valid JSON: {exc}", False, tuple(warns)

    if not isinstance(parsed, dict):
        return None, None, AIErrorCode.INVALID_RESPONSE, "Model JSON root must be an object.", False, tuple(warns)

    try:
        payload = GroundedModelPayload.model_validate(parsed)
    except ValidationError as exc:
        return None, None, AIErrorCode.INVALID_RESPONSE, f"Model output failed schema validation: {exc}", False, tuple(warns)

    v_rep = grounded_validation_service.validate_grounded_payload(
        payload=payload,
        facts=facts,
        selected_evidence=selected_evidence,
        authoritative_summary=authoritative_summary,
        physics_completeness=physics_completeness,
        evidence_sufficiency=evidence_sufficiency,
        user_query=user_query,
    )
    if v_rep.status == ValidationStatus.REJECTED:
        detail = "; ".join(
            [
                *[f"invalid_fact:{x}" for x in v_rep.invalid_fact_refs],
                *[f"invalid_evidence:{x}" for x in v_rep.invalid_evidence_refs],
                *v_rep.numeric_mismatch_details,
                *v_rep.safety_violation_details,
                *v_rep.substantive_failure_details,
            ]
        )
        return None, v_rep, AIErrorCode.INVALID_RESPONSE, f"Deterministic validation rejected output: {detail}", False, tuple(warns)

    return payload, v_rep, None, None, False, tuple(warns)


def _build_failure_response(
    request_id: str,
    request: GroundedGenerationRequest,
    t_total0: float,
    code: AIErrorCode,
    message: str,
    status: GenerationStatus = GenerationStatus.FAILED,
    physics_completeness: PhysicsCompletenessState = PhysicsCompletenessState.UNAVAILABLE,
    retrieval_evidence_sufficiency: Optional[EvidenceSufficiencyState] = None,
    evidence_sufficiency: EvidenceSufficiencyState = EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE,
    provenance: Optional[ContextProvenance] = None,
    facts: Tuple[TrustedFact, ...] = (),
    selected_evidence: Tuple[GroundedEvidenceRecord, ...] = (),
    citations: Tuple[CitationRecord, ...] = (),
    authoritative_summary: Optional[Dict[str, Any]] = None,
    budget: Optional[ContextBudgetSummary] = None,
    validation: Optional[GroundedValidationReport] = None,
    usage: Optional[TokenUsage] = None,
    structured_mode: StructuredMode = StructuredMode.NONE,
    queue_wait_ms: float = 0.0,
    provider_latency_ms: float = 0.0,
    validation_ms: float = 0.0,
    repair_ms: float = 0.0,
    stage_timings_ms: Optional[Dict[str, float]] = None,
    warnings: Tuple[str, ...] = (),
    limitations: Tuple[str, ...] = (),
    retryable: bool = False,
    provider_status_code: Optional[int] = None,
) -> GroundedAIResponse:
    total_ms = max(0.0, (time.monotonic() - t_total0) * 1000.0)
    claim_basis = grounded_validation_service.determine_server_claim_basis(
        request.context_selection.scenario,
        physics_completeness,
        evidence_sufficiency,
    )
    fallback_obj: Optional[GroundedFallbackPayload] = None
    out_warnings = list(warnings)
    if facts or selected_evidence:
        fallback_obj = GroundedFallbackPayload(
            available=True,
            notice=(
                "Grounded AI interpretation was unavailable or rejected; presenting deterministic "
                "server-owned facts and retrieved source passages only (not an AI-generated conclusion)."
            ),
            trusted_facts=facts,
            evidence_passages=selected_evidence,
            limitations=limitations,
        )
        if "EVIDENCE_ONLY_FALLBACK_PROVIDED" not in out_warnings:
            out_warnings.append("EVIDENCE_ONLY_FALLBACK_PROVIDED")
    return GroundedAIResponse(
        schema_version="1.0.0",
        prompt_version=grounded_validation_service.GROUNDED_PROMPT_VERSION,
        request_id=request_id,
        scenario=request.context_selection.scenario,
        generated_at_utc=datetime.now(timezone.utc),
        execution_status=status,
        structured_mode_used=structured_mode,
        validation=validation or GroundedValidationReport(status=ValidationStatus.REJECTED),
        server_claim_basis=claim_basis,
        physics_completeness=physics_completeness,
        retrieval_evidence_sufficiency=retrieval_evidence_sufficiency if retrieval_evidence_sufficiency is not None else evidence_sufficiency,
        evidence_sufficiency=evidence_sufficiency,
        provenance=provenance or ContextProvenance(),
        trusted_facts=facts,
        selected_evidence=selected_evidence,
        resolved_citations=(),
        authoritative_summary=authoritative_summary or {},
        model_interpretation=None,
        fallback=fallback_obj,
        budget=budget or ContextBudgetSummary(),
        usage=usage,
        timings=InferenceTimings(
            queue_wait_ms=queue_wait_ms,
            provider_latency_ms=provider_latency_ms,
            validation_ms=validation_ms,
            repair_ms=repair_ms,
            total_ms=total_ms,
        ),
        stage_timings_ms=stage_timings_ms or {},
        warnings=tuple(dict.fromkeys(out_warnings)),
        limitations=limitations,
        error=AIErrorInfo(
            code=code,
            message=message,
            retryable=retryable,
            provider_status_code=provider_status_code,
        ),
    )


def _sanitize_rejected_payload(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text.strip():
        return None
    try:
        parsed = json.loads(raw_text)
    except Exception:
        return {"raw_excerpt": raw_text.strip()[:400]}
    if not isinstance(parsed, dict):
        return {"raw_excerpt": str(parsed)[:400]}
    out: Dict[str, Any] = {}
    for k in (
        "summary",
        "explanation",
        "referenced_fact_ids",
        "referenced_evidence_ids",
        "supported_interpretation",
        "uncertainty_and_limitations",
        "missing_information",
    ):
        if k in parsed:
            v = parsed[k]
            if isinstance(v, str):
                out[k] = v[:500]
            elif isinstance(v, list):
                out[k] = [str(x)[:200] for x in v[:10]]
            else:
                out[k] = str(v)[:200]
    return out


async def generate_grounded(
    request: GroundedGenerationRequest,
    settings_override: Optional[AISettings] = None,
    adapter_override: Optional[llm_provider_service.BaseLLMProviderAdapter] = None,
    client_override: Optional[httpx.AsyncClient] = None,
    retrieval_fn: Optional[Callable[[KnowledgeRetrievalRequest], KnowledgeRetrievalResponse]] = None,
    diagnostic_sink: Optional[Dict[str, Any]] = None,
) -> GroundedAIResponse:
    t_total0 = time.monotonic()
    request_id = uuid.uuid4().hex[:16]
    stage_timings: Dict[str, float] = {}

    if llm_service._shutdown_flag.is_set():
        return _build_failure_response(
            request_id,
            request,
            t_total0,
            AIErrorCode.SERVICE_SHUTTING_DOWN,
            "AI service is shutting down.",
        )

    try:
        settings = settings_override if settings_override is not None else llm_config_service.build_and_validate_ai_settings()
    except llm_config_service.AIConfigurationError as exc:
        return _build_failure_response(
            request_id,
            request,
            t_total0,
            AIErrorCode.INVALID_CONFIGURATION,
            str(exc),
        )

    eff_deadline_s = request.total_deadline_seconds or settings.total_deadline_seconds
    deadline_mono = t_total0 + eff_deadline_s

    resolved: Optional[grounded_context_service.ResolvedPhysicsContext] = None
    lease_released = True
    cancel_box: Dict[str, Any] = {"lock": threading.Lock(), "cancelled": False, "lease_id": None}
    try:
        t_ctx0 = time.monotonic()
        try:
            resolved = await asyncio.to_thread(
                grounded_context_service.resolve_physics_context,
                request.context_selection,
                cancel_box,
            )
            lease_released = resolved.lease_id is None
        except asyncio.CancelledError:
            with cancel_box["lock"]:
                cancel_box["cancelled"] = True
                lid = cancel_box.get("lease_id")
                if lid:
                    from app.services import collision_service

                    collision_service.release_trusted_evidence_lease(lid)
                    cancel_box["lease_id"] = None
            raise
        except grounded_context_service.ContextResolutionError as exc:
            stage_timings["context_resolution_ms"] = (time.monotonic() - t_ctx0) * 1000.0
            return _build_failure_response(
                request_id,
                request,
                t_total0,
                exc.code,
                str(exc),
                physics_completeness=exc.completeness,
                limitations=exc.limitations,
                stage_timings_ms=stage_timings,
            )
        stage_timings["context_resolution_ms"] = (time.monotonic() - t_ctx0) * 1000.0

        if (deadline_mono - time.monotonic()) <= 0.1:
            return _build_failure_response(
                request_id,
                request,
                t_total0,
                AIErrorCode.TIMEOUT,
                "Orchestration deadline exhausted after context resolution.",
                physics_completeness=resolved.completeness,
                provenance=resolved.provenance.model_copy(update={"evidence_lease_released": True}),
                facts=resolved.facts,
                authoritative_summary=resolved.authoritative_summary,
                stage_timings_ms=stage_timings,
                warnings=resolved.required_warnings,
                limitations=resolved.limitations,
            )

        t_rag0 = time.monotonic()
        (
            ret_evidence,
            ret_citations,
            ret_suff,
            corpus_ver,
            index_id,
            ranking_cfg_id,
            rag_warns,
        ) = await asyncio.to_thread(
            grounded_context_service.retrieve_scientific_evidence,
            request,
            retrieval_fn,
        )
        stage_timings["retrieval_ms"] = (time.monotonic() - t_rag0) * 1000.0

        provenance = resolved.provenance.model_copy(
            update={
                "corpus_version": corpus_ver,
                "index_id": index_id,
                "ranking_config_id": ranking_cfg_id,
            }
        )
        all_warnings: List[str] = [*resolved.required_warnings, *rag_warns]

        if not settings.enabled:
            return _build_failure_response(
                request_id,
                request,
                t_total0,
                AIErrorCode.AI_DISABLED,
                "AI functionality is disabled (AI_ENABLED=0); returning resolved trusted facts and citations only.",
                physics_completeness=resolved.completeness,
                evidence_sufficiency=ret_suff,
                provenance=provenance.model_copy(update={"evidence_lease_released": True}),
                facts=resolved.facts,
                selected_evidence=ret_evidence,
                citations=ret_citations,
                authoritative_summary=resolved.authoritative_summary,
                stage_timings_ms=stage_timings,
                warnings=tuple(dict.fromkeys(all_warnings)),
                limitations=resolved.limitations,
            )

        if len(request.user_query) > settings.max_input_chars:
            return _build_failure_response(
                request_id,
                request,
                t_total0,
                AIErrorCode.CONTEXT_OVERFLOW,
                f"User query exceeds AI_MAX_INPUT_CHARS ({settings.max_input_chars}).",
                physics_completeness=resolved.completeness,
                evidence_sufficiency=ret_suff,
                provenance=provenance.model_copy(update={"evidence_lease_released": True}),
                facts=resolved.facts,
                authoritative_summary=resolved.authoritative_summary,
                stage_timings_ms=stage_timings,
                warnings=tuple(dict.fromkeys(all_warnings)),
                limitations=resolved.limitations,
            )

        t_asm0 = time.monotonic()
        allow_compat = (
            False
            if settings.provider == LLMProviderKind.OLLAMA
            else (
                request.allow_compatibility_mode
                if request.allow_compatibility_mode is not None
                else settings.allow_compatibility_mode
            )
        )
        matching_caps = (
            llm_service._verified_caps
            if (
                llm_service._verified_caps is not None
                and llm_service._verified_caps.provider == settings.provider
                and llm_service._verified_caps.model_id == settings.model_id
            )
            else None
        )
        discovered_ctx = matching_caps.discovered_context_length if matching_caps is not None else None
        active_mode = StructuredMode.NATIVE_JSON_SCHEMA

        try:
            messages, sel_ev, eff_suff, budget_sum = grounded_validation_service.assemble_grounded_prompt_and_budget(
                request=request,
                facts=resolved.facts,
                retrieved_evidence=ret_evidence,
                retrieval_sufficiency=ret_suff,
                required_warnings=all_warnings,
                limitations=resolved.limitations,
                authoritative_summary=resolved.authoritative_summary,
                settings=settings,
                include_schema_in_prompt=False,
                discovered_context_length=discovered_ctx,
            )
        except llm_prompt_service.ContextBudgetExceededError as exc:
            stage_timings["assembly_ms"] = (time.monotonic() - t_asm0) * 1000.0
            return _build_failure_response(
                request_id,
                request,
                t_total0,
                AIErrorCode.CONTEXT_OVERFLOW,
                str(exc),
                physics_completeness=resolved.completeness,
                evidence_sufficiency=ret_suff,
                provenance=provenance.model_copy(update={"evidence_lease_released": True}),
                facts=resolved.facts,
                authoritative_summary=resolved.authoritative_summary,
                stage_timings_ms=stage_timings,
                warnings=tuple(dict.fromkeys(all_warnings)),
                limitations=resolved.limitations,
            )
        stage_timings["assembly_ms"] = (time.monotonic() - t_asm0) * 1000.0

        sel_ev_ids = {e.chunk_id for e in sel_ev}
        sel_citations = tuple(c for c in ret_citations if c.chunk_id in sel_ev_ids)

        think_override: Optional[bool] = None
        omit_think = False
        if settings.provider == LLMProviderKind.OLLAMA:
            if matching_caps is not None and matching_caps.advertised_thinking == CapabilityState.UNSUPPORTED:
                if settings.thinking_mode == ThinkingMode.ON:
                    return _build_failure_response(
                        request_id,
                        request,
                        t_total0,
                        AIErrorCode.UNSUPPORTED_CAPABILITIES,
                        "Model does not advertise thinking capability; cannot enable AI_THINKING_MODE=on.",
                        physics_completeness=resolved.completeness,
                        evidence_sufficiency=eff_suff,
                        provenance=provenance.model_copy(update={"evidence_lease_released": True}),
                        facts=resolved.facts,
                        selected_evidence=sel_ev,
                        citations=sel_citations,
                        authoritative_summary=resolved.authoritative_summary,
                        budget=budget_sum,
                        stage_timings_ms=stage_timings,
                    )
                if settings.thinking_mode == ThinkingMode.OFF:
                    omit_think = True
                    all_warnings.append("NON_THINKING_MODEL_THINK_OMITTED")
            elif settings.thinking_mode == ThinkingMode.OFF:
                think_override = False
            elif settings.thinking_mode == ThinkingMode.ON:
                think_override = True

        schema_dict = grounded_validation_service.get_grounded_payload_json_schema(
            facts=resolved.facts,
            selected_evidence=sel_ev,
            evidence_sufficiency=eff_suff,
        )
        queue_wait_ms = 0.0
        provider_latency_ms = 0.0
        validation_ms = 0.0
        repair_ms = 0.0
        permit_held = False

        try:
            queue_wait_ms = await llm_service._acquire_permit(settings, deadline_mono)
            permit_held = True
            adapter = adapter_override if adapter_override is not None else llm_provider_service.get_provider_adapter(settings.provider)
            client = client_override if client_override is not None else llm_service._get_or_create_client(settings)[0]

            t_llm0 = time.monotonic()
            try:
                gen_res = await llm_service._call_adapter_with_retry(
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
                if exc.code == AIErrorCode.UNSUPPORTED_CAPABILITIES and allow_compat and "thinking" not in str(exc).lower():
                    active_mode = StructuredMode.COMPATIBILITY_JSON
                    messages, sel_ev, eff_suff, budget_sum = grounded_validation_service.assemble_grounded_prompt_and_budget(
                        request=request,
                        facts=resolved.facts,
                        retrieved_evidence=ret_evidence,
                        retrieval_sufficiency=ret_suff,
                        required_warnings=all_warnings,
                        limitations=resolved.limitations,
                        authoritative_summary=resolved.authoritative_summary,
                        settings=settings,
                        include_schema_in_prompt=True,
                        discovered_context_length=discovered_ctx,
                    )
                    sel_ev_ids = {e.chunk_id for e in sel_ev}
                    sel_citations = tuple(c for c in ret_citations if c.chunk_id in sel_ev_ids)
                    schema_dict = grounded_validation_service.get_grounded_payload_json_schema(
                        facts=resolved.facts,
                        selected_evidence=sel_ev,
                        evidence_sufficiency=eff_suff,
                    )
                    all_warnings.append("COMPATIBILITY_JSON_MODE_USED")
                    gen_res = await llm_service._call_adapter_with_retry(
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
                else:
                    raise
            provider_latency_ms = (time.monotonic() - t_llm0) * 1000.0
            stage_timings["llm_inference_ms"] = provider_latency_ms

            t_val0 = time.monotonic()
            payload, v_rep, err_code, err_msg, is_refusal, val_warns = _validate_grounded_json(
                gen_res,
                resolved.facts,
                sel_ev,
                resolved.authoritative_summary,
                resolved.completeness,
                eff_suff,
                user_query=request.user_query,
            )
            validation_ms += (time.monotonic() - t_val0) * 1000.0
            all_warnings.extend(val_warns)

            if diagnostic_sink is not None:
                sel_id_set = {e.evidence_ref_id for e in sel_ev}
                diagnostic_sink["selected_evidence_ids"] = [
                    {"evidence_ref_id": e.evidence_ref_id, "chunk_id": e.chunk_id} for e in sel_ev
                ]
                diagnostic_sink["omitted_evidence_ids"] = [
                    {"evidence_ref_id": e.evidence_ref_id, "chunk_id": e.chunk_id}
                    for e in ret_evidence
                    if e.evidence_ref_id not in sel_id_set
                ]
                diagnostic_sink["context_selection_reason"] = budget_sum.context_selection_reason
                diagnostic_sink["initial_budget"] = {
                    "estimated_prompt_tokens": budget_sum.estimated_prompt_tokens,
                    "reserved_output_tokens": budget_sum.reserved_output_tokens,
                    "effective_context_budget_tokens": budget_sum.effective_context_budget_tokens,
                    "counting_method": budget_sum.counting_method,
                    "is_approximate": budget_sum.is_approximate,
                }
                diagnostic_sink["repair_status"] = "not_needed"

            if payload is None and diagnostic_sink is not None:
                diagnostic_sink["sanitized_rejected_payload"] = _sanitize_rejected_payload(gen_res.raw_text)
                diagnostic_sink["initial_validation_failure"] = {
                    "error_message": err_msg,
                    "validation": v_rep.model_dump(mode="json") if v_rep is not None else None,
                }

            if (
                payload is None
                and not is_refusal
                and settings.max_repair_attempts >= 1
                and gen_res.raw_text.strip()
                and gen_res.finish_reason not in ("length", "incomplete")
                and (deadline_mono - time.monotonic()) > 0.5
            ):
                t_rep0 = time.monotonic()
                repair_include_schema = active_mode == StructuredMode.COMPATIBILITY_JSON
                repair_msgs = llm_prompt_service.build_repair_messages(
                    messages,
                    gen_res.raw_text,
                    err_msg or "Grounded validation failed",
                    schema_dict,
                    include_schema_in_prompt=repair_include_schema,
                    include_invalid_output=False,
                )
                try:
                    rep_budget = llm_prompt_service.estimate_and_check_context_budget(
                        repair_msgs,
                        settings,
                        schema_dict=None if repair_include_schema else schema_dict,
                        discovered_context_length=discovered_ctx,
                        is_repair_attempt=True,
                    )
                    if diagnostic_sink is not None:
                        diagnostic_sink["repair_budget"] = {
                            "estimated_prompt_tokens": rep_budget.estimated_prompt_tokens,
                            "reserved_output_tokens": rep_budget.reserved_output_tokens,
                            "reserved_repair_tokens": rep_budget.reserved_repair_tokens,
                            "total_required_tokens": rep_budget.total_required_tokens,
                            "effective_budget_tokens": rep_budget.effective_budget_tokens,
                            "counting_method": rep_budget.counting_method,
                        }
                    rep_res = await llm_service._call_adapter_with_retry(
                        adapter,
                        client,
                        settings,
                        repair_msgs,
                        schema_dict,
                        active_mode,
                        deadline_mono,
                        think_override=think_override,
                        omit_think=omit_think,
                    )
                    t_val1 = time.monotonic()
                    payload, v_rep, err_code, err_msg, is_refusal, rep_warns = _validate_grounded_json(
                        rep_res,
                        resolved.facts,
                        sel_ev,
                        resolved.authoritative_summary,
                        resolved.completeness,
                        eff_suff,
                        user_query=request.user_query,
                    )
                    validation_ms += (time.monotonic() - t_val1) * 1000.0
                    gen_res = rep_res
                    all_warnings.append("BOUNDED_SCHEMA_REPAIR_ATTEMPTED")
                    all_warnings.extend(rep_warns)
                    if diagnostic_sink is not None:
                        diagnostic_sink["repair_status"] = "attempted_succeeded" if payload is not None else "attempted_failed"
                        if payload is None:
                            diagnostic_sink["sanitized_rejected_payload"] = _sanitize_rejected_payload(rep_res.raw_text)
                except llm_prompt_service.ContextBudgetExceededError:
                    all_warnings.append("REPAIR_SKIPPED_CONTEXT_BUDGET")
                    if diagnostic_sink is not None:
                        diagnostic_sink["repair_status"] = "skipped_budget"
                repair_ms = (time.monotonic() - t_rep0) * 1000.0
            elif payload is None and diagnostic_sink is not None:
                diagnostic_sink["repair_status"] = "skipped_disabled_or_deadline"

            stage_timings["validation_ms"] = validation_ms

            usage = TokenUsage(
                prompt_tokens=gen_res.provider_prompt_tokens,
                completion_tokens=gen_res.provider_completion_tokens,
                total_tokens=gen_res.provider_total_tokens,
                reasoning_tokens=gen_res.provider_reasoning_tokens,
                estimated_prompt_tokens=budget_sum.estimated_prompt_tokens,
                counting_method=budget_sum.counting_method,
                is_approximate=budget_sum.is_approximate,
            )
            budget_sum = budget_sum.model_copy(
                update={
                    "actual_prompt_tokens": gen_res.provider_prompt_tokens,
                    "actual_completion_tokens": gen_res.provider_completion_tokens,
                    "actual_total_tokens": gen_res.provider_total_tokens,
                }
            )

            if payload is None or v_rep is None:
                return _build_failure_response(
                    request_id,
                    request,
                    t_total0,
                    err_code or AIErrorCode.INVALID_RESPONSE,
                    err_msg or "Grounded interpretation validation failed.",
                    status=GenerationStatus.REFUSED if is_refusal else GenerationStatus.FAILED,
                    physics_completeness=resolved.completeness,
                    evidence_sufficiency=eff_suff,
                    provenance=provenance.model_copy(update={"evidence_lease_released": True}),
                    facts=resolved.facts,
                    selected_evidence=sel_ev,
                    citations=sel_citations,
                    authoritative_summary=resolved.authoritative_summary,
                    budget=budget_sum,
                    validation=v_rep,
                    usage=usage,
                    structured_mode=active_mode,
                    queue_wait_ms=queue_wait_ms,
                    provider_latency_ms=provider_latency_ms,
                    validation_ms=validation_ms,
                    repair_ms=repair_ms,
                    stage_timings_ms=stage_timings,
                    warnings=tuple(dict.fromkeys(all_warnings)),
                    limitations=resolved.limitations,
                    provider_status_code=gen_res.http_status,
                )

            t_rev0 = time.monotonic()
            reval_ok, reval_warn, still_current = await asyncio.to_thread(
                grounded_context_service.revalidate_context_before_publish,
                resolved,
                request.context_selection.allow_historical_snapshot,
            )
            stage_timings["revalidation_ms"] = (time.monotonic() - t_rev0) * 1000.0
            if reval_warn:
                all_warnings.append(reval_warn)

            if not reval_ok:
                return _build_failure_response(
                    request_id,
                    request,
                    t_total0,
                    AIErrorCode.CONTEXT_STALE,
                    reval_warn or "Context changed or expired before publication.",
                    physics_completeness=PhysicsCompletenessState.EXPIRED,
                    evidence_sufficiency=eff_suff,
                    provenance=provenance.model_copy(
                        update={
                            "evidence_lease_released": True,
                            "snapshot_revalidated_before_publish": False,
                        }
                    ),
                    facts=resolved.facts,
                    selected_evidence=sel_ev,
                    citations=sel_citations,
                    authoritative_summary=resolved.authoritative_summary,
                    budget=budget_sum,
                    validation=GroundedValidationReport(status=ValidationStatus.REJECTED),
                    usage=usage,
                    structured_mode=active_mode,
                    queue_wait_ms=queue_wait_ms,
                    provider_latency_ms=provider_latency_ms,
                    validation_ms=validation_ms,
                    repair_ms=repair_ms,
                    stage_timings_ms=stage_timings,
                    warnings=tuple(dict.fromkeys(all_warnings)),
                    limitations=resolved.limitations,
                )

            final_origin = provenance.data_origin if still_current else DataOriginKind.HISTORICAL_PREDICTION
            final_prov = provenance.model_copy(
                update={
                    "data_origin": final_origin,
                    "evidence_lease_released": True,
                    "snapshot_revalidated_before_publish": True,
                }
            )
            payload = payload.model_copy(
                update={
                    "referenced_fact_ids": tuple(dict.fromkeys(payload.referenced_fact_ids)),
                    "referenced_evidence_ids": tuple(dict.fromkeys(payload.referenced_evidence_ids)),
                }
            )
            claim_basis = grounded_validation_service.determine_server_claim_basis(
                request.context_selection.scenario,
                resolved.completeness,
                eff_suff,
                accepted_payload=payload,
                has_facts=bool(resolved.facts),
                has_selected_evidence=bool(sel_ev),
            )
            used_chunk_ids = {
                e.chunk_id for e in sel_ev if e.evidence_ref_id in set(payload.referenced_evidence_ids)
            }
            seen_cids = set()
            dedup_cits = []
            for c in sel_citations:
                if c.chunk_id in used_chunk_ids and c.chunk_id not in seen_cids:
                    seen_cids.add(c.chunk_id)
                    dedup_cits.append(c)
            used_citations = tuple(dedup_cits)
            return GroundedAIResponse(
                schema_version="1.0.0",
                prompt_version=grounded_validation_service.GROUNDED_PROMPT_VERSION,
                request_id=request_id,
                scenario=request.context_selection.scenario,
                generated_at_utc=datetime.now(timezone.utc),
                execution_status=GenerationStatus.SUCCEEDED,
                structured_mode_used=active_mode,
                validation=v_rep,
                server_claim_basis=claim_basis,
                physics_completeness=resolved.completeness,
                retrieval_evidence_sufficiency=ret_suff,
                evidence_sufficiency=eff_suff,
                provenance=final_prov,
                trusted_facts=resolved.facts,
                selected_evidence=sel_ev,
                resolved_citations=used_citations,
                authoritative_summary=resolved.authoritative_summary,
                model_interpretation=payload,
                budget=budget_sum,
                usage=usage,
                timings=InferenceTimings(
                    queue_wait_ms=queue_wait_ms,
                    provider_latency_ms=provider_latency_ms,
                    validation_ms=validation_ms,
                    repair_ms=repair_ms,
                    total_ms=max(0.0, (time.monotonic() - t_total0) * 1000.0),
                ),
                stage_timings_ms=stage_timings,
                warnings=tuple(dict.fromkeys(all_warnings)),
                limitations=resolved.limitations,
                error=None,
            )
        except asyncio.CancelledError:
            return _build_failure_response(
                request_id,
                request,
                t_total0,
                AIErrorCode.CANCELLED,
                "Grounded generation request was cancelled.",
                physics_completeness=resolved.completeness,
                evidence_sufficiency=eff_suff,
                provenance=provenance.model_copy(update={"evidence_lease_released": True}),
                facts=resolved.facts,
                selected_evidence=sel_ev,
                citations=sel_citations,
                authoritative_summary=resolved.authoritative_summary,
                budget=budget_sum,
                stage_timings_ms=stage_timings,
            )
        except llm_provider_service.LLMProviderError as exc:
            return _build_failure_response(
                request_id,
                request,
                t_total0,
                exc.code,
                str(exc),
                physics_completeness=resolved.completeness,
                evidence_sufficiency=eff_suff,
                provenance=provenance.model_copy(update={"evidence_lease_released": True}),
                facts=resolved.facts,
                selected_evidence=sel_ev,
                citations=sel_citations,
                authoritative_summary=resolved.authoritative_summary,
                budget=budget_sum,
                structured_mode=active_mode,
                queue_wait_ms=queue_wait_ms,
                provider_latency_ms=provider_latency_ms,
                validation_ms=validation_ms,
                repair_ms=repair_ms,
                stage_timings_ms=stage_timings,
                warnings=tuple(dict.fromkeys(all_warnings)),
                limitations=resolved.limitations,
                retryable=exc.retryable,
                provider_status_code=exc.status_code,
            )
        finally:
            if permit_held:
                llm_service._release_permit()
    finally:
        with cancel_box["lock"]:
            cancel_box["cancelled"] = True
            lid = cancel_box.get("lease_id")
            if lid and (resolved is None or not lease_released):
                from app.services import collision_service

                collision_service.release_trusted_evidence_lease(lid)
                cancel_box["lease_id"] = None
                lease_released = True
        if resolved is not None and not lease_released:
            grounded_context_service.release_physics_context(resolved)
