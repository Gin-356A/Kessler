import abc
import json
import math
import re
from typing import Any, Dict, Optional, Sequence, Tuple

import httpx

from app.models.llm import (
    AIErrorCode,
    AISettings,
    CapabilityState,
    LLMProviderKind,
    ProviderCapabilities,
    ProviderGenerationResult,
    StructuredMode,
    ThinkingMode,
)
from app.services import llm_config_service

_NUM_CTX_RE = re.compile(r"\bnum_ctx\s+(\d+)\b")


class LLMProviderError(Exception):
    def __init__(
        self,
        code: AIErrorCode,
        message: str,
        retryable: bool = False,
        status_code: Optional[int] = None,
        retry_after_seconds: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


def _parse_retry_after(header_val: Optional[str]) -> Optional[float]:
    if not header_val:
        return None
    try:
        val = float(header_val.strip())
        if math.isfinite(val) and val >= 0.0:
            return min(val, 60.0)
    except ValueError:
        return None
    return None


def _build_timeout(settings: AISettings, remaining_s: float) -> httpx.Timeout:
    eff = max(0.05, remaining_s)
    return httpx.Timeout(
        connect=min(settings.connect_timeout_seconds, eff),
        read=min(settings.read_timeout_seconds, eff),
        write=min(settings.connect_timeout_seconds, eff),
        pool=min(settings.queue_timeout_seconds, eff),
    )


async def _read_bounded_json(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    settings: AISettings,
    remaining_s: float,
    json_body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    allow_retry_on_dispatch: bool = False,
) -> Tuple[int, Dict[str, Any]]:
    secret = settings.api_key.get_secret_value()
    timeout = _build_timeout(settings, remaining_s)
    try:
        async with client.stream(
            method,
            url,
            json=json_body,
            headers=headers,
            timeout=timeout,
            follow_redirects=False,
        ) as resp:
            if 300 <= resp.status_code < 400:
                raise LLMProviderError(
                    AIErrorCode.CONNECTION_ERROR,
                    f"Provider attempted disallowed HTTP redirect ({resp.status_code}).",
                    retryable=False,
                    status_code=resp.status_code,
                )

            cl_header = resp.headers.get("content-length")
            if cl_header:
                try:
                    if int(cl_header) > settings.max_response_bytes:
                        raise LLMProviderError(
                            AIErrorCode.INVALID_RESPONSE,
                            f"Provider response Content-Length ({cl_header}) exceeds max_response_bytes ({settings.max_response_bytes}).",
                            retryable=False,
                            status_code=resp.status_code,
                        )
                except ValueError:
                    pass

            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes():
                total += len(chunk)
                if total > settings.max_response_bytes:
                    raise LLMProviderError(
                        AIErrorCode.INVALID_RESPONSE,
                        f"Provider response exceeded max_response_bytes ({settings.max_response_bytes}).",
                        retryable=False,
                        status_code=resp.status_code,
                    )
                chunks.append(chunk)

            raw_bytes = b"".join(chunks)
            try:
                raw_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise LLMProviderError(
                    AIErrorCode.INVALID_RESPONSE,
                    f"Provider returned invalid UTF-8 response: {exc}",
                    retryable=False,
                    status_code=resp.status_code,
                ) from exc

            status = int(resp.status_code)
            if status in (401, 403):
                raise LLMProviderError(
                    AIErrorCode.AUTHENTICATION_FAILED,
                    f"Provider authentication failed (HTTP {status}).",
                    retryable=False,
                    status_code=status,
                )
            if status == 429:
                ra = _parse_retry_after(resp.headers.get("retry-after"))
                raise LLMProviderError(
                    AIErrorCode.RATE_LIMITED,
                    "Provider rate limit exceeded (HTTP 429).",
                    retryable=True,
                    status_code=status,
                    retry_after_seconds=ra,
                )
            if status >= 500:
                safe_detail = llm_config_service.redact_secrets(raw_text[:300], secret)
                raise LLMProviderError(
                    AIErrorCode.PROVIDER_SERVER_ERROR,
                    f"Provider server error (HTTP {status}): {safe_detail}",
                    retryable=allow_retry_on_dispatch,
                    status_code=status,
                )

            try:
                parsed = json.loads(raw_text) if raw_text.strip() else {}
            except json.JSONDecodeError as exc:
                safe_detail = llm_config_service.redact_secrets(raw_text[:200], secret)
                raise LLMProviderError(
                    AIErrorCode.INVALID_RESPONSE,
                    f"Provider returned malformed JSON (HTTP {status}): {safe_detail}",
                    retryable=False,
                    status_code=status,
                ) from exc

            if not isinstance(parsed, dict):
                raise LLMProviderError(
                    AIErrorCode.INVALID_RESPONSE,
                    f"Provider JSON root must be an object, got {type(parsed).__name__}.",
                    retryable=False,
                    status_code=status,
                )

            if status >= 400:
                err_msg = llm_config_service.redact_secrets(
                    str(parsed.get("error") or parsed.get("message") or raw_text[:300]),
                    secret,
                )
                low = err_msg.lower()
                if status == 404 or "model" in low and "not found" in low:
                    raise LLMProviderError(
                        AIErrorCode.MODEL_UNAVAILABLE,
                        f"Provider model unavailable (HTTP {status}): {err_msg}",
                        retryable=False,
                        status_code=status,
                    )
                if any(k in low for k in ("response_format", "json_schema", "structured", "unsupported", "does not support thinking", "thinking")):
                    raise LLMProviderError(
                        AIErrorCode.UNSUPPORTED_CAPABILITIES,
                        f"Provider rejected capability/format control (HTTP {status}): {err_msg}",
                        retryable=False,
                        status_code=status,
                    )
                if any(k in low for k in ("context length", "maximum context", "too many tokens", "input length exceeds", "context window")):
                    raise LLMProviderError(
                        AIErrorCode.CONTEXT_OVERFLOW,
                        f"Provider reported context overflow (HTTP {status}): {err_msg}",
                        retryable=False,
                        status_code=status,
                    )
                raise LLMProviderError(
                    AIErrorCode.INVALID_RESPONSE,
                    f"Provider returned HTTP {status}: {err_msg}",
                    retryable=False,
                    status_code=status,
                )

            return status, parsed
    except LLMProviderError:
        raise
    except httpx.TimeoutException as exc:
        safe_msg = llm_config_service.redact_secrets(str(exc), secret)
        raise LLMProviderError(
            AIErrorCode.TIMEOUT,
            f"Provider request timed out: {safe_msg}",
            retryable=allow_retry_on_dispatch,
        ) from exc
    except httpx.ConnectError as exc:
        safe_msg = llm_config_service.redact_secrets(str(exc), secret)
        raise LLMProviderError(
            AIErrorCode.CONNECTION_ERROR,
            f"Failed to connect to provider: {safe_msg}",
            retryable=True,
        ) from exc
    except httpx.HTTPError as exc:
        safe_msg = llm_config_service.redact_secrets(str(exc), secret)
        raise LLMProviderError(
            AIErrorCode.CONNECTION_ERROR,
            f"Provider HTTP transport failure: {safe_msg}",
            retryable=False,
        ) from exc


class BaseLLMProviderAdapter(abc.ABC):
    @abc.abstractmethod
    async def probe_capabilities(
        self,
        client: httpx.AsyncClient,
        settings: AISettings,
        remaining_s: float,
    ) -> Tuple[CapabilityState, CapabilityState, ProviderCapabilities]:
        raise NotImplementedError

    @abc.abstractmethod
    async def generate(
        self,
        client: httpx.AsyncClient,
        settings: AISettings,
        messages: Sequence[Dict[str, str]],
        json_schema: Dict[str, Any],
        structured_mode: StructuredMode,
        remaining_s: float,
        think_override: Optional[bool] = None,
        omit_think: bool = False,
    ) -> ProviderGenerationResult:
        raise NotImplementedError


class OllamaProviderAdapter(BaseLLMProviderAdapter):
    async def probe_capabilities(
        self,
        client: httpx.AsyncClient,
        settings: AISettings,
        remaining_s: float,
    ) -> Tuple[CapabilityState, CapabilityState, ProviderCapabilities]:
        tags_url = f"{settings.base_url}/api/tags"
        _, tags_body = await _read_bounded_json(
            client,
            "GET",
            tags_url,
            settings,
            remaining_s,
            allow_retry_on_dispatch=True,
        )
        models = tags_body.get("models") or []
        names = [str(m.get("name") or m.get("model") or "") for m in models if isinstance(m, dict)]
        model_found = any(n == settings.model_id or n.split(":")[0] == settings.model_id for n in names if n)
        model_state = CapabilityState.DISCOVERED if model_found else CapabilityState.UNSUPPORTED

        discovered_ctx: Optional[int] = None
        adv_schema = CapabilityState.UNKNOWN
        adv_thinking = CapabilityState.UNKNOWN
        thinking_vals: Tuple[str, ...] = ()
        details: list[str] = []

        if model_found and settings.model_id:
            try:
                _, show_body = await _read_bounded_json(
                    client,
                    "POST",
                    f"{settings.base_url}/api/show",
                    settings,
                    max(0.5, remaining_s * 0.5),
                    json_body={"model": settings.model_id},
                    allow_retry_on_dispatch=True,
                )
                adv_schema = CapabilityState.ADVERTISED
                model_info = show_body.get("model_info")
                if isinstance(model_info, dict):
                    for k, v in model_info.items():
                        if k.endswith(".context_length") and isinstance(v, int) and v > 0:
                            discovered_ctx = v
                            break
                if discovered_ctx is None:
                    params_txt = str(show_body.get("parameters") or "")
                    m_ctx = _NUM_CTX_RE.search(params_txt)
                    if m_ctx:
                        discovered_ctx = int(m_ctx.group(1))
                thinking_meta = show_body.get("thinking")
                caps_list = show_body.get("capabilities")
                if isinstance(thinking_meta, dict) and isinstance(thinking_meta.get("values"), list):
                    vals = thinking_meta["values"]
                    thinking_vals = tuple(str(v).lower() if isinstance(v, bool) else str(v) for v in vals)
                    if any(v is True or (isinstance(v, str) and v.lower() in ("low", "medium", "high")) for v in vals):
                        adv_thinking = CapabilityState.ADVERTISED
                    elif vals == [False]:
                        adv_thinking = CapabilityState.UNSUPPORTED
                elif isinstance(caps_list, list):
                    norm_caps = [str(c).lower() for c in caps_list]
                    if "thinking" in norm_caps:
                        adv_thinking = CapabilityState.ADVERTISED
                    else:
                        adv_thinking = CapabilityState.UNSUPPORTED
            except LLMProviderError as exc:
                details.append(f"ollama_show_skipped:{exc.code.value}")
        elif not model_found:
            details.append("configured_model_not_in_ollama_tags")

        caps = ProviderCapabilities(
            provider=LLMProviderKind.OLLAMA,
            model_id=settings.model_id,
            advertised_json_schema=adv_schema,
            discovered_context_length=discovered_ctx,
            verified_json_schema=CapabilityState.UNKNOWN,
            verified_inference=CapabilityState.UNKNOWN,
            advertised_thinking=adv_thinking,
            verified_thinking=CapabilityState.UNKNOWN,
            thinking_supported_values=thinking_vals,
            details=tuple(details),
        )
        return CapabilityState.VERIFIED, model_state, caps

    async def generate(
        self,
        client: httpx.AsyncClient,
        settings: AISettings,
        messages: Sequence[Dict[str, str]],
        json_schema: Dict[str, Any],
        structured_mode: StructuredMode,
        remaining_s: float,
        think_override: Optional[bool] = None,
        omit_think: bool = False,
    ) -> ProviderGenerationResult:
        payload: Dict[str, Any] = {
            "model": settings.model_id,
            "messages": list(messages),
            "stream": False,
            "keep_alive": settings.ollama_keep_alive,
            "options": {
                "temperature": settings.temperature,
                "num_predict": settings.max_output_tokens,
                "num_ctx": settings.context_budget_tokens,
            },
        }
        if not omit_think:
            if think_override is not None:
                payload["think"] = bool(think_override)
            elif settings.thinking_mode == ThinkingMode.OFF:
                payload["think"] = False
            elif settings.thinking_mode == ThinkingMode.ON:
                payload["think"] = True

        if structured_mode == StructuredMode.NATIVE_JSON_SCHEMA:
            payload["format"] = json_schema
        elif structured_mode == StructuredMode.COMPATIBILITY_JSON:
            payload["format"] = "json"

        from urllib.parse import urlparse
        from app.services.compute_engine import ollama_slot
        from app.services import ollama_runtime
        if llm_config_service._is_loopback(urlparse(settings.base_url).hostname or ""):
            with ollama_slot() as admitted:
                if not admitted:
                    ollama_runtime.defer("Local compute capacity busy. Retry shortly.")
                status, body = await ollama_runtime.chat(client, settings, payload, remaining_s)
        else:
            if settings.ollama_num_gpu is not None:
                payload["options"]["num_gpu"] = settings.ollama_num_gpu
            status, body = await _read_bounded_json(
                client, "POST", f"{settings.base_url}/api/chat", settings,
                remaining_s, json_body=payload, allow_retry_on_dispatch=True)
        msg = body.get("message")
        if not isinstance(msg, dict):
            raise LLMProviderError(
                AIErrorCode.INVALID_RESPONSE,
                "Ollama response missing message object.",
                retryable=False,
                status_code=status,
            )
        content_val = msg.get("content")
        if content_val is None:
            content_val = ""
        if not isinstance(content_val, str):
            raise LLMProviderError(
                AIErrorCode.INVALID_RESPONSE,
                "Ollama response message.content must be a string.",
                retryable=False,
                status_code=status,
            )
        raw_thinking = msg.get("thinking")
        r_present = isinstance(raw_thinking, str) and bool(raw_thinking.strip())
        r_chars = len(raw_thinking) if isinstance(raw_thinking, str) else 0

        p_tok = body.get("prompt_eval_count")
        c_tok = body.get("eval_count")
        tot = (int(p_tok) + int(c_tok)) if isinstance(p_tok, int) and isinstance(c_tok, int) else None
        done_reason = body.get("done_reason")
        if done_reason is None and body.get("done") is False:
            done_reason = "incomplete"

        return ProviderGenerationResult(
            raw_text=content_val,
            finish_reason=str(done_reason) if done_reason is not None else ("stop" if body.get("done") else None),
            refusal_reason=None,
            provider_prompt_tokens=int(p_tok) if isinstance(p_tok, int) and p_tok >= 0 else None,
            provider_completion_tokens=int(c_tok) if isinstance(c_tok, int) and c_tok >= 0 else None,
            provider_total_tokens=tot if (tot is not None and tot >= 0) else None,
            provider_reasoning_tokens=None,
            reasoning_present=r_present,
            reasoning_char_count=r_chars,
            http_status=status,
            used_structured_mode=structured_mode,
        )


class OpenAICompatibleProviderAdapter(BaseLLMProviderAdapter):
    def _headers(self, settings: AISettings) -> Dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        secret = settings.api_key.get_secret_value()
        if secret:
            hdrs["Authorization"] = f"Bearer {secret}"
        return hdrs

    async def probe_capabilities(
        self,
        client: httpx.AsyncClient,
        settings: AISettings,
        remaining_s: float,
    ) -> Tuple[CapabilityState, CapabilityState, ProviderCapabilities]:
        _, body = await _read_bounded_json(
            client,
            "GET",
            f"{settings.base_url}/v1/models",
            settings,
            remaining_s,
            headers=self._headers(settings),
            allow_retry_on_dispatch=True,
        )
        data = body.get("data") or []
        ids = [str(item.get("id") or "") for item in data if isinstance(item, dict)]
        found = settings.model_id in ids if settings.model_id else False
        model_state = CapabilityState.DISCOVERED if found else CapabilityState.UNSUPPORTED
        caps = ProviderCapabilities(
            provider=LLMProviderKind.OPENAI_COMPATIBLE,
            model_id=settings.model_id,
            advertised_json_schema=CapabilityState.UNKNOWN,
            discovered_context_length=None,
            verified_json_schema=CapabilityState.UNKNOWN,
            verified_inference=CapabilityState.UNKNOWN,
            details=() if found else ("configured_model_not_in_v1_models",),
        )
        return CapabilityState.VERIFIED, model_state, caps

    async def generate(
        self,
        client: httpx.AsyncClient,
        settings: AISettings,
        messages: Sequence[Dict[str, str]],
        json_schema: Dict[str, Any],
        structured_mode: StructuredMode,
        remaining_s: float,
        think_override: Optional[bool] = None,
        omit_think: bool = False,
    ) -> ProviderGenerationResult:
        payload: Dict[str, Any] = {
            "model": settings.model_id,
            "messages": list(messages),
            "temperature": settings.temperature,
            "max_tokens": settings.max_output_tokens,
            "stream": False,
        }
        if structured_mode == StructuredMode.NATIVE_JSON_SCHEMA:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "kessler_structured_response",
                    "strict": True,
                    "schema": json_schema,
                },
            }
        elif structured_mode == StructuredMode.COMPATIBILITY_JSON:
            payload["response_format"] = {"type": "json_object"}

        status, body = await _read_bounded_json(
            client,
            "POST",
            f"{settings.base_url}/v1/chat/completions",
            settings,
            remaining_s,
            json_body=payload,
            headers=self._headers(settings),
            allow_retry_on_dispatch=False,
        )
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LLMProviderError(
                AIErrorCode.INVALID_RESPONSE,
                "OpenAI-compatible response missing choices[0].",
                retryable=False,
                status_code=status,
            )
        ch0 = choices[0]
        msg = ch0.get("message")
        if not isinstance(msg, dict):
            raise LLMProviderError(
                AIErrorCode.INVALID_RESPONSE,
                "OpenAI-compatible response missing choices[0].message.",
                retryable=False,
                status_code=status,
            )
        refusal = msg.get("refusal")
        content = msg.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise LLMProviderError(
                AIErrorCode.INVALID_RESPONSE,
                "OpenAI-compatible choices[0].message.content must be a string or null.",
                retryable=False,
                status_code=status,
            )
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        p_tok = usage.get("prompt_tokens")
        c_tok = usage.get("completion_tokens")
        t_tok = usage.get("total_tokens")
        c_details = usage.get("completion_tokens_details")
        r_tok = c_details.get("reasoning_tokens") if isinstance(c_details, dict) else None
        finish_reason = ch0.get("finish_reason")

        return ProviderGenerationResult(
            raw_text=content,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            refusal_reason=str(refusal) if isinstance(refusal, str) and refusal.strip() else None,
            provider_prompt_tokens=int(p_tok) if isinstance(p_tok, int) and p_tok >= 0 else None,
            provider_completion_tokens=int(c_tok) if isinstance(c_tok, int) and c_tok >= 0 else None,
            provider_total_tokens=int(t_tok) if isinstance(t_tok, int) and t_tok >= 0 else None,
            provider_reasoning_tokens=int(r_tok) if isinstance(r_tok, int) and r_tok >= 0 else None,
            http_status=status,
            used_structured_mode=structured_mode,
        )


def get_provider_adapter(provider: LLMProviderKind) -> BaseLLMProviderAdapter:
    if provider == LLMProviderKind.OLLAMA:
        return OllamaProviderAdapter()
    if provider == LLMProviderKind.OPENAI_COMPATIBLE:
        return OpenAICompatibleProviderAdapter()
    raise ValueError(f"Unsupported provider: {provider}")
