import { frontendEnv } from '@/lib/env';

export class KesslerApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly isNetworkError: boolean;
  readonly isRateLimited: boolean;
  readonly isValidationError: boolean;
  readonly isServiceUnavailable: boolean;
  readonly isMalformedResponse: boolean;

  constructor(params: {
    message: string;
    status?: number;
    detail?: string;
    isNetworkError?: boolean;
    isMalformedResponse?: boolean;
  }) {
    super(params.message);
    this.name = 'KesslerApiError';
    this.status = params.status ?? 0;
    this.detail = params.detail ?? params.message;
    this.isNetworkError = Boolean(params.isNetworkError);
    this.isRateLimited = this.status === 429;
    this.isValidationError = this.status === 422;
    this.isServiceUnavailable = this.status === 503;
    this.isMalformedResponse = Boolean(params.isMalformedResponse);
  }
}

function extractErrorDetail(payload: unknown, fallback: string): string {
  if (typeof payload === 'string' && payload.trim()) return payload;
  if (payload && typeof payload === 'object') {
    const rec = payload as Record<string, unknown>;
    if (typeof rec.detail === 'string') return rec.detail;
    if (rec.detail && typeof rec.detail === 'object') {
      const d = rec.detail as Record<string, unknown>;
      if (typeof d.message === 'string') return d.message;
    }
    if (typeof rec.message === 'string') return rec.message;
  }
  return fallback;
}

export async function apiFetchJson<T>(
  path: string,
  options: {
    signal?: AbortSignal;
    timeoutMs?: number;
    validate?: (data: unknown) => data is T;
  } = {},
): Promise<T> {
  const timeoutMs = options.timeoutMs ?? 15000;
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(new DOMException('Request timed out', 'TimeoutError')), timeoutMs);

  const onExternalAbort = () => controller.abort(options.signal?.reason);
  if (options.signal) {
    if (options.signal.aborted) {
      window.clearTimeout(timeoutId);
      throw new DOMException('Aborted', 'AbortError');
    }
    options.signal.addEventListener('abort', onExternalAbort, { once: true });
  }

  const url = `${frontendEnv.apiBaseUrl}${path}`;
  try {
    const res = await fetch(url, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal: controller.signal,
    });

    const text = await res.text();
    let parsed: unknown = null;
    if (text) {
      try {
        parsed = JSON.parse(text);
      } catch {
        throw new KesslerApiError({
          message: `Malformed JSON response from ${path}`,
          status: res.status,
          isMalformedResponse: true,
        });
      }
    }

    if (!res.ok) {
      const detail = extractErrorDetail(parsed, `HTTP ${res.status} from ${path}`);
      throw new KesslerApiError({
        message: detail,
        status: res.status,
        detail,
      });
    }

    if (options.validate && !options.validate(parsed)) {
      throw new KesslerApiError({
        message: `Incompatible response schema from ${path}`,
        status: res.status,
        isMalformedResponse: true,
      });
    }

    return parsed as T;
  } catch (err) {
    if (err instanceof KesslerApiError) throw err;
    if (err instanceof DOMException && err.name === 'AbortError') throw err;
    const msg = err instanceof Error ? err.message : 'Backend connection failed';
    throw new KesslerApiError({
      message: msg,
      status: 0,
      isNetworkError: true,
    });
  } finally {
    window.clearTimeout(timeoutId);
    options.signal?.removeEventListener('abort', onExternalAbort);
  }
}
