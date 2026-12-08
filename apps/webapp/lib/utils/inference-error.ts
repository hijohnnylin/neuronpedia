/**
 * An error the inference server returned, carrying its status and message.
 *
 * Without this the routes collapse every non-2xx into `500 Unknown Error`, which
 * throws away the half of the response that tells the caller what to do — e.g.
 * "this model's tokenizer has no chat template, use /api/steer with a raw prompt".
 *
 * In its own module so `api-error.ts` can import it without an import cycle.
 */
export class InferenceServerError extends Error {
  readonly status: number;

  /**
   * The server's `Retry-After`, in seconds, when it sent one. Inference sends it only with a
   * capacity 503 (queue full, or no slot came free in time), which is how those are told apart
   * from a 503 that is a real fault.
   */
  readonly retryAfterSeconds?: number;

  constructor(status: number, message: string, retryAfterSeconds?: number) {
    super(message);
    this.name = 'InferenceServerError';
    this.status = status;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

/**
 * Seconds from a `Retry-After` header, which may be delta-seconds or an HTTP date. Undefined when
 * absent or unparseable.
 */
export const parseRetryAfterSeconds = (value: string | null | undefined, now = Date.now()): number | undefined => {
  if (!value) {
    return undefined;
  }
  const trimmed = value.trim();
  if (/^\d+(\.\d+)?$/.test(trimmed)) {
    return Math.ceil(Number(trimmed));
  }
  const date = Date.parse(trimmed);
  if (Number.isNaN(date)) {
    return undefined;
  }
  return Math.max(0, Math.ceil((date - now) / 1000));
};
