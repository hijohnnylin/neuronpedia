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

  constructor(status: number, message: string) {
    super(message);
    this.name = 'InferenceServerError';
    this.status = status;
  }
}
