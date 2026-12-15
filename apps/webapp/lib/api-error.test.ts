import { beforeEach, describe, expect, it, vi } from 'vitest';

const { captureException } = vi.hoisted(() => ({ captureException: vi.fn() }));
vi.mock('@sentry/nextjs', () => ({ captureException }));

import { ApiError, rejectMalformedJsonAsBadRequest, toErrorResponse } from './api-error';
import { InferenceServerError } from './utils/inference-error';

beforeEach(() => {
  captureException.mockReset();
  vi.spyOn(console, 'error').mockImplementation(() => {});
  vi.spyOn(console, 'warn').mockImplementation(() => {});
});

describe('toErrorResponse for inference errors', () => {
  it('passes an inference 400 through with its message and does not report it', async () => {
    const response = toErrorResponse(new InferenceServerError(400, 'Text too long: 402 tokens, max is 200'));

    expect(response.status).toBe(400);
    expect(await response.json()).toMatchObject({ error: 'Text too long: 402 tokens, max is 200' });
    expect(captureException).not.toHaveBeenCalled();
  });

  it('passes a busy inference server through as 429', async () => {
    const response = toErrorResponse(new InferenceServerError(429, 'Server busy'));

    expect(response.status).toBe(429);
    expect(captureException).not.toHaveBeenCalled();
  });

  it('keeps any other inference status an opaque, reported 500', async () => {
    const response = toErrorResponse(new InferenceServerError(422, 'body -> feature -> index: str type expected'));

    expect(response.status).toBe(500);
    expect((await response.json()).error).not.toContain('index');
    expect(captureException).toHaveBeenCalledOnce();
  });
});

describe('toErrorResponse for capacity refusals', () => {
  it('does not report a busy ApiError, and sends its Retry-After', async () => {
    const response = toErrorResponse(new ApiError(503, 'The inference server is busy.', { retryAfterSeconds: 10 }));

    expect(response.status).toBe(503);
    expect(response.headers.get('Retry-After')).toBe('10');
    expect(captureException).not.toHaveBeenCalled();
  });

  it('does not report an inference 503 that carries Retry-After', () => {
    const response = toErrorResponse(new InferenceServerError(503, 'The server is at capacity', 10));

    expect(response.status).toBe(503);
    expect(response.headers.get('Retry-After')).toBe('10');
    expect(captureException).not.toHaveBeenCalled();
  });

  it('recognizes a slot timeout from a pod that predates Retry-After', () => {
    const response = toErrorResponse(new InferenceServerError(503, 'Request timed out waiting for a slot'));

    expect(response.status).toBe(503);
    expect(response.headers.get('Retry-After')).toBeNull();
    expect(captureException).not.toHaveBeenCalled();
  });

  it('still reports an inference 503 that is a real fault, such as an OOM', () => {
    const response = toErrorResponse(new InferenceServerError(503, 'The server ran out of GPU memory'));

    expect(response.status).toBe(503);
    expect(captureException).toHaveBeenCalledOnce();
  });

  it('still reports a 503 ApiError without Retry-After', () => {
    toErrorResponse(new ApiError(503, 'Maintenance'));

    expect(captureException).toHaveBeenCalledOnce();
  });

  it('does not attach Retry-After to a status that is not a retry signal', () => {
    const response = toErrorResponse(new InferenceServerError(500, 'boom', 10));

    expect(response.status).toBe(500);
    expect(response.headers.get('Retry-After')).toBeNull();
  });
});

describe('rejectMalformedJsonAsBadRequest', () => {
  const post = (body: string) => new Request('https://example.com/api/steer', { method: 'POST', body });

  it('turns a body that is not valid JSON into an unreported 400 that says so', async () => {
    const request = post('{"modelId": "gpt2-small" "prompt": "hi"}');
    rejectMalformedJsonAsBadRequest(request);

    const error = await request.json().catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);

    const response = toErrorResponse(error);
    expect(response.status).toBe(400);
    expect((await response.json()).error).toMatch(/^Request body is not valid JSON/);
    expect(captureException).not.toHaveBeenCalled();
  });

  it('leaves a valid body untouched', async () => {
    const request = post('{"modelId": "gpt2-small"}');
    rejectMalformedJsonAsBadRequest(request);

    expect(await request.json()).toEqual({ modelId: 'gpt2-small' });
  });
});
