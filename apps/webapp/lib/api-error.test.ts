import { beforeEach, describe, expect, it, vi } from 'vitest';

const { captureException } = vi.hoisted(() => ({ captureException: vi.fn() }));
vi.mock('@sentry/nextjs', () => ({ captureException }));

import { toErrorResponse } from './api-error';
import { InferenceServerError } from './utils/inference-error';

beforeEach(() => {
  captureException.mockReset();
  vi.spyOn(console, 'error').mockImplementation(() => {});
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
