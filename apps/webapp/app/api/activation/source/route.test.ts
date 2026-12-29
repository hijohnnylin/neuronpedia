import { NextRequest } from 'next/server';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const { runInferenceActivationSource, captureException, assertUserCanAccessModelAndSourceSet } = vi.hoisted(() => ({
  assertUserCanAccessModelAndSourceSet: vi.fn(),
  runInferenceActivationSource: vi.fn(),
  captureException: vi.fn(),
}));

vi.mock('@sentry/nextjs', () => ({ captureException }));
vi.mock('@/lib/db/userCanAccess', () => ({ assertUserCanAccessModelAndSourceSet }));
vi.mock('@/lib/utils/inference', () => ({ runInferenceActivationSource }));
// The real wrapper resolves the user from the database. Keep only its error handling, which is
// the part under test: whatever escapes the handler goes through `toErrorResponse`.
vi.mock('@/lib/with-user', async () => {
  const { toErrorResponse } = await import('@/lib/api-error');
  return {
    withOptionalUser:
      (handler: (request: NextRequest & { user: null }) => Promise<Response>) => async (request: NextRequest) => {
        try {
          return await handler(Object.assign(request, { user: null }));
        } catch (error) {
          return toErrorResponse(error, request);
        }
      },
  };
});

import { ApiError } from '@/lib/api-error';
import { InferenceServerError } from '@/lib/utils/inference-error';
import { POST } from './route';

const post = (body: unknown) =>
  POST(
    new NextRequest('http://localhost/api/activation/source', {
      method: 'POST',
      body: JSON.stringify(body),
      headers: { 'Content-Type': 'application/json' },
    }),
  );

const validBody = { modelId: 'gpt2-small', source: '6-res-jb', customText: 'hello' };

beforeEach(() => {
  runInferenceActivationSource.mockReset();
  captureException.mockReset();
  vi.spyOn(console, 'error').mockImplementation(() => {});
  vi.spyOn(console, 'warn').mockImplementation(() => {});
});

describe('POST /api/activation/source', () => {
  it('keeps the success body byte for byte: { data, response: {} }', async () => {
    const payload = { results: [{ tokens: ['<bos>', 'hello'], activeFeatures: { '3': [[1, 0.5]] } }] };
    runInferenceActivationSource.mockResolvedValue(payload);

    const response = await post(validBody);

    expect(response.status).toBe(200);
    expect(await response.text()).toBe(JSON.stringify({ data: payload, response: {} }));
    expect(runInferenceActivationSource).toHaveBeenCalledWith('gpt2-small', '6-res-jb', ['hello'], null, undefined);
  });

  it('answers an inference 400 as a 400 with its message, not a 200', async () => {
    runInferenceActivationSource.mockRejectedValue(new InferenceServerError(400, 'Text too long'));

    const response = await post(validBody);

    expect(response.status).toBe(400);
    expect(await response.json()).toEqual({ error: 'Text too long', message: 'Text too long' });
    expect(captureException).not.toHaveBeenCalled();
  });

  it('answers our own deadline as a 503 with Retry-After, and does not report it', async () => {
    runInferenceActivationSource.mockRejectedValue(
      new ApiError(503, 'The inference server is busy. Please retry shortly.', { retryAfterSeconds: 10 }),
    );

    const response = await post(validBody);

    expect(response.status).toBe(503);
    expect(response.headers.get('Retry-After')).toBe('10');
    expect((await response.json()).error).toBe('The inference server is busy. Please retry shortly.');
    expect(captureException).not.toHaveBeenCalled();
  });

  it('passes a capacity 503 from inference through with its Retry-After', async () => {
    runInferenceActivationSource.mockRejectedValue(new InferenceServerError(503, 'At capacity', 10));

    const response = await post(validBody);

    expect(response.status).toBe(503);
    expect(response.headers.get('Retry-After')).toBe('10');
    expect(captureException).not.toHaveBeenCalled();
  });

  it('still reports an inference 500, as an opaque 500', async () => {
    runInferenceActivationSource.mockRejectedValue(new InferenceServerError(500, '/srv/app/x.py line 3'));

    const response = await post(validBody);

    expect(response.status).toBe(500);
    expect((await response.json()).error).not.toContain('x.py');
    expect(captureException).toHaveBeenCalledOnce();
  });

  it('returns 404 with the reason for a model or source the caller cannot access', async () => {
    assertUserCanAccessModelAndSourceSet.mockRejectedValueOnce(new ApiError(404, 'Not available.'));

    const response = await post(validBody);

    expect(response.status).toBe(404);
    expect((await response.json()).message).toBe('Not available.');
    expect(runInferenceActivationSource).not.toHaveBeenCalled();
    expect(captureException).not.toHaveBeenCalled();
  });
});
