import { beforeEach, describe, expect, it, vi } from 'vitest';

// vi.mock is hoisted above the imports, so its factory can only close over
// values created by vi.hoisted.
const { resolveHost, getTransformerLensModelIdIfExists } = vi.hoisted(() => ({
  resolveHost: vi.fn(),
  getTransformerLensModelIdIfExists: vi.fn(),
}));

vi.mock('../db/compute-host', () => ({
  resolveHost,
  resolveHosts: vi.fn(),
  NoComputeHostError: class NoComputeHostError extends Error {},
}));
vi.mock('@/lib/db/model', () => ({ getTransformerLensModelIdIfExists }));
vi.mock('@/lib/db/neuron', () => ({ getNeuronOnly: vi.fn() }));
vi.mock('../env', () => ({ INFERENCE_SERVER_SECRET: 'test-secret' }));

import { ApiError } from '@/lib/api-error';
import {
  INFERENCE_BUSY_RETRY_AFTER_SECONDS,
  INFERENCE_REQUEST_TIMEOUT_MS,
  runInferenceActivationSource,
  tokenizeText,
} from './inference';
import { InferenceServerError } from './inference-error';

type Sent = { url: string; body: Record<string, unknown> };

let sent: Sent[] = [];

/** Install a fetch, as the typed client calls it, that answers every request with `answer`. */
const answerWith = (answer: (signal?: AbortSignal | null) => Promise<Response>) => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (request: Request, init?: RequestInit) => {
      sent.push({ url: request.url, body: await request.clone().json() });
      return answer(init?.signal);
    }),
  );
};

const json = (body: unknown, status = 200, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json', ...headers } });

/** A response that never arrives, and rejects the way undici does when the signal fires. */
const silent = (signal?: AbortSignal | null) =>
  new Promise<Response>((_, reject) => {
    signal?.addEventListener('abort', () => reject(signal.reason));
  });

const runSource = () => runInferenceActivationSource('gpt2-small', '6-res-jb', ['hello'], null, 8);

beforeEach(() => {
  sent = [];
  resolveHost.mockReset().mockResolvedValue('https://pod');
  getTransformerLensModelIdIfExists.mockReset().mockResolvedValue('gpt2');
});

describe('runInferenceActivationSource', () => {
  it('returns the payload itself on success', async () => {
    const payload = { results: [{ tokens: ['<bos>', 'hello'], activeFeatures: { '3': [[1, 0.5]] } }] };
    answerWith(async () => json(payload));

    await expect(runSource()).resolves.toEqual(payload);
    expect(sent).toEqual([
      {
        url: 'https://pod/v1/activation/source',
        body: { prompts: ['hello'], model: 'gpt2', source: '6-res-jb', topK: 8 },
      },
    ]);
  });

  it('throws an inference 400 with its message rather than returning it as data', async () => {
    answerWith(async () => json({ error: 'Batch size 5 exceeds maximum of 4' }, 400));

    const error = await runSource().catch((e: unknown) => e);
    expect(error).toBeInstanceOf(InferenceServerError);
    expect(error).toMatchObject({ status: 400, message: 'Batch size 5 exceeds maximum of 4' });
  });

  it("carries a capacity 503's Retry-After", async () => {
    answerWith(async () => json({ error: 'The server is at capacity' }, 503, { 'Retry-After': '10' }));

    await expect(runSource()).rejects.toMatchObject({ status: 503, retryAfterSeconds: 10 });
  });

  it('turns our own deadline into a retryable 503, not a 500', async () => {
    // `AbortSignal.timeout` runs on a native timer that fake timers do not reach, so stand in
    // a controller driven by `setTimeout`, which they do.
    vi.useFakeTimers();
    const timeoutSpy = vi.spyOn(AbortSignal, 'timeout').mockImplementation((ms) => {
      const controller = new AbortController();
      setTimeout(() => controller.abort(new DOMException(`timed out after ${ms}ms`, 'TimeoutError')), Number(ms));
      return controller.signal;
    });
    answerWith(silent);

    const pending = runSource();
    pending.catch(() => {}); // asserted below
    await vi.advanceTimersByTimeAsync(INFERENCE_REQUEST_TIMEOUT_MS + 1);

    const error = await pending.catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({
      status: 503,
      message: 'The inference server is busy. Please retry shortly.',
      retryAfterSeconds: INFERENCE_BUSY_RETRY_AFTER_SECONDS,
    });
    timeoutSpy.mockRestore();
    vi.useRealTimers();
  });

  it('leaves a transport failure that is not our deadline alone', async () => {
    answerWith(async () => {
      throw new TypeError('fetch failed');
    });

    await expect(runSource()).rejects.toThrow('fetch failed');
  });
});

describe('tokenizeText', () => {
  it('returns the payload itself on success', async () => {
    const payload = { tokens: [1, 2], tokenStrings: ['a', 'b'], prependBos: true };
    answerWith(async () => json(payload));

    await expect(tokenizeText('gpt2-small', 'ab', true)).resolves.toEqual(payload);
    expect(sent[0].url).toBe('https://pod/v1/tokenize');
  });

  it('throws on an inference error', async () => {
    answerWith(async () => json({ error: 'boom' }, 500));

    await expect(tokenizeText('gpt2-small', 'ab', true)).rejects.toMatchObject({ status: 500, message: 'boom' });
  });
});
