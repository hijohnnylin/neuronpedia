import { NextRequest } from 'next/server';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  assertUserCanAccessModelAndSource: vi.fn(),
  getActivationsTopKByToken: vi.fn(),
}));

vi.mock('@/lib/db/neuron', () => ({ getNeuronsForTopkSearcherExplanationOnly: vi.fn() }));
vi.mock('@/lib/db/user', () => ({
  getAuthenticatedUserFromApiKey: vi.fn(),
  getUserById: vi.fn(),
  makeAuthedUserFromSessionOrReturnNull: vi.fn(async () => null),
}));
vi.mock('@/lib/db/userCanAccess', () => ({
  assertUserCanAccessModelAndSource: mocks.assertUserCanAccessModelAndSource,
}));
vi.mock('@/lib/utils/inference', () => ({ getActivationsTopKByToken: mocks.getActivationsTopKByToken }));

import { ApiError, notFound } from '@/lib/api-error';
import { POST } from './route';

const postRaw = (body: string) =>
  POST(new NextRequest('http://localhost/api/search-topk-by-token', { method: 'POST', body }));

const post = (body: object) => postRaw(JSON.stringify(body));

const validBody = { modelId: 'gpt2-small', source: '6-res-jb', text: 'hello' };

describe('POST /api/search-topk-by-token', () => {
  beforeEach(() => {
    mocks.assertUserCanAccessModelAndSource.mockReset();
    mocks.getActivationsTopKByToken.mockReset();
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'warn').mockImplementation(() => {});
  });

  it('returns 404 with the reason for a model or source the caller cannot access', async () => {
    mocks.assertUserCanAccessModelAndSource.mockRejectedValue(notFound('Not available.'));
    const res = await post({ ...validBody, source: 'no-such-source' });
    expect(res.status).toBe(404);
    expect((await res.json()).message).toBe('Not available.');
    expect(mocks.getActivationsTopKByToken).not.toHaveBeenCalled();
  });

  it('returns 400 for a body that is not valid JSON', async () => {
    const res = await postRaw('{"modelId": ');
    expect(res.status).toBe(400);
    expect((await res.json()).message).toContain('Request body is not valid JSON');
  });

  it('answers our own inference deadline as a 503 with Retry-After', async () => {
    mocks.getActivationsTopKByToken.mockRejectedValue(
      new ApiError(503, 'The inference server is busy. Please retry shortly.', { retryAfterSeconds: 10 }),
    );
    const res = await post(validBody);
    expect(res.status).toBe(503);
    expect(res.headers.get('Retry-After')).toBe('10');
    expect((await res.json()).message).toBe('The inference server is busy. Please retry shortly.');
  });
});
