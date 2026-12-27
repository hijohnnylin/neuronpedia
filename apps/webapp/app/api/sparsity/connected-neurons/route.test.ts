import { NextRequest } from 'next/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  fetch: vi.fn(),
  assertUserCanAccessModel: vi.fn(),
  explanationFindMany: vi.fn(),
  userFromApiKey: vi.fn(),
  userFromSession: vi.fn(),
  captureException: vi.fn(),
}));

vi.mock('@/lib/db', () => ({
  prisma: {
    explanation: { findMany: mocks.explanationFindMany },
  },
}));
vi.mock('@/lib/db/userCanAccess', () => ({
  assertUserCanAccessModel: mocks.assertUserCanAccessModel,
}));
vi.mock('@/lib/db/user', () => ({
  getAuthenticatedUserFromApiKey: mocks.userFromApiKey,
  getUserById: vi.fn(),
  makeAuthedUserFromSessionOrReturnNull: mocks.userFromSession,
}));
vi.mock('@sentry/nextjs', () => ({ captureException: mocks.captureException }));

import { ApiError } from '@/lib/api-error';
import { GET } from './route';

const VALID_QUERY = 'modelId=evidence-private-model&layer=0&index=5';

function get(query = VALID_QUERY, headers?: HeadersInit) {
  return GET(
    new NextRequest(`http://localhost/api/sparsity/connected-neurons?${query}`, {
      headers,
    }),
  );
}

function traceOk() {
  return {
    ok: true,
    status: 200,
    json: async () => ({ layer: 0, neuron: 5, trace_forward: [], trace_backward: [] }),
  };
}

beforeEach(() => {
  mocks.fetch.mockReset();
  mocks.assertUserCanAccessModel.mockReset();
  mocks.explanationFindMany.mockReset();
  mocks.userFromApiKey.mockReset();
  mocks.userFromSession.mockReset();
  mocks.captureException.mockReset();
  // Anonymous by default (no session, no API key).
  mocks.userFromSession.mockResolvedValue(null);
  mocks.userFromApiKey.mockResolvedValue({ id: 'user-1', name: 'api-key-user' });
  mocks.assertUserCanAccessModel.mockResolvedValue(true);
  mocks.explanationFindMany.mockResolvedValue([]);
  mocks.fetch.mockResolvedValue(traceOk());
  vi.stubGlobal('fetch', mocks.fetch);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('GET /api/sparsity/connected-neurons parameter validation', () => {
  it('returns 400 without touching the database or the sparsity server when params are missing', async () => {
    const res = await get('layer=0&index=5');
    expect(res.status).toBe(400);
    expect(mocks.assertUserCanAccessModel).not.toHaveBeenCalled();
    expect(mocks.fetch).not.toHaveBeenCalled();
  });

  it('returns 400 for a non-integer layer', async () => {
    const res = await get('modelId=evidence-private-model&layer=x&index=5');
    expect(res.status).toBe(400);
    expect(mocks.fetch).not.toHaveBeenCalled();
  });
});

describe('GET /api/sparsity/connected-neurons access control', () => {
  it('returns 404 to a caller without access, without calling the sparsity server', async () => {
    mocks.assertUserCanAccessModel.mockRejectedValue(
      new ApiError(404, 'The model, source, or feature you specified is not available.'),
    );
    const res = await get();
    expect(res.status).toBe(404);
    expect(mocks.fetch).not.toHaveBeenCalled();
    expect(mocks.assertUserCanAccessModel).toHaveBeenCalledWith('evidence-private-model', null);
  });

  it('passes the API-key user to the access check when x-api-key is present', async () => {
    const res = await get(VALID_QUERY, { 'x-api-key': 'test-key' });
    expect(res.status).toBe(200);
    expect(mocks.assertUserCanAccessModel).toHaveBeenCalledWith('evidence-private-model', {
      id: 'user-1',
      name: 'api-key-user',
    });
  });
});

describe('GET /api/sparsity/connected-neurons upstream behavior', () => {
  it('bounds the sparsity fetch with an AbortSignal timeout', async () => {
    const res = await get();
    expect(res.status).toBe(200);
    expect(mocks.fetch).toHaveBeenCalledOnce();
    const init = mocks.fetch.mock.calls[0][1];
    expect(init.signal).toBeInstanceOf(AbortSignal);
  });

  it('returns 502 when the sparsity server is unreachable', async () => {
    mocks.fetch.mockRejectedValue(new Error('fetch failed'));
    const res = await get();
    expect(res.status).toBe(502);
    const body = await res.json();
    expect(body.error).toBe('The sparsity service is unavailable. Please try again shortly.');
    expect(mocks.captureException).toHaveBeenCalledOnce();
  });

  it('preserves the sparsity server status and error text when it responds with an error', async () => {
    mocks.fetch.mockResolvedValue({ ok: false, status: 503, text: async () => 'model not loaded' });
    const res = await get();
    expect(res.status).toBe(503);
    const body = await res.json();
    expect(body.error).toContain('503');
    expect(body.error).toContain('model not loaded');
  });
});
