import { ComputeService } from '@prisma/client';
import { beforeEach, describe, expect, it, vi } from 'vitest';

// vi.mock is hoisted above the imports, so its factory can only close over
// values created by vi.hoisted.
const { findMany, userCanAccessModelAndSourceSet, envState } = vi.hoisted(() => ({
  findMany: vi.fn(),
  userCanAccessModelAndSourceSet: vi.fn(),
  envState: { useLocalhostInference: false, useLocalhostGraph: false, useLocalhostNla: false },
}));

vi.mock('@/lib/db', () => ({ prisma: { computeHost: { findMany } } }));
vi.mock('./userCanAccess', () => ({ userCanAccessModelAndSourceSet }));
// Pinned so the secret assertion does not depend on the runner's environment.
vi.mock('../env', () => ({
  INFERENCE_SERVER_SECRET: 'test-secret',
  GRAPH_SERVER_SECRET: '',
  NLA_SERVER_SECRET: '',
  AUTOINTERP_SERVER_SECRET: '',
  SPARSITY_SERVER_SECRET: '',
  LOCALHOST_INFERENCE_HOST: 'https://local-inference',
  INFERENCE_HOST_OVERRIDES: { 'override-model': 'https://override' },
  get USE_LOCALHOST_INFERENCE() {
    return envState.useLocalhostInference;
  },
  LOCALHOST_GRAPH_HOST: 'https://local-graph',
  get USE_LOCALHOST_GRAPH() {
    return envState.useLocalhostGraph;
  },
  LOCALHOST_NLA_HOST: 'https://local-nla',
  get USE_LOCALHOST_NLA() {
    return envState.useLocalhostNla;
  },
}));

import { ApiError, toErrorResponse } from '../api-error';
import { NoComputeHostError, computeFetch, resolveHost, resolveHosts } from './compute-host';

const host = (hostUrl: string) => ({ hostUrl });

// Each test uses its own model id: the resolver caches by target, so sharing one
// would leak results between tests.
let modelCounter = 0;
const freshModel = () => {
  modelCounter += 1;
  return `model-${modelCounter}`;
};

beforeEach(() => {
  findMany.mockReset();
  userCanAccessModelAndSourceSet.mockReset().mockResolvedValue(true);
  envState.useLocalhostInference = false;
  envState.useLocalhostGraph = false;
  envState.useLocalhostNla = false;
});

describe('resolveHosts', () => {
  it('sends inference to the localhost host, and only inference, when USE_LOCALHOST_INFERENCE is on', async () => {
    envState.useLocalhostInference = true;
    findMany.mockResolvedValue([host('https://registered')]);

    expect(await resolveHosts({ service: ComputeService.INFERENCE, modelId: freshModel() })).toEqual([
      'https://local-inference',
    ]);
    expect(findMany).not.toHaveBeenCalled();
    expect(await resolveHosts({ service: ComputeService.GRAPH, modelId: freshModel() })).toEqual([
      'https://registered',
    ]);
  });

  it('sends graph and NLA to their localhost hosts when their flags are on', async () => {
    envState.useLocalhostGraph = true;
    envState.useLocalhostNla = true;
    findMany.mockResolvedValue([host('https://registered')]);

    expect(await resolveHosts({ service: ComputeService.GRAPH, modelId: freshModel() })).toEqual([
      'https://local-graph',
    ]);
    expect(await resolveHosts({ service: ComputeService.NLA, modelId: freshModel(), nlaSourceId: 'nla-a' })).toEqual([
      'https://local-nla',
    ]);
    expect(findMany).not.toHaveBeenCalled();
    expect(await resolveHosts({ service: ComputeService.INFERENCE, modelId: freshModel() })).toEqual([
      'https://registered',
    ]);
  });

  it('sends inference for an overridden model to its override host, and only inference', async () => {
    findMany.mockResolvedValue([host('https://registered')]);

    expect(await resolveHosts({ service: ComputeService.INFERENCE, modelId: 'override-model' })).toEqual([
      'https://override',
    ]);
    expect(findMany).not.toHaveBeenCalled();
    expect(await resolveHosts({ service: ComputeService.INFERENCE, modelId: freshModel() })).toEqual([
      'https://registered',
    ]);
    expect(await resolveHosts({ service: ComputeService.GRAPH, modelId: 'override-model' })).toEqual([
      'https://registered',
    ]);
  });

  it('offers every registered host, deduplicated', async () => {
    findMany.mockResolvedValue([host('https://a'), host('https://b'), host('https://a')]);

    const hosts = await resolveHosts({ service: ComputeService.INFERENCE, modelId: freshModel() });
    expect(hosts.slice().sort()).toEqual(['https://a', 'https://b']);
  });

  it('matches an NLA host on its single source column', async () => {
    findMany.mockResolvedValue([]);
    const modelId = freshModel();
    await resolveHosts({ service: ComputeService.NLA, modelId, nlaSourceId: 'nla-a' });

    // An NLA process is bound to one source at startup, so this is a column
    // match, not a join.
    expect(findMany.mock.calls[0][0].where).toMatchObject({
      service: ComputeService.NLA,
      modelId,
      nlaSourceId: 'nla-a',
    });
  });

  it('matches a graph host on its source set', async () => {
    findMany.mockResolvedValue([]);
    const modelId = freshModel();
    await resolveHosts({ service: ComputeService.GRAPH, modelId, sourceSetName: 'set' });

    expect(findMany.mock.calls[0][0].where).toMatchObject({
      service: ComputeService.GRAPH,
      modelId,
      sourceSets: { some: { sourceSetName: 'set', sourceSetModelId: modelId } },
    });
  });

  it('matches an inference host on a source set through the sources it serves', async () => {
    findMany.mockResolvedValue([]);
    const modelId = freshModel();
    await resolveHosts({ service: ComputeService.INFERENCE, modelId, sourceSetName: 'gemmascope-res-16k' });

    // Inference hosts are linked per source, so asking only for a set link finds
    // nothing -- which is how every set-name lookup broke against backfilled rows.
    expect(findMany.mock.calls[0][0].where).toMatchObject({
      service: ComputeService.INFERENCE,
      modelId,
      OR: [
        { sourceSets: { some: { sourceSetName: 'gemmascope-res-16k', sourceSetModelId: modelId } } },
        { sources: { some: { sourceModelId: modelId, source: { setName: 'gemmascope-res-16k' } } } },
      ],
    });
  });

  it('matches an inference host on the exact source, not on the model alone', async () => {
    findMany.mockResolvedValue([]);
    const modelId = freshModel();
    await resolveHosts({ service: ComputeService.INFERENCE, modelId, sourceId: '20-gemmascope-res-16k' });

    expect(findMany.mock.calls[0][0].where).toMatchObject({
      service: ComputeService.INFERENCE,
      modelId,
      sources: { some: { sourceId: '20-gemmascope-res-16k', sourceModelId: modelId } },
    });
  });

  it('does not fall back to a host with no source links when nothing serves the source', async () => {
    // A host linked to no sources runs the model without SAEs. Sending it an SAE
    // request fails inside the pod ("Found 0 entries", "Invalid source set").
    findMany.mockResolvedValue([]);

    const hosts = await resolveHosts({
      service: ComputeService.INFERENCE,
      modelId: freshModel(),
      sourceId: '20-gemmascope-res-16k',
    });

    expect(hosts).toEqual([]);
    expect(findMany).toHaveBeenCalledTimes(1);
  });

  it('does not fall back for a source set either', async () => {
    findMany.mockResolvedValue([]);

    const hosts = await resolveHosts({
      service: ComputeService.INFERENCE,
      modelId: freshModel(),
      sourceSetName: 'gemmascope-res-16k',
    });

    expect(hosts).toEqual([]);
    expect(findMany).toHaveBeenCalledTimes(1);
  });

  it('still offers any host for the model when no source is named', async () => {
    findMany.mockResolvedValue([host('https://lens-only')]);
    const modelId = freshModel();

    expect(await resolveHosts({ service: ComputeService.INFERENCE, modelId })).toEqual(['https://lens-only']);
    expect(findMany.mock.calls[0][0].where).toEqual({ service: ComputeService.INFERENCE, modelId });
  });

  it('does not fall back for graph, where an unlinked host is a misconfiguration', async () => {
    findMany.mockResolvedValue([]);

    const hosts = await resolveHosts({
      service: ComputeService.GRAPH,
      modelId: freshModel(),
      sourceSetName: 'set',
    });

    expect(hosts).toEqual([]);
    expect(findMany).toHaveBeenCalledTimes(1);
  });

  it('returns nothing when the user cannot see the source set', async () => {
    userCanAccessModelAndSourceSet.mockResolvedValue(false);

    const hosts = await resolveHosts({
      service: ComputeService.INFERENCE,
      modelId: freshModel(),
      sourceSetName: 'private-set',
    });

    expect(hosts).toEqual([]);
    expect(findMany).not.toHaveBeenCalled();
  });

  it('serves a repeat lookup from cache', async () => {
    findMany.mockResolvedValue([host('https://a')]);
    const modelId = freshModel();

    await resolveHosts({ service: ComputeService.INFERENCE, modelId });
    await resolveHosts({ service: ComputeService.INFERENCE, modelId });

    expect(findMany).toHaveBeenCalledTimes(1);
  });
});

describe('resolveHost with no matching host', () => {
  it('throws a 404 ApiError naming the model and source, which is not reported as a server fault', async () => {
    findMany.mockResolvedValue([]);
    const modelId = freshModel();

    const error = await resolveHost({
      service: ComputeService.INFERENCE,
      modelId,
      sourceId: '20-gemmascope-res-16k',
    }).catch((e) => e);

    expect(error).toBeInstanceOf(NoComputeHostError);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.message).toContain(`model "${modelId}" source "20-gemmascope-res-16k"`);

    const response = toErrorResponse(error);
    expect(response.status).toBe(404);
    expect((await response.json()).message).toBe(error.message);
  });
});

describe('computeFetch', () => {
  const ok = () => new Response('{}', { status: 200 });
  const boom = () => new Response('nope', { status: 503 });

  it('moves to the next host after a failure', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(boom()).mockResolvedValueOnce(ok());
    vi.stubGlobal('fetch', fetchMock);
    findMany.mockResolvedValue([host('https://a'), host('https://b')]);

    const res = await computeFetch({ service: ComputeService.INFERENCE, modelId: freshModel() }, '/v1/x', {
      method: 'POST',
      body: '{}',
    });

    expect(res.status).toBe(200);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it('returns the last upstream response when every host fails', async () => {
    findMany.mockResolvedValue([host('https://a'), host('https://b')]);
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(boom()));

    const res = await computeFetch({ service: ComputeService.INFERENCE, modelId: freshModel() }, '/v1/x');

    // 503 rather than a generic 500, so the caller can tell "busy" from "broken".
    expect(res.status).toBe(503);
  });

  it('throws when no host even responded', async () => {
    findMany.mockResolvedValue([host('https://a')]);
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('ECONNREFUSED')));

    await expect(computeFetch({ service: ComputeService.INFERENCE, modelId: freshModel() }, '/v1/x')).rejects.toThrow(
      'ECONNREFUSED',
    );
  });

  it('returns a client error from the first host without trying the rest', async () => {
    findMany.mockResolvedValue([host('https://a'), host('https://b')]);
    const fetchMock = vi.fn().mockResolvedValue(new Response('bad body', { status: 422 }));
    vi.stubGlobal('fetch', fetchMock);

    const res = await computeFetch({ service: ComputeService.INFERENCE, modelId: freshModel() }, '/v1/x');

    expect(res.status).toBe(422);
    // A malformed request fails the same way everywhere, so retrying it would
    // only mark a healthy fleet as sick.
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("fails over from a gateway's empty 404, which means the pod behind it is gone", async () => {
    findMany.mockResolvedValue([host('https://a'), host('https://b')]);
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response('', { status: 404 }))
      .mockResolvedValueOnce(ok());
    vi.stubGlobal('fetch', fetchMock);

    const res = await computeFetch(
      { service: ComputeService.NLA, modelId: freshModel(), nlaSourceId: 's' },
      '/tokenize',
    );

    expect(res.status).toBe(200);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("returns the server's own JSON 404 without trying the rest", async () => {
    findMany.mockResolvedValue([host('https://a'), host('https://b')]);
    const fetchMock = vi
      .fn()
      .mockResolvedValue(
        new Response('{"detail":"Not Found"}', { status: 404, headers: { 'content-type': 'application/json' } }),
      );
    vi.stubGlobal('fetch', fetchMock);

    const res = await computeFetch({ service: ComputeService.INFERENCE, modelId: freshModel() }, '/v1/x');

    expect(res.status).toBe(404);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('abandons a host that hangs and fails over to the next', async () => {
    findMany.mockResolvedValue([host('https://a'), host('https://b')]);
    const fetchMock = vi
      .fn()
      .mockImplementationOnce(
        (_url: string, init: RequestInit) =>
          new Promise((_resolve, reject) => {
            init.signal?.addEventListener('abort', () => reject((init.signal as AbortSignal).reason));
          }),
      )
      .mockResolvedValueOnce(ok());
    vi.stubGlobal('fetch', fetchMock);

    const res = await computeFetch({ service: ComputeService.INFERENCE, modelId: freshModel() }, '/v1/x', {
      timeoutMs: 20,
    });

    expect(res.status).toBe(200);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it('caps a streamed attempt only until its headers arrive', async () => {
    findMany.mockResolvedValue([host('https://a')]);
    let signal: AbortSignal | undefined;
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(async (_url: string, init: RequestInit) => {
        signal = init.signal ?? undefined;
        return ok();
      }),
    );

    await computeFetch({ service: ComputeService.NLA, modelId: freshModel() }, '/explain', {
      timeoutMs: 20,
      streaming: true,
    });
    await new Promise((resolve) => {
      setTimeout(resolve, 50);
    });

    expect(signal?.aborted).toBe(false);
  });

  it('still caps the body of an attempt that is not streamed', async () => {
    findMany.mockResolvedValue([host('https://a')]);
    let signal: AbortSignal | undefined;
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(async (_url: string, init: RequestInit) => {
        signal = init.signal ?? undefined;
        return ok();
      }),
    );

    await computeFetch({ service: ComputeService.NLA, modelId: freshModel() }, '/explain', { timeoutMs: 20 });
    await new Promise((resolve) => {
      setTimeout(resolve, 50);
    });

    expect(signal?.aborted).toBe(true);
  });

  it('fails over from a streamed attempt whose headers never arrive', async () => {
    findMany.mockResolvedValue([host('https://a'), host('https://b')]);
    const fetchMock = vi
      .fn()
      .mockImplementationOnce(
        (_url: string, init: RequestInit) =>
          new Promise((_resolve, reject) => {
            init.signal?.addEventListener('abort', () => reject((init.signal as AbortSignal).reason));
          }),
      )
      .mockResolvedValueOnce(ok());
    vi.stubGlobal('fetch', fetchMock);

    const res = await computeFetch({ service: ComputeService.NLA, modelId: freshModel() }, '/explain', {
      timeoutMs: 20,
      streaming: true,
    });

    expect(res.status).toBe(200);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it('does not try another host when the caller itself aborts', async () => {
    findMany.mockResolvedValue([host('https://a'), host('https://b')]);
    const controller = new AbortController();
    controller.abort();
    const fetchMock = vi.fn().mockRejectedValue(new DOMException('aborted', 'AbortError'));
    vi.stubGlobal('fetch', fetchMock);

    // The client has gone, so a second host would only burn GPU time on an
    // answer nobody will read.
    await expect(
      computeFetch({ service: ComputeService.INFERENCE, modelId: freshModel() }, '/v1/x', {
        signal: controller.signal,
      }),
    ).rejects.toThrow();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('retries a host that failed on an earlier request', async () => {
    findMany.mockResolvedValue([host('https://flaky')]);
    const fetchMock = vi.fn().mockResolvedValueOnce(boom()).mockResolvedValueOnce(ok());
    vi.stubGlobal('fetch', fetchMock);
    const target = { service: ComputeService.INFERENCE, modelId: freshModel() };

    expect((await computeFetch(target, '/v1/x')).status).toBe(503);
    // No memory of the failure between requests, so the host is tried again
    // straight away rather than sitting out a backoff window.
    expect((await computeFetch(target, '/v1/x')).status).toBe(200);
  });

  it('sends the service secret', async () => {
    findMany.mockResolvedValue([host('https://a')]);
    const fetchMock = vi.fn().mockResolvedValue(ok());
    vi.stubGlobal('fetch', fetchMock);

    await computeFetch({ service: ComputeService.INFERENCE, modelId: freshModel() }, '/v1/x');

    const headers = fetchMock.mock.calls[0][1].headers as Headers;
    expect(headers.get('Content-Type')).toBe('application/json');
    expect(headers.get('X-SECRET-KEY')).toBe('test-secret');
  });
});
