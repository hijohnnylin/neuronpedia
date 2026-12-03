import { ApiError } from '@/lib/api-error';
import { prisma } from '@/lib/db';
import { ComputeService, Prisma } from '@prisma/client';
import {
  AUTOINTERP_SERVER_SECRET,
  GRAPH_SERVER_SECRET,
  INFERENCE_HOST_OVERRIDES,
  INFERENCE_SERVER_SECRET,
  LOCALHOST_GRAPH_HOST,
  LOCALHOST_INFERENCE_HOST,
  LOCALHOST_NLA_HOST,
  NLA_SERVER_SECRET,
  SPARSITY_SERVER_SECRET,
  USE_LOCALHOST_GRAPH,
  USE_LOCALHOST_INFERENCE,
  USE_LOCALHOST_NLA,
} from '../env';
import { getSourceSetNameFromSource } from '../utils/source';
import { AuthenticatedUser } from '../with-user';
import { userCanAccessModelAndSourceSet } from './userCanAccess';

/**
 * Ceiling on one attempt, per service, so a host that accepts the connection
 * and then hangs is abandoned while there is still budget to try another.
 * Without this the request occupies the serverless function until the platform
 * kills it, and the remaining hosts are never reached.
 *
 * Sized to the work, not to taste: building an attribution graph is minutes of
 * GPU time, an NLA pass is seconds. A caller with a tighter or looser bound
 * should pass `timeoutMs` rather than moving these.
 *
 * Only the services that actually reach `computeFetch` are listed. Inference does not — it
 * streams, so it resolves a URL and fetches directly — and an entry for it here read as though
 * jlens and steering were covered by a 60s cap when nothing bounded them at all. Their
 * deadlines live beside those calls, in `lib/utils/inference.ts`.
 */
const ATTEMPT_TIMEOUT_MS: Partial<Record<ComputeService, number>> = {
  [ComputeService.GRAPH]: 300_000,
  [ComputeService.NLA]: 90_000,
};

/** For a service with no entry above, i.e. one that has just acquired its first caller. */
const DEFAULT_ATTEMPT_TIMEOUT_MS = 60_000;

// Resolution is a join across three or four tables and the answer rarely
// changes, so hold it briefly per serverless instance.
const CACHE_TTL_MS = 30_000;

/**
 * Nothing registered serves the target. This is an expected state (a source whose pod is
 * down or not yet launched), so it is a 404 the route wrapper renders, not a Sentry error.
 */
export class NoComputeHostError extends ApiError {
  constructor(target: ResolveTarget) {
    super(
      404,
      `No ${target.service} host available for model "${target.modelId}"` +
        (target.sourceId ? ` source "${target.sourceId}"` : '') +
        (target.sourceSetName ? ` source set "${target.sourceSetName}"` : '') +
        (target.nlaSourceId ? ` NLA source "${target.nlaSourceId}"` : ''),
    );
    this.name = 'NoComputeHostError';
  }
}

/**
 * What the caller needs a host for.
 *
 * For INFERENCE, `sourceId` and `sourceSetName` narrow to hosts linked to the
 * matching SAE; none is returned when no host lists it. Passing neither asks
 * for any host serving the model,
 * which is what jlens, steering and the assistant axis want.
 */
export type ResolveTarget = {
  service: ComputeService;
  modelId: string;
  sourceId?: string;
  sourceSetName?: string;
  nlaSourceId?: string;
  user?: AuthenticatedUser | null;
};

type CachedHost = { hostUrl: string };

const cache = new Map<string, { hosts: CachedHost[]; expiresAt: number }>();

const cacheKey = (target: ResolveTarget) =>
  [target.service, target.modelId, target.sourceId ?? '', target.sourceSetName ?? '', target.nlaSourceId ?? ''].join(
    '\u0000',
  );

const SERVICE_SECRETS: Record<ComputeService, string> = {
  INFERENCE: INFERENCE_SERVER_SECRET,
  GRAPH: GRAPH_SERVER_SECRET,
  NLA: NLA_SERVER_SECRET,
  AUTOINTERP: AUTOINTERP_SERVER_SECRET,
  SPARSITY: SPARSITY_SERVER_SECRET,
};

export const computeHeaders = (service: ComputeService, extra?: HeadersInit): Headers => {
  const headers = new Headers({ 'Content-Type': 'application/json' });
  const secret = SERVICE_SECRETS[service];
  if (secret) {
    headers.set('X-SECRET-KEY', secret);
  }
  if (extra) {
    new Headers(extra).forEach((value, key) => headers.set(key, value));
  }
  return headers;
};

function shuffleInPlace<T>(arr: T[]): T[] {
  for (let i = arr.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

/**
 * Candidate URLs in random order, so load spreads instead of piling onto
 * whichever row the database returned first.
 *
 * There is no health ranking. `computeFetch` fails over within a request, and
 * a host that is down refuses connections cheaply, so remembering the failure
 * between requests would only save that cheap retry on a fraction of traffic.
 */
function orderHosts(hosts: CachedHost[]): string[] {
  return [...new Set(shuffleInPlace([...hosts]).map((host) => host.hostUrl))];
}

function buildWhere(target: ResolveTarget): Prisma.ComputeHostWhereInput {
  const base: Prisma.ComputeHostWhereInput = {
    service: target.service,
    modelId: target.modelId,
  };

  if (target.nlaSourceId) {
    return { ...base, nlaSourceId: target.nlaSourceId };
  }
  if (target.sourceSetName) {
    const setLink = {
      sourceSets: { some: { sourceSetName: target.sourceSetName, sourceSetModelId: target.modelId } },
    };
    if (target.service !== ComputeService.INFERENCE) {
      return { ...base, ...setLink };
    }
    // An inference host is linked to the individual sources it loaded, not to
    // the sets they belong to, so a set matches when the host serves any source
    // in it. Registration does also write a direct set link, so accept either:
    // the rows carried over from the pre-registry tables have only the source
    // side, and matching on the set link alone would miss them.
    return {
      ...base,
      OR: [
        setLink,
        { sources: { some: { sourceModelId: target.modelId, source: { setName: target.sourceSetName } } } },
      ],
    };
  }
  if (target.sourceId) {
    return { ...base, sources: { some: { sourceId: target.sourceId, sourceModelId: target.modelId } } };
  }
  return base;
}

// A source-specific lookup matches only hosts linked to that source. A host with no
// source links serves the model without SAEs (lens, steering, raw activations), so
// it is not a fallback: an SAE request sent there fails inside the pod.
async function queryHosts(target: ResolveTarget): Promise<CachedHost[]> {
  return prisma.computeHost.findMany({ where: buildWhere(target), select: { hostUrl: true } });
}

async function assertCanAccess(target: ResolveTarget): Promise<boolean> {
  const sourceSetName = target.sourceSetName ?? (target.sourceId ? getSourceSetNameFromSource(target.sourceId) : null);
  if (!sourceSetName) {
    return true;
  }
  return userCanAccessModelAndSourceSet(target.modelId, sourceSetName, target.user ?? null, true);
}

/** The local server set by a USE_LOCALHOST_* flag for this service, if any. */
function localhostHost(service: ComputeService): string | undefined {
  if (service === ComputeService.INFERENCE && USE_LOCALHOST_INFERENCE) {
    return LOCALHOST_INFERENCE_HOST;
  }
  if (service === ComputeService.GRAPH && USE_LOCALHOST_GRAPH) {
    return LOCALHOST_GRAPH_HOST;
  }
  if (service === ComputeService.NLA && USE_LOCALHOST_NLA) {
    return LOCALHOST_NLA_HOST;
  }
  return undefined;
}

/**
 * Base URLs for the given target, best candidate first. Empty when the caller
 * cannot see the source set, or when nothing is registered.
 */
export async function resolveHosts(target: ResolveTarget): Promise<string[]> {
  if (!(await assertCanAccess(target))) {
    return [];
  }
  const localhost = localhostHost(target.service);
  if (localhost) {
    return [localhost];
  }
  const override = target.service === ComputeService.INFERENCE ? INFERENCE_HOST_OVERRIDES[target.modelId] : undefined;
  if (override) {
    return [override];
  }

  const key = cacheKey(target);
  const cached = cache.get(key);
  if (cached && cached.expiresAt > Date.now()) {
    return orderHosts(cached.hosts);
  }

  const hosts = await queryHosts(target);
  cache.set(key, { hosts, expiresAt: Date.now() + CACHE_TTL_MS });
  return orderHosts(hosts);
}

/** The single best host. Throws when there is none. */
export async function resolveHost(target: ResolveTarget): Promise<string> {
  const hosts = await resolveHosts(target);
  if (hosts.length === 0) {
    throw new NoComputeHostError(target);
  }
  return hosts[0];
}

/**
 * Whether a failed request says anything about the host.
 *
 * A 422 for a malformed body means the same on every host, so retrying is both
 * pointless and a good way to mark a whole healthy fleet as sick. Only statuses
 * that describe the server's own condition count.
 */
const isHostFault = (status: number) => status >= 500 || status === 408 || status === 429;

/**
 * A 404 the host's own server never wrote.
 *
 * Every compute server is FastAPI, whose 404s (an unknown route, a missing
 * resource) are JSON. A 404 with no JSON body comes from the gateway in front
 * of it instead: RunPod's proxy answers that way for a pod that has been
 * terminated or whose port is not up yet, without the request reaching any
 * server. That says the host is gone, not that the request was wrong, so it
 * fails over like a 5xx.
 */
const isGatewayNotFound = (res: Response) =>
  res.status === 404 && !(res.headers.get('content-type') ?? '').includes('application/json');

/** Aborts after `ms`, like AbortSignal.timeout, unless `clear()` runs first. */
const headersDeadline = (ms: number) => {
  const controller = new AbortController();
  const timer = setTimeout(
    () => controller.abort(new DOMException(`The operation timed out after ${ms}ms`, 'TimeoutError')),
    ms,
  );
  return { signal: controller.signal, clear: () => clearTimeout(timer) };
};

/**
 * Fetch from a compute host, failing over across every candidate.
 *
 * A 2xx returns immediately. A 5xx, 408, 429, a gateway's 404 (see
 * isGatewayNotFound) or a thrown error moves on to the next host. Any other 4xx is the caller's fault and is returned as-is, since
 * no other host would answer differently.
 *
 * When every host has been tried, the last response is returned so the caller
 * can forward upstream semantics such as 429 or 503; if no host responded at
 * all, the last error is thrown.
 *
 * Each attempt is capped by `timeoutMs`, defaulting to the service's entry in
 * ATTEMPT_TIMEOUT_MS. An attempt that times out counts as a host fault. An
 * abort from the caller's own signal does not: the client has gone, so another
 * host would only burn more GPU time on an answer nobody will read.
 *
 * With `streaming`, the cap applies only until the response headers arrive. A
 * streamed body can run longer than one attempt, and the cap would cut it off.
 *
 * `init.body` must be replayable across attempts, so a string or a Uint8Array
 * rather than a ReadableStream.
 */
export async function computeFetch(
  target: ResolveTarget,
  path: string,
  init: Omit<RequestInit, 'headers'> & { headers?: HeadersInit; timeoutMs?: number; streaming?: boolean } = {},
): Promise<Response> {
  const hosts = await resolveHosts(target);
  if (hosts.length === 0) {
    throw new NoComputeHostError(target);
  }

  const {
    timeoutMs = ATTEMPT_TIMEOUT_MS[target.service] ?? DEFAULT_ATTEMPT_TIMEOUT_MS,
    signal: callerSignal,
    streaming = false,
    ...rest
  } = init;
  const fetchInit: RequestInit = { ...rest, headers: computeHeaders(target.service, init.headers) };

  let lastResponse: Response | null = null;
  let lastError: unknown = null;

  const releaseLast = async () => {
    if (lastResponse?.body) {
      await lastResponse.body.cancel().catch(() => undefined);
    }
  };

  for (let i = 0; i < hosts.length; i += 1) {
    const hostUrl = hosts[i];
    const url = `${hostUrl}${path}`;
    const deadline = streaming ? headersDeadline(timeoutMs) : { signal: AbortSignal.timeout(timeoutMs), clear() {} };
    const attemptTimeout = deadline.signal;
    try {
      // eslint-disable-next-line no-await-in-loop
      const res = await fetch(url, {
        ...fetchInit,
        signal: callerSignal ? AbortSignal.any([callerSignal, attemptTimeout]) : attemptTimeout,
      }).finally(deadline.clear);
      if (res.ok || (!isHostFault(res.status) && !isGatewayNotFound(res))) {
        // eslint-disable-next-line no-await-in-loop
        await releaseLast();
        return res;
      }
      // eslint-disable-next-line no-await-in-loop
      await releaseLast();
      lastResponse = res;
      console.warn(`[computeFetch] ${url} -> ${res.status}; ${hosts.length - i - 1} host(s) remaining`);
    } catch (err) {
      if (callerSignal?.aborted) {
        throw err;
      }
      lastError = err;
      const why = attemptTimeout.aborted ? `timed out after ${timeoutMs}ms` : `threw: ${err}`;
      console.warn(`[computeFetch] ${url} ${why}; ${hosts.length - i - 1} host(s) remaining`);
    }
  }

  if (lastResponse) {
    return lastResponse;
  }
  throw lastError instanceof Error ? lastError : new Error(`All ${target.service} hosts unreachable`);
}
