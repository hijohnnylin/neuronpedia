import * as Sentry from '@sentry/nextjs';
import { NextRequest, NextResponse } from 'next/server';
import { ValidationError } from 'yup';
import { ZodError } from 'zod';
import { InferenceServerError } from './utils/inference-error';

/**
 * The API's error contract, applied centrally by the wrappers in `with-user.ts`.
 *
 * Two rules it exists to enforce.
 *
 * A message only reaches a client if someone wrote it for a client. Everything else becomes a
 * fixed string, because raw exception text carries things we do not want to publish: a prisma
 * error names the source file and line it was thrown from, and an upstream python traceback
 * carries absolute server paths. Constructing an `ApiError` is the act of declaring a message
 * safe, and it is the only way to say anything specific.
 *
 * And every 5xx reaches Sentry. `instrumentation.ts` wires `onRequestError`, which Next.js only
 * calls for errors that *escape* a handler — so catching an error here also means taking over
 * responsibility for reporting it. Handling an error without reporting it is how a route becomes
 * invisible.
 */

const SERVER_FAULT_MESSAGE = 'Something went wrong on our end. The error has been reported.';

const INFERENCE_CALLER_STATUSES = new Set([400, 429, 503]);

// What an inference pod that predates `Retry-After` says when no slot came free in time.
const LEGACY_SLOT_TIMEOUT_MESSAGE = /timed out waiting for a slot/i;

export class ApiError extends Error {
  readonly status: number;

  /** Sent as `Retry-After`. Set on a capacity refusal, which is also what keeps it out of Sentry. */
  readonly retryAfterSeconds?: number;

  constructor(status: number, message: string, options?: { cause?: unknown; retryAfterSeconds?: number }) {
    super(message, options);
    this.name = 'ApiError';
    this.status = status;
    this.retryAfterSeconds = options?.retryAfterSeconds;
  }
}

/** The request was wrong: malformed, missing a field, or out of range. */
export const badRequest = (message: string) => new ApiError(400, message);

/** Authenticated, but not allowed to touch this. */
export const forbidden = (message: string) => new ApiError(403, message);

export const notFound = (message: string) => new ApiError(404, message);

/**
 * A body that is not valid JSON is the caller's mistake, but `request.json()` throws a bare
 * `SyntaxError` for it, which `toErrorResponse` cannot tell apart from one of our own parse
 * failures and so reports as a 500. Wrapping the request's own `json()` marks exactly the
 * body-parse case as a 400, for every wrapped route, without touching their call sites.
 */
export function rejectMalformedJsonAsBadRequest(request: Request) {
  const parseBody = request.json.bind(request);
  // eslint-disable-next-line no-param-reassign
  request.json = async () => {
    try {
      return await parseBody();
    } catch (error) {
      if (error instanceof SyntaxError) {
        throw badRequest(`Request body is not valid JSON: ${error.message}`);
      }
      throw error;
    }
  };
}

/**
 * A service we depend on failed. Ours, not the caller's, so the detail stays in `cause` where
 * only Sentry sees it.
 */
export const upstreamError = (serviceName: string, cause?: unknown) =>
  new ApiError(502, `The ${serviceName} service is unavailable. Please try again shortly.`, { cause });

/**
 * A 503 that means "at capacity, retry shortly", rather than that something broke.
 *
 * These are expected whenever one client outpaces a pod, so reporting them would bury the real
 * faults: a sustained burst from a single API user was enough to make the inference deadline the
 * top issue. The marker is a `Retry-After`, which inference sends only with a capacity refusal
 * and which `inferenceBusyError` sets for our own deadline; an OOM or a timeout inside a handler
 * comes without one and is still reported.
 */
function isCapacityRefusal(error: unknown): boolean {
  if (error instanceof ApiError) {
    return error.status === 503 && error.retryAfterSeconds !== undefined;
  }
  if (error instanceof InferenceServerError && error.status === 503) {
    return error.retryAfterSeconds !== undefined || LEGACY_SLOT_TIMEOUT_MESSAGE.test(error.message);
  }
  return false;
}

function retryAfterOf(error: unknown): number | undefined {
  if (error instanceof ApiError || error instanceof InferenceServerError) {
    return error.retryAfterSeconds;
  }
  return undefined;
}

function classify(error: unknown): { status: number; message: string } {
  if (error instanceof ApiError) {
    return { status: error.status, message: error.message };
  }
  // Validation messages are generated from a schema we wrote, so they describe the caller's
  // input rather than our internals, and they are the most useful thing we can say.
  if (error instanceof ValidationError || error instanceof ZodError) {
    return { status: 400, message: error.message };
  }
  // Inference writes these messages for the caller: bad input (400) and capacity (429, 503).
  // Any other status from it, e.g. a 422 for a request we built wrong, is our fault.
  if (error instanceof InferenceServerError && INFERENCE_CALLER_STATUSES.has(error.status)) {
    return { status: error.status, message: error.message };
  }
  // Everything unclassified — including every prisma error — is our fault and stays opaque.
  return { status: 500, message: SERVER_FAULT_MESSAGE };
}

export function toErrorResponse(error: unknown, request?: NextRequest): NextResponse {
  const { status, message } = classify(error);
  const route = request ? `${request.method} ${request.nextUrl.pathname}` : 'api';

  if (status >= 500 && isCapacityRefusal(error)) {
    console.warn(`${route} -> ${status} (at capacity): ${message}`);
  } else if (status >= 500) {
    console.error(`${route} -> ${status}`, error);
    Sentry.captureException(error, request ? { tags: { route: request.nextUrl.pathname } } : undefined);
  }

  // Only passed on where the status is too: a 500 we made of an upstream error says nothing
  // about when to retry.
  const retryAfter = status === 429 || status === 503 ? retryAfterOf(error) : undefined;
  const headers = retryAfter !== undefined ? { 'Retry-After': String(retryAfter) } : undefined;

  // v1 answers with `error` on 49 routes and `message` on 35, and the frontend reads whichever
  // its author happened to pick. Emitting both keeps every existing reader working; v2 picks one.
  return NextResponse.json({ error: message, message }, { status, headers });
}
