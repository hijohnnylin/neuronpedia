// Removes sign-in credentials from URLs before an event leaves for Sentry. Used by the client,
// server and edge configs.
//
// The email sign-in link is /auth/email?token=...&email=..., and the confirm step redirects to
// /api/auth/callback/email with the same query. Sentry records page and request URLs in many places
// (the transaction name, request.url, span descriptions and data, breadcrumbs), and its own scrubbing
// only removes keys that look like secrets, so the email address went through.

import type { Breadcrumb, Event } from '@sentry/nextjs';

const SENSITIVE_PARAMS = ['email', 'token'];

const REDACTED = '[Filtered]';

const SENSITIVE_PARAM_PATTERN = new RegExp(`([?&](?:${SENSITIVE_PARAMS.join('|')})=)[^&#\\s"']*`, 'gi');

/**
 * Replaces the value of every sensitive query parameter in a string that contains URLs.
 */
export function scrubSensitiveParams(value: string): string {
  return value.replace(SENSITIVE_PARAM_PATTERN, `$1${REDACTED}`);
}

function isSensitiveParam(name: string): boolean {
  return SENSITIVE_PARAMS.includes(name.toLowerCase());
}

// A query string here is a raw string on the client and may be a string, a record or a list of
// pairs on the server.
function scrubQueryString(query: NonNullable<Event['request']>['query_string']) {
  if (typeof query === 'string') {
    const prefixed = scrubSensitiveParams(`?${query}`);
    return prefixed.slice(1);
  }
  if (Array.isArray(query)) {
    return query.map(([name, value]) => [name, isSensitiveParam(name) ? REDACTED : value] as [string, string]);
  }
  if (query && typeof query === 'object') {
    return Object.fromEntries(
      Object.entries(query).map(([name, value]) => [name, isSensitiveParam(name) ? REDACTED : value]),
    );
  }
  return query;
}

// Span data and breadcrumb data are open-ended, so every string value in them is scrubbed rather
// than a list of known keys such as url.full or http.target.
function scrubRecord<T extends Record<string, unknown>>(record: T | undefined): T | undefined {
  if (!record) {
    return record;
  }
  const scrubbed: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(record)) {
    scrubbed[key] = typeof value === 'string' ? scrubSensitiveParams(value) : value;
  }
  return scrubbed as T;
}

function scrubBreadcrumb(breadcrumb: Breadcrumb): Breadcrumb {
  return {
    ...breadcrumb,
    message: breadcrumb.message === undefined ? undefined : scrubSensitiveParams(breadcrumb.message),
    data: scrubRecord(breadcrumb.data),
  };
}

/**
 * Removes sensitive query parameters from every URL an error or transaction event carries.
 */
export function scrubSensitiveUrls<T extends Event>(event: T): T {
  if (event.transaction) {
    event.transaction = scrubSensitiveParams(event.transaction);
  }

  if (event.request) {
    if (event.request.url) {
      event.request.url = scrubSensitiveParams(event.request.url);
    }
    if (event.request.query_string !== undefined) {
      event.request.query_string = scrubQueryString(event.request.query_string);
    }
    if (event.request.headers?.Referer) {
      event.request.headers.Referer = scrubSensitiveParams(event.request.headers.Referer);
    }
    if (event.request.headers?.referer) {
      event.request.headers.referer = scrubSensitiveParams(event.request.headers.referer);
    }
  }

  if (event.contexts?.trace?.data) {
    event.contexts.trace.data = scrubRecord(event.contexts.trace.data);
  }

  if (event.spans) {
    event.spans = event.spans.map((span) => ({
      ...span,
      description: span.description === undefined ? undefined : scrubSensitiveParams(span.description),
      data: scrubRecord(span.data) ?? span.data,
    }));
  }

  if (event.breadcrumbs) {
    event.breadcrumbs = event.breadcrumbs.map(scrubBreadcrumb);
  }

  return event;
}
