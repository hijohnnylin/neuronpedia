// Groups server errors that have one cause but many stack traces. Used by sentry.server.config.ts.

import type { ErrorEvent, EventHint } from '@sentry/nextjs';

// Database failures surface in every route that queries, so Sentry splits them by route. Each
// pattern gets one fingerprint. Query errors (for example a unique constraint) keep their own issues.
const DATABASE_FAILURES: [RegExp, string][] = [
  [/too many clients already|too many database connections/i, 'database-too-many-connections'],
  [/can't reach database server/i, 'database-unreachable'],
  [/timed out fetching a new connection from the connection pool/i, 'database-pool-timeout'],
];

export function groupDatabaseFailures(event: ErrorEvent, _hint?: EventHint): ErrorEvent {
  const values = event.exception?.values ?? [];
  const match = DATABASE_FAILURES.find(([pattern]) => values.some((value) => pattern.test(value.value ?? '')));
  if (match) {
    event.fingerprint = [match[1]];
  }
  return event;
}
