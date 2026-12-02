import type { ErrorEvent } from '@sentry/nextjs';
import { describe, expect, it } from 'vitest';

import { groupDatabaseFailures } from './sentry-fingerprint';

const event = (type: string, value: string): ErrorEvent => ({
  type: undefined,
  exception: { values: [{ type, value }] },
});

const TOO_MANY =
  '\nInvalid `prisma.model.findUnique()` invocation:\n\n\nToo many database connections opened: FATAL: sorry, too many clients already';

describe('groupDatabaseFailures', () => {
  it('gives every connection-limit error one fingerprint, whatever the Prisma error type', () => {
    expect(groupDatabaseFailures(event('PrismaClientInitializationError', TOO_MANY)).fingerprint).toEqual([
      'database-too-many-connections',
    ]);
    expect(groupDatabaseFailures(event('PrismaClientKnownRequestError', TOO_MANY)).fingerprint).toEqual([
      'database-too-many-connections',
    ]);
  });

  it('groups an unreachable database separately', () => {
    const result = groupDatabaseFailures(event('PrismaClientInitializationError', "Can't reach database server at x"));
    expect(result.fingerprint).toEqual(['database-unreachable']);
  });

  it('leaves query errors and other errors to default grouping', () => {
    const unique = event('PrismaClientKnownRequestError', 'Unique constraint failed on the fields: (`id`)');
    expect(groupDatabaseFailures(unique).fingerprint).toBeUndefined();
    expect(groupDatabaseFailures(event('TypeError', 'r.split is not a function')).fingerprint).toBeUndefined();
    expect(groupDatabaseFailures({ type: undefined }).fingerprint).toBeUndefined();
  });
});
