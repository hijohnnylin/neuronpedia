import { Visibility } from '@prisma/client';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const { findMany } = vi.hoisted(() => ({ findMany: vi.fn() }));
vi.mock('@/lib/db', () => ({ prisma: { sourceRelease: { findMany } } }));

const { getUnlistedReleasesForModel } = await import('./source');

describe('getUnlistedReleasesForModel', () => {
  beforeEach(() => {
    findMany.mockReset().mockResolvedValue([{ name: 'looped-transformers' }]);
  });

  it("never looks up unlisted releases for a public or private model's page", async () => {
    expect(await getUnlistedReleasesForModel({ id: 'gpt2-small', visibility: Visibility.PUBLIC })).toEqual([]);
    expect(await getUnlistedReleasesForModel({ id: 'secret', visibility: Visibility.PRIVATE })).toEqual([]);
    expect(findMany).not.toHaveBeenCalled();
  });

  it('asks only for unlisted releases, through sets that are not private', async () => {
    await getUnlistedReleasesForModel({ id: 'inkling-2-mini', visibility: Visibility.UNLISTED });
    const { where } = findMany.mock.calls[0][0];
    expect(where.visibility).toBe('UNLISTED');
    expect(where.sourceSets.some).toMatchObject({
      modelId: 'inkling-2-mini',
      visibility: { in: ['PUBLIC', 'UNLISTED'] },
    });
  });
});
