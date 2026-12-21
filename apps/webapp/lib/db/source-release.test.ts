import { beforeEach, describe, expect, it, vi } from 'vitest';

// vi.mock is hoisted above the imports, so its factory can only close over values created by vi.hoisted.
const { findUnique } = vi.hoisted(() => ({ findUnique: vi.fn() }));
vi.mock('@/lib/db', () => ({ prisma: { sourceRelease: { findUnique } } }));

const { getSourceRelease } = await import('./source');

type Where = { OR: Record<string, unknown>[] };

// The visibilities a where clause lets through for a signed-out visitor (who has no creator rows).
function visibilitiesAllowed(where: Where): string[] {
  return where.OR.map((clause) => clause.visibility).filter((v): v is string => typeof v === 'string');
}

function setsAndSourcesWhere(): { sets: Where; sources: Where } {
  const query = findUnique.mock.calls[1][0];
  return { sets: query.include.sourceSets.where, sources: query.include.sourceSets.include.sources.where };
}

describe('getSourceRelease, signed out', () => {
  beforeEach(() => {
    findUnique.mockReset();
  });

  it("opens an unlisted release's own unlisted sets and sources by its link", async () => {
    findUnique.mockResolvedValueOnce({ visibility: 'UNLISTED' }).mockResolvedValueOnce({ name: 'looped-transformers' });
    await getSourceRelease('looped-transformers', null);
    const { sets, sources } = setsAndSourcesWhere();
    expect(visibilitiesAllowed(sets).sort()).toEqual(['PUBLIC', 'UNLISTED']);
    expect(visibilitiesAllowed(sources).sort()).toEqual(['PUBLIC', 'UNLISTED']);
  });

  it('keeps unlisted sets and sources out of a public release', async () => {
    findUnique.mockResolvedValueOnce({ visibility: 'PUBLIC' }).mockResolvedValueOnce({ name: 'neurons' });
    await getSourceRelease('neurons', null);
    const { sets, sources } = setsAndSourcesWhere();
    expect(visibilitiesAllowed(sets)).toEqual(['PUBLIC']);
    expect(visibilitiesAllowed(sources)).toEqual(['PUBLIC']);
  });

  it('returns nothing for a release the visitor cannot open (private)', async () => {
    findUnique.mockResolvedValueOnce(null);
    expect(await getSourceRelease('some-private-release', null)).toBeNull();
    expect(findUnique).toHaveBeenCalledTimes(1);
    // Private releases are never let through: only public and unlisted ones are.
    expect(visibilitiesAllowed(findUnique.mock.calls[0][0].where).sort()).toEqual(['PUBLIC', 'UNLISTED']);
  });
});
