import { beforeEach, describe, expect, it, vi } from 'vitest';

// vi.mock is hoisted above the imports, so its factory can only close over values created by vi.hoisted.
const { getGlobalModels, queryRaw, releaseFindUnique } = vi.hoisted(() => ({
  getGlobalModels: vi.fn(),
  queryRaw: vi.fn(),
  releaseFindUnique: vi.fn(),
}));

vi.mock('./model', () => ({ getGlobalModels }));
vi.mock('./userCanAccess', () => ({
  assertUserCanAccessModelAndSource: vi.fn(),
  assertUserCanAccessModelAndSourceSet: vi.fn(),
  assertUserCanAccessRelease: vi.fn(),
}));
vi.mock('@/lib/db', () => ({
  prisma: {
    sourceRelease: { findUnique: releaseFindUnique },
    $transaction: async (fn: (tx: unknown) => unknown) => fn({ $executeRaw: vi.fn(), $queryRaw: queryRaw }),
  },
}));

const { searchExplanationsReleaseVec } = await import('./explanation');

// The (modelId, sourceId) pairs the query's IN list names, in order.
function searchedSources(): string[] {
  const sql = queryRaw.mock.calls[0][0] as TemplateStringsArray;
  const values = queryRaw.mock.calls[0].slice(1) as unknown[];
  // Prisma.join gives a Sql fragment, whose values are the pairs flattened.
  const list = values.find((v) => typeof v === 'object' && v !== null && 'values' in v) as { values: unknown[] };
  expect(sql.join('?')).toContain('IN (');
  const pairs: string[] = [];
  for (let i = 0; i < list.values.length; i += 2) {
    pairs.push(`${list.values[i]}/${list.values[i + 1]}`);
  }
  return pairs;
}

describe('searchExplanationsReleaseVec', () => {
  beforeEach(() => {
    queryRaw.mockReset().mockResolvedValue([]);
    releaseFindUnique.mockReset().mockResolvedValue({ visibility: 'PUBLIC' });
    // What the user can see: inkling's private sets are already left out by getGlobalModels for
    // someone who cannot access them, so here they stand for a user who can.
    getGlobalModels.mockReset().mockResolvedValue([
      {
        id: 'gpt2-small',
        sourceSets: [
          { name: 'neurons', releaseName: 'neurons', sources: [{ id: '0' }, { id: '1' }] },
          { name: 'res-jb', releaseName: 'res-jb', sources: [{ id: '0-res-jb' }] },
        ],
      },
      {
        id: 'inkling-2-mini',
        sourceSets: [
          { name: 'neurons', releaseName: 'looped-transformers', sources: [{ id: '36' }] },
          {
            name: 'mlpin-matryoshka-32k',
            releaseName: 'looped-transformers',
            sources: [{ id: '24-mlpin-matryoshka-32k' }],
          },
        ],
      },
    ]);
  });

  it("searches only the release's own sets, each on its own model", async () => {
    await searchExplanationsReleaseVec('looped-transformers', '[0]', 0);
    // Not gpt2-small's neurons, although that set has the same name as one in the release.
    expect(searchedSources()).toEqual(['inkling-2-mini/36', 'inkling-2-mini/24-mlpin-matryoshka-32k']);
  });

  it("searches every model's neurons set for the neurons release, whatever release it is in", async () => {
    await searchExplanationsReleaseVec('neurons', '[0]', 0);
    expect(searchedSources()).toEqual(['gpt2-small/0', 'gpt2-small/1', 'inkling-2-mini/36']);
  });

  it('runs no query when the user can see none of the release', async () => {
    getGlobalModels.mockResolvedValue([]);
    expect(await searchExplanationsReleaseVec('looped-transformers', '[0]', 0)).toEqual([]);
    expect(queryRaw).not.toHaveBeenCalled();
  });

  describe('an unlisted model (the catalog holds it for everyone, signed out too)', () => {
    beforeEach(() => {
      getGlobalModels.mockResolvedValue([
        {
          id: 'gpt2-small',
          visibility: 'PUBLIC',
          sourceSets: [{ name: 'neurons', visibility: 'PUBLIC', sources: [{ id: '0', visibility: 'PUBLIC' }] }],
        },
        {
          id: 'inkling-2-mini',
          visibility: 'UNLISTED',
          sourceSets: [
            {
              name: 'neurons',
              visibility: 'UNLISTED',
              releaseName: 'looped-transformers',
              sources: [{ id: '36', visibility: 'UNLISTED' }],
            },
          ],
        },
        {
          id: 'public-model',
          visibility: 'PUBLIC',
          sourceSets: [
            {
              name: 'neurons',
              visibility: 'PUBLIC',
              sources: [
                { id: '1', visibility: 'PUBLIC' },
                { id: '2', visibility: 'UNLISTED' },
              ],
            },
          ],
        },
      ]);
    });

    it('stays out of a public release such as neurons, down to an unlisted source', async () => {
      releaseFindUnique.mockResolvedValue({ visibility: 'PUBLIC' });
      await searchExplanationsReleaseVec('neurons', '[0]', 0);
      expect(searchedSources()).toEqual(['gpt2-small/0', 'public-model/1']);
    });

    it('is searched in its own unlisted release', async () => {
      releaseFindUnique.mockResolvedValue({ visibility: 'UNLISTED' });
      await searchExplanationsReleaseVec('looped-transformers', '[0]', 0);
      expect(searchedSources()).toEqual(['inkling-2-mini/36']);
    });
  });
});
