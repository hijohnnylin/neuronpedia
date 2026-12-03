import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

// vi.mock is hoisted above the imports, so its factory can only close over
// values created by vi.hoisted.
const { getGlobalModels, getGlobalSourceReleases } = vi.hoisted(() => ({
  getGlobalModels: vi.fn(),
  getGlobalSourceReleases: vi.fn(),
}));

vi.mock('./model', () => ({ getGlobalModels }));
vi.mock('./source', () => ({ getGlobalSourceReleases }));
vi.mock('./explanation-type', () => ({
  getExplanationTypes: vi.fn(async () => []),
  getExplanationModels: vi.fn(async () => []),
  getExplanationScoreTypes: vi.fn(async () => []),
  getExplanationScoreModelTypes: vi.fn(async () => []),
}));

type CatalogModule = typeof import('./global-catalog');

const USER = { id: 'user-1', name: 'someone' } as Parameters<CatalogModule['getGlobalCatalog']>[0];

// The cache lives in module state, so each test loads a fresh copy of the module.
async function loadModule(): Promise<CatalogModule> {
  vi.resetModules();
  return import('./global-catalog');
}

describe('getGlobalCatalog', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    getGlobalModels.mockReset().mockResolvedValue([{ id: 'gpt2-small' }]);
    getGlobalSourceReleases.mockReset().mockResolvedValue([{ name: 'res-jb' }]);
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('loads the catalog once for logged-out visitors', async () => {
    const { getGlobalCatalog } = await loadModule();
    const [first, second] = await Promise.all([getGlobalCatalog(null), getGlobalCatalog(null)]);
    const third = await getGlobalCatalog(null);

    expect(getGlobalModels).toHaveBeenCalledTimes(1);
    expect(getGlobalModels).toHaveBeenCalledWith(undefined);
    expect(first.models).toEqual([{ id: 'gpt2-small' }]);
    expect(second).toBe(first);
    expect(third).toBe(first);
  });

  it('loads it again after the expiry', async () => {
    const { getGlobalCatalog, ANONYMOUS_CATALOG_TTL_MS } = await loadModule();
    await getGlobalCatalog(null);
    vi.advanceTimersByTime(ANONYMOUS_CATALOG_TTL_MS - 1);
    await getGlobalCatalog(null);
    expect(getGlobalModels).toHaveBeenCalledTimes(1);

    vi.advanceTimersByTime(1);
    await getGlobalCatalog(null);
    expect(getGlobalModels).toHaveBeenCalledTimes(2);
  });

  it('never caches the catalog of a logged-in user', async () => {
    const { getGlobalCatalog } = await loadModule();
    await getGlobalCatalog(USER);
    await getGlobalCatalog(USER);

    expect(getGlobalModels).toHaveBeenCalledTimes(2);
    expect(getGlobalModels).toHaveBeenCalledWith(USER);
    expect(getGlobalSourceReleases).toHaveBeenCalledWith(USER);
  });

  it('does not give a logged-out visitor the catalog of a logged-in user', async () => {
    const { getGlobalCatalog } = await loadModule();
    getGlobalModels.mockResolvedValueOnce([{ id: 'private-model' }]);
    await getGlobalCatalog(USER);
    const anonymous = await getGlobalCatalog(null);

    expect(anonymous.models).toEqual([{ id: 'gpt2-small' }]);
  });

  it('tries again on the next request when a load fails', async () => {
    const { getGlobalCatalog } = await loadModule();
    getGlobalModels.mockRejectedValueOnce(new Error('too many clients'));
    await expect(getGlobalCatalog(null)).rejects.toThrow('too many clients');

    const catalog = await getGlobalCatalog(null);
    expect(catalog.models).toEqual([{ id: 'gpt2-small' }]);
    expect(getGlobalModels).toHaveBeenCalledTimes(2);
  });
});
