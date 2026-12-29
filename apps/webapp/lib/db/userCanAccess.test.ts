import { beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  userFindUnique: vi.fn(),
  modelFindUnique: vi.fn(),
  sourceSetFindUnique: vi.fn(),
}));

vi.mock('@/lib/db', () => ({
  prisma: {
    user: { findUnique: mocks.userFindUnique },
    model: { findUnique: mocks.modelFindUnique },
    sourceSet: { findUnique: mocks.sourceSetFindUnique },
  },
}));
vi.mock('@sentry/nextjs', () => ({ captureException: vi.fn() }));
// react's cache memoizes per request; an identity stands-in keeps every test call
// hitting the mocks so cases do not share memoized results.
vi.mock('react', () => ({ cache: (fn: unknown) => fn }));

import { userCanAccessModel, userCanAccessModelAndSourceSet } from './userCanAccess';

const anonymous = null;
const creator = { id: 'creator-1', name: 'creator' };

describe('userCanAccessModel', () => {
  beforeEach(() => {
    mocks.userFindUnique.mockReset();
    mocks.modelFindUnique.mockReset();
    mocks.sourceSetFindUnique.mockReset();
  });

  it('lets admins through without a visibility lookup', async () => {
    mocks.userFindUnique.mockResolvedValue({ admin: true });
    await expect(userCanAccessModel('gpt2-small', { id: 'admin-1', name: 'admin' })).resolves.toBe(true);
    expect(mocks.modelFindUnique).not.toHaveBeenCalled();
  });

  it('treats UNLISTED as link-accessible when allowUnlisted is true', async () => {
    mocks.modelFindUnique.mockResolvedValue({ id: 'unlisted-model' });
    await expect(userCanAccessModel('unlisted-model', anonymous, true)).resolves.toBe(true);
    const { where } = mocks.modelFindUnique.mock.calls[0][0];
    expect(where.OR).toContainEqual({ visibility: 'PUBLIC' });
    expect(where.OR).toContainEqual({ visibility: 'UNLISTED' });
  });

  it('denies anonymous callers UNLISTED models in strict mode', async () => {
    mocks.modelFindUnique.mockResolvedValue(null);
    await expect(userCanAccessModel('unlisted-model', anonymous, false)).resolves.toBe(false);
    const { where } = mocks.modelFindUnique.mock.calls[0][0];
    // The only branch is PUBLIC: no UNLISTED branch, and no creatorId branch (anonymous).
    expect(where.OR).toEqual([{ visibility: 'PUBLIC' }]);
  });

  it('lets a creator reach their own UNLISTED model in strict mode', async () => {
    mocks.userFindUnique.mockResolvedValue({ admin: false });
    mocks.modelFindUnique.mockResolvedValue({ id: 'own-model' });
    await expect(userCanAccessModel('own-model', creator, false)).resolves.toBe(true);
    const { where } = mocks.modelFindUnique.mock.calls[0][0];
    expect(where.OR).toContainEqual({ creatorId: 'creator-1' });
  });

  it('denies anonymous callers PRIVATE models in both modes', async () => {
    mocks.modelFindUnique.mockResolvedValue(null);
    await expect(userCanAccessModel('private-model', anonymous, true)).resolves.toBe(false);
    await expect(userCanAccessModel('private-model', anonymous, false)).resolves.toBe(false);
  });
});

describe('userCanAccessModelAndSourceSet', () => {
  beforeEach(() => {
    mocks.userFindUnique.mockReset();
    mocks.modelFindUnique.mockReset();
    mocks.sourceSetFindUnique.mockReset();
  });

  it('forwards allowUnlisted through the cache wrapper to both clauses', async () => {
    mocks.modelFindUnique.mockResolvedValue({ id: 'm' });
    mocks.sourceSetFindUnique.mockResolvedValue({ modelId: 'm' });
    await expect(userCanAccessModelAndSourceSet('m', 'res-jb', anonymous, true)).resolves.toBe(true);
    expect(mocks.modelFindUnique.mock.calls[0][0].where.OR).toContainEqual({ visibility: 'UNLISTED' });
    expect(mocks.sourceSetFindUnique.mock.calls[0][0].where.OR).toContainEqual({ visibility: 'UNLISTED' });
  });

  it('applies strict mode to the sourceSet clause too', async () => {
    mocks.modelFindUnique.mockResolvedValue({ id: 'm' });
    mocks.sourceSetFindUnique.mockResolvedValue(null);
    await expect(userCanAccessModelAndSourceSet('m', 'res-jb', anonymous, false)).resolves.toBe(false);
    expect(mocks.sourceSetFindUnique.mock.calls[0][0].where.OR).toEqual([{ visibility: 'PUBLIC' }]);
  });
});
