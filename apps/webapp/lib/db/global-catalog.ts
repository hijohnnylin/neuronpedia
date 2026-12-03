import { AuthenticatedUser } from '@/lib/with-user';
import {
  getExplanationModels,
  getExplanationScoreModelTypes,
  getExplanationScoreTypes,
  getExplanationTypes,
} from './explanation-type';
import { getGlobalModels } from './model';
import { getGlobalSourceReleases } from './source';

// A visibility change can take this long to show for logged-out visitors.
export const ANONYMOUS_CATALOG_TTL_MS = 60 * 1000;

async function loadGlobalCatalog(user?: AuthenticatedUser) {
  const [models, explanationTypes, explanationModels, releases, explanationScoreTypes, explanationScoreModelTypes] =
    await Promise.all([
      getGlobalModels(user),
      getExplanationTypes(),
      getExplanationModels(),
      getGlobalSourceReleases(user),
      getExplanationScoreTypes(),
      getExplanationScoreModelTypes(),
    ]);
  return { models, explanationTypes, explanationModels, releases, explanationScoreTypes, explanationScoreModelTypes };
}

export type GlobalCatalog = Awaited<ReturnType<typeof loadGlobalCatalog>>;

let anonymousCatalog: { promise: Promise<GlobalCatalog>; expiresAt: number } | null = null;

/**
 * The models, sources and explanation types that every page carries. Logged-out visitors all get the
 * same catalog, so each server instance keeps it in memory. It is not in the Next data cache, which
 * skips entries over 2 MB. Callers must not change the result.
 */
export function getGlobalCatalog(user: AuthenticatedUser | null): Promise<GlobalCatalog> {
  if (user) {
    return loadGlobalCatalog(user);
  }
  const now = Date.now();
  if (!anonymousCatalog || anonymousCatalog.expiresAt <= now) {
    const promise = loadGlobalCatalog();
    anonymousCatalog = { promise, expiresAt: now + ANONYMOUS_CATALOG_TTL_MS };
    promise.catch(() => {
      if (anonymousCatalog?.promise === promise) {
        anonymousCatalog = null;
      }
    });
  }
  return anonymousCatalog.promise;
}
