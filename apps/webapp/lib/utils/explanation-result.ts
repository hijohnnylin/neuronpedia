import { ExplanationWithPartialRelations } from '@/prisma/generated/zod';

/** Whether a search result carries its top activation's tokens (stored in the database). */
export function hasActivationTokens(result: ExplanationWithPartialRelations): boolean {
  return Boolean(result.neuron?.activations?.[0]?.tokens);
}

/**
 * Whether a search result names its feature (model, layer and index), from its neuron or from
 * the explanation itself. Enough to open or steer the feature even when its activations live in
 * external dashboards rather than the database.
 */
export function hasFeatureId(result: ExplanationWithPartialRelations): boolean {
  const modelId = result.neuron?.modelId ?? result.modelId;
  const layer = result.neuron?.layer ?? result.layer;
  const index = result.neuron?.index ?? result.index;
  return Boolean(modelId && layer && index !== undefined && index !== null && index !== '');
}

/** The default strength a "+ Steer" click from search adds a result at. */
export const DEFAULT_STEER_STRENGTH = 40;

/**
 * The strength to steer a search result at. A result whose explanation describes the feature's
 * negative side steers it negative: by its own negative extreme when that is known (a neuron's
 * dashboard minimum), else by the size of its positive peak. Any other result steers at its
 * positive peak, or the default when there is none.
 */
export function steerStrengthForResult(result: ExplanationWithPartialRelations, negativeExtreme?: number): number {
  const peak = result.neuron?.maxActApprox || DEFAULT_STEER_STRENGTH;
  if (result.pole !== 'NEGATIVE') {
    return peak;
  }
  if (negativeExtreme !== undefined && Number.isFinite(negativeExtreme) && negativeExtreme < 0) {
    return negativeExtreme;
  }
  return -peak;
}
