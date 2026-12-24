import { INKLING_STEER_PRESETS } from '@/lib/utils/inkling-steer-presets';
import { INKLING_MODEL_ID } from '@/lib/utils/looped-transformers';
import { STEER_STRENGTH_MAX, STEER_STRENGTH_MIN } from '@/lib/utils/steer';
import { describe, expect, it } from 'vitest';

describe('INKLING_STEER_PRESETS', () => {
  it('has a different alias for each preset, since links select by alias', () => {
    const aliases = INKLING_STEER_PRESETS.map((preset) => preset.alias);
    expect(new Set(aliases).size).toBe(aliases.length);
  });

  it('steers its own model within the strengths the API accepts', () => {
    INKLING_STEER_PRESETS.flatMap((preset) => preset.features).forEach((feature) => {
      expect(feature.modelId).toBe(INKLING_MODEL_ID);
      expect(feature.strength).toBeGreaterThanOrEqual(STEER_STRENGTH_MIN);
      expect(feature.strength).toBeLessThanOrEqual(STEER_STRENGTH_MAX);
    });
  });
});
