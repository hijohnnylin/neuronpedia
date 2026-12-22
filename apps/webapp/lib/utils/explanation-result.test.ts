import { ExplanationWithPartialRelations } from '@/prisma/generated/zod';
import { describe, expect, it } from 'vitest';
import { hasActivationTokens, hasFeatureId, steerStrengthForResult } from './explanation-result';

const result = (fields: object) => fields as unknown as ExplanationWithPartialRelations;

describe('search result feature id', () => {
  it('is read from the explanation when the result has no neuron', () => {
    expect(hasFeatureId(result({ modelId: 'm', layer: '24', index: '106779' }))).toBe(true);
  });

  it('counts index 0', () => {
    expect(hasFeatureId(result({ modelId: 'm', layer: '0', index: '0' }))).toBe(true);
  });

  it('is missing without a layer', () => {
    expect(hasFeatureId(result({ modelId: 'm', index: '1' }))).toBe(false);
  });
});

describe('search result activation tokens', () => {
  it('needs the first activation to carry tokens', () => {
    expect(hasActivationTokens(result({ neuron: { activations: [{ tokens: ['a'] }] } }))).toBe(true);
    expect(hasActivationTokens(result({ neuron: { activations: [] } }))).toBe(false);
    expect(hasActivationTokens(result({ modelId: 'm', layer: '0', index: '1' }))).toBe(false);
  });
});

describe('steer strength for a search result', () => {
  it('is the positive peak for a positive or unmarked explanation', () => {
    expect(steerStrengthForResult(result({ neuron: { maxActApprox: 5.66 } }))).toBe(5.66);
    expect(steerStrengthForResult(result({ pole: 'POSITIVE', neuron: { maxActApprox: 5.66 } }), -0.85)).toBe(5.66);
  });

  it('defaults to 40 without a peak', () => {
    expect(steerStrengthForResult(result({ modelId: 'm', layer: '0', index: '1' }))).toBe(40);
  });

  it('is the negative extreme for a negative explanation when known', () => {
    expect(steerStrengthForResult(result({ pole: 'NEGATIVE', neuron: { maxActApprox: 5.66 } }), -0.85)).toBe(-0.85);
  });

  it('falls back to minus the peak, then minus 40, for a negative explanation', () => {
    expect(steerStrengthForResult(result({ pole: 'NEGATIVE', neuron: { maxActApprox: 5.66 } }))).toBe(-5.66);
    expect(steerStrengthForResult(result({ pole: 'NEGATIVE', neuron: { maxActApprox: 5.66 } }), 0.2)).toBe(-5.66);
    expect(steerStrengthForResult(result({ pole: 'NEGATIVE' }))).toBe(-40);
  });
});
