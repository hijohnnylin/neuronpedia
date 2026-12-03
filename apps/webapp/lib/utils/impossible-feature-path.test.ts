import { describe, expect, it } from 'vitest';
import { isImpossibleFeaturePath, MAX_NEURON_LAYER } from './impossible-feature-path';

describe('isImpossibleFeaturePath', () => {
  it('accepts real feature and neuron URLs', () => {
    expect(isImpossibleFeaturePath('/gpt2-small/8-res-jb/23486')).toBe(false);
    expect(isImpossibleFeaturePath('/gemma-2-2b/20-gemmascope-res-16k/1141')).toBe(false);
    expect(isImpossibleFeaturePath('/gpt2-small/embed-res-jb/5')).toBe(false);
    expect(isImpossibleFeaturePath('/qwen3-8b/21/7500')).toBe(false);
    expect(isImpossibleFeaturePath('/llama3.3-70b-it/79/100')).toBe(false);
    expect(isImpossibleFeaturePath(`/gpt2-small/${MAX_NEURON_LAYER - 1}/1`)).toBe(false);
  });

  it('rejects a negative layer or index', () => {
    expect(isImpossibleFeaturePath('/gpt2-small/-590/5731')).toBe(true);
    expect(isImpossibleFeaturePath('/gpt2-small/-0/1')).toBe(true);
    expect(isImpossibleFeaturePath('/gpt2-small/-8-res-jb/1')).toBe(true);
    expect(isImpossibleFeaturePath('/gpt2-small/8-res-jb/-1')).toBe(true);
  });

  it('rejects a neuron layer past every model', () => {
    expect(isImpossibleFeaturePath(`/gpt2-small/${MAX_NEURON_LAYER}/1`)).toBe(true);
    expect(isImpossibleFeaturePath('/gpt2-small/450/8383')).toBe(true);
  });

  it('ignores paths that are not three parts', () => {
    expect(isImpossibleFeaturePath('/')).toBe(false);
    expect(isImpossibleFeaturePath('/gpt2-small')).toBe(false);
    expect(isImpossibleFeaturePath('/gpt2-small/-590')).toBe(false);
    expect(isImpossibleFeaturePath('/gpt2-small/-590/5731/extra')).toBe(false);
    expect(isImpossibleFeaturePath('/gpt2-small//5731')).toBe(false);
  });

  it('ignores other routes with three parts', () => {
    expect(isImpossibleFeaturePath('/user/-someone/lists')).toBe(false);
    expect(isImpossibleFeaturePath('/user/300/vectors')).toBe(false);
    expect(isImpossibleFeaturePath('/api/list/-1')).toBe(false);
    expect(isImpossibleFeaturePath('/_next/data/-1')).toBe(false);
    expect(isImpossibleFeaturePath('/auth/email/confirm')).toBe(false);
    expect(isImpossibleFeaturePath('/beta/circuit/clt')).toBe(false);
  });
});
