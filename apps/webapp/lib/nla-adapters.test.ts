import { ApiError } from '@/lib/api-error';
import { describe, expect, it } from 'vitest';

import { adapterField, nlaAdaptersFor, parseNlaAdapter, TABOO_WORDS } from './nla-adapters';

describe('parseNlaAdapter', () => {
  it('reads no adapter as the base model', () => {
    expect(parseNlaAdapter('qwen3-8b', 'mbazzani-l24', undefined)).toBe('');
    expect(parseNlaAdapter('qwen3-8b', 'mbazzani-l24', null)).toBe('');
    expect(parseNlaAdapter('gemma-3-27b-it', 'kitft-l41', '')).toBe('');
  });

  it("accepts an adapter on the source's list", () => {
    expect(parseNlaAdapter('qwen3-8b', 'mbazzani-l24', 'taboo-moon')).toBe('taboo-moon');
  });

  it.each([
    ['a name not on the list', 'qwen3-8b', 'mbazzani-l24', 'taboo-sun'],
    ['a repository', 'qwen3-8b', 'mbazzani-l24', 'adamkarvonen/Qwen3-8B-taboo-moon_50_mix'],
    ['a non-string', 'qwen3-8b', 'mbazzani-l24', ['taboo-moon']],
    ["another source's adapter", 'gemma-3-27b-it', 'kitft-l41', 'taboo-moon'],
  ])('refuses %s with a 400', (_case, modelId, sourceId, adapter) => {
    expect(() => parseNlaAdapter(modelId, sourceId, adapter)).toThrow(ApiError);
    try {
      parseNlaAdapter(modelId, sourceId, adapter);
    } catch (e) {
      expect((e as ApiError).status).toBe(400);
    }
  });
});

describe('nlaAdaptersFor', () => {
  it('lists the 20 Taboo LoRAs for Qwen3-8B and nothing for other sources', () => {
    const adapters = nlaAdaptersFor('qwen3-8b', 'mbazzani-l24');
    expect(adapters.map((a) => a.id)).toEqual(TABOO_WORDS.map((w) => `taboo-${w}`));
    expect(adapters[0].repo).toBe('adamkarvonen/Qwen3-8B-taboo-ship_50_mix');
    expect(nlaAdaptersFor('gemma-3-27b-it', 'kitft-l41')).toEqual([]);
    expect(nlaAdaptersFor(undefined, undefined)).toEqual([]);
  });
});

describe('adapterField', () => {
  it('leaves the field out for the base model', () => {
    expect(adapterField('')).toEqual({});
    expect(adapterField('taboo-moon')).toEqual({ adapter: 'taboo-moon' });
  });
});
