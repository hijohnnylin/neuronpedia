import { describe, expect, it } from 'vitest';
import { fitsSavedSearchIndex } from './saved-search';

const search = {
  modelId: 'gpt2-small',
  query: 'hello world',
  selectedLayers: ['6-res-jb'],
  sourceSet: 'res-jb',
  sortByIndexes: [1],
};

describe('fitsSavedSearchIndex', () => {
  it('accepts an ordinary search', () => {
    expect(fitsSavedSearchIndex(search)).toBe(true);
    expect(fitsSavedSearchIndex({ ...search, query: 'a'.repeat(2000) })).toBe(true);
  });

  it('rejects a text longer than an index row', () => {
    expect(fitsSavedSearchIndex({ ...search, query: 'a'.repeat(2704) })).toBe(false);
  });

  it('counts UTF-8 bytes, not characters', () => {
    expect(fitsSavedSearchIndex({ ...search, query: '日'.repeat(1000) })).toBe(false);
  });

  it('counts the selected layers and sort indexes', () => {
    expect(fitsSavedSearchIndex({ ...search, selectedLayers: Array(200).fill('6-res-jb') })).toBe(false);
    expect(fitsSavedSearchIndex({ ...search, sortByIndexes: Array(700).fill(1) })).toBe(false);
  });
});
