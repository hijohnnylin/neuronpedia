import { describe, expect, it } from 'vitest';
import { parseJsonArrayParam, parseJsonStringArrayParam } from './json-query-param';

describe('parseJsonArrayParam', () => {
  it('parses a valid JSON array', () => {
    expect(parseJsonArrayParam('["a","b"]')).toEqual(['a', 'b']);
  });

  it('returns an empty array for missing or non-string values', () => {
    expect(parseJsonArrayParam(undefined)).toEqual([]);
    expect(parseJsonArrayParam('')).toEqual([]);
    expect(parseJsonArrayParam(['["a"]', '["b"]'])).toEqual([]);
  });

  it('falls back to decoding a double-encoded value', () => {
    expect(parseJsonArrayParam('[%2220-gemmascope-res-16k%22]')).toEqual(['20-gemmascope-res-16k']);
    expect(parseJsonArrayParam('%5B%2220-gemmascope-res-16k%22%5D')).toEqual(['20-gemmascope-res-16k']);
  });

  it('returns an empty array for invalid JSON', () => {
    expect(parseJsonArrayParam('+"gpt2-small"')).toEqual([]);
    expect(parseJsonArrayParam('[]+ORDER+BY+1000--+-')).toEqual([]);
    expect(parseJsonArrayParam('%E0%A4%A')).toEqual([]);
  });

  it('returns an empty array when the JSON is not an array', () => {
    expect(parseJsonArrayParam('5')).toEqual([]);
    expect(parseJsonArrayParam('{"a":1}')).toEqual([]);
  });
});

describe('parseJsonStringArrayParam', () => {
  it('keeps only string items', () => {
    expect(parseJsonStringArrayParam('["a", 1, null, "b"]')).toEqual(['a', 'b']);
  });
});
