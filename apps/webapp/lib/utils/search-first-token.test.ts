import { describe, expect, it } from 'vitest';
import { indexesWithoutFirstToken, topWithoutFirstToken, withoutFirstToken } from './search-first-token';

describe('indexesWithoutFirstToken', () => {
  it('skips position 0', () => {
    expect(indexesWithoutFirstToken(4)).toEqual([1, 2, 3]);
  });

  it('keeps the only token of a one-token text', () => {
    expect(indexesWithoutFirstToken(1)).toEqual([]);
  });
});

describe('withoutFirstToken', () => {
  it('zeroes the first token and finds the max among the rest', () => {
    const activation = { index: 7, values: [9, 1, 3, -2], maxValue: 9, maxValueIndex: 0 };
    expect(withoutFirstToken(activation)).toEqual({ index: 7, values: [0, 1, 3, -2], maxValue: 3, maxValueIndex: 2 });
  });

  it('does not change the activation it is given', () => {
    const activation = { values: [-5, -1], maxValue: -1, maxValueIndex: 1 };
    withoutFirstToken(activation);
    expect(activation.values).toEqual([-5, -1]);
  });
});

describe('topWithoutFirstToken', () => {
  it('ranks by the other tokens and keeps the number asked for', () => {
    const onlyFirst = { index: 1, values: [90, 0, 1], maxValue: 90, maxValueIndex: 0 };
    const strong = { index: 2, values: [0, 8, 2], maxValue: 8, maxValueIndex: 1 };
    const stronger = { index: 3, values: [9, 1, 8.5], maxValue: 9, maxValueIndex: 0 };
    expect(topWithoutFirstToken([onlyFirst, stronger, strong], 2).map((a) => a.index)).toEqual([3, 2]);
  });
});
