import { describe, expect, it } from 'vitest';
import { parseRetryAfterSeconds } from './inference-error';

describe('parseRetryAfterSeconds', () => {
  it('reads delta-seconds, rounding up', () => {
    expect(parseRetryAfterSeconds('10')).toBe(10);
    expect(parseRetryAfterSeconds(' 2.5 ')).toBe(3);
  });

  it('reads an HTTP date relative to now', () => {
    const now = Date.parse('Tue, 08 Dec 2026 12:00:00 GMT');
    expect(parseRetryAfterSeconds('Tue, 08 Dec 2026 12:00:30 GMT', now)).toBe(30);
    expect(parseRetryAfterSeconds('Tue, 08 Dec 2026 11:00:00 GMT', now)).toBe(0);
  });

  it('is undefined when absent or unparseable', () => {
    expect(parseRetryAfterSeconds(null)).toBeUndefined();
    expect(parseRetryAfterSeconds('')).toBeUndefined();
    expect(parseRetryAfterSeconds('soon')).toBeUndefined();
  });
});
