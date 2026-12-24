// Models without a BOS token (e.g. Inkling, Qwen3) give the first token of a text the outsized activations that others
// give their BOS. It then takes most or all search results, so a search that ignores the BOS leaves it out.

/** How many more results per source to ask for, to replace the ones that only the first token brought in. */
export const FIRST_TOKEN_EXTRA_RESULTS = 200;

/** The token positions to rank by so that the first token is left out. */
export function indexesWithoutFirstToken(tokenCount: number): number[] {
  return Array.from({ length: Math.max(0, tokenCount - 1) }, (_, i) => i + 1);
}

/** The activation with its first token zeroed, which is how the inference server returns an ignored BOS. */
export function withoutFirstToken<T extends { values: number[]; maxValue: number; maxValueIndex: number }>(
  activation: T,
): T {
  const values = [0, ...activation.values.slice(1)];
  const maxValueIndex = values.reduce((best, value, i) => (value > values[best] ? i : best), 0);
  return { ...activation, values, maxValue: values[maxValueIndex], maxValueIndex };
}

/** The strongest `numResults` activations by max value once the first token is left out. */
export function topWithoutFirstToken<T extends { values: number[]; maxValue: number; maxValueIndex: number }>(
  activations: T[],
  numResults: number,
): T[] {
  return activations
    .map(withoutFirstToken)
    .sort((a, b) => b.maxValue - a.maxValue)
    .slice(0, numResults);
}
