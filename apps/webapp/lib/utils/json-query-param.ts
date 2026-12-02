/**
 * Parses a JSON array from a URL query value. Returns `[]` when the value is missing, is not a
 * string, is not valid JSON, or is not an array. Some links are double-encoded, so the raw value
 * is tried first, then the URI-decoded value.
 */
export function parseJsonArrayParam<T = unknown>(value: unknown): T[] {
  if (typeof value !== 'string' || value === '') {
    return [];
  }
  const candidates = [value];
  try {
    candidates.push(decodeURIComponent(value));
  } catch {
    // Malformed percent-encoding. Use the raw value only.
  }
  for (const candidate of candidates) {
    try {
      const parsed: unknown = JSON.parse(candidate);
      return Array.isArray(parsed) ? (parsed as T[]) : [];
    } catch {
      // Try the next candidate.
    }
  }
  return [];
}

/** Like `parseJsonArrayParam`, but keeps only the string items. */
export function parseJsonStringArrayParam(value: unknown): string[] {
  return parseJsonArrayParam<unknown>(value).filter((item): item is string => typeof item === 'string');
}
