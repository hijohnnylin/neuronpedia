// Postgres refuses a btree index row larger than this many bytes, and so refuses the whole insert.
const MAX_INDEX_ROW_BYTES = 2704;
// Row header plus the fixed-size columns of the key (ignoreBos, numResults, densityThreshold), with padding.
const FIXED_BYTES = 40;
const ARRAY_HEADER_BYTES = 24;

const encoder = new TextEncoder();

/** The most bytes Postgres needs for a string: a length header, the UTF-8 bytes and alignment padding. */
function textBytes(text: string): number {
  return 4 + encoder.encode(text).length + 3;
}

/**
 * Whether a search is small enough for the unique index of SavedSearch, which holds the whole search text. A larger
 * search can't be saved, so it has to run without the cache. Postgres may compress a long text enough to fit, but how
 * far can't be known here, so this counts the uncompressed size.
 */
export function fitsSavedSearchIndex(search: {
  modelId: string;
  query: string;
  selectedLayers: string[];
  sourceSet: string;
  sortByIndexes: number[];
}): boolean {
  const layersBytes = search.selectedLayers.reduce((sum, layer) => sum + textBytes(layer), ARRAY_HEADER_BYTES);
  const indexesBytes = ARRAY_HEADER_BYTES + 4 * search.sortByIndexes.length;
  const total =
    FIXED_BYTES +
    textBytes(search.modelId) +
    textBytes(search.query) +
    textBytes(search.sourceSet) +
    layersBytes +
    indexesBytes;
  return total <= MAX_INDEX_ROW_BYTES;
}
