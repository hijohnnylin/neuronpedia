// No model has this many layers; the largest has 80.
export const MAX_NEURON_LAYER = 256;

// Three-part paths that are not /<model>/<layer>/<index>, where the second part can be anything.
const NOT_FEATURE_PREFIXES = ['api', 'user'];

/**
 * True for a feature URL that cannot exist: a negative layer or index, or a neuron layer past every
 * model. The page for one still renders in full with status 200, so crawlers keep fetching them.
 * Takes a lowercase pathname.
 */
export function isImpossibleFeaturePath(pathname: string) {
  const parts = pathname.split('/').slice(1);
  if (parts.length !== 3 || parts.some((part) => part === '')) {
    return false;
  }
  const [first, layer, index] = parts;
  if (first.startsWith('_') || NOT_FEATURE_PREFIXES.includes(first)) {
    return false;
  }
  if (layer.startsWith('-') || index.startsWith('-')) {
    return true;
  }
  return /^\d+$/.test(layer) && Number(layer) >= MAX_NEURON_LAYER;
}
