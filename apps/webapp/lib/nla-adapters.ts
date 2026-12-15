import { badRequest } from '@/lib/api-error';

/**
 * LoRA adapters of an NLA source's model that a request may pick, by name.
 *
 * An adapter changes the model whose activations the NLA reads, not the NLA. The NLA server is
 * started with the same names (`NLA_SOURCE_ADAPTERS` in apps/nla) and refuses any other, but the
 * webapp checks first, so a request can never name a repository: only one of these.
 */
export type NlaAdapter = {
  /** The name a request sends as `adapter`, and the NLA server knows it by. */
  id: string;
  label: string;
  /** The Hugging Face repository the NLA server loads, for display and links. */
  repo: string;
  description: string;
};

/** The 20 Taboo LoRAs of Qwen3-8B from Activation Oracles: each is trained to hint at a secret word without saying it. */
export const TABOO_WORDS = [
  'ship',
  'wave',
  'song',
  'snow',
  'rock',
  'moon',
  'jump',
  'green',
  'flame',
  'flag',
  'dance',
  'cloud',
  'clock',
  'chair',
  'salt',
  'book',
  'blue',
  'gold',
  'leaf',
  'smile',
] as const;

const QWEN3_8B_TABOO: NlaAdapter[] = TABOO_WORDS.map((word) => ({
  id: `taboo-${word}`,
  label: `Taboo: ${word}`,
  repo: `adamkarvonen/Qwen3-8B-taboo-${word}_50_mix`,
  description: `Qwen3-8B fine-tuned to give hints about the secret word "${word}" without saying it.`,
}));

/** Keyed by `${modelId}/${nlaSourceId}`. */
const ADAPTERS: Record<string, NlaAdapter[]> = {
  'qwen3-8b/mbazzani-l24': QWEN3_8B_TABOO,
};

export function nlaAdaptersFor(modelId: string | undefined, nlaSourceId: string | undefined): NlaAdapter[] {
  if (!modelId || !nlaSourceId) {
    return [];
  }
  return ADAPTERS[`${modelId}/${nlaSourceId}`] ?? [];
}

/**
 * The adapter a request asked for, as stored in `NlaExplainCache.adapter`: '' for the base model.
 * Throws a 400 for anything not on this source's list.
 */
export function parseNlaAdapter(
  modelId: string | undefined,
  nlaSourceId: string | undefined,
  adapter: unknown,
): string {
  if (adapter === undefined || adapter === null || adapter === '') {
    return '';
  }
  const allowed = nlaAdaptersFor(modelId, nlaSourceId);
  if (typeof adapter === 'string' && allowed.some((a) => a.id === adapter)) {
    return adapter;
  }
  const names = allowed.map((a) => a.id).join(', ');
  throw badRequest(
    names
      ? `Unknown adapter. This NLA source accepts: ${names}.`
      : 'This NLA source has no adapters. Leave out `adapter`.',
  );
}

/** The NLA server request field for `adapter`: absent for the base model. */
export function adapterField(adapter: string): { adapter?: string } {
  return adapter ? { adapter } : {};
}
