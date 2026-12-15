import { computeAutoSelection } from '@/app/[modelId]/nla/nla-utils';
import type { TokenInfo } from '@/lib/api/nla-types';
import { MAX_TOKENS_TO_EXPLAIN } from '@/lib/nla-constants';

// For `/api/nla/share`. A Next.js route file may export only its handlers, so these live here.

/**
 * The tokens a share explains: the NLA page's auto selection, plus `requested` when it is outside
 * it. The earliest auto-selected token gives way so the count stays at the cap.
 */
export function selectSharePositions(tokens: TokenInfo[], requested?: number): number[] {
  const positions = [...computeAutoSelection(tokens, MAX_TOKENS_TO_EXPLAIN)].sort((a, b) => a - b);
  if (requested === undefined || positions.includes(requested)) return positions;
  return [...positions.slice(positions.length + 1 - MAX_TOKENS_TO_EXPLAIN), requested].sort((a, b) => a - b);
}

/**
 * The explained token the page opens on: the first of the reply's text, else the first of the
 * reply at all (a chat with no reply yet ends in the header of the one the model would write), else
 * the first explained token.
 */
export function sharePosition(tokens: TokenInfo[], positions: number[]): number | null {
  const explained = tokens.filter((t) => positions.includes(t.position));
  const reply = explained.filter((t) => t.role === 'assistant');
  return (reply.find((t) => t.section === 'content') ?? reply[0] ?? explained[0])?.position ?? null;
}
