import { computeAutoSelection } from '@/app/[modelId]/nla/nla-utils';
import { ApiError, badRequest, toErrorResponse, upstreamError } from '@/lib/api-error';
import type { TokenInfo, TokenizeResponse } from '@/lib/api/nla-types';
import { prisma } from '@/lib/db';
import { nlaFetch } from '@/lib/db/nla-source';
import { ChatMessage, isChatMessageArray } from '@/lib/nla-chat-template';
import { MAX_COMMENT_LENGTH, MAX_TEXT_LENGTH, MAX_TOKENS_TO_EXPLAIN, NLA_ENABLE_THINKING } from '@/lib/nla-constants';
import { isFormPost, shareFromForm } from '@/lib/utils/share-form';
import { RequestOptionalUser, withOptionalUser } from '@/lib/with-user';
import { NextRequest, NextResponse } from 'next/server';
import { POST as explain } from '../explain/route';

const BUSY = 'The NLA is busy. Try again in a few minutes.';

const fail = (status: number, error: string) => NextResponse.json({ error }, { status });

/**
 * @swagger
 * /api/nla/share:
 *   post:
 *     summary: Explain and Share a Chat
 *     tags:
 *       - NLA
 *     security:
 *       - apiKey: []
 *       - {}
 *     description: |
 *       Runs an NLA over an existing chat and returns a page that shows the
 *       result to anyone with the link. No new tokens are generated.
 *
 *       The server picks the tokens to explain, as the NLA page does: the end
 *       of the last user message and the start of the reply, or the end of a
 *       chat that has no reply. To pick them yourself, use `/api/nla/explain`.
 *
 *       The page opens on the first token of the reply, or for a chat with no
 *       reply, on the start of the reply the model would write next. Pass
 *       `position` to open on another token; it is explained too.
 *
 *       See `GET /api/nla/sources` for valid `(modelId, nlaSourceId)` pairs.
 *     requestBody:
 *       required: true
 *       content:
 *         application/json:
 *           schema:
 *             type: object
 *             required:
 *               - modelId
 *               - nlaSourceId
 *               - messages
 *             properties:
 *               modelId:
 *                 type: string
 *                 description: The Neuronpedia model id (e.g. `gemma-3-27b-it`).
 *               nlaSourceId:
 *                 type: string
 *                 description: The NLA source id (e.g. `kitft-l41`).
 *               messages:
 *                 type: array
 *                 description: Chat turns, 16384 characters or less in total. The server applies the model's chat template.
 *                 items:
 *                   type: object
 *                   required: [role, content]
 *                   properties:
 *                     role: { type: string, enum: [user, assistant] }
 *                     content: { type: string }
 *               comment:
 *                 type: string
 *                 maxLength: 512
 *                 description: Optional Markdown that the page shows above the result.
 *               position:
 *                 type: integer
 *                 minimum: 0
 *                 description: Optional token position the page opens on, counted in the chat-templated tokens. It is added to the explained tokens.
 *             example:
 *               modelId: gemma-3-27b-it
 *               nlaSourceId: kitft-l41
 *               messages:
 *                 - role: user
 *                   content: What is the capital of Canada?
 *                 - role: assistant
 *                   content: Ottawa.
 *         application/x-www-form-urlencoded:
 *           schema:
 *             type: object
 *             required:
 *               - share
 *             properties:
 *               share:
 *                 type: string
 *                 description: The JSON body above, as a string. For a browser form.
 *     responses:
 *       200:
 *         description: The share was created.
 *         content:
 *           application/json:
 *             schema:
 *               type: object
 *               properties:
 *                 id:
 *                   type: string
 *                   description: The share id.
 *                 path:
 *                   type: string
 *                   description: The relative path of the page on Neuronpedia.
 *       303:
 *         description: Form posts only. Redirects to the page. A form post that fails gets an HTML error page with the status below.
 *       400:
 *         description: Invalid JSON body or a validation error.
 *       429:
 *         description: Rate-limited, or the NLA is busy.
 */
export const POST = withOptionalUser(async (request: RequestOptionalUser) => {
  if (isFormPost(request)) {
    // An error here is a page too, not JSON.
    return shareFromForm(request, 'NLA', (body) =>
      createShare(body, request).catch((error) => toErrorResponse(error, request)),
    );
  }
  let body;
  try {
    body = await request.json();
  } catch {
    return fail(400, 'Invalid JSON body');
  }
  return createShare(body, request);
});

async function createShare(body: unknown, request: NextRequest): Promise<NextResponse> {
  const { modelId, nlaSourceId, messages, comment, position } = (body ?? {}) as Record<string, unknown>;
  if (typeof modelId !== 'string' || !modelId || typeof nlaSourceId !== 'string' || !nlaSourceId) {
    return fail(400, 'Both modelId and nlaSourceId are required. See GET /api/nla/sources for valid pairs.');
  }
  if (!isChatMessageArray(messages)) {
    return fail(400, 'messages must be a non-empty array of user and assistant messages.');
  }
  if (messages.reduce((n, m) => n + m.content.length, 0) > MAX_TEXT_LENGTH) {
    return fail(400, `messages must have ${MAX_TEXT_LENGTH} characters or less in total.`);
  }
  if (comment !== undefined && (typeof comment !== 'string' || comment.length > MAX_COMMENT_LENGTH)) {
    return fail(400, `comment must be a string of ${MAX_COMMENT_LENGTH} characters or less.`);
  }
  if (position !== undefined && !(Number.isInteger(position) && (position as number) >= 0)) {
    return fail(400, 'position must be a non-negative integer.');
  }

  const { text, tokens } = await tokenize(modelId, nlaSourceId, messages);
  if (typeof position === 'number' && position >= tokens.length) {
    return fail(400, `position must be less than ${tokens.length}, the number of tokens in this chat.`);
  }
  const positions = selectSharePositions(tokens, typeof position === 'number' ? position : undefined);
  // The public route: it has the cache, and stores the row that the page loads.
  const response = await explain(
    new NextRequest(new URL('/api/nla/explain', request.url), {
      method: 'POST',
      body: JSON.stringify({
        modelId,
        nlaSourceId,
        text,
        messages,
        positions,
        tokens: tokens.map((t) => t.token),
        tokenSpans: tokens.map((t) => ({
          position: t.position,
          token: t.token,
          role: t.role,
          section: t.section,
          channel: t.channel,
          message_index: t.message_index,
        })),
      }),
    }),
  );
  if (response.status === 429) return fail(429, BUSY);
  if (!response.ok) return response;
  const { cacheId } = (await response.json()) as { cacheId?: string };
  if (!cacheId) return fail(502, 'The NLA result was not saved. Try again.');

  // The page opens on this token. It shows a comment only with a token.
  const focus = typeof position === 'number' ? position : sharePosition(tokens, positions);
  const share = await prisma.nlaExplainShare.create({
    data: { cacheId, position: focus, comment: comment ?? '' },
    select: { id: true },
  });
  return NextResponse.json({ id: share.id, path: `/nla/${share.id}` });
}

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

async function tokenize(modelId: string, nlaSourceId: string, messages: ChatMessage[]): Promise<TokenizeResponse> {
  const response = await nlaFetch(modelId, nlaSourceId, '/tokenize', {
    method: 'POST',
    body: JSON.stringify({
      messages,
      add_generation_prompt: messages[messages.length - 1].role !== 'assistant',
      enable_thinking: NLA_ENABLE_THINKING,
    }),
  });
  if (response.ok) return (await response.json()) as TokenizeResponse;
  const cause = new Error(`NLA tokenize error: ${response.status} - ${await response.text()}`);
  if (response.status === 429) throw new ApiError(429, BUSY, { cause });
  // The chat template refuses some orders of messages, and it adds characters.
  if (response.status === 400) {
    throw badRequest(
      'The model cannot read this chat. Messages must alternate, with a user message first, and fit in ' +
        `${MAX_TEXT_LENGTH} characters with the chat template.`,
    );
  }
  throw upstreamError('NLA', cause);
}
