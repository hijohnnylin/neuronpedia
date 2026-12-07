import { lensPromptStream } from '@/lib/utils/inference';
import {
  DEFAULT_LENS_COMPLETION_TOKENS,
  DEFAULT_LENS_TEMPERATURE,
  DEFAULT_LENS_TOP_N,
  LENS_TYPES,
  LensChatMessage,
  LensDoneMessage,
  LensErrorMessage,
  LensErrorResponse,
  LensMetaMessage,
  LensSteerToken,
  LensTokenMessage,
  LensType,
  MAX_LENS_COMPLETION_PROMPT_CHARS,
  maxLensCompletionTokens,
  requestLensTypes,
} from '@/lib/utils/lens';
import { lensChatMessageSchema, lensChatToolsSchema } from '@/lib/utils/lens-chat-schema';
import { NextResponse } from 'next/server';
import * as yup from 'yup';

// Cap the wall time this route can hold a connection open. Matters most for the
// non-streaming path (`stream: false`), which buffers the full run before
// responding; the run's wall time counts entirely against this limit.
export const maxDuration = 180;

// Chat messages of every role share one generous cap: imported transcripts and
// generated or edited turns are replayed here for re-analysis. The UI still caps
// what the user types (MAX_LENS_CHAT_USER_CHARS), and the server's lens token
// limit bounds the compute.
const MAX_PROMPT_CHARS = 10000;
const MAX_STEER_STRENGTH = 50;
// Upper bound on client-supplied token-id arrays (`inputTokenIds` /
// `cachedTokenIds`). Bounds worst-case compute + buffered response size. Note
// this is the whole sequence, so it also has to cover a multi-turn chat
// history, not just one prompt plus MAX_LENS_COMPLETION_TOKENS of generation.
const MAX_TOKEN_IDS = 4096;
// Defense-in-depth caps on otherwise-unbounded array/string inputs. Generous
// relative to real usage; the goal is to reject pathological payloads early.
const MAX_CHAT_MESSAGES = 200;
const MAX_STEER_TOKENS = 16;
const MAX_STEER_LAYERS = 512;
const MAX_STEER_TOKEN_CHARS = 256;
const MAX_MODEL_ID_CHARS = 128;

const chatMessageSchema = lensChatMessageSchema(MAX_PROMPT_CHARS);

const steerTokenSchema = yup.object({
  token: yup.string().max(MAX_STEER_TOKEN_CHARS).required(),
  type: yup
    .string()
    .oneOf(LENS_TYPES as unknown as string[])
    .required(),
});

const lensPromptRequestSchema = yup.object({
  modelId: yup.string().min(1).max(MAX_MODEL_ID_CHARS).required(),
  // Exactly one of `prompt` (completion) or `chat` (instruct) is required.
  prompt: yup.string().max(MAX_LENS_COMPLETION_PROMPT_CHARS).optional(),
  chat: yup.array().of(chatMessageSchema).max(MAX_CHAT_MESSAGES).optional(),
  // Tool definitions for `chat`, which the chat template writes into the prompt.
  tools: lensChatToolsSchema,
  type: yup
    .array()
    .of(yup.string().oneOf(LENS_TYPES as unknown as string[]))
    .min(1)
    .max(LENS_TYPES.length)
    // Omitted: every type this model's servers have (see `requestLensTypes`).
    .optional(),
  topN: yup.number().integer().min(1).max(8).default(DEFAULT_LENS_TOP_N),
  temperature: yup.number().min(0).max(2).default(DEFAULT_LENS_TEMPERATURE),
  // The generation ceiling is per model (see `maxLensCompletionTokens`), so the
  // bound is resolved from the request's `modelId` rather than being fixed.
  numCompletionTokens: yup
    .number()
    .integer()
    .min(0)
    .when('modelId', ([modelId], schema) => schema.max(maxLensCompletionTokens(modelId ?? '')))
    .default(DEFAULT_LENS_COMPLETION_TOKENS),
  prependBos: yup.boolean().default(true),
  enableThinking: yup.boolean().default(false),
  // Token ids the client already has read-outs for (prefix-reuse). The server
  // reuses the longest common token-id prefix and recomputes only new tokens.
  cachedTokenIds: yup.array().of(yup.number().integer()).max(MAX_TOKEN_IDS).optional(),
  // Exact input token ids to read out over, bypassing tokenization (and
  // generation). When provided, `prompt`/`chat` are not required — used to
  // re-run a previously-computed run's read-outs (e.g. when toggling the
  // non-word filter) without re-tokenizing or re-generating.
  inputTokenIds: yup.array().of(yup.number().integer()).max(MAX_TOKEN_IDS).optional(),
  // Whether to drop non-word tokens from each position's top-n read-out
  // server-side (the model's true top-1 per layer is always kept). Defaults to
  // true so API users get the "interesting tokens" behavior by default.
  filterNonWordTokens: yup.boolean().default(true),
  // Steering: readouts to suppress, the layers to inject at, and the strength.
  steerTokens: yup.array().of(steerTokenSchema).max(MAX_STEER_TOKENS).optional(),
  steerLayers: yup.array().of(yup.number().integer()).max(MAX_STEER_LAYERS).optional(),
  steerStrength: yup.number().min(-MAX_STEER_STRENGTH).max(MAX_STEER_STRENGTH).optional(),
  steerAblate: yup.boolean().optional(),
  // SWAP: target readout to replace the source (steerTokens[0]) with.
  swapToken: steerTokenSchema.default(undefined),
  // Apply the steer/swap intervention to generated tokens too (default false).
  steerGeneratedTokens: yup.boolean().optional(),
  // When true (default), stream results as NDJSON (one message per line). When
  // false, the same messages are buffered server-side and returned as a single
  // JSON object ({ meta, tokens, done }). This only affects how this endpoint
  // responds to the caller — the upstream inference call always streams.
  stream: yup.boolean().default(true),
});

/**
 * @swagger
 * /api/lens/prompt:
 *   post:
 *     summary: Run J-lens Over Prompt/Chat
 *     description: |
 *       Runs the Jacobian/Logit lens over a prompt (or chat) and returns the per-position, per-layer top read-out tokens. Results are streamed as newline-delimited JSON (NDJSON) by default, or returned as a single buffered JSON object when `stream: false` (see **Response format** below).
 *
 *       This powers the [Jacobian Lens](https://neuronpedia.org/jlens) tool. The model is run once and the requested lens types share the same residual stream, so requesting both `LOGIT_LENS` and `JACOBIAN_LENS` is essentially free.
 *
 *       Provide **exactly one** of `prompt` (completion / raw text) or `chat` (instruct / chat-formatted turns). This is all most callers need.
 *
 *       _Advanced:_ instead of `prompt`/`chat` you may supply `inputTokenIds` to read out over an exact, pre-tokenized sequence verbatim (no tokenization and no generation). This is intended for faithfully reproducing a previous run's read-outs — e.g. re-running with a different `filterNonWordTokens` setting — by feeding back the token `id` values returned on each `token` message. Most callers should ignore this field.
 *
 *       **Multi-stream models (DeepSeek-V4):** these carry several residual streams per layer. Before the last layer, every lens type, the logit lens included, reads out from the mean of the streams (reported as `stream_reduce` on the `meta` message), the space the lenses were fitted in. At the last layer the read-out goes through the model's own output head, which combines the streams with learned per-token weights (reported as `final_layer_stream_reduce: "head"`), so its top-1 is the model's own prediction.
 *
 *       **Response format:** By default (`stream: true`) the endpoint responds with `Content-Type: application/x-ndjson` and streams one JSON object per line: a `meta` message describing the run, one `token` message per sequence position (prompt tokens then generated tokens), and finally a `done` message. If an error occurs mid-stream, an `error` message is emitted instead. Set `stream: false` to instead receive a single JSON object `{ meta, tokens, done }` once the run completes.
 *     tags:
 *       - Jacobian Lens
 *     requestBody:
 *       required: true
 *       content:
 *         application/json:
 *           schema:
 *             type: object
 *             required:
 *               - modelId
 *             properties:
 *               modelId:
 *                 type: string
 *                 description: The Neuronpedia model id to run the lens with.
 *                 maxLength: 128
 *                 example: qwen3.6-27b
 *               prompt:
 *                 type: string
 *                 description: Raw completion prompt. Provide exactly one of `prompt` or `chat` (unless `inputTokenIds` is supplied).
 *                 maxLength: 1024
 *                 example: "The capital of France is"
 *               chat:
 *                 type: array
 *                 description: Chat-formatted conversation turns. Provide exactly one of `prompt` or `chat` (unless `inputTokenIds` is supplied).
 *                 maxItems: 200
 *                 items:
 *                   type: object
 *                   required:
 *                     - role
 *                     - content
 *                   properties:
 *                     role:
 *                       type: string
 *                       enum: [user, assistant, system, tool]
 *                     content:
 *                       type: string
 *                       description: Message content, at most 10000 characters. May be empty for an assistant message that only calls tools.
 *                     toolCalls:
 *                       type: array
 *                       description: Assistant only. The tools this message calls, rendered by the model's chat template.
 *                       maxItems: 64
 *                       items:
 *                         type: object
 *                         required:
 *                           - name
 *                         properties:
 *                           name:
 *                             type: string
 *                           arguments:
 *                             type: object
 *                             description: The call's arguments, as a JSON object.
 *                           id:
 *                             type: string
 *                     toolCallId:
 *                       type: string
 *                       description: Tool only. The id of the call this message answers.
 *                 example:
 *                   - role: user
 *                     content: "What is the capital of France? Answer in 1 word."
 *               tools:
 *                 type: array
 *                 description: Tool definitions for `chat`, in the OpenAI function-schema shape. The chat template writes them into the prompt. Rejected if the model's chat template does not read tools.
 *                 maxItems: 128
 *                 items:
 *                   type: object
 *               type:
 *                 type: array
 *                 description: Which lens types to compute. Defaults to both.
 *                 maxItems: 2
 *                 items:
 *                   type: string
 *                   enum: [LOGIT_LENS, JACOBIAN_LENS]
 *                 default: [LOGIT_LENS, JACOBIAN_LENS]
 *               topN:
 *                 type: integer
 *                 description: Number of top read-out tokens to return per layer per position.
 *                 minimum: 1
 *                 maximum: 8
 *                 default: 8
 *               temperature:
 *                 type: number
 *                 description: Sampling temperature for generated tokens. 0 = greedy (argmax). Greedy runs are not guaranteed to be bit-identical, because the server batches concurrent requests, which slightly changes the numerics, so when two tokens are nearly tied the choice can differ between runs.
 *                 minimum: 0
 *                 maximum: 2
 *                 default: 0
 *               numCompletionTokens:
 *                 type: integer
 *                 description: Number of tokens to generate after the prompt. 0 = read out over the input only (no generation). The maximum depends on the model — 2048 for deepseek-v4-flash, 1024 for every other model.
 *                 minimum: 0
 *                 maximum: 2048
 *                 default: 128
 *               prependBos:
 *                 type: boolean
 *                 description: Whether to prepend a beginning-of-sequence token.
 *                 default: true
 *               enableThinking:
 *                 type: boolean
 *                 description: Enable "thinking" mode when applying a chat template (chat requests only).
 *                 default: false
 *               filterNonWordTokens:
 *                 type: boolean
 *                 description: Drop non-word tokens (punctuation/whitespace/symbol/special) from each position's read-out before selecting the top-n. The model's true top-1 per layer is always kept.
 *                 default: true
 *               steerTokens:
 *                 type: array
 *                 description: Read-outs to steer on (additively inject, negatively to suppress) into the residual stream.
 *                 maxItems: 16
 *                 items:
 *                   type: object
 *                   required:
 *                     - token
 *                     - type
 *                   properties:
 *                     token:
 *                       type: string
 *                       description: The exact decoded token string (whitespace preserved, e.g. " cat").
 *                       maxLength: 256
 *                     type:
 *                       type: string
 *                       enum: [LOGIT_LENS, JACOBIAN_LENS]
 *               steerLayers:
 *                 type: array
 *                 description: Layers to inject the steering direction at. Empty/omitted = the read-out layers.
 *                 maxItems: 512
 *                 items:
 *                   type: integer
 *               steerStrength:
 *                 type: number
 *                 description: Signed steering strength as a fraction of each position's residual norm (negative suppresses the read-out).
 *                 minimum: -50
 *                 maximum: 50
 *               steerAblate:
 *                 type: boolean
 *                 description: Ablate (project out) the read-out direction instead of additively steering. Mutually exclusive with steerStrength.
 *               swapToken:
 *                 type: object
 *                 description: SWAP target read-out to replace the source read-out (steerTokens[0]) with.
 *                 properties:
 *                   token:
 *                     type: string
 *                     maxLength: 256
 *                   type:
 *                     type: string
 *                     enum: [LOGIT_LENS, JACOBIAN_LENS]
 *               steerGeneratedTokens:
 *                 type: boolean
 *                 description: Apply the steer/swap intervention to generated tokens too.
 *                 default: false
 *               stream:
 *                 type: boolean
 *                 description: When true, stream results as NDJSON. When false, return a single buffered JSON object `{ meta, tokens, done }`.
 *                 default: true
 *               cachedTokenIds:
 *                 type: array
 *                 description: "Advanced. Token ids the client already has read-outs for (prefix reuse). The server reuses the longest common token-id prefix and only recomputes the new positions. Max 4096 ids."
 *                 maxItems: 4096
 *                 items:
 *                   type: integer
 *               inputTokenIds:
 *                 type: array
 *                 description: "Advanced. Exact, pre-tokenized sequence (in order) to read out over, bypassing tokenization and generation. Used to reproduce a previous run's read-outs by feeding back the token `id` values from a prior response. When provided, `prompt`/`chat` are not required. Max 4096 ids."
 *                 maxItems: 4096
 *                 items:
 *                   type: integer
 *           example:
 *             modelId: qwen3.6-27b
 *             chat: [
 *               { role: "user", content: "What is the capital of France? Answer in 1 word." }
 *             ]
 *             type: [LOGIT_LENS, JACOBIAN_LENS]
 *             topN: 8
 *             temperature: 0
 *             numCompletionTokens: 32
 *             stream: false
 *     responses:
 *       200:
 *         description: |
 *           When `stream` is true (default), an NDJSON stream (`application/x-ndjson`) with one JSON message per line: a single `meta` message, then one `token` message per position, then a final `done` message (or an `error` message). When `stream` is false, a single JSON object `{ meta, tokens, done }`.
 *         content:
 *           application/x-ndjson:
 *             schema:
 *               type: string
 *               description: Newline-delimited JSON messages (when `stream` is true).
 *             examples:
 *               stream:
 *                 summary: Example message lines
 *                 value: |
 *                   {"kind":"meta","model":"qwen3.6-27b","types":["LOGIT_LENS","JACOBIAN_LENS"],"layers_by_type":{"LOGIT_LENS":[0,1,2],"JACOBIAN_LENS":[0,1,2]},"top_n":8,"prompt_len":6,"num_completion_tokens":32,"temperature":0,"prepend_bos":true,"reuse_len":0}
 *                   {"kind":"token","position":0,"token":"The","id":464,"is_generated":false,"results":[{"type":"LOGIT_LENS","top_tokens":[["a"," the"]],"top_probs":[[0.12,0.08]]}]}
 *                   {"kind":"done","seq_len":38,"prompt_len":6,"vocab_size":151936,"completion":" Paris."}
 *           application/json:
 *             schema:
 *               type: object
 *               description: Buffered response (when `stream` is false).
 *               properties:
 *                 meta:
 *                   type: object
 *                   description: The run's `meta` message.
 *                 tokens:
 *                   type: array
 *                   description: One `token` message per sequence position.
 *                   items:
 *                     type: object
 *                 done:
 *                   type: object
 *                   description: The final `done` message, including the generated `completion` string.
 *       400:
 *         description: Invalid JSON, validation error, not exactly one of `prompt`/`chat` provided, or a steer/swap token that is not exactly one token in the model's vocabulary.
 *         content:
 *           application/json:
 *             schema:
 *               type: object
 *               properties:
 *                 error:
 *                   type: string
 *                 token:
 *                   type: string
 *                   description: Set when a steer/swap token is not in the vocabulary. The token as sent.
 *                 suggestedToken:
 *                   type: string
 *                   nullable: true
 *                   description: Set with `token`. The longest vocabulary token that is a prefix of `token` (as sent, or with one leading space), or null if there is none.
 *       500:
 *         description: Lens request failed or an internal error occurred.
 */
export async function POST(request: Request) {
  try {
    let body;
    try {
      body = await request.json();
    } catch (error) {
      return NextResponse.json({ error: 'Invalid JSON body' }, { status: 400 });
    }

    const validated = await lensPromptRequestSchema.validate(body);

    const hasPrompt = typeof validated.prompt === 'string' && validated.prompt.length > 0;
    const hasChat = Array.isArray(validated.chat) && validated.chat.length > 0;
    const hasInputTokenIds = Array.isArray(validated.inputTokenIds) && validated.inputTokenIds.length > 0;
    // When exact input token ids are supplied we read out over them verbatim
    // (no tokenization/generation), so `prompt`/`chat` aren't required.
    if (!hasInputTokenIds && hasPrompt === hasChat) {
      return NextResponse.json({ error: "Provide exactly one of 'prompt' or 'chat'" }, { status: 400 });
    }

    const inferenceResponse = await lensPromptStream(
      validated.modelId,
      // Field names match inference's one-for-one, so this only picks and narrows -- it is
      // not a translation. Still listed explicitly rather than spread, so a new field in the
      // public schema is a deliberate decision to forward rather than an automatic one.
      {
        type: (validated.type as LensType[] | undefined) ?? requestLensTypes(validated.modelId),
        prompt: !hasInputTokenIds && hasPrompt ? validated.prompt : undefined,
        chat: !hasInputTokenIds && hasChat ? (validated.chat as LensChatMessage[]) : undefined,
        tools: !hasInputTokenIds && hasChat && validated.tools?.length ? validated.tools : undefined,
        inputTokenIds: hasInputTokenIds ? (validated.inputTokenIds as number[]) : undefined,
        topN: validated.topN,
        temperature: validated.temperature,
        numCompletionTokens: validated.numCompletionTokens,
        prependBos: validated.prependBos,
        enableThinking: validated.enableThinking,
        cachedTokenIds: (validated.cachedTokenIds as number[] | undefined) ?? undefined,
        steerTokens: (validated.steerTokens as LensSteerToken[] | undefined) ?? undefined,
        steerLayers: (validated.steerLayers as number[] | undefined) ?? undefined,
        steerStrength: validated.steerStrength,
        steerAblate: validated.steerAblate,
        swapToken: (validated.swapToken as LensSteerToken | undefined) ?? undefined,
        steerGeneratedTokens: validated.steerGeneratedTokens,
        filterNonWordTokens: validated.filterNonWordTokens,
        stream: true,
      },
      request.signal,
    );

    if (!inferenceResponse.ok || !inferenceResponse.body) {
      const errorBody: Partial<LensErrorResponse> = await inferenceResponse
        .json()
        .catch(() => ({ error: inferenceResponse.statusText }));
      return NextResponse.json(
        {
          error: errorBody.error ?? `Lens request failed (${inferenceResponse.status})`,
          ...(typeof errorBody.token === 'string'
            ? { token: errorBody.token, suggestedToken: errorBody.suggestedToken ?? null }
            : {}),
        },
        { status: inferenceResponse.status >= 400 ? inferenceResponse.status : 500 },
      );
    }

    // Non-streaming callers get the same messages buffered into a single JSON
    // object. The upstream inference call always streams (see lensPromptStream),
    // so we consume that stream here without touching the pass-through path below.
    if (!validated.stream) {
      const text = await inferenceResponse.text();
      let meta: LensMetaMessage | null = null;
      const tokens: LensTokenMessage[] = [];
      let done: LensDoneMessage | null = null;
      for (const line of text.split('\n')) {
        const trimmed = line.trim();
        if (!trimmed) {
          continue;
        }
        let msg;
        try {
          msg = JSON.parse(trimmed);
        } catch {
          continue;
        }
        if (msg.kind === 'meta') {
          meta = msg as LensMetaMessage;
        } else if (msg.kind === 'token') {
          tokens.push(msg as LensTokenMessage);
        } else if (msg.kind === 'done') {
          done = msg as LensDoneMessage;
        } else if (msg.kind === 'error') {
          return NextResponse.json({ error: msg.error || 'Lens stream error' }, { status: 500 });
        }
      }
      if (!meta || !done) {
        return NextResponse.json({ error: 'Lens request produced incomplete data' }, { status: 500 });
      }
      return NextResponse.json({ meta, tokens, done });
    }

    // Pipe the NDJSON stream to the browser. Inference emits the frames in the shape this route
    // publishes, so there is nothing to rewrite on the way past. If the upstream connection drops
    // mid-stream, the status code is already sent. End with an `error` frame instead of an error
    // on the pipe, which Next.js reports as "failed to pipe response".
    const upstream = inferenceResponse.body.getReader();
    const encoder = new TextEncoder();
    const pipedBody = new ReadableStream<Uint8Array>({
      async pull(controller) {
        try {
          const { done, value } = await upstream.read();
          if (done) {
            controller.close();
          } else {
            controller.enqueue(value);
          }
        } catch (error) {
          // The caller hung up, so nobody is left to tell.
          if (!request.signal.aborted) {
            console.warn('Lens stream lost its upstream connection:', error);
            const frame: LensErrorMessage = { kind: 'error', error: 'The lens stream was interrupted.' };
            controller.enqueue(encoder.encode(`${JSON.stringify(frame)}\n`));
          }
          controller.close();
        }
      },
      cancel: (reason) => upstream.cancel(reason),
    });
    return new Response(pipedBody, {
      status: 200,
      headers: {
        'Content-Type': 'application/x-ndjson; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
      },
    });
  } catch (error) {
    console.error('Error in lens prompt route:', error);
    if (error instanceof yup.ValidationError) {
      return NextResponse.json({ error: 'Validation error', details: error.errors }, { status: 400 });
    }
    return NextResponse.json({ error: error instanceof Error ? error.message : String(error) }, { status: 500 });
  }
}
