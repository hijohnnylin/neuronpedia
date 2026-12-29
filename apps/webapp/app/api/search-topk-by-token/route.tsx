import { ApiError } from '@/lib/api-error';
import { ActivationTopkByTokenBatchResponse, ActivationTopkByTokenResponse } from '@/lib/api/inference-types';
import { getNeuronsForTopkSearcherExplanationOnly } from '@/lib/db/neuron';
import { assertUserCanAccessModelAndSource } from '@/lib/db/userCanAccess';
import { getActivationsTopKByToken, SearchTopKResult } from '@/lib/utils/inference';
import { getSourceSetNameFromSource, sourceSetIgnoresDensity } from '@/lib/utils/source';
import { RequestOptionalUser, withOptionalUser } from '@/lib/with-user';
import { NextResponse } from 'next/server';
import { boolean, mixed, number, object, string, ValidationError } from 'yup';

export const maxDuration = 30;

const NUMBER_TOPK_RESULTS = 10;
const DEFAULT_DENSITY_THRESHOLD = 0.01;

const searchWithTopKRequestSchema = object({
  modelId: string().required().max(50),
  source: string().required().max(50),
  text: mixed().required(),
  numResults: number().optional().min(1).max(20).default(NUMBER_TOPK_RESULTS),
  ignoreBos: boolean().optional().default(true),
  densityThreshold: number().optional().default(DEFAULT_DENSITY_THRESHOLD),
});

/**
 * @swagger
 * /api/search-topk-by-token:
 *   post:
 *     summary: Top Features for Text by Token
 *     tags:
 *       - Search TopK by Token
 *     description: Returns the top-k activating features for each token in the provided text
 *     requestBody:
 *       required: true
 *       content:
 *         application/json:
 *           schema:
 *             type: object
 *             required:
 *               - modelId
 *               - source
 *               - text
 *             properties:
 *               modelId:
 *                 type: string
 *                 description: ID of the model to search
 *                 maxLength: 50
 *                 example: "gpt2-small"
 *               source:
 *                 type: string
 *                 description: Source name to search
 *                 maxLength: 50
 *                 example: "6-res-jb"
 *               text:
 *                 oneOf:
 *                   - type: string
 *                   - type: array
 *                     items:
 *                       type: string
 *                 description: Text to analyze
 *                 maxLength: 1000
 *                 example: "The quick brown fox jumps over the lazy dog"
 *               numResults:
 *                 type: number
 *                 description: Number of top features to return per token
 *                 minimum: 1
 *                 maximum: 20
 *                 default: 10
 *                 example: 10
 *               ignoreBos:
 *                 type: boolean
 *                 description: Whether to omit sequence-boundary tokens (beginning-of-sequence and end-of-sequence) and their features from the results. If the model has no beginning-of-sequence token, the first token is returned with no features instead (single text only).
 *                 default: true
 *                 example: true
 *               densityThreshold:
 *                 type: number
 *                 description: Filter features by density threshold (0-1)
 *                 minimum: 0
 *                 maximum: 1
 *                 default: 0.01
 *                 example: 0.01
 *     responses:
 *       200:
 *         description: Successful response with top-k activations by token
 *       400:
 *         description: Bad request, validation error
 */

export const POST = withOptionalUser(async (request: RequestOptionalUser) => {
  try {
    const body = await searchWithTopKRequestSchema.validate(await request.json());

    const { modelId, source, text, numResults, ignoreBos } = body;

    if (typeof text !== 'string' && !Array.isArray(text)) {
      throw new Error('text must be a string or array of strings.');
    }

    const densityThreshold = body.densityThreshold || -1;
    if (densityThreshold !== -1 && (densityThreshold <= 0 || densityThreshold >= 1)) {
      throw new Error('densityThreshold must be between 0 and 1.');
    }

    await assertUserCanAccessModelAndSource(modelId, source, request.user);

    const result = await getActivationsTopKByToken(modelId, source, text, numResults, ignoreBos, request.user);

    // for batch don't return the neurons
    if (Array.isArray(text)) {
      const batchResult = result as ActivationTopkByTokenBatchResponse;
      const toReturn: SearchTopKResult[] = [];
      batchResult.results.forEach((promptResult) => {
        toReturn.push({
          source,
          // Deliberately not filtered on `isSpecial` the way the single-prompt
          // path below is. That asymmetry predates the flag — the batch path
          // never had the EOS filter — so it is left alone here and the flag is
          // simply passed through for callers to act on.
          results: promptResult.results.map((r) => ({
            position: r.tokenPosition,
            token: r.token,
            isSpecial: r.isSpecial,
            topFeatures: r.topFeatures.map((f) => ({
              activationValue: f.activationValue,
              featureIndex: f.featureIndex,
              feature: undefined,
            })),
          })),
        });
      });
      return NextResponse.json({ results: toReturn });
    }

    const singleResult = result as ActivationTopkByTokenResponse;

    const neuronData = await getNeuronsForTopkSearcherExplanationOnly(modelId, source, singleResult, request.user);

    // make a toReturn object
    const toReturn: SearchTopKResult = {
      source,
      results: singleResult.results.map((r) => ({
        position: r.tokenPosition,
        token: r.token,
        isSpecial: r.isSpecial,
        topFeatures: r.topFeatures.map((f) => ({
          activationValue: f.activationValue,
          featureIndex: f.featureIndex,
          // A neuron whose dashboard is in files has no row until something is written for it.
          feature: neuronData.find((n) => n.index === f.featureIndex.toString()) ?? {
            modelId,
            layer: source,
            index: f.featureIndex.toString(),
            sourceSetName: getSourceSetNameFromSource(source),
            explanations: [],
          },
        })),
      })),
    };

    // The inference server's `ignore_bos` only drops position 0, so a trailing
    // EOS survives it. `isSpecial` comes from the tokenizer's own special-token
    // ids, which is how this stays a filter on scaffolding generally rather than
    // a list of literals that has to grow with every model family.
    if (ignoreBos) {
      toReturn.results = toReturn.results.filter((r) => !r.isSpecial);

      // Position 0 is still here only when the model has no BOS token. Its first token then sets off mostly the same
      // features whatever the word is, so keep the token but not its features.
      const [first] = toReturn.results;
      if (first?.position === 0 && toReturn.results.length > 1) {
        first.topFeatures = [];
      }
    }

    // remove all that are below the density threshold
    if (densityThreshold !== -1 && !sourceSetIgnoresDensity(getSourceSetNameFromSource(source))) {
      toReturn.results = toReturn.results.map((r) => {
        // A feature with no density stats (a neuron with no row) is kept.
        r.topFeatures = r.topFeatures.filter(
          (f) =>
            f.feature?.frac_nonzero === undefined ||
            (f.feature.frac_nonzero && f.feature.frac_nonzero <= densityThreshold),
        );
        return r;
      });
    }

    return NextResponse.json(toReturn);
  } catch (error) {
    console.error('error', error);
    if (error instanceof ValidationError) {
      return NextResponse.json({ message: error.message }, { status: 400 });
    }
    if (error instanceof ApiError) {
      throw error;
    }
    return NextResponse.json({ message: error instanceof Error ? error.message : 'Unknown Error' }, { status: 500 });
  }
});
