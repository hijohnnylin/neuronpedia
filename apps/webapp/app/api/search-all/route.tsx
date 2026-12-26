// TODO: rewrite this entirely. has a bunch of lazy var things going on.

import {
  InferenceActivationAllResponse,
  InferenceActivationAllResult,
} from '@/components/provider/inference-activation-all-provider';
import { badRequest } from '@/lib/api-error';
import { ActivationAllBatchResponse, ActivationAllResponse } from '@/lib/api/inference-types';
import { prisma } from '@/lib/db';
import { createInferenceActivationsAndReturn } from '@/lib/db/activation';
import { getNeuronsForSearcher } from '@/lib/db/neuron';
import { sourceSetRanksByPercentile } from '@/lib/db/neuron-dashboard';
import { assertUserCanAccessModelAndSourceSet } from '@/lib/db/userCanAccess';
import {
  DEMO_MODE,
  INFERENCE_ACTIVATION_USER_ID_DO_NOT_INCLUDE_IN_PUBLIC_ACTIVATIONS,
  PUBLIC_ACTIVATIONS_USER_IDS,
} from '@/lib/env';
import { modelHasBos, runInferenceActivationAll, tokenizeText } from '@/lib/utils/inference';
import { fitsSavedSearchIndex } from '@/lib/utils/saved-search';
import {
  FIRST_TOKEN_EXTRA_RESULTS,
  indexesWithoutFirstToken,
  topWithoutFirstToken,
  withoutFirstToken,
} from '@/lib/utils/search-first-token';
import { RequestOptionalUser, withOptionalUser } from '@/lib/with-user';
import { NextResponse } from 'next/server';

// Hobby plans don't support > 60 seconds
// export const maxDuration = 120;

const NUMBER_TOP_RESULTS = 50;
const DEFAULT_DENSITY_THRESHOLD = -1;

/**
 * @swagger
 * /api/search-all:
 *   post:
 *     summary: Top Features for Entire Text
 *     description: Returns the top features for a given text input. Equivalent to the https://neuronpedia.org/search functionality. Contact us to increase your rate limit for free if you hit it.
 *     tags:
 *       - Search via Inference
 *     security:
 *       - apiKey: []
 *     requestBody:
 *       required: true
 *       content:
 *         application/json:
 *           schema:
 *             type: object
 *             properties:
 *               modelId:
 *                 description: The model to search.
 *                 type: string
 *                 required: true
 *                 default: gpt2-small
 *               sourceSet:
 *                 description: The SAE set to search.
 *                 type: string
 *                 required: true
 *                 default: res-jb
 *               text:
 *                 oneOf:
 *                   - type: string
 *                   - type: array
 *                     items:
 *                       type: string
 *                 description: The custom text to run through the model. Either a single string or an array of strings.
 *                 required: true
 *                 default: hello world
 *               selectedLayers:
 *                 description: The SAE IDs to search. Use [] to search all SAEs in this SAE set.
 *                 type: array
 *                 items:
 *                   type: string
 *                 default:
 *                   - 6-res-jb
 *               sortIndexes:
 *                 description: The token(s) to sort by. Specify multiple to sort by the sum of the selected tokens. Use [] to sort by max activation of any token (default behavior). In this "hello world" example, a <|endoftext|> is automatically prepended, so sorting by index 1 means we sort by token " hello".
 *                 type: array
 *                 items:
 *                   type: number
 *                 default:
 *                   - 1
 *               ignoreBos:
 *                 description: Don't return results where the top token activation is the BOS token. If the model has no BOS token, the first token is left out instead (single text only).
 *                 type: boolean
 *                 default: true
 *               densityThreshold:
 *                 description: Don't return features with a density greater than this threshold. Should be between 0 and 1. -1 means no threshold (default).
 *                 type: number
 *                 default: -1
 *               numResults:
 *                 description: The max number of results to return. May return fewer if density threshold is used. Max is 100.
 *                 type: number
 *                 default: 50
 *     responses:
 *       200:
 *         description: Successful search with results
 *         content:
 *           application/json:
 *             schema:
 *               type: object
 *               properties:
 *                 tokens:
 *                   type: array
 *                   items:
 *                     type: string
 *                 result:
 *                   type: array
 *                   items:
 *                     type: object
 *                     properties:
 *                       modelId:
 *                         type: string
 *                       layer:
 *                         type: string
 *                       index:
 *                         type: string
 *                       values:
 *                         type: array
 *                         items:
 *                           type: number
 *                       maxValue:
 *                         type: number
 *                       maxValueIndex:
 *                         type: number
 *                       rankedByLowest:
 *                         description: Only for neuron source sets ranked by percentile. True when the neuron matched by its lowest (most negative) activation on the sort tokens, not its highest.
 *                         type: boolean
 *       400:
 *         description: Invalid request body or missing search text.
 *       500:
 *         description: Internal server error during the search process.
 */

export const POST = withOptionalUser(async (request: RequestOptionalUser) => {
  const body = await request.json();
  if (body.text === undefined || body.text === null || body.text === '') {
    throw badRequest('Missing search text.');
  }

  console.log(body);

  const { modelId } = body;
  if (typeof modelId !== 'string' || modelId === '') {
    throw badRequest('Missing modelId.');
  }
  const sourceSetName = body.sourceSet;
  if (typeof sourceSetName !== 'string' || sourceSetName === '') {
    throw badRequest('Missing sourceSet.');
  }
  if (
    typeof body.text !== 'string' &&
    !(Array.isArray(body.text) && body.text.every((t: unknown) => typeof t === 'string'))
  ) {
    throw badRequest('text must be a string or an array of strings.');
  }
  if (body.selectedLayers !== undefined && !Array.isArray(body.selectedLayers)) {
    throw badRequest('selectedLayers must be an array.');
  }
  if (body.sortIndexes !== undefined && !Array.isArray(body.sortIndexes)) {
    throw badRequest('sortIndexes must be an array.');
  }
  const selectedLayers = ((body.selectedLayers || []) as string[]).sort();
  const sortIndexes = ((body.sortIndexes || []) as number[]).sort();
  // Same default as the SavedSearch column and the documented request field.
  const ignoreBos = body.ignoreBos ?? true;
  if (typeof ignoreBos !== 'boolean') {
    throw badRequest('ignoreBos must be a boolean.');
  }

  if (body.numResults !== undefined && typeof body.numResults !== 'number') {
    throw badRequest('numResults must be a number.');
  }
  const numResults = body.numResults || NUMBER_TOP_RESULTS;
  if (numResults < 1) {
    throw badRequest('numResults must be greater than 0.');
  } else if (numResults > 100) {
    throw badRequest('numResults must be less than 100.');
  }

  if (body.densityThreshold !== undefined && typeof body.densityThreshold !== 'number') {
    throw badRequest('densityThreshold must be a number.');
  }
  const densityThreshold = body.densityThreshold || DEFAULT_DENSITY_THRESHOLD;
  if (densityThreshold !== DEFAULT_DENSITY_THRESHOLD && (densityThreshold <= 0 || densityThreshold >= 1)) {
    throw badRequest('densityThreshold must be between 0 and 1.');
  }

  // Throws a 404 ApiError, which the wrapper renders. Catching it here to return 500 was
  // reporting a caller's typo as a Neuronpedia outage.
  await assertUserCanAccessModelAndSourceSet(modelId, sourceSetName, request.user);
  const rankByPercentile = await sourceSetRanksByPercentile(modelId, sourceSetName);

  // if it's a batch search, we don't need to check savedSearch or fetch the feature
  if (Array.isArray(body.text)) {
    const resultsBatch = (await runInferenceActivationAll(
      modelId,
      sourceSetName,
      body.text,
      numResults,
      selectedLayers,
      sortIndexes,
      ignoreBos,
      request.user,
      rankByPercentile,
    )) as ActivationAllBatchResponse;

    const batchResults: InferenceActivationAllResponse[] = [];
    resultsBatch.results.forEach((promptSearchAllResult) => {
      const result: InferenceActivationAllResponse = {
        tokens: promptSearchAllResult.tokens,
        result: promptSearchAllResult.activations.map((activation) => ({
          modelId,
          layer: activation.source,
          index: activation.index.toString(),
          maxValue: activation.maxValue,
          maxValueIndex: activation.maxValueIndex,
          values: activation.values,
          neuron: undefined,
          dfaValues: activation.dfaValues ?? undefined,
          dfaTargetIndex: activation.dfaTargetIndex ?? undefined,
          dfaMaxValue: activation.dfaMaxValue ?? undefined,
          rankedByLowest: activation.rankedByLowest ?? undefined,
        })),
        sortIndexes,
      };
      batchResults.push(result);
    });

    return NextResponse.json({ results: batchResults });
  }
  const skipFirstToken = ignoreBos && sortIndexes.length === 0 && !(await modelHasBos(modelId));

  // see if we found this before. The cache key has no ranking method, so percentile searches skip it, and so do
  // searches without the first token, which have older results saved under the same key.
  const useSavedSearch = !rankByPercentile && !skipFirstToken;
  const savedSearch = !useSavedSearch
    ? null
    : await prisma.savedSearch.findUnique({
        where: {
          modelId_query: {
            modelId,
            query: body.text,
            selectedLayers,
            sortByIndexes: sortIndexes,
            sourceSet: sourceSetName,
            ignoreBos,
            numResults,
            densityThreshold,
          },
        },
        include: {
          activations: {
            orderBy: {
              order: 'asc',
            },
            include: {
              activation: {
                include: {
                  neuron: {
                    include: {
                      activations: {
                        orderBy: {
                          maxValue: 'desc',
                        },
                        take: 1,
                        where: {
                          creatorId: {
                            in: PUBLIC_ACTIVATIONS_USER_IDS,
                          },
                        },
                      },
                      explanations: {
                        // include: {
                        //   author: {
                        //     select: {
                        //       name: true,
                        //     },
                        //   },
                        //   votes: true,
                        // },
                        orderBy: [{ scoreV2: 'desc' }, { scoreV1: 'desc' }],
                      },
                      model: true,
                    },
                  },
                },
              },
            },
          },
        },
      });

  let hasMissingNeuron = false;

  if (savedSearch) {
    console.log('found saved search');
    const activations = savedSearch.activations.map((a) => a.activation);
    // eslint-disable-next-line
    var { tokens } = savedSearch;
    // eslint-disable-next-line
    var searchResults: InferenceActivationAllResult[] = [];
    activations.forEach((activation) => {
      searchResults.push({
        modelId,
        layer: activation.layer,
        index: activation.neuron.index,
        maxValue: activation.maxValue,
        maxValueIndex: activation.maxValueTokenIndex,
        values: activation.values,
        neuron: activation.neuron,
        dfaValues: activation.dfaValues ?? undefined,
        dfaMaxValue: activation.dfaMaxValue !== null ? activation.dfaMaxValue : undefined,
        dfaTargetIndex: activation.dfaTargetIndex !== null ? activation.dfaTargetIndex : undefined,
      });
    });
  } else {
    console.log('no saved search found');
    let rankIndexes = sortIndexes;
    let numToRequest = numResults;
    if (skipFirstToken && rankByPercentile) {
      rankIndexes = indexesWithoutFirstToken((await tokenizeText(modelId, body.text, false)).tokens.length);
    } else if (skipFirstToken) {
      // Without percentiles, the inference server ranks by the sum over the tokens given, not by the max. So ask for
      // more results and rank them here.
      numToRequest += FIRST_TOKEN_EXTRA_RESULTS * Math.max(selectedLayers.length, 1);
    }
    const result: ActivationAllResponse = (await runInferenceActivationAll(
      modelId,
      sourceSetName,
      body.text,
      numToRequest,
      selectedLayers,
      rankIndexes,
      ignoreBos,
      request.user,
      rankByPercentile,
    )) as ActivationAllResponse;

    console.log('got activations: ', result.activations.length);
    console.log('got tokens: ', result.tokens.length);

    // A text of one token has nothing else to rank by.
    if (skipFirstToken && result.tokens.length > 1) {
      result.activations = rankByPercentile
        ? result.activations.map(withoutFirstToken)
        : topWithoutFirstToken(result.activations, numResults);
    } else {
      result.activations = result.activations.slice(0, numResults);
    }

    const neuronData = await getNeuronsForSearcher(modelId, sourceSetName, result, request.user);
    console.log('got neurons');
    // var so that it can be accessed later in the outer scope
    // eslint-disable-next-line
    var { tokens } = result;
    const { activations } = result;

    // create searchresults
    // eslint-disable-next-line
    var searchResults: InferenceActivationAllResult[] = [];
    activations.forEach((activation) => {
      const neuron = neuronData.find(
        (neuronDataNeuron) =>
          neuronDataNeuron.index === activation.index.toString() && neuronDataNeuron.layer === activation.source,
      );
      if (!neuron) {
        console.log(`couldnt find neuron for activation: ${activation.index}`);
        hasMissingNeuron = true;

        searchResults.push({
          modelId,
          layer: activation.source,
          index: activation.index.toString(),
          maxValue: activation.maxValue,
          maxValueIndex: activation.maxValueIndex,
          values: activation.values,
          neuron: undefined,
          dfaValues: activation.dfaValues ?? undefined,
          dfaTargetIndex: activation.dfaTargetIndex ?? undefined,
          dfaMaxValue: activation.dfaMaxValue ?? undefined,
          rankedByLowest: activation.rankedByLowest ?? undefined,
        });
        return;
      }
      if (densityThreshold !== DEFAULT_DENSITY_THRESHOLD && neuron.frac_nonzero > densityThreshold) {
        // don't save this because it's too dense
        console.log(`skipping dense neuron: ${neuron.index}`);
        return;
      }
      // A percentile rank already says how strong a match is, and it can be on the negative side.
      if (
        rankByPercentile ||
        (sortIndexes.length === 0 && activation.maxValue > 0) ||
        (sortIndexes.length > 0 && activation.sumValues != null && activation.sumValues > 0)
      ) {
        searchResults.push({
          modelId,
          layer: neuron.layer,
          index: neuron.index,
          maxValue: activation.maxValue,
          maxValueIndex: activation.maxValueIndex,
          values: activation.values,
          neuron,
          dfaValues: activation.dfaValues ?? undefined,
          dfaTargetIndex: activation.dfaTargetIndex ?? undefined,
          dfaMaxValue: activation.dfaMaxValue ?? undefined,
          rankedByLowest: activation.rankedByLowest ?? undefined,
        });
      }
    });
  }

  const toReturn: InferenceActivationAllResponse = {
    tokens,

    result: searchResults,
    sortIndexes,
  };

  const canSaveSearch =
    useSavedSearch &&
    fitsSavedSearchIndex({
      modelId,
      query: body.text,
      selectedLayers,
      sourceSet: sourceSetName,
      sortByIndexes: sortIndexes,
    });

  // if not a cached retrieval, make savedsearch
  if (!savedSearch && !hasMissingNeuron && canSaveSearch) {
    // look up the userid to use for creating search
    if (request.user) {
      // eslint-disable-next-line
      var userIdForSearch = request.user.id;
    } else {
      // eslint-disable-next-line
      var userIdForSearch = INFERENCE_ACTIVATION_USER_ID_DO_NOT_INCLUDE_IN_PUBLIC_ACTIVATIONS;
    }

    // create all the activations first
    // then connect all
    const toCreateMany: {
      tokens: string[];
      index: string;
      layer: string;
      modelId: string;
      maxValue: number;
      maxValueTokenIndex: number;
      minValue: number;
      values: number[];
      dfaValues: number[] | undefined;
      dfaTargetIndex: number | undefined;
      dfaMaxValue: number | undefined;
      creatorId: string;
    }[] = [];

    console.log(`creating: ${searchResults.length}`);

    searchResults.forEach((searchResult) => {
      if (searchResult.neuron) {
        toCreateMany.push({
          tokens,
          index: searchResult.index,
          layer: searchResult.layer,
          modelId,
          maxValue: searchResult.maxValue,
          maxValueTokenIndex: searchResult.maxValueIndex,
          minValue: Math.min(...searchResult.values),
          values: searchResult.values,
          dfaValues: searchResult.dfaValues,
          dfaTargetIndex: searchResult.dfaTargetIndex,
          dfaMaxValue: searchResult.dfaMaxValue,

          creatorId: userIdForSearch,
        });
      }
    });

    const actIds = await createInferenceActivationsAndReturn(modelId, sourceSetName, toCreateMany, request.user);

    console.log(`${actIds.length} activations created`);

    // make actIds the same order as searchResult
    const matchingActIds: {
      id: string;
      modelId: string;
      layer: string;
      index: string;
    }[] = [];
    toReturn.result.forEach((r) => {
      actIds.forEach((actId: any) => {
        if (actId.modelId === r.modelId && actId.layer === r.layer && actId.index === r.index) {
          matchingActIds.push(actId);
        }
      });
    });

    if (DEMO_MODE) {
      console.log('skipping saved search creation in demo mode');
    } else {
      const savedSearch = await prisma.savedSearch.create({
        data: {
          modelId,
          query: body.text,
          selectedLayers,
          sortByIndexes: sortIndexes,

          tokens,

          userId: userIdForSearch,
          sourceSet: sourceSetName,
          ignoreBos,
          numResults,
          densityThreshold,
        },
      });

      console.log('savedSearchCreated');

      // create the connections
      const toConnectNew: {
        savedSearchId: string;
        activationId: string;
        order: number;
      }[] = [];

      matchingActIds.forEach((item, i) => {
        toConnectNew.push({
          order: i,
          savedSearchId: savedSearch.id,
          activationId: item.id,
        });
      });

      await prisma.savedSearchActivation.createMany({
        data: toConnectNew,
      });
      console.log(`connections created: ${toConnectNew.length}`);
    }
  }

  return NextResponse.json(toReturn);
});
