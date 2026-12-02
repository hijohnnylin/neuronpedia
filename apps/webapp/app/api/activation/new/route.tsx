import { badRequest } from '@/lib/api-error';
import { prisma } from '@/lib/db';
import { assertUserCanAccessModelAndSourceSet } from '@/lib/db/userCanAccess';
import { getActivationForFeature } from '@/lib/utils/inference';
import { getSourceSetNameFromSource } from '@/lib/utils/source';
import { RequestOptionalUser, withOptionalUser } from '@/lib/with-user';
import { NextResponse } from 'next/server';

/**
 * @swagger
 * /api/activation/new:
 *   post:
 *     summary: Feature Activation for Text
 *     description: Gets activation values for a given feature when processing custom input text. Equivalent to going to a feature page and entering custom text. The example shows this feature https://neuronpedia.org/gpt2-small/9-res-jb/200
 *     tags:
 *       - Activations
 *     requestBody:
 *       required: true
 *       content:
 *         application/json:
 *           schema:
 *             type: object
 *             required:
 *               - feature
 *               - customText
 *             properties:
 *               feature:
 *                 type: object
 *                 properties:
 *                   modelId:
 *                     description: The model the feature is in.
 *                     type: string
 *                     required: true
 *                     default: gpt2-small
 *                   source:
 *                     description: The SAE ID the feature is in.
 *                     type: string
 *                     required: true
 *                     default: 9-res-jb
 *                   index:
 *                     description: The index of the feature.
 *                     type: string
 *                     required: true
 *                     default: "200"
 *               customText:
 *                 oneOf:
 *                   - type: string
 *                   - type: array
 *                     items:
 *                       type: string
 *                 description: The custom text to process. Either a single string or an array of strings.
 *                 required: true
 *                 default: Hello world
 *               ignoreBos:
 *                 type: boolean
 *                 description: When true, omits the leading beginning-of-sequence token (and its activation value) from the result.
 *                 default: false
 *     responses:
 *       200:
 *         description: Successful response, with activation data
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/InferenceActivationResultSingle'
 *       400:
 *         description: Bad request, missing or invalid input
 *       401:
 *         description: Unauthorized, user doesn't have access to the model or SAE set
 *       500:
 *         description: Internal server error
 *
 * components:
 *   schemas:
 *     NeuronSchema:
 *       type: object
 *       required:
 *         - modelId
 *         - source
 *         - index
 *       properties:
 *         modelId:
 *           type: string
 *         source:
 *           type: string
 *         index:
 *           type: string
 *         sourceSetName:
 *           type: string
 *     InferenceActivationResultSingle:
 *       type: object
 *       properties:
 *         tokens:
 *           type: array
 *           items:
 *             type: string
 *         activations:
 *           type: object
 *           properties:
 *             layer:
 *               type: string
 *             index:
 *               type: number
 *             values:
 *               type: array
 *               items:
 *                 type: number
 *             maxValue:
 *               type: number
 *             maxValueIndex:
 *               type: number
 *             dfaValues:
 *               type: array
 *               items:
 *                 type: number
 *             dfaTargetIndex:
 *               type: number
 *             dfaMaxValue:
 *               type: number
 *         error:
 *           type: string
 */

export const POST = withOptionalUser(async (request: RequestOptionalUser) => {
  const body = await request.json();

  let { neuron } = body;
  if (!neuron) {
    neuron = body.feature;
  }
  if (!neuron.layer) {
    neuron.layer = neuron.source;
  }
  if (!neuron.modelId || (!neuron.layer && !neuron.source) || !neuron.index) {
    throw badRequest('Invalid feature.');
  }
  // API callers send the index as a number, but the database and inference take a string.
  neuron.index = String(neuron.index);
  if (!body.customText) {
    throw badRequest('Missing custom text.');
  }

  const sourceSetName = getSourceSetNameFromSource(neuron.layer);
  try {
    await assertUserCanAccessModelAndSourceSet(neuron.modelId, sourceSetName, request.user);
  } catch (error) {
    return NextResponse.json({ message: error instanceof Error ? error.message : 'Unknown Error' }, { status: 500 });
  }
  // The dashboard hides the test box when inference is off, but this route takes unauthenticated
  // calls, so the guard has to exist here too rather than only in the UI.
  const target = await prisma.neuron.findUnique({
    where: {
      modelId_layer_index: { modelId: neuron.modelId, layer: neuron.layer, index: neuron.index.toString() },
    },
    select: {
      hasVector: true,
      model: { select: { inferenceEnabled: true } },
      source: { select: { inferenceEnabled: true } },
    },
  });
  let inferenceEnabled: boolean | undefined;
  if (target) {
    // A vector is run by the model alone, so it only needs the model to be enabled. An SAE feature
    // needs its source loaded on a host, which is what the source flag tracks.
    inferenceEnabled = target.hasVector ? target.model.inferenceEnabled : target.source?.inferenceEnabled;
  } else {
    // A source set with dashboard files has no Neuron rows, so check the index and source instead.
    const source = await prisma.source.findUnique({
      where: { modelId_id: { modelId: neuron.modelId, id: neuron.layer } },
      select: {
        inferenceEnabled: true,
        set: { select: { externalDashboardsUrl: true, model: { select: { neuronsPerLayer: true } } } },
      },
    });
    const index = neuron.index.toString();
    if (
      !source?.set.externalDashboardsUrl ||
      !/^\d+$/.test(index) ||
      parseInt(index, 10) >= source.set.model.neuronsPerLayer
    ) {
      return NextResponse.json({ message: 'Feature not found.' }, { status: 404 });
    }
    inferenceEnabled = source.inferenceEnabled;
  }
  if (!inferenceEnabled) {
    return NextResponse.json(
      { message: `Inference is not enabled for ${neuron.modelId}/${neuron.layer}.` },
      { status: 400 },
    );
  }

  const activation = await getActivationForFeature(neuron, body.customText, request.user, body.ignoreBos === true);

  return NextResponse.json(activation);
});
