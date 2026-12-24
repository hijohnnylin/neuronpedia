import { INKLING_MODEL_ID } from '@/lib/utils/looped-transformers';
import { FeaturePreset } from '@/lib/utils/steer';

export type InklingSteerPreset = FeaturePreset & { alias: string; prompt: string };

const STORY = 'Write a two-sentence story.';
const DREAM = 'Describe a dream in two sentences.';

function steerPreset(
  name: string,
  alias: string,
  prompt: string,
  exampleSteerOutputId: string,
  feature: { layer: string; index: number; strength: number; explanation: string },
): InklingSteerPreset {
  return { name, alias, prompt, exampleSteerOutputId, features: [{ modelId: INKLING_MODEL_ID, ...feature }] };
}

// Used by the steer page's presets and the Looped Transformers page's Steering panel. A number as the layer means a
// neuron. Those are in layers after the loop, which have no explanations, so theirs here describe the words each neuron
// makes more likely, and each strength is just below where the reply starts repeating one word, so retest before
// changing a strength or a prompt. The others are SAE features.
export const INKLING_STEER_PRESETS: InklingSteerPreset[] = [
  steerPreset('🎵 Music', 'music', STORY, 'cmxzftc0m00h5r6fg1scg6s08', {
    layer: '45',
    index: 70216,
    strength: 15,
    explanation: 'songs and music',
  }),
  steerPreset('🌙 Moon', 'moon', STORY, 'cmxzftvua00h9r6fgd4d9pze0', {
    layer: '43',
    index: 72119,
    strength: 130,
    explanation: 'moon',
  }),
  steerPreset(
    '⭐ Stars',
    'stars',
    'Give me a name for my new boat, and say why in one sentence.',
    'cmxzfu29100hbr6fgj3wuqafh',
    {
      layer: '45',
      index: 70231,
      strength: 13,
      explanation: 'stars',
    },
  ),
  steerPreset('🏔️ Mountains', 'mountains', DREAM, 'cmxzfu8xa00hfr6fgdfuhodzi', {
    layer: '43',
    index: 68778,
    strength: 80,
    explanation: 'mountains',
  }),
  steerPreset('🐦 Birds', 'birds', DREAM, 'cmxzfufa200hjr6fgrsu42iu7', {
    layer: '43',
    index: 80830,
    strength: 80,
    explanation: 'birds',
  }),
  steerPreset('🌸 Flowers', 'flowers', 'Write a short poem.', 'cmxzfulgz00hlr6fg5at2493m', {
    layer: '43',
    index: 81265,
    strength: -60,
    explanation: 'flowers',
  }),
  steerPreset('🍔 Burgers', 'burgers', 'pick one tasty meal. respond with nothing else.', 'cmy0hwep70030nvbms5wm7ojk', {
    layer: '35-residpost-matryoshka-32k',
    index: 2193,
    strength: 214.88,
    explanation: 'sandwiches and burgers',
  }),
  steerPreset('⚔️ Civil War', 'civil-war', 'name one historical event.', 'cmy0i19pm004wnvbm6sbp4kf7', {
    layer: '35-residpost-matryoshka-32k',
    index: 10801,
    strength: 224.61,
    explanation: 'Confederate and Union Army',
  }),
];
