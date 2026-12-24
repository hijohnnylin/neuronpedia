import { NPSteerMethod } from '@/lib/api/inference-types';
import { NeuronPartial } from '@/prisma/generated/zod';
import { Model } from '@prisma/client';
import { STEER_FORCE_ALLOW_INSTRUCT_MODELS } from '../env';

export const STEER_N_COMPLETION_TOKENS = 256;
export const STEER_N_COMPLETION_TOKENS_LARGE_LLM = 1024;
export const STEER_N_COMPLETION_TOKENS_GRAPH = 10;
export const STEER_N_COMPLETION_TOKENS_THINKING = 512;
export const STEER_N_COMPLETION_TOKENS_GRAPH_MAX = 20;
// Public /api/steer-logits limit. Graph steering regenerates the whole sequence through the
// transcoders, about 0.4s a token on qwen3-4b, so 256 tokens ran ~100s and hit RunPod's proxy
// cutoff (HTTP 524 at ~125s). 64 keeps the slowest graph model well inside it.
export const STEER_N_COMPLETION_TOKENS_GRAPH_API_MAX = 64;
export const STEER_N_COMPLETION_TOKENS_MAX = 256;
export const STEER_N_COMPLETION_TOKENS_MAX_ASSISTANT_AXIS = 768;
export const STEER_N_COMPLETION_TOKENS_MAX_LARGE_LLM = 1024;
export const STEER_N_COMPLETION_TOKENS_MAX_THINKING = 768;
export const STEER_TEMPERATURE = 0.5;
export const STEER_TEMPERATURE_GRAPH = 0;
export const STEER_TEMPERATURE_MAX = 2;
export const STEER_STRENGTH_MULTIPLIER = 1;
export const STEER_STRENGTH_MULTIPLIER_MAX = 10;
export const STEER_STRENGTH_MIN = -300;
export const STEER_STRENGTH_MAX = 300;
export const STEER_STRENGTH_GRAPH = 100;
export const STEER_STRENGTH_ADDED_MULTIPLIER_MIN = -5;
export const STEER_STRENGTH_ADDED_MULTIPLIER_MAX = 5;
export const STEER_STRENGTH_ADDED_MULTIPLIER_GRAPH = -1;
export const STEER_STRENGTH_ADDED_MULTIPLIER_CUSTOM_GRAPH = 1;
export const STEER_MULTIPLIER_STEP = 0.1;
export const STEER_SPECIAL_TOKENS = true;
// Flat subtraction from the logit of every token already generated. 0 is off. The old frequency
// penalty is accepted for compatibility but no backend applies it.
export const STEER_PRESENCE_PENALTY_GRAPH = 0;
export const STEER_PRESENCE_PENALTY = 0;
export const STEER_PRESENCE_PENALTY_MIN = -2;
export const STEER_PRESENCE_PENALTY_MAX = 2;
export const STEER_FREQUENCY_PENALTY = 1.0;
export const STEER_FREQUENCY_PENALTY_MIN = -2;
export const STEER_FREQUENCY_PENALTY_MAX = 2;
export const STEER_MAX_PROMPT_CHARS = 2048;
export const STEER_MAX_PROMPT_CHARS_THINKING = 8192;
export const STEER_MAX_PROMPT_CHARS_ASSISTANT_AXIS = 29696; // about 4 chars per token: 8192 tokens less a 768-token reply
// Chat models whose pods take 4096+ tokens, so a conversation may use STEER_MAX_PROMPT_CHARS_THINKING.
export const STEER_LONG_CHAT_MODELS = ['llama3.3-70b-it', 'gpt-oss-20b', 'qwen3-32b', 'gemma-4-31b-it'];
export const STEER_SEED = 16;
export const STEER_METHOD = NPSteerMethod.SIMPLE_ADDITIVE;
export const STEER_METHOD_ASSISTANT_CAP = NPSteerMethod.PROJECTION_CAP;
export const STEER_TOPK_LOGITS = 5;
export const STEER_TOPK_LOGITS_MAX = 10;
export const STEER_FREEZE_ATTENTION = true;
export const STEER_N_LOGPROBS = 5;

// Part of the saved-completion lookup key, so bump this whenever the text we store or the settings
// that produced it change shape -- otherwise rows written under the old semantics keep being served
// as hits. Version 3: sampling follows the checkpoint's generation_config and applies the presence
// penalty, so earlier rows came from different settings.
export const STEER_COMPLETION_VERSION = 3;
// Rows below this version have the prompt baked into outputText, because inference used to return
// prompt + generation.
export const STEER_COMPLETION_VERSION_WITHOUT_PROMPT = 2;

/**
 * The one vector the assistant-axis page reads.
 *
 * That page shows a single named direction, so its id is a constant rather than something to
 * discover from a response. Here rather than beside any one of them because four places need the
 * same string: the route resolving the deprecated `isAssistantAxis` flag, the chart picking its
 * readout out of `axes`, and the legacy title table keyed by it.
 */
export const ASSISTANT_AXIS_ID = 'lu_assistant-axis';

export const ERROR_STEER_MAX_PROMPT_CHARS =
  'Total conversation length exceeds the maximum number of characters allowed. Please click Reset to start a new conversation.';

export function replaceSteerModelIdIfNeeded(modelId: string) {
  if (STEER_FORCE_ALLOW_INSTRUCT_MODELS.includes(modelId)) {
    // Only remove -it if it's at the end of the string
    return modelId.endsWith('-it') ? modelId.slice(0, -3) : modelId;
  }
  return modelId;
}

export type ChatMessage = {
  // role: "user" | "assistant" | "model" | "system";
  content: string;
  role: string;
};

export type SteerFeature = {
  modelId: string;
  layer: string;
  index: number;
  explanation?: string;
  strength: number;
  hasVector?: boolean;
  neuron?: NeuronPartial;
};

/** The features with exact repeats removed, so a repeat steers as one copy. `conflict` is the first
 * feature listed again at another strength, which the caller must refuse: we cannot know if both
 * copies were meant to add up. */
export function removeRepeatedFeatures<T extends Pick<SteerFeature, 'modelId' | 'layer' | 'index' | 'strength'>>(
  features: T[],
): { features: T[]; conflict: T | null } {
  const strengths = new Map<string, number>();
  const kept: T[] = [];
  for (const feature of features) {
    const key = JSON.stringify([feature.modelId, feature.layer, feature.index]);
    const strength = strengths.get(key);
    if (strength === undefined) {
      strengths.set(key, feature.strength);
      kept.push(feature);
    } else if (strength !== feature.strength) {
      return { features: kept, conflict: feature };
    }
  }
  return { features: kept, conflict: null };
}

export function repeatedFeatureMessage(feature: Pick<SteerFeature, 'modelId' | 'layer' | 'index'>) {
  return `Feature ${feature.modelId}/${feature.layer}/${feature.index} is listed more than once with different strengths. List it once, with the strength you want.`;
}

export type PromptPreset = { name: string; prompt: string };
export type FeaturePreset = {
  name: string;
  features: SteerFeature[];
  isUserVector?: boolean;
  exampleSteerOutputId?: string;
  exampleDefaultOutputId?: string;
  steerMethod?: NPSteerMethod;
  alias?: string; // can directly link to this preset from URL
  prompt?: string; // put in the message box when the preset is selected
};

export type SteerPreset = {
  model: Model;
  defaultPrompt: string;
  promptPresets: PromptPreset[];
  featurePresets: FeaturePreset[];
  defaultSelectedFeatures: SteerFeature[];
};
