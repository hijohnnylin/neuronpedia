import Anthropic from '@anthropic-ai/sdk';
import { GoogleGenerativeAI } from '@google/generative-ai';
import { Activation, ExplanationModelType, Neuron, UserSecretType } from '@prisma/client';
import OpenAI from 'openai';
import {
  AutoInterpModelType,
  getAnthropicModelId,
  getExplainerReasoningEffort,
  OPENROUTER_BASE_URL,
} from '../utils/autointerp';
import {
  formatMaxActivatingTokens,
  formatTokensAfterMaxActivatingToken,
  formatTopActivatingTexts,
} from './autointerp-explainer-logits';
import { makeAnthropicMessage, makeOaiMessage } from './autointerp-shared';

// Port of MaxActivationAndLogitsGeneralExplainer in automated-interpretability. Keep the prompt the same as
// there, so that explanations made here and in batch runs are comparable.

const MAX_COMPLETION_TOKENS = 2000;

// The same replacements that the batch script does before the explainer sees the text. The ones in
// lib/utils/activations are for display: they put special space and line break characters in.
const TOKEN_REPLACEMENTS: [string, string][] = [
  ['âĢĶ', '—'],
  ['âĢĵ', '–'],
  ['âĢľ', '"'],
  ['âĢĿ', '"'],
  ['âĢĺ', "'"],
  ['âĢĻ', "'"],
  ['âĢĭ', ' '],
  ['Ġ', ' '],
  ['Ċ', '\n'],
  ['<0x0A>', '\n'],
  ['ĉ', '\t'],
  ['▁', ' '],
  ['<|endoftext|>', ' '],
  ['<bos>', ' '],
  ['<|begin_of_text|>', ' '],
  ['<|end_of_text|>', ' '],
];

const cleanToken = (token: string) => TOKEN_REPLACEMENTS.reduce((text, [from, to]) => text.replaceAll(from, to), token);

export const systemMessage = `You are explaining the behavior of a neuron in a neural network. Your response should be a concise explanation (3 to 20 words) that captures what the neuron detects or predicts by finding patterns in lists.

To determine the explanation, you are given four lists:

- TOP_POSITIVE_LOGITS, which are the most likely words or tokens associated with this neuron.
- TOP_ACTIVATING_TEXTS, which are top activating texts.

- MAX_ACTIVATING_TOKENS, which are the top activating tokens in the top activating texts.
- TOKENS_AFTER_MAX_ACTIVATING_TOKEN, which are the tokens immediately after the max activating token.
Your job is to explain the behavior of the neuron in a single short phrase. You should look at the lists and find a pattern that helps you explain the behavior of the neuron.

Rules:
- Keep your explanation concise (3 to 20 words).
- The explanation could be a single word, or phrase, or pattern.
- The explanation could be about tokens following or preceding certain tokens.
- The explanation could be about words starting with a sequence.
- Avoid simply listing all the tokens. Instead, try to find patterns.
- Just say the pattern itself, and do not start with phrases like "words related to", "concepts related to", or "variations of the word".
- Do not start your explanation with "This neuron detects/predicts".
- Do not mention "tokens" or "patterns" in your explanation.
- Do not capitalize the first letter unless it is a proper noun.
- The explanation should be specific. For example, "unique words" is not a specific enough pattern, nor is "foreign words".
- Not ALL top activating texts/tokens have to match the exact same pattern, but a majority should.
- If you absolutely cannot make any guesses, return the first token in MAX_ACTIVATING_TOKENS.

Your response should be exactly a short phrase that explains the behavior of the neuron, not a full sentence.`;

const PREFIXES_TO_REMOVE = [
  'References to ',
  'Associated with ',
  'Relates to ',
  'Relating to ',
  'Occurrences of ',
  'Mentions of ',
  'Related to ',
  'Words related to ',
  'Concepts related to ',
  'Variations of the word ',
  'Words indicating ',
  'Words ',
  'The word ',
  'The phrase ',
  'The tokens ',
  'This neuron detects',
  'This neuron predicts',
  'This neuron activates for',
];

const SUFFIXES_TO_REMOVE = [
  ' or related terms',
  ' and related terms',
  ' or its variations',
  ' and its variations',
  ' or related forms',
  ' and related forms',
];

const removeTrailingPeriod = (text: string) => (text.endsWith('.') ? text.slice(0, -1) : text);

// strip_explanation, then the trailing period, as in postprocess_explanations
export const postProcessGeneralExplanation = (explanation: string | null): string => {
  let cleaned = explanation ?? '';
  const prefix = PREFIXES_TO_REMOVE.find((p) => cleaned.startsWith(p));
  if (prefix) {
    cleaned = cleaned.slice(prefix.length);
  }
  const suffix = SUFFIXES_TO_REMOVE.find((s) => cleaned.endsWith(s));
  if (suffix) {
    cleaned = cleaned.slice(0, -suffix.length);
  }
  // Some models output these Unicode spaces
  cleaned = cleaned
    .replace(/\u202f/g, ' ')
    .replace(/[\u2003\u2002]/g, '')
    .trim();
  cleaned = removeTrailingPeriod(removeTrailingPeriod(cleaned).trim());
  if (cleaned.length === 0) {
    throw new Error('Explanation is empty');
  }
  return cleaned;
};

// The activations are already sign-flipped for a negative explanation, and topLogits are then the negative logits
export const makeGeneralUserMessage = (
  activations: Pick<Activation, 'tokens' | 'values'>[],
  topLogits: string[],
): string => {
  const cleaned = activations.map(({ tokens, values }) => ({
    tokens: tokens.map((token) => cleanToken(token)),
    values,
  }));
  const logits = topLogits.map((logit) => cleanToken(logit).replace(/\n/g, '').trim());

  return `

<MAX_ACTIVATING_TOKENS>

${formatMaxActivatingTokens(cleaned)}

</MAX_ACTIVATING_TOKENS>


<TOKENS_AFTER_MAX_ACTIVATING_TOKEN>

${formatTokensAfterMaxActivatingToken(cleaned)}

</TOKENS_AFTER_MAX_ACTIVATING_TOKEN>


<TOP_POSITIVE_LOGITS>

${logits.join('\n')}

</TOP_POSITIVE_LOGITS>


<TOP_ACTIVATING_TEXTS>

${formatTopActivatingTexts(cleaned)}

</TOP_ACTIVATING_TEXTS>


Explain the neuron above with a word or phrase, not a complete sentence.`;
};

export const generateExplanationNpActsLogitsGeneral = async (
  activations: Activation[],
  feature: Neuron,
  explanationModel: ExplanationModelType,
  explanationModelOpenRouterId: string | null,
  explainerModelType: AutoInterpModelType,
  explainerKeyType: UserSecretType,
  explainerKey: string,
  // For a sign-flipped neuron: the tokens that a negative activation promotes
  useNegativeLogits = false,
) => {
  const userMessage = makeGeneralUserMessage(activations, useNegativeLogits ? feature.neg_str : feature.pos_str);

  if (explainerModelType === AutoInterpModelType.OPENAI || explainerKeyType === UserSecretType.OPENROUTER) {
    const openai = new OpenAI({
      baseURL: explainerKeyType === UserSecretType.OPENROUTER ? OPENROUTER_BASE_URL : undefined,
      apiKey: explainerKey,
    });
    const chatCompletion = await openai.chat.completions.create({
      messages: [makeOaiMessage('system', systemMessage), makeOaiMessage('user', userMessage)],
      model:
        explanationModelOpenRouterId && explainerKeyType === UserSecretType.OPENROUTER
          ? explanationModelOpenRouterId
          : explanationModel.name,
      max_completion_tokens: MAX_COMPLETION_TOKENS,
      temperature: 1.0,
      top_p: 1.0,
      reasoning_effort: getExplainerReasoningEffort(explainerModelType),
    });
    return postProcessGeneralExplanation(chatCompletion.choices[0].message.content);
  }
  if (explainerModelType === AutoInterpModelType.ANTHROPIC) {
    const anthropic = new Anthropic({ apiKey: explainerKey });
    const msg = await anthropic.messages.create({
      model: getAnthropicModelId(explanationModel.name),
      max_tokens: MAX_COMPLETION_TOKENS,
      temperature: 1.0,
      system: systemMessage,
      messages: [makeAnthropicMessage('user', userMessage)],
    });
    // Newer Claude models can put a thinking block before the text
    return postProcessGeneralExplanation(
      msg.content.find((block): block is Anthropic.TextBlock => block.type === 'text')?.text ?? null,
    );
  }
  if (explainerModelType === AutoInterpModelType.GOOGLE) {
    const gemini = new GoogleGenerativeAI(explainerKey);
    const model = gemini.getGenerativeModel({ model: explanationModel.name, systemInstruction: systemMessage });
    const result = await model.generateContent(userMessage);
    return postProcessGeneralExplanation(result.response.text());
  }
  return '';
};
