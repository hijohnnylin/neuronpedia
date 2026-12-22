import { Activation, Explanation } from '@prisma/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { selectScoringActivations } from '../utils/autointerp';
import { AuthenticatedUser } from '../with-user';
import { cropToPeak, generateScoreJev, jevModelNameForScoreType, uniqueCrops } from './autointerp-scorer-jev';

const { create } = vi.hoisted(() => ({ create: vi.fn() }));
vi.mock('@/lib/db', () => ({ prisma: { explanationScore: { create } } }));
vi.mock('@/lib/env', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/env')>()),
  TYPESAFE_API_KEY: 'test-key',
}));

const ratingResponse = {
  model: 'jev-1.16.0',
  answers: {
    rating: { type: 'score', score: 3, legend: {}, probabilities: { '3': 1 }, confidence: 1 },
    fit: { type: 'noul', noul: 0.5 },
  },
  usage: { input_tokens: 900, output_tokens: 1 },
};

// 100 distinct tokens with one peak at `peak`.
const activation = (id: number, peak: number, peakValue: number) =>
  ({
    tokens: Array.from({ length: 100 }, (_, i) => ` t${id}_${i}`),
    values: Array.from({ length: 100 }, (_, i) => (i === peak ? peakValue : 0)),
    maxValue: Math.max(0, peakValue),
    minValue: Math.min(0, peakValue),
  }) as unknown as Activation;

const explanation = { id: 'exp', description: 'test tokens' } as Explanation;
const user = { id: 'user' } as AuthenticatedUser;

describe('cropToPeak', () => {
  it('keeps at most 24 tokens on each side of the peak', () => {
    const a = activation(0, 50, 10);
    const c = cropToPeak(a.tokens, a.values, 24);
    expect(c.tokens).toEqual(a.tokens.slice(26, 75));
    expect(c.values[24]).toBe(10);
  });

  it('is shorter at the edges of the text', () => {
    const first = activation(0, 0, 10);
    expect(cropToPeak(first.tokens, first.values, 24).tokens).toEqual(first.tokens.slice(0, 25));
    const last = activation(0, 99, 10);
    expect(cropToPeak(last.tokens, last.values, 24).tokens).toEqual(last.tokens.slice(75));
  });
});

describe('uniqueCrops', () => {
  it('skips a text with the same words around the peak, and fills the slot with the next one', () => {
    const a = activation(0, 50, 10);
    const sameCrop = { ...a, tokens: [' other', ...a.tokens.slice(1)] };
    const b = activation(1, 50, 9);
    const c = activation(2, 50, 8);
    const crops = uniqueCrops([a, sameCrop, b, c], 24, 2);
    expect(crops.map((x) => x.tokens[24])).toEqual([' t0_50', ' t1_50']);
  });
});

describe('jev_score-1_16', () => {
  const fetchMock = vi.fn();

  beforeEach(() => {
    fetchMock.mockImplementation(async () => new Response(JSON.stringify(ratingResponse)));
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.clearAllMocks();
  });

  it('sends one request with 10 cropped examples to the pinned model, and stores that model', async () => {
    const top = Array.from({ length: 12 }, (_, i) => activation(i, 50, 10));
    await generateScoreJev('jev_score-1_16', top, [], explanation, [' a', ' b'], user);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const body = JSON.parse(fetchMock.mock.calls[0][1].body);
    expect(body.model).toBe('jev-1.16.0');
    expect(body.state.examples).toHaveLength(10);
    expect(body.state.examples[0].trim().split(' ')).toHaveLength(49);
    expect(body.state.examples[0]).toContain('<< t0_50>>');

    const { data } = create.mock.calls[0][0];
    expect(data.explanationScoreTypeName).toBe('jev_score-1_16');
    expect(data.explanationScoreModelName).toBe('jev-1.16.0');
    expect(data.value).toBe(0.75);
    expect(JSON.parse(data.jsonDetails).logit_fit).toBeNull();
  });

  it('marks the most negative token for a negative explanation', async () => {
    const { activations } = selectScoringActivations([activation(0, 60, -8), activation(1, 50, 9)], true);
    await generateScoreJev('jev_score-1_16', activations, [], explanation, [], user);
    const body = JSON.parse(fetchMock.mock.calls[0][1].body);
    expect(body.state.examples).toHaveLength(1);
    expect(body.state.examples[0]).toContain('<< t0_60>>');
  });

  it('leaves jev_score on jev-latest with 12 full examples and the logits question', async () => {
    const top = Array.from({ length: 12 }, (_, i) => activation(i, 50, 10));
    await generateScoreJev('jev_score', top, [], explanation, [' a'], user);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    const body = JSON.parse(fetchMock.mock.calls[0][1].body);
    expect(body.model).toBe('jev-latest');
    expect(body.state.examples).toHaveLength(12);
    expect(body.state.examples[0].trim().split(' ')).toHaveLength(100);
    expect(jevModelNameForScoreType('jev_score')).toBe('jev-latest');
  });
});
