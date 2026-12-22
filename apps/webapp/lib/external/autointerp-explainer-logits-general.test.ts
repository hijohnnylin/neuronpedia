import { describe, expect, it } from 'vitest';
import { makeGeneralUserMessage, postProcessGeneralExplanation } from './autointerp-explainer-logits-general';

describe('makeGeneralUserMessage', () => {
  it('lists the peak tokens, the tokens after them, the logits and the texts, in that order', () => {
    const message = makeGeneralUserMessage(
      [
        { tokens: ['▁the', '▁cat', '▁sat'], values: [0, 5, 1] },
        { tokens: ['A', 'Ċ', '▁dog'], values: [0, 0, 3] },
      ],
      ['▁cats', '\nkitten'],
    );
    expect(message).toBe(`

<MAX_ACTIVATING_TOKENS>

cat
dog

</MAX_ACTIVATING_TOKENS>


<TOKENS_AFTER_MAX_ACTIVATING_TOKEN>

sat


</TOKENS_AFTER_MAX_ACTIVATING_TOKEN>


<TOP_POSITIVE_LOGITS>

cats
kitten

</TOP_POSITIVE_LOGITS>


<TOP_ACTIVATING_TEXTS>

 the cat sat
A   dog

</TOP_ACTIVATING_TEXTS>


Explain the neuron above with a word or phrase, not a complete sentence.`);
  });

  it('shows 24 tokens on each side of the peak', () => {
    const tokens = Array.from({ length: 60 }, (_, i) => `[${i}]`);
    const message = makeGeneralUserMessage([{ tokens, values: tokens.map((_, i) => (i === 30 ? 1 : 0)) }], []);
    expect(message).toContain('\n[6][7]');
    expect(message).toContain('[53][54]\n');
  });
});

describe('postProcessGeneralExplanation', () => {
  it('removes one known prefix, one known suffix and the trailing period', () => {
    expect(postProcessGeneralExplanation('Words related to cats and related terms')).toBe('cats');
    expect(postProcessGeneralExplanation('The word cat.')).toBe('cat');
    expect(postProcessGeneralExplanation('References to Mentions of cats')).toBe('Mentions of cats');
    expect(postProcessGeneralExplanation('This neuron detects cats')).toBe('cats');
  });

  it('cleans Unicode spaces and keeps other text', () => {
    expect(postProcessGeneralExplanation('red\u202fcars\u2003')).toBe('red cars');
    expect(postProcessGeneralExplanation('method 1 of 3')).toBe('method 1 of 3');
  });

  it('rejects an empty explanation', () => {
    expect(() => postProcessGeneralExplanation(null)).toThrow();
    expect(() => postProcessGeneralExplanation(' . ')).toThrow();
  });
});
