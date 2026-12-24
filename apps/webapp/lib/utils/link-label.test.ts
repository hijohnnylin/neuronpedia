import { describe, expect, it } from 'vitest';
import { externalLinkLabel } from './link-label';

describe('externalLinkLabel', () => {
  it('shows a site other than Hugging Face as its domain', () => {
    expect(externalLinkLabel('https://thinkingmachines.ai/news/inkling-2-mini/')).toBe('thinkingmachines.ai');
    expect(externalLinkLabel('https://www.arxiv.org/abs/2408.05147')).toBe('arxiv.org');
  });

  it('shows a Hugging Face link with its repo', () => {
    expect(externalLinkLabel('https://huggingface.co/thinkingmachines/Inkling-2-Mini')).toBe(
      'huggingface.co/thinkingmachines/Inkling-2-Mini',
    );
    expect(externalLinkLabel('https://huggingface.co/neuronpedia/inkling-2-mini-saes/tree/main/layer_24')).toBe(
      'huggingface.co/neuronpedia/inkling-2-mini-saes',
    );
    expect(externalLinkLabel('https://huggingface.co/datasets/owner/data')).toBe('huggingface.co/datasets/owner/data');
    expect(externalLinkLabel('https://huggingface.co/')).toBe('huggingface.co');
  });

  it('shows a Hugging Face link with only its owner when asked to', () => {
    expect(externalLinkLabel('https://huggingface.co/thinkingmachines/Inkling-2-Mini', true)).toBe(
      'huggingface.co/thinkingmachines',
    );
    expect(externalLinkLabel('https://huggingface.co/datasets/owner/data', true)).toBe('huggingface.co/datasets/owner');
    expect(externalLinkLabel('https://thinkingmachines.ai/news/inkling-2-mini/', true)).toBe('thinkingmachines.ai');
  });

  it('returns a malformed url as it is', () => {
    expect(externalLinkLabel('not a url')).toBe('not a url');
  });
});
