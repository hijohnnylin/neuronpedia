import { LensTokenMessage, LensType } from '@/lib/utils/lens';
import { describe, expect, it } from 'vitest';
import { buildSteerExport, generatedText, parseFixture } from './jlens-export';

const BASE = { version: 1, kind: 'chat', modelId: 'm', exportedAt: '', meta: null, tokens: [], messages: [] };

describe('parseFixture oracle field', () => {
  it('reads a file with no oracle field (every share before the oracle)', () => {
    expect(parseFixture(BASE).oracle).toBeUndefined();
  });

  it('keeps a good oracle field', () => {
    const oracle = { maxBullets: 2, reads: [] };
    expect(parseFixture({ ...BASE, oracle }).oracle).toEqual(oracle);
  });

  it('drops a bad oracle field and keeps the run', () => {
    const parsed = parseFixture({ ...BASE, oracle: { reads: 'x' } });
    expect(parsed.oracle).toBeUndefined();
    expect(parsed.kind).toBe('chat');
  });
});

describe('parseFixture layer range field', () => {
  it('reads a file with no layer range', () => {
    expect(parseFixture(BASE).layerRange).toBeUndefined();
  });

  it('keeps a good layer range', () => {
    expect(parseFixture({ ...BASE, layerRange: [0, 21] }).layerRange).toEqual([0, 21]);
  });

  it('drops a bad layer range and keeps the run', () => {
    for (const layerRange of [[21, 0], [0], [-1, 5], [0.5, 3], 'x']) {
      const parsed = parseFixture({ ...BASE, layerRange });
      expect(parsed.layerRange).toBeUndefined();
      expect(parsed.kind).toBe('chat');
    }
  });
});

// A chat run as the stream delivers it: a spanned user turn, then the assistant
// turn's header and its generated reply.
function chatRun(reply: string[]): LensTokenMessage[] {
  const tok = (token: string, extra: Partial<LensTokenMessage>): LensTokenMessage => ({
    kind: 'token',
    position: 0,
    token,
    id: 0,
    is_generated: false,
    results: [],
    ...extra,
  });
  const tokens = [
    tok('<user>', { role: 'user', message_index: 0, section: 'header' }),
    tok('Tell me a joke', { role: 'user', message_index: 0, section: 'content' }),
    tok('<assistant>', { role: 'assistant', section: 'header' }),
    ...reply.map((t) => tok(t, { role: 'assistant', section: 'content', is_generated: true })),
  ];
  return tokens.map((t, i) => ({ ...t, position: i, id: i }));
}

const STEER = {
  token: 'cats',
  type: LensType.LOGIT_LENS,
  layers: [3],
  strength: 4,
  ablate: false,
  mode: 'steer' as const,
  swapToken: '',
  steerGenerated: false,
};

describe('steered run text in exports', () => {
  it('reads a chat run the way its reply is stored', () => {
    expect(generatedText('chat', chatRun(['Why', ' dogs', '?']))).toBe('Why dogs?');
  });

  it('reads only the generated tokens of a completion run', () => {
    const tokens = chatRun(['Why', ' dogs', '?']).map((t) => ({ ...t, role: null, section: null }));
    expect(generatedText('completion', tokens)).toBe('Why dogs?');
  });

  it('has no text when the tokens carry no generated flag', () => {
    const tokens = chatRun(['Why']).map((t) => ({ ...t, is_generated: false }));
    expect(generatedText('chat', tokens)).toBeUndefined();
  });

  it('labels the steered run and swaps the last reply for the steered one', () => {
    const baseline = [
      { role: 'user', content: 'Tell me a joke' },
      { role: 'assistant', content: 'Why dogs?' },
    ];
    const steer = buildSteerExport('chat', STEER, null, chatRun(['Why', ' cats', '?']), baseline);
    expect(steer?.completion).toBe('Why cats?');
    expect(steer?.messages).toEqual([baseline[0], { role: 'assistant', content: 'Why cats?' }]);
    expect(steer?.about).toContain('STEERED');
    expect(steer?.about).toContain('BASELINE');
    // The readable fields come before the token stream when written out.
    expect(Object.keys(steer ?? {}).slice(0, 3)).toEqual(['about', 'completion', 'messages']);
  });

  it('writes no steered run when there is none', () => {
    expect(buildSteerExport('chat', null, null, chatRun(['x']))).toBeUndefined();
    expect(buildSteerExport('chat', STEER, null, [])).toBeUndefined();
  });

  it('still loads a file that has the steered text', () => {
    const steer = buildSteerExport('completion', STEER, null, chatRun(['Why']));
    expect(parseFixture({ ...BASE, kind: 'completion', prompt: 'p', steer }).steer?.config).toEqual(STEER);
  });
});
