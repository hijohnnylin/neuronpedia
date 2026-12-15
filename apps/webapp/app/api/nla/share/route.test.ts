import { NextRequest } from 'next/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({ create: vi.fn(), nlaFetch: vi.fn(), explain: vi.fn() }));

vi.mock('@/lib/db', () => ({ prisma: { nlaExplainShare: { create: mocks.create } } }));
vi.mock('@/lib/db/nla-source', () => ({ nlaFetch: mocks.nlaFetch }));
vi.mock('../explain/route', () => ({ POST: mocks.explain }));
vi.mock('@sentry/nextjs', () => ({ captureException: vi.fn() }));
vi.mock('@/lib/with-user', async () => {
  const { toErrorResponse } = await import('@/lib/api-error');
  return {
    withOptionalUser: (handler: (r: Request) => Promise<Response>) => (r: Request) =>
      handler(r).catch((error) => toErrorResponse(error)),
  };
});

import { selectSharePositions, sharePosition } from '@/lib/nla-share-positions';
import { POST } from './route';

const MESSAGES = [
  { role: 'user', content: 'Name a yellow fruit.' },
  { role: 'assistant', content: 'A banana.' },
];
const BODY = { modelId: 'gemma-3-27b-it', nlaSourceId: 'kitft-l41', messages: MESSAGES };

// 20 tokens of the user message, then 30 of the reply.
const TOKENS = Array.from({ length: 50 }, (_, position) => ({
  token: `t${position}`,
  token_id: position,
  position,
  role: position < 20 ? 'user' : 'assistant',
  section: position === 20 || position === 21 ? 'header' : 'content',
  channel: null,
  message_index: position < 20 ? 0 : 1,
  fragment_index: 0,
  fragment_count: 1,
}));

const send = (init: { body: BodyInit }) =>
  (POST as unknown as (r: Request) => Promise<Response>)(
    new NextRequest('http://localhost/api/nla/share', { method: 'POST', ...init }),
  );
const post = (body: unknown) => send({ body: JSON.stringify(body) });
const postForm = (share: string) => send({ body: new URLSearchParams({ share }) });

describe('POST /api/nla/share', () => {
  beforeEach(() => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    mocks.create.mockReset().mockResolvedValue({ id: 'share1' });
    mocks.nlaFetch.mockReset().mockImplementation(async () => Response.json({ text: '<t>', tokens: TOKENS }));
    mocks.explain.mockReset().mockImplementation(async () => Response.json({ results: [], cacheId: 'cache1' }));
  });
  afterEach(() => vi.restoreAllMocks());

  it('explains the end of the user message and the start of the reply, and stores a share', async () => {
    const res = await post({ ...BODY, comment: 'From a test' });
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ id: 'share1', path: '/nla/share1' });
    expect(JSON.parse(mocks.nlaFetch.mock.calls[0][3].body)).toMatchObject({ add_generation_prompt: false });
    const sent = await mocks.explain.mock.calls[0][0].json();
    expect(sent).toMatchObject({ ...BODY, text: '<t>' });
    expect(sent.positions).toEqual([17, 18, 19, ...Array.from({ length: 13 }, (_, i) => 20 + i)]);
    expect(sent.tokens).toHaveLength(50);
    expect(mocks.create.mock.calls[0][0].data).toEqual({ cacheId: 'cache1', position: 22, comment: 'From a test' });
  });

  it('opens on the start of the reply when the chat has no reply yet', async () => {
    // 20 tokens of the user message, then the 3 header tokens of the reply to come.
    const prompt = TOKENS.slice(0, 23).map((t) =>
      t.position < 20 ? t : { ...t, role: 'assistant', section: 'header', message_index: null },
    );
    mocks.nlaFetch.mockImplementation(async () => Response.json({ text: '<t>', tokens: prompt }));
    const res = await post({ ...BODY, messages: MESSAGES.slice(0, 1) });
    expect(res.status).toBe(200);
    expect(JSON.parse(mocks.nlaFetch.mock.calls[0][3].body)).toMatchObject({ add_generation_prompt: true });
    expect(mocks.create.mock.calls[0][0].data.position).toBe(20);
  });

  it('opens on a requested position and explains it too', async () => {
    const res = await post({ ...BODY, position: 5 });
    expect(res.status).toBe(200);
    const sent = await mocks.explain.mock.calls[0][0].json();
    expect(sent.positions).toHaveLength(16);
    expect(sent.positions[0]).toBe(5);
    expect(sent.positions).not.toContain(17);
    expect(mocks.create.mock.calls[0][0].data.position).toBe(5);
  });

  it('refuses a position past the end of the chat', async () => {
    const res = await post({ ...BODY, position: 50 });
    expect(res.status).toBe(400);
    expect((await res.json()).error).toMatch(/less than 50/);
    expect(mocks.explain).not.toHaveBeenCalled();
  });

  it('redirects a form post to the share', async () => {
    const res = await postForm(JSON.stringify(BODY));
    expect(res.status).toBe(303);
    expect(res.headers.get('location')).toBe('/nla/share1');
  });

  it.each([
    ['no source', { ...BODY, nlaSourceId: undefined }, /nlaSourceId are required/],
    ['a system message', { ...BODY, messages: [{ role: 'system', content: 'x' }] }, /user and assistant/],
    ['too much text', { ...BODY, messages: [{ role: 'user', content: 'x'.repeat(16385) }] }, /16384 characters/],
    ['a long comment', { ...BODY, comment: 'x'.repeat(513) }, /512 characters/],
    ['a negative position', { ...BODY, position: -1 }, /non-negative integer/],
    ['a fractional position', { ...BODY, position: 1.5 }, /non-negative integer/],
    ['no object', null, /are required/],
  ])('refuses %s before it calls the NLA', async (_, body, error) => {
    const res = await post(body);
    expect(res.status).toBe(400);
    expect((await res.json()).error).toMatch(error);
    expect(mocks.nlaFetch).not.toHaveBeenCalled();
  });

  it('says that the NLA is busy', async () => {
    mocks.explain.mockResolvedValue(Response.json({ error: 'NLA server error: 429' }, { status: 429 }));
    const res = await post(BODY);
    expect(res.status).toBe(429);
    expect((await res.json()).error).toMatch(/busy/);
    expect(mocks.create).not.toHaveBeenCalled();
  });

  it('says why when the chat template refuses the messages', async () => {
    mocks.nlaFetch.mockResolvedValue(new Response('roles must alternate at /srv/x.py', { status: 400 }));
    const res = await post(BODY);
    expect(res.status).toBe(400);
    expect((await res.json()).error).toMatch(/must alternate, with a user message first/);
  });

  it('shows a form error as a page, with no server detail', async () => {
    mocks.nlaFetch.mockResolvedValue(new Response('Traceback /srv/x.py', { status: 500 }));
    const res = await postForm(JSON.stringify(BODY));
    expect(res.status).toBe(502);
    expect(res.headers.get('content-type')).toMatch(/text\/html/);
    const html = await res.text();
    expect(html).toContain('NLA share failed');
    expect(html).not.toContain('Traceback');
    expect((await postForm('{')).status).toBe(400);
  });
});

describe('selectSharePositions and sharePosition', () => {
  it('keeps the auto selection when the requested token is in it', () => {
    expect(selectSharePositions(TOKENS, 20)).toEqual(selectSharePositions(TOKENS));
  });

  it('opens on the reply text, then the reply header, then the first explained token', () => {
    expect(sharePosition(TOKENS, [18, 20, 21, 22])).toBe(22);
    expect(sharePosition(TOKENS, [18, 20, 21])).toBe(20);
    expect(sharePosition(TOKENS, [18, 19])).toBe(18);
    expect(sharePosition(TOKENS, [])).toBeNull();
  });
});
