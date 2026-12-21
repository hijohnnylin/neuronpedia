import type { Event } from '@sentry/nextjs';
import { describe, expect, it } from 'vitest';

import { scrubSensitiveParams, scrubSensitiveUrls } from './sentry-scrub';

const SIGN_IN = 'https://www.neuronpedia.org/auth/email?callbackUrl=%2F&token=abc123&email=a%40b.com';
const SCRUBBED = 'https://www.neuronpedia.org/auth/email?callbackUrl=%2F&token=[Filtered]&email=[Filtered]';

describe('scrubSensitiveParams', () => {
  it('filters the email and token values and keeps the rest of the URL', () => {
    expect(scrubSensitiveParams(SIGN_IN)).toBe(SCRUBBED);
  });

  it('matches the parameter names case-insensitively, first or later in the query', () => {
    expect(scrubSensitiveParams('/api/auth/callback/email?Email=x@y.z&TOKEN=t#top')).toBe(
      '/api/auth/callback/email?Email=[Filtered]&TOKEN=[Filtered]#top',
    );
  });

  it('leaves parameters that only end in a sensitive name alone', () => {
    expect(scrubSensitiveParams('/search?useremail=x&csrfToken=y')).toBe('/search?useremail=x&csrfToken=y');
  });

  it('scrubs a URL embedded in a span description', () => {
    expect(scrubSensitiveParams(`GET ${SIGN_IN}`)).toBe(`GET ${SCRUBBED}`);
  });
});

describe('scrubSensitiveUrls', () => {
  it('scrubs the request, trace context, spans and breadcrumbs of a pageload', () => {
    const event: Event = {
      type: 'transaction',
      transaction: '/auth/email',
      request: { url: SIGN_IN, query_string: 'token=abc123&email=a%40b.com', headers: { Referer: SIGN_IN } },
      contexts: { trace: { trace_id: 't', span_id: 's', data: { 'url.full': SIGN_IN, 'http.status': 200 } } },
      spans: [
        {
          span_id: 's1',
          trace_id: 't',
          start_timestamp: 0,
          description: `GET ${SIGN_IN}`,
          data: { 'http.url': SIGN_IN },
        },
      ],
      breadcrumbs: [{ category: 'navigation', data: { from: SIGN_IN, to: '/' } }],
    };

    const scrubbed = scrubSensitiveUrls(event);

    expect(scrubbed.request?.url).toBe(SCRUBBED);
    expect(scrubbed.request?.query_string).toBe('token=[Filtered]&email=[Filtered]');
    expect(scrubbed.request?.headers?.Referer).toBe(SCRUBBED);
    expect(scrubbed.contexts?.trace?.data).toEqual({ 'url.full': SCRUBBED, 'http.status': 200 });
    expect(scrubbed.spans?.[0].description).toBe(`GET ${SCRUBBED}`);
    expect(scrubbed.spans?.[0].data).toEqual({ 'http.url': SCRUBBED });
    expect(scrubbed.breadcrumbs?.[0].data).toEqual({ from: SCRUBBED, to: '/' });
    expect(JSON.stringify(scrubbed)).not.toContain('a%40b.com');
  });

  it('scrubs a server query string given as a record or as pairs', () => {
    expect(scrubSensitiveUrls({ request: { query_string: { email: 'a@b.com', page: '2' } } }).request).toEqual({
      query_string: { email: '[Filtered]', page: '2' },
    });
    expect(
      scrubSensitiveUrls({
        request: {
          query_string: [
            ['token', 't'],
            ['page', '2'],
          ],
        },
      }).request,
    ).toEqual({
      query_string: [
        ['token', '[Filtered]'],
        ['page', '2'],
      ],
    });
  });
});
