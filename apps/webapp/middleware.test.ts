import { NextRequest } from 'next/server';
import { describe, expect, it } from 'vitest';
import middleware from './middleware';

// The public API authenticates with the x-api-key header (API_KEY_HEADER_NAME in lib/env.ts).
// A browser cross-origin call first sends an OPTIONS preflight naming x-api-key in
// Access-Control-Request-Headers; unless the response's Access-Control-Allow-Headers lists
// it, the browser blocks the real request before it is sent.
describe('middleware CORS', () => {
  it('allows the x-api-key header in CORS responses for API routes', async () => {
    const request = new NextRequest('http://localhost/api/features', {
      method: 'OPTIONS',
      headers: {
        origin: 'https://example.com',
        'access-control-request-method': 'POST',
        'access-control-request-headers': 'x-api-key',
      },
    });
    const response = await middleware(request);
    expect(response.headers.get('access-control-allow-origin')).toBe('*');
    expect(response.headers.get('access-control-allow-methods')).toBe('GET, POST');
    expect(response.headers.get('access-control-allow-headers')).toContain('x-api-key');
    expect(response.headers.get('access-control-allow-headers')).toContain('Content-Type');
  });

  it('leaves non-API routes without CORS headers', async () => {
    const request = new NextRequest('http://localhost/models', { method: 'GET' });
    const response = await middleware(request);
    expect(response.headers.get('access-control-allow-origin')).toBeNull();
  });
});
