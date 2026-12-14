import { NextResponse } from 'next/server';

// A browser form can post a share's JSON as a `share` field. A form post is a page load, so another
// site can open a share in a new tab without pop-up or CORS rules. The reply is the share page.
const SHARE_FORM_FIELD = 'share';

export function isFormPost(request: Request) {
  const type = request.headers.get('content-type') ?? '';
  return type.startsWith('application/x-www-form-urlencoded') || type.startsWith('multipart/form-data');
}

/** Redirects to the `path` of the JSON reply of `createShare`, or shows its `error` as a page. */
export async function shareFromForm(
  request: Request,
  tool: string,
  createShare: (body: unknown) => Promise<Response>,
): Promise<NextResponse> {
  let body;
  try {
    const field = (await request.formData()).get(SHARE_FORM_FIELD);
    body = JSON.parse(typeof field === 'string' ? field : '');
  } catch {
    return formErrorPage(tool, 400, `The form has no valid JSON in its '${SHARE_FORM_FIELD}' field.`);
  }
  const response = await createShare(body);
  const reply = await response.json().catch(() => ({}));
  if (response.ok && typeof reply.path === 'string') {
    return new NextResponse(null, { status: 303, headers: { Location: reply.path } });
  }
  const details = Array.isArray(reply.details) ? ` ${reply.details.join('; ')}` : '';
  return formErrorPage(tool, response.status, `${reply.error ?? 'The share failed.'}${details}`);
}

function formErrorPage(tool: string, status: number, message: string) {
  const text = message.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  const html =
    '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">' +
    `<title>${tool} share failed</title>` +
    '<body style="font-family:system-ui,sans-serif;max-width:40rem;margin:4rem auto;padding:0 1rem">' +
    `<h1 style="font-size:1.25rem">${tool} share failed</h1><p>${text}</p></body>`;
  return new NextResponse(html, { status, headers: { 'Content-Type': 'text/html; charset=utf-8' } });
}
