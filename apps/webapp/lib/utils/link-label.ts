// The text shown for an external link on a release page: the site, without "www.". Hugging Face
// hosts the model and its SAEs alike, so a link there also shows its repo ("owner/name"), and two
// of them on one release can be told apart.
export function externalLinkLabel(url: string): string {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return url;
  }
  const host = parsed.hostname.replace(/^www\./, '');
  if (host !== 'huggingface.co') {
    return host;
  }
  const segments = parsed.pathname.split('/').filter(Boolean);
  // datasets/owner/name and spaces/owner/name keep their kind, so they read as what they are
  const repo = segments[0] === 'datasets' || segments[0] === 'spaces' ? segments.slice(0, 3) : segments.slice(0, 2);
  return repo.length > 0 ? `${host}/${repo.join('/')}` : host;
}
