// Removes the query params from the address bar and keeps the #hash. It adds no history entry, because Back would then
// stay on the same page.
export function removeQueryParams() {
  const { pathname, search, hash } = window.location;
  if (search) {
    window.history.replaceState({}, '', `${pathname}${hash}`);
  }
}
