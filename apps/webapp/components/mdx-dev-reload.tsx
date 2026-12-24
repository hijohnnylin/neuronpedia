'use client';

import { usePathname } from 'next/navigation';
import { useEffect } from 'react';

// Mounted by the root layout under `next dev` only. A full reload rather than `router.refresh()`:
// refresh refetches the route but leaves the rendered post unchanged, and a plain page load is what
// already picks up an edit today.
//
// Only blog pages connect. The connection stays open, and a browser allows about six per site across all
// of its tabs, so with one on every page a few open tabs leave none for the requests that pages make.
export default function MdxDevReload() {
  const pathname = usePathname();
  const isBlogPage = pathname === '/blog' || pathname.startsWith('/blog/');

  useEffect(() => {
    if (!isBlogPage) {
      return undefined;
    }
    const source = new EventSource('/api/dev/mdx-reload');
    source.onmessage = () => {
      window.location.reload();
    };
    return () => {
      source.close();
    };
  }, [isBlogPage]);

  return null;
}
