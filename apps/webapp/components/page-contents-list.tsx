'use client';

import { MouseEvent, useCallback, useEffect, useRef, useState } from 'react';

// How long a section is held in place after a jump, while the panels above it load.
const HOLD_MS = 10000;

const RELEASE_EVENTS = ['wheel', 'touchmove', 'keydown', 'pointerdown'] as const;

// The first section scrolls to the top of the page, so that the page's header shows too.
function scrollToSection(id: string, isFirst: boolean, smooth: boolean) {
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const behavior = smooth && !reduceMotion ? 'smooth' : 'instant';
  if (isFirst) {
    window.scrollTo({ top: 0, behavior });
  } else {
    document.getElementById(id)?.scrollIntoView({ behavior });
  }
}

// The last section whose top has reached the reading line, or the last one at the bottom of the page.
function sectionInView(ids: string[]) {
  const root = document.documentElement;
  if (window.scrollY > 0 && window.scrollY + window.innerHeight >= root.scrollHeight - 2) {
    return ids[ids.length - 1];
  }
  const reached = ids.filter((id) => {
    const element = document.getElementById(id);
    if (!element) return false;
    const offset = parseFloat(getComputedStyle(element).scrollMarginTop) || 0;
    return element.getBoundingClientRect().top <= offset + 40;
  });
  return reached[reached.length - 1] ?? ids[0];
}

// Points the URL at a section without adding a history entry. The first section is the top of the page, so it has no hash.
function replaceHash(id: string, isFirst: boolean) {
  const hash = isFirst ? '' : `#${id}`;
  if (window.location.hash !== hash) {
    window.history.replaceState(null, '', `${window.location.pathname}${window.location.search}${hash}`);
  }
}

// Contents list in the empty space to the left of the panels, for pages whose panels are at most max-w-screen-lg wide. It's
// shown only where the window has room for it, and smaller where there's just enough. It also keeps a linked section in
// place while the panels above it load, so it stays mounted at every width. Its parent must be `relative` and hold the
// panels.
export default function PageContentsList({ sections }: { sections: { id: string; label: string }[] }) {
  const [activeId, setActiveId] = useState(sections[0]?.id);
  const held = useRef<{ id: string; smooth: boolean; until: number } | null>(null);
  const navRef = useRef<HTMLElement>(null);

  const firstId = sections[0]?.id;

  const jumpTo = useCallback(
    (id: string, smooth: boolean) => {
      held.current = { id, smooth, until: Date.now() + HOLD_MS };
      setActiveId(id);
      scrollToSection(id, id === firstId, smooth);
    },
    [firstId],
  );

  useEffect(() => {
    const ids = sections.map((section) => section.id);
    const release = () => {
      held.current = null;
    };
    const current = () => (held.current && Date.now() < held.current.until ? held.current : null);
    const onScroll = () => {
      if (current()) return;
      const id = sectionInView(ids);
      setActiveId(id);
      replaceHash(id, id === firstId);
    };
    // Back and forward: the browser restores the scroll position itself.
    window.addEventListener('popstate', release);
    window.addEventListener('scroll', onScroll, { passive: true });
    RELEASE_EVENTS.forEach((name) => window.addEventListener(name, release, { passive: true }));

    const observer = new ResizeObserver(() => {
      const target = current();
      if (target) scrollToSection(target.id, target.id === firstId, target.smooth);
    });
    if (navRef.current?.parentElement) observer.observe(navRef.current.parentElement);

    const hashId = window.location.hash.slice(1);
    if (ids.includes(hashId)) {
      jumpTo(hashId, false);
      replaceHash(hashId, hashId === firstId);
    } else {
      setActiveId(sectionInView(ids));
    }
    return () => {
      window.removeEventListener('popstate', release);
      window.removeEventListener('scroll', onScroll);
      RELEASE_EVENTS.forEach((name) => window.removeEventListener(name, release));
      observer.disconnect();
    };
  }, [sections, firstId, jumpTo]);

  const onClick = (event: MouseEvent, id: string) => {
    // Leave open-in-new-tab clicks to the browser.
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const hash = id === firstId ? '' : `#${id}`;
    if (window.location.hash !== hash) {
      window.history.pushState(null, '', `${window.location.pathname}${window.location.search}${hash}`);
    }
    jumpTo(id, true);
  };

  return (
    <nav
      ref={navRef}
      aria-label="On this page"
      className="absolute bottom-0 right-[calc(50%+512px+14px)] top-6 hidden w-[136px] min-[1350px]:block min-[1424px]:right-[calc(50%+512px+24px)] min-[1424px]:w-40"
    >
      <ul className="sticky top-[108px] flex flex-col gap-y-0.5 text-[11px] leading-snug min-[1424px]:text-[13px]">
        {sections.map(({ id, label }) => (
          <li key={id}>
            <a
              href={`#${id}`}
              onClick={(event) => onClick(event, id)}
              aria-current={activeId === id ? 'location' : undefined}
              className={`block whitespace-nowrap rounded-full px-2.5 py-1.5 min-[1424px]:px-3 ${
                activeId === id ? 'bg-sky-200 font-medium text-sky-800' : 'text-slate-500 hover:text-sky-700'
              }`}
            >
              {label}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
}
