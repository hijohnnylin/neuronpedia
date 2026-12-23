'use client';

import { useEffect, useReducer } from 'react';

// The waits grow because each update makes React start the new page's render again, and a slow page has to finish.
const NUDGE_DELAYS_MS = [400, 800, 1400, 2400, 4000, 7000, 12000];

// Works around a React bug that is in the React copy Next 15.5 bundles (https://github.com/react/react/issues/37830):
// when the new page's data arrives at the wrong moment of a render, React forgets to show it. The progress bar then
// runs until some state update, such as another click, makes React look again. This makes that update.
// Remove it after the upgrade to a Next version that bundles React 19.3 or later.
export default function StuckNavigationFix() {
  const [, nudge] = useReducer((count: number) => count + 1, 0);

  useEffect(() => {
    let timers: number[] = [];
    const clear = () => {
      timers.forEach((timer) => {
        window.clearTimeout(timer);
      });
      timers = [];
    };
    // Sent by `instrumentation-client.ts`, the only place Next reports the start of a navigation.
    const onNavigationStart = (event: Event) => {
      clear();
      const target = new URL((event as CustomEvent<string>).detail, window.location.href).href;
      timers = NUDGE_DELAYS_MS.map((delay) =>
        window.setTimeout(() => {
          if (window.location.href === target) {
            clear();
          } else {
            nudge();
          }
        }, delay),
      );
    };
    window.addEventListener('navigation-start', onNavigationStart);
    return () => {
      window.removeEventListener('navigation-start', onNavigationStart);
      clear();
    };
  }, []);

  return null;
}
