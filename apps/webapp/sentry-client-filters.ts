// Filters for browser errors that our code did not cause. Used by instrumentation-client.ts.

import type { ErrorEvent, EventHint } from '@sentry/nextjs';

// Must equal `applicationKey` in the withSentryConfig call in next.config.js.
export const SENTRY_APPLICATION_KEY = 'neuronpedia-webapp';

// Schemes of browser extension and automation scripts.
export const DENY_URLS: RegExp[] = [
  /^chrome-extension:\/\//i,
  /^moz-extension:\/\//i,
  /^safari-extension:\/\//i,
  /^safari-web-extension:\/\//i,
  /^ms-browser-extension:\/\//i,
  // Scripts that Puppeteer-based automation (for example chrome-devtools-mcp) evaluates in the page.
  /^pptr:/i,
];

// Messages that only come from code we do not own. Each string matches as a substring.
export const IGNORE_ERRORS: (string | RegExp)[] = [
  // Wallet and other extensions that inject scripts into the page.
  'Failed to connect to MetaMask',
  'MetaMask extension not found',
  'Receiving end does not exist',
  'runtime.sendMessage',
  'chrome: call method',
  'The provider is disconnected from all chains',
  'Cannot redefine property: vultisig',
  'Talisman extension has not been configured',
  // In-app browsers and WebViews.
  'zaloJSV2',
  'Java bridge method invocation error',
  'Java object is gone',
  'WKWebView API client did not respond',
  // Web proxy tools.
  '__uv$setSource',
  'EmptyRanges',
  // Wallet rejections that are not Error objects.
  'Object Not Found Matching Id',
  'Object captured as promise rejection with keys: code, message, stack',
  // The browser stopped a video or audio play() call.
  /play\(\) request was interrupted/,
  // Minified third-party errors with a 1-2 letter message, for example "Error: pa".
  /^(Error: )?[A-Za-z]{1,2}$/,
];

// Network and abort messages. These only drop when nothing in our code handled the error.
const UNHANDLED_NETWORK_MESSAGES: RegExp[] = [
  /^(TypeError: )?Failed to fetch\.?$/,
  /^(TypeError: )?Load failed\.?$/,
  /^(TypeError: )?NetworkError when attempting to fetch resource\.?$/,
  /^(TypeError: )?fetch failed$/,
  /^(AbortError: )?signal is aborted without reason$/,
  /^(AbortError: )?The (user|operation) aborted a request\.?$/,
  /^AbortError\b/,
];

const DOM_MUTATION_MESSAGE = /Failed to execute '(removeChild|insertBefore)' on 'Node'/;

function exceptionValues(event: ErrorEvent) {
  return event.exception?.values ?? [];
}

function isUnhandledRejection(event: ErrorEvent): boolean {
  return exceptionValues(event).some((value) => value.mechanism?.type.includes('onunhandledrejection'));
}

// Browser translation tools add these classes to <html> and then edit the DOM that React owns.
function isPageTranslated(): boolean {
  if (typeof document === 'undefined') return false;
  const { classList } = document.documentElement;
  return classList.contains('translated-ltr') || classList.contains('translated-rtl');
}

// Sentry runs ignoreErrors and denyUrls first. This runs for the cases they cannot express.
export function dropUnownedErrors(event: ErrorEvent, _hint?: EventHint): ErrorEvent | null {
  const values = exceptionValues(event);

  // Errors that our own code caught and reported have a different mechanism, so they stay.
  if (isUnhandledRejection(event)) {
    const isNetworkNoise = values.some((value) =>
      UNHANDLED_NETWORK_MESSAGES.some((pattern) => pattern.test(value.value ?? '')),
    );
    if (isNetworkNoise) return null;
  }

  if (isPageTranslated() && values.some((value) => DOM_MUTATION_MESSAGE.test(value.value ?? ''))) {
    return null;
  }

  return event;
}

// True when the build plugin tagged our bundles with SENTRY_APPLICATION_KEY. Without the tag,
// every stack frame looks like third-party code, so the filter must stay off.
export function isApplicationKeyInjected(): boolean {
  const metadata = (globalThis as { _sentryModuleMetadata?: Record<string, Record<string, unknown>> })
    ._sentryModuleMetadata;
  if (!metadata) return false;
  const key = `_sentryBundlerPluginAppKey:${SENTRY_APPLICATION_KEY}`;
  return Object.values(metadata).some((entry) => key in entry);
}
