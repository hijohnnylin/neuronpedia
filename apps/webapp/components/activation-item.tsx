'use client';

import { Dialog, DialogContent, DialogHeader, DialogTitle } from '@/components/shadcn/dialog';
import useNeuronDashboardDoc, { NeuronDashboardDocContext } from '@/lib/hooks/use-neuron-dashboard-doc';
import {
  ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS,
  LINE_BREAK_REPLACEMENT_CHAR,
  makeActivationBackgroundColorWithDFA,
  replaceHtmlAnomalies,
} from '@/lib/utils/activations';
import { cn } from '@/lib/utils/ui';
import * as Tooltip from '@radix-ui/react-tooltip';
import { ChevronsUpDown, Play } from 'lucide-react';
import { ActivationPartialWithRelations } from 'prisma/generated/zod';
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import ActivationItemTokenTooltip from './activation-item-token-tooltip';

const ACTIVATION_MAX_COPY_TOKENS = 512;
// In a compare column, a collapsed row shows at most this many lines of text, scrolled to the peak token.
const COMPARE_CLAMP_LINES = 4;
const DFA_TARGET_TOKEN_CLASSNAME = 'border-2 border-orange-400';
const DFA_SOURCE_TOKEN_CLASSNAME = 'border-2 border-emerald-400';
const REGULAR_TOKEN_CLASSNAME = 'border-2 border-transparent hover:bg-slate-200';
export const CENTER_ME_CLASSNAME = 'center-me';

const BOTTOM_ACTIVATION_DATA_SOURCE = 'bottom';

// Document text outside the stored window: it has no activation values, so it is not colored.
function PlainTokens({
  tokens,
  showLineBreaks,
  className,
}: {
  tokens: string[];
  showLineBreaks: boolean;
  className: string;
}) {
  return (
    <>
      {tokens.map((token, i) => {
        const text = replaceHtmlAnomalies(token);
        return (
          <span key={i}>
            <span className={`inline-block whitespace-pre font-mono text-slate-400 ${className}`}>
              {text.length > 0 && text.trim() === '' ? text.replace(/\s/g, '\u00A0') : text}
            </span>
            {(token.indexOf('\n') !== -1 || text === LINE_BREAK_REPLACEMENT_CHAR) && showLineBreaks && <br />}
          </span>
        );
      })}
    </>
  );
}

// The peak token as a chip. A token that is only whitespace (after line breaks become ↵) is kept as a blank
// pill of the same height, the same way the activation text keeps whitespace tokens with non-breaking spaces.
function TokenChip({ token, className }: { token: string | undefined; className?: string }) {
  const text = replaceHtmlAnomalies(token ?? '');
  const isBlank = text.trim() === '';
  return (
    <span
      className={cn(
        'inline-block whitespace-pre rounded bg-slate-100 px-1.5 font-mono font-bold',
        isBlank && 'min-w-[1.25rem]',
        className,
      )}
      title={isBlank ? 'whitespace token' : undefined}
    >
      {isBlank ? text.replace(/\s/g, '\u00A0') || '\u00A0' : text}
    </span>
  );
}

export default function ActivationItem({
  activation,
  // only use this if you want the activation colors to be relative to other activations in a list
  // otherwise, we assume that the darkest green will be the max activation value of the tokens
  // in this activation text
  overallMaxActivationValueInList = activation.maxValue || 0,
  tokensToDisplayAroundMaxActToken = 10000,
  showLineBreaks = false,
  setActivationTestText,
  showTopActivationToken = false,
  centerAndBorderOnTokenIndex = undefined,
  enableExpanding = true,
  dfa = false,
  dfaSplit = false,
  showCopy = true,
  overrideTextSize = 'text-xs',
  overrideLeading = 'leading-none sm:leading-tight',
  overrideTextColor = 'text-slate-600',
  className,
  overallMinActivationValueInList,
  fullContext,
}: {
  activation: ActivationPartialWithRelations;
  overallMaxActivationValueInList?: number;
  tokensToDisplayAroundMaxActToken?: number;
  showLineBreaks?: boolean;
  setActivationTestText?: (value: string) => void;
  showTopActivationToken?: boolean;
  centerAndBorderOnTokenIndex?: number;
  enableExpanding?: boolean;
  dfa?: boolean;
  dfaSplit?: boolean;
  showCopy?: boolean;
  overrideTextSize?: string;
  overrideLeading?: string;
  overrideTextColor?: string;
  className?: string;
  // most negative value in the list, so negative tokens share one red scale; defaults to this row's own minimum
  overallMinActivationValueInList?: number;
  // document text around the window, shown uncolored before and after it
  fullContext?: NeuronDashboardDocContext;
}) {
  const [currentRange, setCurrentRange] = useState(tokensToDisplayAroundMaxActToken);
  const [isExpanded, setIsExpanded] = useState(false);
  const [dfaMaxIndex, setDfaMaxIndex] = useState(0);
  const [zHoveredTargetIndex, setZHoveredTargetIndex] = useState<number | null>(null);
  const dashboardDoc = useNeuronDashboardDoc(activation.id);
  const [docContext, setDocContext] = useState<NeuronDashboardDocContext | 'loading' | 'error' | null>(null);
  const [isCopying, setIsCopying] = useState(false);
  const [isFullContextOpen, setIsFullContextOpen] = useState(false);
  const fullContextRef = useRef<HTMLDivElement>(null);
  const clampRef = useRef<HTMLDivElement>(null);

  const maxActivationTokenIndex = activation.maxValueTokenIndex || 0;
  const maxActivationValue = activation.maxValue || 0;
  const maxDfaTokenIndex = activation.dfaValues?.indexOf(Math.max(...activation.dfaValues)) || 0;
  const maxDfaValue = activation.dfaMaxValue || 0;
  const zLength = Math.min(
    activation.zQIndices?.length || 0,
    activation.zKIndices?.length || 0,
    activation.zValues?.length || 0,
  );
  const hasZPattern = zLength > 0;
  const effectiveDfa = dfa && !hasZPattern;

  const isBottomActivation = activation.dataSource === BOTTOM_ACTIVATION_DATA_SOURCE;
  const minActivationTokenIndex = activation.values ? activation.values.indexOf(Math.min(...activation.values)) : 0;
  const negativeScale = Math.abs(
    isBottomActivation
      ? activation.minValue || 0
      : (overallMinActivationValueInList ?? Math.min(0, ...(activation.values || []))),
  );

  // For bottom activations, center around the most negative value; otherwise center around max
  const anchorTokenIndex = isBottomActivation ? minActivationTokenIndex : maxActivationTokenIndex;

  let firstTokenShown = -1;

  useEffect(() => {
    if (!isExpanded) {
      setCurrentRange(tokensToDisplayAroundMaxActToken);
    } else {
      setCurrentRange(10000);
    }
  }, [isExpanded]);

  useEffect(() => {
    if (effectiveDfa) {
      setDfaMaxIndex(activation.dfaValues?.indexOf(Math.max(...activation.dfaValues)) || 0);
    }
  }, [effectiveDfa, activation.dfaValues]);

  const zContributionsBySource = useMemo(() => {
    const contributions = new Map<number, number>();
    if (!hasZPattern || zHoveredTargetIndex === null) {
      return contributions;
    }
    for (let i = 0; i < zLength; i += 1) {
      const q = activation.zQIndices?.[i];
      const k = activation.zKIndices?.[i];
      const v = activation.zValues?.[i];
      if (q === undefined || k === undefined || v === undefined) {
        continue;
      }
      // In Neuronpedia exports, zQ acts like source and zK acts like target.
      // Hovered token is target; highlight source contributors.
      if (k === zHoveredTargetIndex) {
        contributions.set(q, (contributions.get(q) || 0) + v);
      }
    }
    return contributions;
  }, [activation.zKIndices, activation.zQIndices, activation.zValues, hasZPattern, zHoveredTargetIndex, zLength]);

  const zHoveredMaxContribution = useMemo(() => {
    let maxContribution = 0;
    zContributionsBySource.forEach((value) => {
      if (value > maxContribution) {
        maxContribution = value;
      }
    });
    return maxContribution;
  }, [zContributionsBySource]);

  function tokenIsInRangeOfAnchorToken(tokenIndex: number, maxIndex: number) {
    if (!activation.tokens) {
      return false;
    }
    return tokenIndex > maxIndex - currentRange && tokenIndex < maxIndex + currentRange;
  }

  function shouldShowToken(tokenIndex: number) {
    if (!activation.tokens) {
      return false;
    }
    if (activation.maxValue === 0) {
      // show the middle of the text
      return (
        tokenIndex > activation.tokens.length / 2 - currentRange &&
        tokenIndex < activation.tokens.length / 2 + currentRange
      );
    }

    let toReturn = false;
    const isInMaxActBuffer =
      tokenIndex > anchorTokenIndex - currentRange && tokenIndex < anchorTokenIndex + currentRange;
    if (effectiveDfa && activation.dfaTargetIndex !== undefined && activation.dfaTargetIndex !== null) {
      const isInDFASourceBuffer =
        tokenIndex > maxDfaTokenIndex - currentRange && tokenIndex < maxDfaTokenIndex + currentRange;
      const isInTargetDFABuffer =
        tokenIndex > activation.dfaTargetIndex - currentRange && tokenIndex < activation.dfaTargetIndex + currentRange;
      toReturn = isInDFASourceBuffer || isInTargetDFABuffer;
    } else {
      toReturn = isInMaxActBuffer;
    }
    if (toReturn === true && firstTokenShown === -1) {
      firstTokenShown = tokenIndex;
    }

    return toReturn;
  }

  const showFullContextButton =
    dashboardDoc !== null &&
    !fullContext &&
    (isExpanded || tokensToDisplayAroundMaxActToken >= ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS[2].size);

  function openFullContext() {
    setIsFullContextOpen(true);
    if (dashboardDoc && (docContext === null || docContext === 'error')) {
      setDocContext('loading');
      dashboardDoc
        .loadContext()
        .then(setDocContext)
        .catch(() => setDocContext('error'));
    }
  }

  useEffect(() => {
    if (isFullContextOpen && typeof docContext === 'object' && docContext !== null) {
      requestAnimationFrame(() => {
        fullContextRef.current?.querySelector(`.${CENTER_ME_CLASSNAME}`)?.scrollIntoView({ block: 'center' });
      });
    }
  }, [isFullContextOpen, docContext]);

  async function copyToTestField() {
    if (!setActivationTestText) {
      return;
    }
    if (dashboardDoc) {
      // The whole document, so a test sees the same context as the dashboard run.
      setIsCopying(true);
      try {
        setActivationTestText(await dashboardDoc.loadText());
        window.scrollTo(0, 0);
        return;
      } catch (error) {
        console.error('error loading document text, copying the window instead:', error);
      } finally {
        setIsCopying(false);
      }
    }
    const wholeString = activation.tokens?.join('') || '';
    // truncate to the tokens around the max activation
    if (activation.values && activation.tokens && activation.values.length > ACTIVATION_MAX_COPY_TOKENS) {
      const maxIndex = activation.values?.indexOf(Math.max(...activation.values!));
      const startIndex = Math.max(0, maxIndex - ACTIVATION_MAX_COPY_TOKENS / 2);
      const endIndex = Math.min(activation.tokens?.length, maxIndex + ACTIVATION_MAX_COPY_TOKENS / 2);
      const truncatedString = activation.tokens?.slice(startIndex, endIndex);
      setActivationTestText(truncatedString.join(''));
    } else {
      setActivationTestText(wholeString);
    }
    window.scrollTo(0, 0);
  }

  // Compare columns (inside .force-mobile): clamp a collapsed row to COMPARE_CLAMP_LINES lines of text and
  // scroll that window so the peak token stays in it. Clicking the row (expanding) or Expand shows the rest.
  useLayoutEffect(() => {
    const el = clampRef.current;
    if (!el) {
      return undefined;
    }
    const apply = () => {
      el.style.maxHeight = '';
      el.style.overflow = '';
      el.scrollTop = 0;
      if (isExpanded || fullContext || !el.closest('.force-mobile')) {
        return;
      }
      const spans = Array.from(el.querySelectorAll<HTMLElement>('[data-token-index]'));
      const tops = Array.from(new Set(spans.map((t) => t.offsetTop))).sort((a, b) => a - b);
      if (tops.length <= COMPARE_CLAMP_LINES) {
        return;
      }
      const anchor = el.querySelector<HTMLElement>(`[data-token-index="${anchorTokenIndex}"]`);
      const anchorLine = anchor ? Math.max(0, tops.indexOf(anchor.offsetTop)) : 0;
      // the peak token goes on the second line of the window when there is text before it
      const first = Math.max(0, Math.min(anchorLine - 1, tops.length - COMPARE_CLAMP_LINES));
      const last = first + COMPARE_CLAMP_LINES;
      const height = (last < tops.length ? tops[last] : el.scrollHeight) - tops[first];
      el.style.maxHeight = `${height}px`;
      el.style.overflow = 'hidden';
      el.scrollTop = tops[first] - tops[0];
    };
    apply();
    const observer = new ResizeObserver(() => apply());
    if (el.parentElement) {
      observer.observe(el.parentElement);
    }
    return () => observer.disconnect();
  }, [isExpanded, fullContext, anchorTokenIndex, currentRange, showLineBreaks, activation.id]);

  const valueText = isBottomActivation
    ? activation.minValue?.toFixed(Math.abs(activation.minValue).toFixed(2) === '0.00' ? 3 : 2)
    : maxActivationValue?.toFixed(maxActivationValue.toFixed(2) === '0.00' ? 3 : 2);

  const expandButton = (
    <button
      type="button"
      className="flex flex-row items-center gap-x-0.5 rounded bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-500 hover:bg-sky-100 hover:text-sky-700"
      onClick={(e) => {
        e.stopPropagation();
        openFullContext();
      }}
    >
      Expand <ChevronsUpDown className="h-3 w-3" />
    </button>
  );

  // Narrow layouts (a phone, a compare column) hide the token column on the left, so the peak token and
  // Expand go on one line above the text instead.
  const showNarrowHeader = (showTopActivationToken && activation.tokens) || showFullContextButton;

  return (
    <div
      className={cn(
        `flex w-full flex-row ${isExpanded || tokensToDisplayAroundMaxActToken > 100 ? 'items-start' : 'items-center'} justify-start gap-x-2`,
        className,
      )}
    >
      {showTopActivationToken && (
        <div className="flex flex-row items-center gap-x-1.5">
          {effectiveDfa && (
            <div className="hidden items-center justify-start gap-y-0.5 whitespace-nowrap pr-1 text-center font-mono text-[10px] leading-normal text-slate-600 sm:flex sm:w-16 sm:flex-col">
              {activation.tokens && <TokenChip token={activation.tokens[maxDfaTokenIndex]} />}
              {activation.dfaValues && (
                <div className="font-sans font-semibold text-orange-500">
                  {maxDfaValue?.toFixed(maxDfaValue.toFixed(2) === '0.00' ? 3 : 2)}
                </div>
              )}
            </div>
          )}
          <div className="hidden items-center justify-start gap-y-0.5 whitespace-nowrap py-1 pr-1 text-center font-mono text-[10px] leading-normal text-slate-600 sm:flex sm:w-16 sm:flex-col">
            {activation.tokens && <TokenChip token={activation.tokens[anchorTokenIndex]} />}
            <div className={`font-sans font-semibold ${isBottomActivation ? 'text-rose-600' : 'text-emerald-600'}`}>
              {valueText}
            </div>
          </div>
        </div>
      )}
      <div
        // if it's the smallest range and we're split in dfa mode, then force it to be stacked
        className={`min-w-0 flex-1 ${
          effectiveDfa === true &&
          dfaSplit === true &&
          currentRange === ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS[0].size &&
          'flex w-full flex-row items-center overflow-hidden'
        } ${overrideLeading} max-sm:pl-4`}
        onClick={() => {
          if (enableExpanding) {
            setIsExpanded(!isExpanded);
          }
        }}
      >
        {showNarrowHeader && (
          <div className="-ml-4 mb-1.5 flex w-full flex-row items-center justify-between gap-x-2 font-sans sm:hidden">
            {showTopActivationToken && activation.tokens ? (
              <div className="flex min-w-0 flex-row items-center gap-x-1 whitespace-nowrap text-[10px] leading-normal text-slate-600">
                <TokenChip token={activation.tokens[anchorTokenIndex]} className="max-w-[10rem] truncate" />
                <span className={`font-semibold ${isBottomActivation ? 'text-rose-600' : 'text-emerald-600'}`}>
                  {valueText}
                </span>
              </div>
            ) : (
              <div />
            )}
            {showFullContextButton && expandButton}
          </div>
        )}
        {/* if we have DFA and we're split and it isn't expanded, these are the tokens on the left side (max DFA values (orange background), the DFA source) */}
        {effectiveDfa && dfaSplit && !isExpanded && activation.tokens && (
          <>
            {activation.tokens.map((token, tokenIndex) => {
              const tokenWithReplacedAnomalies = replaceHtmlAnomalies(token);
              const tokenEndsWithSpace = tokenWithReplacedAnomalies.endsWith(' ');
              const tokenStartsWithSpace = tokenWithReplacedAnomalies.startsWith(' ');
              // When the token is purely whitespace, swap each whitespace char with a
              // non-breaking space so the span keeps a normal character line-height
              // (otherwise the background gradient ends up shorter than neighboring tokens).
              const displayContent =
                tokenWithReplacedAnomalies.length > 0 && tokenWithReplacedAnomalies.trim() === ''
                  ? tokenWithReplacedAnomalies.replace(/\s/g, '\u00A0')
                  : tokenWithReplacedAnomalies;
              if (tokenIsInRangeOfAnchorToken(tokenIndex, dfaMaxIndex)) {
                return (
                  <span key={tokenIndex}>
                    <Tooltip.Provider skipDelayDuration={0} delayDuration={0}>
                      <Tooltip.Root disableHoverableContent>
                        <Tooltip.Trigger asChild>
                          <span
                            className={`inline-block cursor-default whitespace-nowrap bg-origin-border font-mono ${
                              !dfaSplit && tokenIndex === activation.dfaTargetIndex
                                ? DFA_TARGET_TOKEN_CLASSNAME
                                : effectiveDfa && tokenIndex === dfaMaxIndex
                                  ? DFA_SOURCE_TOKEN_CLASSNAME
                                  : REGULAR_TOKEN_CLASSNAME
                            } ${tokenEndsWithSpace && 'pr-1'} ${tokenStartsWithSpace && 'pl-1'} ${
                              activation.lossValues &&
                              (activation.lossValues[tokenIndex] > 0
                                ? 'border-b-red-400'
                                : activation.lossValues[tokenIndex] < 0
                                  ? 'border-b-blue-400'
                                  : '')
                            } ${overrideTextColor} ${overrideTextSize} `}
                            style={{
                              backgroundImage: dfaSplit
                                ? makeActivationBackgroundColorWithDFA(
                                    activation.dfaMaxValue ? activation.dfaMaxValue : 0,
                                    activation.dfaValues ? activation.dfaValues[tokenIndex] : 0,
                                    '251, 146, 60',
                                  )
                                : makeActivationBackgroundColorWithDFA(
                                    overallMaxActivationValueInList,
                                    activation.values ? activation.values[tokenIndex] : 0,
                                    '52, 211, 153',
                                    activation.dfaValues ? activation.dfaValues[tokenIndex] : 0,
                                    activation.dfaMaxValue ? activation.dfaMaxValue : 0,
                                  ),
                            }}
                          >
                            {displayContent}
                          </span>
                        </Tooltip.Trigger>
                        <ActivationItemTokenTooltip
                          activation={activation}
                          token={token}
                          tokenIndex={tokenIndex}
                          dfaMaxIndex={dfaMaxIndex}
                        />
                      </Tooltip.Root>
                      {(token.indexOf('\n') !== -1 || tokenWithReplacedAnomalies === LINE_BREAK_REPLACEMENT_CHAR) &&
                        showLineBreaks && <br />}
                    </Tooltip.Provider>
                  </span>
                );
              }
              return '';
            })}
            {/* this is the separator between the DFA and the max activations */}
            <span className="inline-block w-full" />
          </>
        )}

        <div ref={clampRef} className="relative">
          {fullContext && (
            <PlainTokens tokens={fullContext.before} showLineBreaks={showLineBreaks} className={overrideTextSize} />
          )}
          {/* in all cases, we should display the activations / max activation (green background) */}
          {activation.tokens &&
            activation.tokens.map((token, tokenIndex) => {
              const tokenWithReplacedAnomalies = replaceHtmlAnomalies(token);
              const tokenEndsWithSpace = tokenWithReplacedAnomalies.endsWith(' ');
              const tokenStartsWithSpace = tokenWithReplacedAnomalies.startsWith(' ');
              // When the token is purely whitespace, swap each whitespace char with a
              // non-breaking space so the span keeps a normal character line-height
              // (otherwise the background gradient ends up shorter than neighboring tokens).
              const displayContent =
                tokenWithReplacedAnomalies.length > 0 && tokenWithReplacedAnomalies.trim() === ''
                  ? tokenWithReplacedAnomalies.replace(/\s/g, '\u00A0')
                  : tokenWithReplacedAnomalies;
              if (
                effectiveDfa && dfaSplit
                  ? tokenIsInRangeOfAnchorToken(tokenIndex, anchorTokenIndex)
                  : shouldShowToken(tokenIndex)
              ) {
                return (
                  <span key={tokenIndex}>
                    {effectiveDfa &&
                      !dfaSplit &&
                      tokenIndex > 0 &&
                      shouldShowToken(tokenIndex - 1) === false &&
                      firstTokenShown !== tokenIndex && (
                        <Tooltip.Provider skipDelayDuration={0} delayDuration={0}>
                          <Tooltip.Root disableHoverableContent>
                            <Tooltip.Trigger asChild>
                              <span className="inline-block cursor-pointer rounded-full border-2 border-x-[4px] border-white bg-slate-100 bg-origin-border px-[4px] py-0 text-[11px] font-medium text-slate-500 hover:bg-sky-200 hover:text-sky-700">
                                ⋯
                              </span>
                            </Tooltip.Trigger>
                            <Tooltip.Portal>
                              <Tooltip.Content
                                className="z-50 flex w-full flex-col items-center gap-y-1.5 rounded border bg-amber-50 px-4 py-2 text-center text-xs font-semibold text-slate-700 shadow"
                                sideOffset={6}
                              >
                                View Full Context
                              </Tooltip.Content>
                            </Tooltip.Portal>
                          </Tooltip.Root>
                        </Tooltip.Provider>
                      )}
                    <Tooltip.Provider skipDelayDuration={0} delayDuration={0}>
                      <Tooltip.Root disableHoverableContent>
                        <Tooltip.Trigger asChild>
                          <span
                            data-token-index={tokenIndex}
                            className={`${centerAndBorderOnTokenIndex === tokenIndex ? CENTER_ME_CLASSNAME : ''} inline-block cursor-default whitespace-nowrap bg-origin-border font-mono ${
                              hasZPattern && zHoveredTargetIndex === tokenIndex
                                ? DFA_TARGET_TOKEN_CLASSNAME
                                : effectiveDfa && tokenIndex === activation.dfaTargetIndex
                                  ? DFA_TARGET_TOKEN_CLASSNAME
                                  : effectiveDfa && (!dfaSplit || isExpanded) && tokenIndex === dfaMaxIndex
                                    ? DFA_SOURCE_TOKEN_CLASSNAME
                                    : centerAndBorderOnTokenIndex === tokenIndex
                                      ? 'border border-slate-600'
                                      : REGULAR_TOKEN_CLASSNAME
                            } ${tokenEndsWithSpace && 'pr-1'} ${tokenStartsWithSpace && 'pl-1'} ${
                              activation.lossValues &&
                              (activation.lossValues[tokenIndex] > 0
                                ? 'border-b-red-400'
                                : activation.lossValues[tokenIndex] < 0
                                  ? 'border-b-blue-400'
                                  : '')
                            } ${overrideTextColor} ${overrideTextSize} `}
                            style={{
                              backgroundImage: (() => {
                                const tokenValue = activation.values ? activation.values[tokenIndex] : 0;
                                const isNegativeToken = tokenValue < 0;
                                // Negative values (MLP neurons, vector projections) are red; positive values are green
                                const useRed = isNegativeToken && negativeScale > 0;
                                const zHoverContribution =
                                  hasZPattern && zHoveredTargetIndex !== null
                                    ? Math.max(0, zContributionsBySource.get(tokenIndex) || 0)
                                    : 0;
                                return makeActivationBackgroundColorWithDFA(
                                  useRed ? negativeScale : overallMaxActivationValueInList,
                                  useRed ? Math.abs(tokenValue) : tokenValue,
                                  useRed ? '253, 164, 175' : '52, 211, 153',
                                  hasZPattern
                                    ? zHoverContribution
                                    : (!dfaSplit || isExpanded) && activation.dfaValues
                                      ? activation.dfaValues[tokenIndex]
                                      : 0,
                                  hasZPattern
                                    ? zHoveredMaxContribution
                                    : (!dfaSplit || isExpanded) && activation.dfaMaxValue
                                      ? activation.dfaMaxValue
                                      : 0,
                                );
                              })(),
                            }}
                            onMouseEnter={() => {
                              if (hasZPattern) {
                                setZHoveredTargetIndex(tokenIndex);
                              }
                            }}
                            onMouseLeave={() => {
                              if (hasZPattern) {
                                setZHoveredTargetIndex(null);
                              }
                            }}
                          >
                            {displayContent}
                          </span>
                        </Tooltip.Trigger>
                        <ActivationItemTokenTooltip
                          activation={activation}
                          token={token}
                          tokenIndex={tokenIndex}
                          dfaMaxIndex={dfaMaxIndex}
                        />
                      </Tooltip.Root>
                      {(token.indexOf('\n') !== -1 || tokenWithReplacedAnomalies === LINE_BREAK_REPLACEMENT_CHAR) &&
                        showLineBreaks && <br />}
                    </Tooltip.Provider>
                  </span>
                );
              }
              return '';
            })}
          {fullContext && (
            <PlainTokens tokens={fullContext.after} showLineBreaks={showLineBreaks} className={overrideTextSize} />
          )}
        </div>
        {showFullContextButton && (
          <div className="hidden w-full flex-row items-center justify-start pt-1.5 font-sans sm:flex">
            {expandButton}
          </div>
        )}
      </div>
      {showCopy && setActivationTestText && (
        <div className="mt-0 flex flex-row items-center justify-end">
          <button
            type="button"
            className="flex cursor-pointer flex-row rounded bg-slate-100 p-1.5 text-[10px] font-medium text-slate-400 hover:bg-slate-200"
            title="Test Prompt"
            disabled={isCopying}
            onClick={copyToTestField}
          >
            <Play className="h-3 w-3" />
          </button>
        </div>
      )}
      {dashboardDoc && !fullContext && (
        <Dialog open={isFullContextOpen} onOpenChange={setIsFullContextOpen}>
          <DialogContent className="flex max-h-[85vh] max-w-4xl flex-col gap-3 bg-white" aria-describedby={undefined}>
            <DialogHeader className="flex flex-row items-center justify-between gap-x-3 space-y-0 pr-8">
              <DialogTitle className="text-left font-mono text-xs font-semibold uppercase text-slate-500">
                {activation.modelId} · Layer {activation.layer} · Neuron {activation.index}
              </DialogTitle>
              {/* Same gate as the row's Test Prompt button: showCopy is off where the model or source cannot run inference. */}
              {showCopy && setActivationTestText && (
                <button
                  type="button"
                  className="flex shrink-0 flex-row items-center gap-x-1 rounded bg-sky-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-sky-700 disabled:opacity-50"
                  disabled={isCopying}
                  onClick={async () => {
                    setIsFullContextOpen(false);
                    await copyToTestField();
                  }}
                >
                  <Play className="h-3 w-3" /> Test Prompt
                </button>
              )}
            </DialogHeader>
            <div ref={fullContextRef} className="min-h-0 overflow-y-auto pr-2">
              {typeof docContext === 'object' && docContext !== null ? (
                <ActivationItem
                  activation={activation}
                  overallMaxActivationValueInList={overallMaxActivationValueInList}
                  overallMinActivationValueInList={overallMinActivationValueInList}
                  showLineBreaks={showLineBreaks}
                  centerAndBorderOnTokenIndex={anchorTokenIndex}
                  enableExpanding={false}
                  showCopy={false}
                  overrideTextSize={overrideTextSize}
                  overrideLeading="leading-tight"
                  fullContext={docContext}
                />
              ) : (
                <div className="py-6 text-center text-xs text-slate-400">
                  {docContext === 'error' ? 'Could not load the full document.' : 'Loading full document...'}
                </div>
              )}
            </div>
          </DialogContent>
        </Dialog>
      )}
    </div>
  );
}
