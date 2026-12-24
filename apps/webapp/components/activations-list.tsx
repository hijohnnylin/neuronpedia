'use client';

import ActivationSingleForm from '@/components/activation-single-form';
import { ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS } from '@/lib/utils/activations';
import { CIRCUIT_SPARSITY_MODELS } from '@/lib/utils/circuit-sparsity';
import { hasNeuronFormatDashboards } from '@/lib/utils/neuron-dashboards';
import * as ToggleGroup from '@radix-ui/react-toggle-group';
import * as Tooltip from '@radix-ui/react-tooltip';
import { HelpCircle } from 'lucide-react';
import { Activation, ActivationPartialWithRelations, NeuronWithPartialRelations } from 'prisma/generated/zod';
import { useEffect, useMemo, useState } from 'react';
import 'react-loading-skeleton/dist/skeleton.css';
import ActivationItem from './activation-item';
import { useGlobalContext } from './provider/global-provider';

export default function ActivationsList({
  feature,
  activations,
  defaultRange = 1,
  defaultShowLineBreaks = true,
  showControls = true,
  showTopActivationToken = true,
  showTest = false,
  showActivations = true,
  showCopy = false,
  defaultActivationTestText,
  activationTestTextCallback,
  embed = false,
  overrideLeading,
  overrideTextSize,
  activationItemClassName,
  showSteerButton = true,
  showTestField = true,
  onlyColumn,
}: {
  feature?: NeuronWithPartialRelations;
  activations: ActivationPartialWithRelations[] | void;
  defaultRange?: number;
  defaultShowLineBreaks?: boolean;
  showControls?: boolean;
  showTopActivationToken?: boolean;
  showTest?: boolean;
  showActivations?: boolean;
  showCopy?: boolean;
  defaultActivationTestText?: string;
  activationTestTextCallback?: (activation?: Activation) => void;
  embed?: boolean;
  overrideLeading?: string | undefined;
  overrideTextSize?: string | undefined;
  activationItemClassName?: string;
  showSteerButton?: boolean;
  showTestField?: boolean;
  // In the two-column layout, show just this column.
  onlyColumn?: 'top' | 'bottom';
}) {
  const { getSourceSet, user } = useGlobalContext();
  // The feature's own source set where it was loaded with one: the global catalog leaves out private models
  // the viewer can still open (an admin who is not the creator).
  const featureSourceSet = feature?.sourceSet || getSourceSet(feature?.modelId || '', feature?.sourceSetName || '');
  // used for showing correct snippet
  const [selectedRange, setSelectedRange] = useState(defaultRange);
  const [showLineBreaks, setShowLineBreaks] = useState(defaultShowLineBreaks);
  // Positive and negative columns side by side: circuit-sparsity models, and dashboards read from files.
  const isTwoColumnLayout =
    CIRCUIT_SPARSITY_MODELS.includes(feature?.modelId || '') || hasNeuronFormatDashboards(featureSourceSet);
  const [dfaSplit, setDfaSplit] = useState(true);
  // used to determine colors
  const [overallMaxValue, setOverallMaxValue] = useState<number>(-100);
  const overallMinValue = useMemo(
    () =>
      (activations || []).reduce(
        (min, act) => (act.values || []).reduce((rowMin, v) => (v < rowMin ? v : rowMin), min),
        0,
      ),
    [activations],
  );
  const [items, setItems] = useState<ActivationPartialWithRelations[]>([]);
  const [topItems, setTopItems] = useState<ActivationPartialWithRelations[]>([]);
  const [bottomItems, setBottomItems] = useState<ActivationPartialWithRelations[]>([]);
  const [activationTestText, setActivationTestText] = useState('');
  const [showHidden, setShowHidden] = useState(false);
  // Mobile shows one column at a time; until the user picks, the side with the larger magnitude.
  const [mobileColumn, setMobileColumn] = useState<'top' | 'bottom' | undefined>();
  const topPeak = useMemo(() => topItems.reduce((max, act) => Math.max(max, act.maxValue || 0), 0), [topItems]);
  const bottomPeak = useMemo(
    () => bottomItems.reduce((min, act) => Math.min(min, act.minValue ?? Math.min(0, ...(act.values || []))), 0),
    [bottomItems],
  );
  const activeMobileColumn = onlyColumn ?? mobileColumn ?? (Math.abs(bottomPeak) > topPeak ? 'bottom' : 'top');

  // A header where a new interval starts in a column. Rows without bins get none.
  function columnIntervalHeader(list: ActivationPartialWithRelations[], i: number, column: 'top' | 'bottom') {
    const act = list[i];
    if (act.binMax === null || act.binMax === undefined) {
      return null;
    }
    const prev = i > 0 ? list[i - 1] : undefined;
    if (prev && prev.binMin === act.binMin && prev.binMax === act.binMax) {
      return null;
    }
    return (
      <div className="-mx-2 -mt-2 mb-2 bg-slate-50 px-3 py-1 font-mono text-[8px] font-bold uppercase text-slate-500">
        {act.binContains === null || act.binContains === undefined
          ? `${column === 'top' ? 'Top' : 'Bottom'} Activations`
          : `Interval ${act.binMin?.toFixed(3)} to ${act.binMax.toFixed(3)} (Contains ${(act.binContains * 100).toFixed(3)}%)`}
      </div>
    );
  }

  function getMaxValueOfActivations(activationsToCheck: ActivationPartialWithRelations[]) {
    let tempOverallMaxValue = -100;
    activationsToCheck.forEach((activation) => {
      if (activation.maxValue && activation.maxValue > tempOverallMaxValue) {
        tempOverallMaxValue = activation.maxValue;
      }
    });
    return tempOverallMaxValue;
  }

  // set highest index of activations, sort by max activation
  // this useEffect fixes actiavtions where they are in the wrong "bin" due to some bug in SAEDashboard
  useEffect(() => {
    if (activations && activations.length > 0) {
      setOverallMaxValue(getMaxValueOfActivations(activations));
      let sortedActs = activations;
      // The two-column layout shows every activation, without filtering
      const skipFiltering = isTwoColumnLayout;

      if (skipFiltering) {
        // Each column is grouped by interval (outermost first), then sorted by value within it.
        const topActivations = activations
          .filter((act) => act.dataSource === 'top')
          .toSorted((a, b) => (b.binMax ?? 0) - (a.binMax ?? 0) || (b.maxValue || 0) - (a.maxValue || 0));
        const bottomActivations = activations
          .filter((act) => act.dataSource === 'bottom')
          .toSorted((a, b) => (a.binMin ?? 0) - (b.binMin ?? 0) || (a.maxValue || 0) - (b.maxValue || 0));
        setTopItems(topActivations);
        setBottomItems(bottomActivations);
        setMobileColumn(undefined);
        setItems(activations);
        return;
      }

      if (featureSourceSet?.showDfa) {
        // remove all where the dfaTargetIndex !== maxActIndex
        if (!showHidden && !skipFiltering) {
          sortedActs = activations.filter((act) => act.dfaTargetIndex === act.maxValueTokenIndex);
          // remove duplicate sortedacts where act.tokens are the same
          const uniqueActsMap = new Map<string, ActivationPartialWithRelations>();
          sortedActs.forEach((act) => {
            if (act.tokens) {
              const key = JSON.stringify(act.tokens.toSorted());
              if (!uniqueActsMap.has(key) && act.maxValue !== undefined && act.maxValue > 0) {
                uniqueActsMap.set(key, act);
              }
            }
          });
          sortedActs = Array.from(uniqueActsMap.values());
        }
        // correct all incorrect quantiles
        // find all quantiles
        const quantilesSet = new Set<number>();
        sortedActs.forEach((act) => {
          if (act.binMax !== undefined && act.binMax !== null) {
            quantilesSet.add(act.binMax);
          }
        });
        if (quantilesSet.size > 1) {
          const quantiles = new Array<number>(...quantilesSet).sort((a, b) => a - b);
          sortedActs.forEach((act, index) => {
            if (act.maxValue !== undefined) {
              if (act.maxValue >= (act.binMax || 0) || act.binMin === -1) {
                // find the correct quantile
                const correctQuantile = quantiles.find((q) => q >= (act.maxValue || 0));
                if (correctQuantile !== undefined) {
                  const correctQuantileIndex = quantiles.indexOf(correctQuantile);
                  if (correctQuantileIndex > 0) {
                    sortedActs[index].binMin = quantiles[correctQuantileIndex - 1];
                    sortedActs[index].binMax = correctQuantile;
                  }
                }
              }
            }
          });
        }
        sortedActs = sortedActs.toSorted((a, b) => {
          if (
            a.values === undefined ||
            b.values === undefined ||
            a.dfaTargetIndex === undefined ||
            a.dfaTargetIndex === null ||
            b.dfaTargetIndex === undefined ||
            b.dfaTargetIndex === null
          ) {
            return 0;
          }
          if (a.binMax && a.maxValue !== 0 && !b.binMax) {
            return 1;
          }
          if (!a.binMax && b.binMax && b.maxValue !== 0) {
            return -1;
          }
          // sort by activation of the targetDFA token
          const targetDFAactA = a.values[a.dfaTargetIndex];
          const targetDFAactB = b.values[b.dfaTargetIndex];

          if (targetDFAactA > targetDFAactB) {
            return -1;
          }
          if (targetDFAactA < targetDFAactB) {
            return 1;
          }
          return 0;
        });
      } else {
        if (!showHidden && !skipFiltering) {
          // remove duplicate sortedacts where act.tokens are the same
          const uniqueActsMap = new Map<string, ActivationPartialWithRelations>();
          activations.forEach((act) => {
            if (act.tokens) {
              const key = JSON.stringify(act.tokens.toSorted());
              if (!uniqueActsMap.has(key) && act.maxValue !== undefined && act.maxValue > 0) {
                uniqueActsMap.set(key, act);
              }
            }
          });

          activations = Array.from(uniqueActsMap.values());
        }
        sortedActs = activations;
        // correct all incorrect quantiles
        // find all quantiles
        const quantilesSet = new Set<number>();
        sortedActs.forEach((act) => {
          if (act.binMax !== undefined && act.binMax !== null) {
            quantilesSet.add(act.binMax);
          }
        });
        if (quantilesSet.size > 1) {
          const quantiles = new Array<number>(...quantilesSet).sort((a, b) => a - b);
          sortedActs.forEach((act, index) => {
            if (act.maxValue !== undefined) {
              if (act.maxValue >= (act.binMax || 0)) {
                // find the correct quantile
                const correctQuantile = quantiles.find((q) => q >= (act.maxValue || 0));
                if (correctQuantile !== undefined) {
                  const correctQuantileIndex = quantiles.indexOf(correctQuantile);
                  if (correctQuantileIndex > 0) {
                    sortedActs[index].binMin = quantiles[correctQuantileIndex - 1];
                    sortedActs[index].binMax = correctQuantile;
                  }
                }
              }
            }
          });
        }
        sortedActs = sortedActs.toSorted((a, b) => {
          if (a.maxValue !== undefined && b.maxValue !== undefined) {
            if (a.binMax && b.binMax) {
              if (a.binMax === b.binMax) {
                return b.maxValue - a.maxValue;
              }
              return b.binMax - a.binMax;
            }
            return b.maxValue - a.maxValue;
          }
          return 0;
        });
      }
      setItems(sortedActs);
    }
  }, [activations, user, showHidden, isTwoColumnLayout]);

  useEffect(() => {
    setSelectedRange(defaultRange);
  }, [defaultRange]);

  useEffect(() => {
    setShowLineBreaks(defaultShowLineBreaks);
  }, [defaultShowLineBreaks]);

  useEffect(() => {
    setActivationTestText(defaultActivationTestText || '');
  }, [defaultActivationTestText]);

  return (
    // A container, so the positive and negative columns split by the list's own width: a compare column
    // gets the mobile layout elsewhere (force-mobile) but still has room for both.
    <div className="@container">
      {feature && showTest && (
        <div className="bg-white pt-1 sm:pt-0">
          <ActivationSingleForm
            key={feature.modelId + feature.layer + feature.index}
            neuron={feature}
            hideBos
            overallMaxValue={overallMaxValue}
            formValue={activationTestText}
            callback={activationTestTextCallback}
            embed={embed}
            hideSteer={!showSteerButton}
            hideTestField={!showTestField}
            overallMinValue={overallMinValue}
          />
        </div>
      )}
      {feature && feature.activations && feature?.activations.length > 0 && showActivations && (
        <div
          className={`${
            showControls ? (isTwoColumnLayout ? 'hidden @[480px]:flex' : 'flex') : 'hidden'
          } flex-row gap-x-2 overflow-hidden border-b bg-white px-2 pb-1 sm:px-3 sm:pb-2`}
        >
          <ToggleGroup.Root
            className="mb-1 ml-auto mt-1 inline-flex flex-1 overflow-hidden rounded bg-slate-100 px-0 py-0 sm:rounded-md"
            type="single"
            defaultValue={ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS[selectedRange].size.toString()}
            value={ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS[selectedRange].size.toString()}
            onValueChange={(value) => {
              if (value) {
                ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS.forEach((r, rIndex) => {
                  if (r.size.toString() === value) {
                    setSelectedRange(rIndex);
                  }
                });
              }
            }}
            aria-label="Range of text to display before and after the highest token"
          >
            {ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS.map((range) => (
              <ToggleGroup.Item
                key={`range-${range.size}`}
                className="flex-1 items-center rounded px-0 py-1 text-[10px] font-medium text-slate-400 transition-all hover:bg-slate-100 data-[state=on]:bg-slate-200 data-[state=on]:text-slate-600 sm:rounded-md sm:py-1.5 sm:text-[11px]"
                value={range.size.toString()}
                aria-label={range.text.toString()}
              >
                {range.text}
              </ToggleGroup.Item>
            ))}
          </ToggleGroup.Root>
          {getSourceSet(feature?.modelId || '', feature?.sourceSetName || '')?.showDfa && (
            <ToggleGroup.Root
              className="mb-1 ml-auto mt-1 inline-flex flex-1 overflow-hidden rounded bg-slate-100 px-0 py-0 sm:rounded-md"
              type="single"
              defaultValue={dfaSplit ? 'split' : 'notSplit'}
              value={dfaSplit ? 'split' : 'notSplit'}
              onValueChange={(value) => {
                setDfaSplit(value === 'split');
              }}
              aria-label="Range of text to display before and after the highest token"
            >
              <ToggleGroup.Item
                key="split"
                className="flex-1 items-center rounded px-1 py-1 text-[10px] font-medium text-slate-400 transition-all hover:bg-slate-100 data-[state=on]:bg-slate-200 data-[state=on]:text-slate-600 sm:rounded-md sm:px-4 sm:py-1.5 sm:text-[11px]"
                value="split"
                aria-label="split"
              >
                Split DFA
              </ToggleGroup.Item>
              <ToggleGroup.Item
                key="notSplit"
                className="flex-1 items-center rounded-md px-1 py-1 text-[10px] font-medium text-slate-400 transition-all hover:bg-slate-100 data-[state=on]:bg-slate-200 data-[state=on]:text-slate-600 sm:px-4 sm:py-1.5 sm:text-[11px]"
                value="notSplit"
                aria-label="notSplit"
              >
                Combine DFA
              </ToggleGroup.Item>
            </ToggleGroup.Root>
          )}
          <ToggleGroup.Root
            className="mb-1 ml-auto mt-1 inline-flex flex-1 overflow-hidden rounded bg-slate-100 px-0 py-0 sm:rounded-md"
            type="single"
            defaultValue={showLineBreaks ? 'showLineBreaks' : 'hideLineBreaks'}
            value={showLineBreaks ? 'showLineBreaks' : 'hideLineBreaks'}
            onValueChange={(value) => {
              setShowLineBreaks(value === 'showLineBreaks');
            }}
            aria-label="Range of text to display before and after the highest token"
          >
            <ToggleGroup.Item
              key="showLineBreaks"
              className="flex-1 items-center rounded px-1 py-1 text-[10px] font-medium text-slate-400 transition-all hover:bg-slate-100 data-[state=on]:bg-slate-200 data-[state=on]:text-slate-600 sm:rounded-md sm:px-4 sm:py-1.5 sm:text-[11px]"
              value="showLineBreaks"
              aria-label="showLineBreaks"
            >
              Show Breaks
            </ToggleGroup.Item>

            <ToggleGroup.Item
              key="hideLineBreaks"
              className="flex-1 items-center rounded-md px-1 py-1 text-[10px] font-medium text-slate-400 transition-all hover:bg-slate-100 data-[state=on]:bg-slate-200 data-[state=on]:text-slate-600 sm:px-4 sm:py-1.5 sm:text-[11px]"
              value="hideLineBreaks"
              aria-label="hideLineBreaks"
            >
              Hide Breaks
            </ToggleGroup.Item>
          </ToggleGroup.Root>
        </div>
      )}
      {showActivations &&
        (!activations || activations.length === 0 || items.length === 0 ? (
          <div className="flex h-48 w-full flex-col items-center justify-center">
            <h1 className="text-lg font-bold text-slate-300">No Known Activations</h1>
          </div>
        ) : isTwoColumnLayout ? (
          // Two-column layout: negative and positive activations
          <div className="flex flex-col gap-x-0 @[480px]:flex-row">
            {/* Narrow (a phone, or a compare column too narrow for two): one column at a time, picked with tabs */}
            <div className={`border-b bg-white px-2 py-1.5 @[480px]:hidden ${onlyColumn ? 'hidden' : ''}`}>
              <div className="flex flex-row overflow-hidden rounded-md border border-sky-600">
                {(['bottom', 'top'] as const).map((column) => (
                  <button
                    key={column}
                    type="button"
                    onClick={() => setMobileColumn(column)}
                    className={`flex flex-1 flex-col items-center justify-center py-1.5 text-center font-mono text-[10px] font-bold uppercase leading-snug transition-all [&:not(:first-child)]:border-l [&:not(:first-child)]:border-sky-600 ${
                      activeMobileColumn === column ? 'bg-sky-600 text-white' : 'bg-white text-sky-700'
                    }`}
                  >
                    <div>{column === 'bottom' ? 'Negative Activations' : 'Positive Activations'}</div>
                    <div className="font-medium normal-case">
                      {column === 'bottom' ? `Min ${Math.round(bottomPeak)}` : `Max +${Math.round(topPeak)}`}
                    </div>
                  </button>
                ))}
              </div>
            </div>
            {/* Right column: Bottom activations (lowest to highest). min-w-0 keeps both columns the same width. */}
            <div
              className={`min-w-0 flex-1 ${activeMobileColumn === 'bottom' ? '' : onlyColumn ? 'hidden' : 'hidden @[480px]:block'}`}
            >
              <div
                className={`${onlyColumn ? 'flex' : 'hidden @[480px]:flex'} flex-row items-center gap-x-1 bg-slate-100 px-3 py-2 font-mono text-[10px] font-bold uppercase text-slate-600`}
              >
                <div className="rounded-sm bg-rose-400 px-1 py-[1px]">Negative</div> Activations
              </div>
              {bottomItems.length === 0 ? (
                <div className="flex h-24 items-center justify-center text-sm text-slate-400">
                  No bottom activations
                </div>
              ) : (
                bottomItems.map((activation, activationIndex) => (
                  <div
                    key={`bottom-activation-${activation.id}`}
                    className="relative border-slate-100 px-2 py-2 [&:not(:last-child)]:border-b"
                  >
                    {columnIntervalHeader(bottomItems, activationIndex, 'bottom')}
                    <div className="flex w-full flex-row items-center justify-center">
                      {/* A token wider than the column is cut at its edge. Its tooltip shows all of it. */}
                      <div className="flex w-full min-w-0 flex-auto flex-col overflow-clip text-left text-sm">
                        {activation.tokens && (
                          <ActivationItem
                            key={`bottom-${ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS[selectedRange].size}-${activationIndex}${showLineBreaks}`}
                            activation={activation}
                            tokensToDisplayAroundMaxActToken={
                              ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS[selectedRange].size
                            }
                            showLineBreaks={showLineBreaks}
                            setActivationTestText={setActivationTestText}
                            showTopActivationToken={showTopActivationToken}
                            dfa={getSourceSet(feature?.modelId || '', feature?.sourceSetName || '')?.showDfa}
                            dfaSplit={dfaSplit}
                            showCopy={showCopy}
                            overallMaxActivationValueInList={overallMaxValue}
                            overallMinActivationValueInList={overallMinValue}
                            overrideLeading={overrideLeading}
                            overrideTextSize={overrideTextSize || 'text-[10px] sm:text-xs'}
                            className={activationItemClassName}
                          />
                        )}
                      </div>
                    </div>
                  </div>
                ))
              )}
            </div>
            {/* Left column: Top activations (highest to lowest) */}
            <div
              className={`min-w-0 flex-1 ${onlyColumn ? '' : 'border-r border-slate-200'} ${activeMobileColumn === 'top' ? '' : onlyColumn ? 'hidden' : 'hidden @[480px]:block'}`}
            >
              <div
                className={`${onlyColumn ? 'flex' : 'hidden @[480px]:flex'} flex-row items-center gap-x-1 bg-slate-100 px-3 py-2 font-mono text-[10px] font-bold uppercase text-slate-600`}
              >
                <div className="rounded-sm bg-emerald-400 px-1 py-[1px]">Positive</div> Activations
              </div>
              {topItems.length === 0 ? (
                <div className="flex h-24 items-center justify-center text-sm text-slate-400">No top activations</div>
              ) : (
                topItems.map((activation, activationIndex) => (
                  <div
                    key={`top-activation-${activation.id}`}
                    className="relative border-slate-100 px-2 py-2 [&:not(:last-child)]:border-b"
                  >
                    {columnIntervalHeader(topItems, activationIndex, 'top')}
                    <div className="flex w-full flex-row items-center justify-center">
                      <div className="flex w-full min-w-0 flex-auto flex-col overflow-clip text-left text-sm">
                        {activation.tokens && (
                          <ActivationItem
                            key={`top-${ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS[selectedRange].size}-${activationIndex}${showLineBreaks}`}
                            activation={activation}
                            tokensToDisplayAroundMaxActToken={
                              ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS[selectedRange].size
                            }
                            showLineBreaks={showLineBreaks}
                            setActivationTestText={setActivationTestText}
                            showTopActivationToken={showTopActivationToken}
                            dfa={getSourceSet(feature?.modelId || '', feature?.sourceSetName || '')?.showDfa}
                            dfaSplit={dfaSplit}
                            showCopy={showCopy}
                            overallMaxActivationValueInList={overallMaxValue}
                            overallMinActivationValueInList={overallMinValue}
                            overrideLeading={overrideLeading}
                            overrideTextSize={overrideTextSize || 'text-[10px] sm:text-xs'}
                            className={activationItemClassName}
                          />
                        )}
                      </div>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        ) : (
          // Standard single-column layout
          <>
            {items.map((activation, activationIndex) => {
              const zLength = Math.min(
                activation.zQIndices?.length || 0,
                activation.zKIndices?.length || 0,
                activation.zValues?.length || 0,
              );
              const hasZPattern = zLength > 0;
              return (
                <div
                  key={`activation-${activation.id}`}
                  id={activationIndex === 0 ? 'firstActivation' : undefined}
                  className={`relative border-slate-100 px-3 py-1 sm:px-5 [&:not(:last-child)]:border-b ${
                    selectedRange > 0 && 'sm:py-2.5'
                  }`}
                >
                  {(activation.binMin === -1 &&
                    activationIndex > 0 &&
                    items[activationIndex - 1].binMax !== activation.binMax) ||
                  activationIndex === 0 ? (
                    <div className="absolute left-0 top-0 hidden h-6 w-full flex-row items-center justify-between bg-slate-100 px-3 font-mono text-[8px] font-bold uppercase text-slate-600 sm:flex">
                      <div className="flex flex-row items-center gap-x-1 leading-normal">
                        <div className="py-[1px]">Top</div>{' '}
                        {activation?.dfaTargetIndex !== null && activation?.dfaTargetIndex !== -1 && (
                          <>
                            <div className="rounded-sm bg-orange-400 px-1 py-[1px]">DFA</div>
                            <div className="py-[1px]">and</div>
                          </>
                        )}
                        <div className="rounded-sm bg-emerald-400 px-1 py-[1px]">Activations</div>
                        {hasZPattern && (
                          <div className="ml-2 normal-case">
                            HOVER{' '}
                            <span className="rounded-sm bg-[linear-gradient(to_bottom,#fb923c_50%,#34d399_50%)] px-1 py-[1px] text-slate-700">
                              ATTENTION
                            </span>
                          </div>
                        )}
                      </div>
                      {activation?.dfaTargetIndex !== null && activation?.dfaTargetIndex !== -1 && (
                        <div className="flex flex-row gap-x-1.5">
                          <Tooltip.Provider delayDuration={0} skipDelayDuration={0}>
                            <Tooltip.Root>
                              <Tooltip.Trigger asChild>
                                <button type="button">
                                  <HelpCircle className="h-3 w-3" />
                                </button>
                              </Tooltip.Trigger>
                              <Tooltip.Portal>
                                <Tooltip.Content
                                  className="rounded bg-slate-500 px-3 py-2 text-xs text-white"
                                  sideOffset={5}
                                >
                                  DFA is Direct Feature Attribution:
                                  <br />
                                  The top source position that the attention layer uses to compute this feature.
                                  <Tooltip.Arrow className="fill-slate-500" />
                                </Tooltip.Content>
                              </Tooltip.Portal>
                            </Tooltip.Root>
                          </Tooltip.Provider>
                          <div className="border-[2px] border-emerald-400 px-1 py-[1px]">DFA Source</div>
                          <div className="border-[2px] border-orange-400 px-1 py-[1px]">DFA Target</div>
                        </div>
                      )}
                    </div>
                  ) : activation.binMax &&
                    activationIndex > 0 &&
                    items[activationIndex - 1].binMax !== activation.binMax ? (
                    <div className="absolute left-0 top-0 hidden h-6 w-full flex-row items-center justify-start bg-slate-100 px-3 font-mono text-[8px] font-bold uppercase text-slate-600 sm:flex">
                      Interval {activation.binMin?.toFixed(3)} - {activation.binMax?.toFixed(3)} (Contains{' '}
                      {((activation.binContains || 0) * 100).toFixed(3)}%)
                    </div>
                  ) : null}
                  <div
                    className={`flex w-full flex-row items-center justify-center ${
                      (activation.binMin === -1 &&
                        activationIndex > 0 &&
                        items[activationIndex - 1].binMax !== activation.binMax) ||
                      activationIndex === 0 ||
                      (activation.binMax &&
                        activationIndex > 0 &&
                        items[activationIndex - 1].binMax !== activation.binMax)
                        ? 'sm:mt-6'
                        : ''
                    }`}
                  >
                    <div className="flex w-full flex-auto flex-col text-left text-sm">
                      {activation.tokens && (
                        <ActivationItem
                          key={`${ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS[selectedRange].size}-${activationIndex}${showLineBreaks}`}
                          activation={activation}
                          tokensToDisplayAroundMaxActToken={
                            ACTIVATION_DISPLAY_DEFAULT_CONTEXT_TOKENS[selectedRange].size
                          }
                          showLineBreaks={showLineBreaks}
                          setActivationTestText={setActivationTestText}
                          showTopActivationToken={showTopActivationToken}
                          dfa={getSourceSet(feature?.modelId || '', feature?.sourceSetName || '')?.showDfa}
                          dfaSplit={dfaSplit}
                          showCopy={showCopy}
                          overallMaxActivationValueInList={overallMaxValue}
                          overallMinActivationValueInList={overallMinValue}
                          overrideLeading={overrideLeading}
                          overrideTextSize={overrideTextSize || 'text-[9.5px] sm:text-xs'}
                          className={activationItemClassName}
                        />
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
            {!showHidden && items.length < activations.length && (
              <div className="flex w-full flex-row items-center justify-center py-3">
                <button
                  type="button"
                  onClick={() => {
                    setShowHidden(true);
                  }}
                  className="rounded bg-slate-200 px-3.5 py-2 text-center text-xs font-medium text-slate-500 hover:bg-slate-300"
                >
                  Show {activations.length - items.length} Duplicates
                </button>
              </div>
            )}
          </>
        ))}
    </div>
  );
}
