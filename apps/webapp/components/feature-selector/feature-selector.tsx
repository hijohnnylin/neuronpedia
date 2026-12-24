'use client';

import { DEFAULT_MODELID, DEFAULT_SOURCESET } from '@/lib/env';
import { FeatureHrefBuilder } from '@/lib/utils/feature-compare';
import { expertUnitOf, LoopPosition, loopPositionLabel, MoeExperts } from '@/lib/utils/moe-neurons';
import { getFeaturePath } from '@/lib/utils/neuron-identifier';
import {
  getDefaultSourceForModel,
  getDefaultSourceSetForModel,
  getLayerNumAsStringFromSource,
  getLayerNumFromSource,
  getSourceSetNameFromSource,
  isNeuronLayerSource,
} from '@/lib/utils/source';
import { SourceReleaseWithPartialRelations } from '@/prisma/generated/zod';
import { useRouter } from '@bprogress/next';
import * as DropdownMenu from '@radix-ui/react-dropdown-menu';
import { ChevronDownIcon, ChevronLeft, ChevronRight, Search } from 'lucide-react';
import Link from 'next/link';
import { useEffect, useRef, useState } from 'react';
import { useGlobalContext } from '../provider/global-provider';
import ModelSelector from './model-selector';
import SourceSelector from './source-selector';

// Styled dropdown for picking an attention head index. Navigates to the head page on select.
function HeadIndexDropdown({
  modelId,
  headLayer,
  numHeadIndexes,
  selectedIndex,
  openInNewTab,
  keepHeadFinderOpen = false,
}: {
  modelId: string;
  headLayer: number;
  numHeadIndexes: number;
  selectedIndex?: string;
  openInNewTab?: boolean;
  keepHeadFinderOpen?: boolean;
}) {
  const router = useRouter();
  const [open, setOpen] = useState(false);
  return (
    <DropdownMenu.Root open={open} onOpenChange={setOpen}>
      <DropdownMenu.Trigger asChild>
        <button
          type="button"
          className="flex h-10 max-h-[40px] min-h-[40px] flex-row items-center justify-center gap-x-1 rounded border border-slate-300 bg-white px-3 py-0 pr-1 text-center font-mono text-xs font-medium text-sky-700 hover:bg-slate-50 focus:outline-none"
        >
          <div className="flex flex-1 flex-col items-center justify-center">
            <div className="flex flex-row items-center justify-center gap-x-0.5 text-[11px] leading-none text-sky-700 sm:text-xs">
              {selectedIndex && selectedIndex.length > 0 ? (
                `HEAD ${selectedIndex}`
              ) : (
                <div className="font-sans text-[11px] leading-[1.2] text-slate-400">
                  Choose
                  <br />
                  Head
                </div>
              )}
            </div>
            {/* <div className="mt-0.5 text-center font-mono text-[8px] font-medium leading-none text-slate-400">HEAD</div> */}
          </div>
          <ChevronDownIcon className="w-4" />
        </button>
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content
          sideOffset={3}
          className="forceShowScrollBar z-50 max-h-[340px] min-w-[72px] cursor-pointer overflow-y-scroll rounded bg-white text-xs font-medium text-sky-700 shadow-[0px_10px_38px_-10px_rgba(22,_23,_24,_0.35),_0px_10px_20px_-15px_rgba(22,_23,_24,_0.2)] sm:max-h-[500px]"
        >
          <DropdownMenu.Label className="sticky top-0 cursor-default border-b border-slate-100 bg-white py-1.5 text-center text-[10px] uppercase text-slate-400">
            Head
          </DropdownMenu.Label>
          {Array.from({ length: numHeadIndexes }, (_, i) => i).map((idx) => (
            <DropdownMenu.Item
              key={idx}
              onSelect={() => {
                const url = `/${modelId}/head/${headLayer}/${idx}${keepHeadFinderOpen ? '?headFinder=true' : ''}`;
                if (openInNewTab) {
                  window.open(url, '_blank');
                } else {
                  router.push(url);
                }
              }}
              className={`${
                String(idx) === selectedIndex ? 'bg-sky-200 text-sky-700' : 'bg-white text-sky-700/70 hover:bg-sky-100'
              } flex w-full cursor-pointer items-center justify-center px-5 py-2 font-mono text-[12px] font-bold focus:outline-none`}
            >
              {idx}
            </DropdownMenu.Item>
          ))}
          <DropdownMenu.Arrow className="fill-white" />
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}

// A link, or a disabled box with no href. Crawlers follow every href, so a disabled step must not have one.
function LinkOrDisabled({
  href,
  disabled,
  className,
  title,
  children,
}: {
  href: string;
  disabled: boolean;
  className: string;
  title?: string;
  children: React.ReactNode;
}) {
  if (disabled) {
    return (
      <span title={title} aria-label={title} aria-disabled className={className}>
        {children}
      </span>
    );
  }
  return (
    <Link href={href} title={title} aria-label={title} className={className}>
      {children}
    </Link>
  );
}

// A short link under a selector box. A real link, so ctrl-click opens a new tab.
function StepLink({
  href,
  disabled,
  title,
  children,
  heightClassName = 'h-3 max-h-3 min-h-3',
  segmented = false,
}: {
  href: string;
  disabled: boolean;
  title: string;
  children: React.ReactNode;
  heightClassName?: string;
  // one part of a joined button row, which supplies the rounding and dividers
  segmented?: boolean;
}) {
  return (
    <LinkOrDisabled
      href={href}
      disabled={disabled}
      title={title}
      className={`flex ${heightClassName} flex-1 select-none flex-row items-center justify-center gap-x-0.5 whitespace-pre ${
        segmented ? 'px-1.5' : 'rounded-sm'
      } bg-slate-200 font-mono text-[8px] font-medium uppercase leading-none text-slate-500 hover:bg-sky-700 hover:text-white ${
        disabled ? 'pointer-events-none opacity-40' : ''
      }`}
    >
      {children}
    </LinkOrDisabled>
  );
}

export default function FeatureSelector({
  defaultModelId,
  defaultSourceSet,
  defaultSource,
  defaultIndex = '0',
  filterToRelease,
  filterToInferenceEnabled = false,
  filterToFeaturedReleases = true,
  filterToPublic = false,
  showModel = true,
  showNextPrev = false,
  openInNewTab = true,
  modelOnSeparateRow = false,
  autoFocus = true,
  callback,
  exclusiveCallback = false,
  includeHeads = false,
  numHeadLayers = 0,
  headLayers,
  numHeadIndexes = 0,
  defaultHeadLayer,
  showHeadFinderToggle = false,
  headFinderActive = false,
  onHeadFinderToggle,
  onModelChange,
  onExitHeadMode,
  includeSteerableNeurons = false,
  getHref,
  trailing,
  nextPrevBelowIndex = false,
  neuronMoe,
  wrapOnMobile = false,
  pageRelease,
}: {
  pageRelease?: SourceReleaseWithPartialRelations;
  defaultModelId?: string;
  defaultSourceSet?: string;
  defaultSource?: string;
  defaultIndex?: string | undefined;
  filterToRelease?: string | undefined;
  filterToFeaturedReleases?: boolean;
  filterToInferenceEnabled?: boolean;
  filterToPublic?: boolean;
  showModel?: boolean;
  showNextPrev?: boolean;
  openInNewTab?: boolean;
  modelOnSeparateRow?: boolean;
  autoFocus?: boolean;
  callback?: (feature: { modelId: string; layer: string; index: string }) => void;
  exclusiveCallback?: boolean;
  // When true, the source dropdown gains an "Attention Heads" entry and the index field
  // becomes a head-index dropdown that navigates to /[modelId]/head/[layer]/[index].
  includeHeads?: boolean;
  numHeadLayers?: number;
  // Explicit list of layers that have head data. Used for hybrid models (e.g.
  // Qwen3-Next / Qwen3.5+) where attention layers are non-contiguous. When
  // omitted, the selector falls back to a contiguous 0..numHeadLayers-1 range.
  headLayers?: number[];
  numHeadIndexes?: number;
  defaultHeadLayer?: number;
  // Shows a "Head Finder" toggle button (only in head mode) to reveal an external head finder UI.
  showHeadFinderToggle?: boolean;
  headFinderActive?: boolean;
  onHeadFinderToggle?: () => void;
  // Notified whenever the selected model changes, so callers can reload model-scoped data.
  onModelChange?: (modelId: string) => void;
  // Notified when the selector leaves attention-head mode (a non-head release/source is picked).
  onExitHeadMode?: () => void;
  // With filterToInferenceEnabled, also offer neuron layers that can be steered
  includeSteerableNeurons?: boolean;
  // Builds the link for a feature, in place of its plain dashboard path. Does not apply to heads.
  getHref?: FeatureHrefBuilder;
  // Shown after the Go button.
  trailing?: React.ReactNode;
  // With showNextPrev, show Prev/Next as small links under the index box, not as buttons on the left.
  nextPrevBelowIndex?: boolean;
  // On a neuron page of a mixture-of-experts or looped model: the layer's experts, to name the expert and
  // unit of an index, and the layer's place in the loop for "← loop →" steps.
  neuronMoe?: { experts: MoeExperts | null; loop: LoopPosition | null };
  // On a phone, move what does not fit to a second line instead of past the edge
  wrapOnMobile?: boolean;
}) {
  const { getFirstSourceForSourceSet, getSourcesForSourceSet, globalModels, getDefaultModel } = useGlobalContext();
  const [modelId, setModelId] = useState(defaultModelId || getDefaultModel()?.id || DEFAULT_MODELID);
  const [sourceSet, setSourceSet] = useState(defaultSourceSet || DEFAULT_SOURCESET);
  const [source, setSource] = useState(defaultSource);
  const [index, setIndex] = useState<string | undefined>(defaultIndex);
  // When defined, the selector is in "attention head" mode and `index` refers to a head index.
  const [headLayer, setHeadLayer] = useState<number | undefined>(defaultHeadLayer);
  const [hasNoSources, setHasNoSources] = useState(false);
  const router = useRouter();
  const featureHref = getHref ?? getFeaturePath;

  const indexInputRef = useRef<HTMLInputElement>(null);

  // On a feature page (neuron or SAE), layer step links go to the page's index in the neighbouring layers.
  const pageModelId = defaultModelId || modelId;
  const pageModel = globalModels[pageModelId];
  const pageIndex = parseInt(defaultIndex, 10);
  const pageSource = defaultSource ?? '';
  const isFeaturePage = Boolean(showNextPrev && headLayer === undefined && pageSource && pageIndex >= 0);
  const pageLayer = isFeaturePage && isNeuronLayerSource(pageSource) ? parseInt(pageSource, 10) : undefined;
  const isNeuronPage = pageLayer !== undefined;
  // Neuron layers are numbered; an SAE steps to the nearest layer of its source set that has a source.
  const saeSetSources =
    isFeaturePage && !isNeuronPage
      ? [...getSourcesForSourceSet(pageModelId, getSourceSetNameFromSource(pageSource), true)].sort(
          (a, b) => getLayerNumFromSource(a) - getLayerNumFromSource(b),
        )
      : [];
  const saePos = saeSetSources.indexOf(pageSource);
  let prevLayerSource: string | null = null;
  let nextLayerSource: string | null = null;
  if (isNeuronPage) {
    prevLayerSource = pageLayer > 0 ? String(pageLayer - 1) : null;
    nextLayerSource = !pageModel?.layers || pageLayer + 1 < pageModel.layers ? String(pageLayer + 1) : null;
  } else if (saePos !== -1) {
    prevLayerSource = saeSetSources[saePos - 1] ?? null;
    nextLayerSource = saeSetSources[saePos + 1] ?? null;
  }
  // neuronsPerLayer counts MLP neurons, so it only bounds neuron pages
  const hasNextIndex = !pageModel?.neuronsPerLayer || pageIndex + 1 < pageModel.neuronsPerLayer;
  // Feature pages use the steps-right-of-Go layout in compare columns too; other pages keep Prev/Next under the index.
  const indexStepLinks = showNextPrev && nextPrevBelowIndex && !isFeaturePage;
  const loop = isNeuronPage ? neuronMoe?.loop : null;
  // Prev/Next sit right of Go, with the layer steps under them.
  const stepsRightOfGo = showNextPrev && !indexStepLinks;
  // On a feature page Prev/Next and the layer steps are half the Go button's height each, so the two rows match it.
  const prevNextHeight = isFeaturePage ? 'h-[19px] max-h-[19px] min-h-[19px]' : 'h-10 max-h-[40px] min-h-[40px]';
  // For mixture-of-experts neurons the index box names the expert and unit of the typed index.
  const typedIndex = index !== undefined && /^\d+$/.test(index) ? Number(index) : null;
  const typedExpertUnit =
    neuronMoe?.experts && typedIndex !== null && source === defaultSource
      ? expertUnitOf(typedIndex, neuronMoe.experts)
      : null;
  const indexCaption = typedExpertUnit ? `E${typedExpertUnit.expert} · U${typedExpertUnit.unit}` : 'INDEX';

  // Same index in the previous or next layer.
  const layerStepRow = (heightClassName?: string) =>
    isFeaturePage && (
      <div className="mt-0.5 flex flex-row divide-x divide-slate-300 overflow-hidden rounded">
        <StepLink
          segmented
          heightClassName={heightClassName}
          href={featureHref(pageModelId, prevLayerSource ?? '', pageIndex)}
          disabled={prevLayerSource === null}
          title="Previous layer, same index"
        >
          <ChevronLeft className="h-2.5 w-2.5" />
          {prevLayerSource !== null && `Layer ${getLayerNumAsStringFromSource(prevLayerSource)}`}
        </StepLink>
        <StepLink
          segmented
          heightClassName={heightClassName}
          href={featureHref(pageModelId, nextLayerSource ?? '', pageIndex)}
          disabled={nextLayerSource === null}
          title="Next layer, same index"
        >
          {nextLayerSource !== null && `Layer ${getLayerNumAsStringFromSource(nextLayerSource)}`}
          <ChevronRight className="h-2.5 w-2.5" />
        </StepLink>
      </div>
    );
  // For looped models, the same index in the same physical layer in the previous or next pass.
  const loopStepRow = loop && (
    <div
      className="mt-0.5 flex flex-row divide-x divide-slate-300 overflow-hidden rounded"
      title={loopPositionLabel(loop)}
    >
      <StepLink
        segmented
        href={featureHref(pageModelId, String(loop.prevLayer), pageIndex)}
        disabled={loop.prevLayer === null}
        title={`Previous loop pass: weights layer ${loop.physicalLayer}, same index`}
      >
        <ChevronLeft className="h-2.5 w-2.5" />
        {loop.prevLayer !== null && `Layer ${loop.prevLayer}`}
      </StepLink>
      <div className="flex h-3 max-h-3 min-h-3 select-none flex-row items-center justify-center whitespace-pre bg-slate-200 px-1 font-mono text-[8px] font-medium uppercase leading-none text-slate-400">
        {loop.inLoop ? `Loop ${loop.pass + 1}/${loop.numPasses}` : 'No loop'}
      </div>
      <StepLink
        segmented
        href={featureHref(pageModelId, String(loop.nextLayer), pageIndex)}
        disabled={loop.nextLayer === null}
        title={`Next loop pass: weights layer ${loop.physicalLayer}, same index`}
      >
        {loop.nextLayer !== null && `Layer ${loop.nextLayer}`}
        <ChevronRight className="h-2.5 w-2.5" />
      </StepLink>
    </div>
  );

  useEffect(() => {
    if (globalModels && !defaultSource) {
      setSource(getFirstSourceForSourceSet(modelId, sourceSet));
    }
  }, []);

  const modelIdChanged = (newModelId: string) => {
    setModelId(newModelId);
    // When already in attention-head mode (the head page), stay in head mode for the new model at
    // layer 0 with no head selected — instead of dropping into the new model's first SAE release.
    if (includeHeads && headLayer !== undefined) {
      setHeadLayer(0);
      setIndex(undefined);
      onModelChange?.(newModelId);
      return;
    }
    setHeadLayer(undefined);
    onModelChange?.(newModelId);
    const newSourceSet = getDefaultSourceSetForModel(globalModels[newModelId], filterToPublic)?.name || '';
    setSourceSet(newSourceSet);
    setSource(getDefaultSourceForModel(globalModels[newModelId], filterToPublic)?.id);
  };

  const layerChanged = (newLayer: string) => {
    setHeadLayer(undefined);
    setSource(newLayer);
    // Selecting a regular (non-head) source/SAE leaves attention-head mode.
    onExitHeadMode?.();
  };

  const headLayerChanged = (newHeadLayer: number) => {
    setHeadLayer(newHeadLayer);
    // Switching layers clears the head selection so the user explicitly picks a head for it.
    setIndex(undefined);
  };

  useEffect(() => {
    if (source !== defaultSource) {
      setIndex('0');
      if (autoFocus) {
        setTimeout(() => {
          indexInputRef.current?.focus();
        }, 200);
      }
    }
  }, [source]);

  // Stay in sync when the controlling head selection changes from the parent (e.g. the head page
  // updates the selected head client-side without remounting this component), so the selector
  // reflects the current head. Ignore an undefined value: the parent clears its selection on a
  // model switch (so it can clear stale metrics), but we keep the selector in head mode at the
  // layer set by `modelIdChanged`.
  useEffect(() => {
    if (defaultHeadLayer !== undefined) {
      setHeadLayer(defaultHeadLayer);
    }
  }, [defaultHeadLayer]);

  useEffect(() => {
    if (defaultIndex !== undefined) {
      setIndex(defaultIndex);
    }
  }, [defaultIndex]);

  return (
    <div className="flex flex-col items-start justify-start">
      {showModel && modelOnSeparateRow && (
        <div className="mb-1.5 flex flex-col">
          <ModelSelector modelId={modelId} modelIdChangedCallback={modelIdChanged} filterToRelease={filterToRelease} />
        </div>
      )}
      <div
        className={`flex items-start gap-x-1 sm:gap-x-2 ${
          wrapOnMobile ? 'flex-wrap justify-start gap-y-1.5 sm:flex-nowrap sm:justify-center' : 'justify-center'
        } ${
          // a narrow compare column moves the step column to its own line rather than clipping it
          stepsRightOfGo && nextPrevBelowIndex ? 'flex-wrap gap-y-1' : ''
        }`}
      >
        {showModel && !modelOnSeparateRow && (
          <ModelSelector modelId={modelId} modelIdChangedCallback={modelIdChanged} filterToRelease={filterToRelease} />
        )}
        <div className="flex flex-col">
          <SourceSelector
            modelId={modelId}
            defaultSource={source}
            sourceChangedCallback={layerChanged}
            defaultSourceSet={defaultSourceSet}
            filterToRelease={filterToRelease}
            filterToInferenceEnabled={filterToInferenceEnabled}
            filterToFeaturedReleases={filterToFeaturedReleases}
            filterToPublic={filterToPublic}
            includeHeads={includeHeads}
            numHeadLayers={numHeadLayers}
            headLayers={headLayers}
            selectedHeadLayer={headLayer}
            headLayerChangedCallback={headLayerChanged}
            compact={Boolean(stepsRightOfGo && loop)}
            noOptionsChangedCallback={setHasNoSources}
            includeSteerableNeurons={includeSteerableNeurons}
            pageRelease={pageRelease}
          />
          {stepsRightOfGo
            ? // On a phone Prev/Next are hidden, so the layer steps stay under the layer box. Compare columns
              // are always laid out as on a phone (force-mobile) but keep the step column, so they skip this.
              !nextPrevBelowIndex && <div className="flex flex-col sm:hidden">{layerStepRow()}</div>
            : layerStepRow()}
          {loopStepRow}
        </div>

        {includeHeads && headLayer !== undefined ? (
          <>
            <HeadIndexDropdown
              modelId={modelId}
              headLayer={headLayer}
              numHeadIndexes={numHeadIndexes}
              selectedIndex={index}
              openInNewTab={openInNewTab}
              keepHeadFinderOpen={headFinderActive}
            />
            {showHeadFinderToggle && includeHeads && headLayer !== undefined && (
              <button
                type="button"
                onClick={onHeadFinderToggle}
                aria-pressed={headFinderActive}
                className={`flex h-10 max-h-[40px] min-h-[40px] select-none flex-col items-center justify-center rounded border px-2 focus:outline-none ${
                  headFinderActive
                    ? 'border-sky-600 bg-sky-600 text-white hover:bg-sky-700'
                    : 'bg-slate-200 text-slate-500 hover:bg-sky-200 hover:text-sky-700'
                }`}
              >
                <Search className="h-3.5 w-3.5" />
                <div className="mt-0.5 text-center text-[8px] font-medium uppercase leading-none">Finder</div>
              </button>
            )}
          </>
        ) : (
          <>
            <div className={`flex flex-col ${indexStepLinks ? 'min-w-[68px]' : ''}`}>
              <div
                className={`flex ${
                  indexStepLinks ? 'h-[22px] max-h-[22px] min-h-[22px]' : 'h-10 max-h-[40px] min-h-[40px]'
                } flex-col items-center justify-center rounded border px-0.5 py-0 text-center font-mono text-xs font-medium text-sky-700 placeholder-slate-400 focus:border-sky-700 focus:ring-0 sm:w-[60px] sm:px-1 ${
                  hasNoSources ? 'border-slate-200 bg-slate-50 opacity-50' : 'border-slate-300 bg-white'
                }`}
              >
                <input
                  type="text"
                  ref={indexInputRef}
                  disabled={hasNoSources}
                  value={index}
                  onChange={(e) => {
                    const newValue = parseInt(e.target.value, 10);
                    if (!Number.isNaN(newValue)) {
                      setIndex(newValue.toString());
                    } else {
                      setIndex('');
                    }
                  }}
                  onKeyDown={(event: React.KeyboardEvent<any>) => {
                    if (event.key === 'Enter') {
                      event.preventDefault();
                      router.push(getHref ? getHref(modelId, source, index || '') : `/${modelId}/${source}/${index}`);
                    }
                  }}
                  placeholder="0"
                  className="w-[50px] border-none bg-transparent px-0 py-0 text-center text-[11px] leading-none text-sky-700 placeholder-slate-400 focus:border-none focus:ring-0 sm:w-[60px] sm:text-xs"
                />
                {!indexStepLinks && (
                  <div className="mt-0.5 text-center font-mono text-[8px] font-medium leading-none text-slate-400">
                    {indexCaption}
                  </div>
                )}
              </div>
              {indexStepLinks && (
                <div className="mt-0.5 flex flex-row gap-x-0.5">
                  <StepLink
                    href={featureHref(modelId, source, pageIndex - 1)}
                    disabled={!(pageIndex > 0)}
                    title="Previous index"
                    heightClassName="h-4 max-h-4 min-h-4"
                  >
                    <ChevronLeft className="h-2.5 w-2.5" />
                    Prev
                  </StepLink>
                  <StepLink
                    href={featureHref(modelId, source, pageIndex + 1)}
                    disabled={isNeuronPage && !hasNextIndex}
                    title="Next index"
                    heightClassName="h-4 max-h-4 min-h-4"
                  >
                    Next
                    <ChevronRight className="h-2.5 w-2.5" />
                  </StepLink>
                </div>
              )}
            </div>
            <button
              type="button"
              onClick={(e) => {
                if (index === undefined || index.trim().length === 0) {
                  alert('Must enter a valid index.');
                  e.preventDefault();
                } else if (/^\+?\d+$/.test(index) === false) {
                  alert('Index must be a positive integer.');
                  e.preventDefault();
                } else {
                  // Get defaulttesttext from query params if present
                  const urlParams = new URLSearchParams(window.location.search);
                  const defaultTestText = urlParams.get('defaulttesttext');
                  const path = getHref ? getHref(modelId, source, index) : `/${modelId}/${source}/${index}`;
                  const testTextParam = `${path.includes('?') ? '&' : '?'}defaulttesttext=${defaultTestText}`;
                  const url = `${path}${defaultTestText ? testTextParam : ''}`;
                  if (!exclusiveCallback) {
                    if (openInNewTab || e.metaKey || e.ctrlKey) {
                      window.open(url, '_blank');
                    } else {
                      router.push(url);
                    }
                  }
                  if (callback) {
                    callback({
                      modelId,
                      layer: source || '',
                      index,
                    });
                  }
                }
              }}
              disabled={hasNoSources}
              className="flex h-10 max-h-[40px] min-h-[40px] select-none items-center justify-center rounded bg-slate-200 px-3 text-[11px] font-medium uppercase text-slate-500 hover:bg-sky-700 hover:text-white disabled:pointer-events-none disabled:opacity-50"
            >
              Go
            </button>
          </>
        )}
        {stepsRightOfGo && (
          // Prev/Next by index, and under it the same index in the neighbouring layers and loop passes.
          <div className={`flex-col ${nextPrevBelowIndex ? 'flex min-w-[96px]' : 'hidden min-w-[124px] sm:flex'}`}>
            <div className="flex flex-row divide-x divide-slate-300 overflow-hidden rounded bg-slate-200">
              <LinkOrDisabled
                disabled={!(pageIndex > 0)}
                title="Previous index"
                className={`group flex ${prevNextHeight} flex-1 select-none flex-row items-center justify-center gap-x-0.5 px-1.5 font-mono text-[10px] font-medium text-slate-500 hover:bg-sky-700 hover:text-white ${
                  pageIndex > 0 ? '' : 'pointer-events-none opacity-50'
                }`}
                href={featureHref(modelId, source, pageIndex - 1)}
              >
                <ChevronLeft className="h-3 w-3 shrink-0" />
                {pageIndex > 0 ? pageIndex - 1 : 'Prev'}
              </LinkOrDisabled>
              <LinkOrDisabled
                disabled={isNeuronPage && !hasNextIndex}
                title="Next index"
                className={`group flex ${prevNextHeight} flex-1 select-none flex-row items-center justify-center gap-x-0.5 px-1.5 font-mono text-[10px] font-medium text-slate-500 hover:bg-sky-700 hover:text-white ${
                  isNeuronPage && !hasNextIndex ? 'pointer-events-none opacity-50' : ''
                }`}
                href={featureHref(modelId, source, pageIndex + 1)}
              >
                {Number.isNaN(pageIndex) ? 'Next' : pageIndex + 1}
                <ChevronRight className="h-3 w-3 shrink-0" />
              </LinkOrDisabled>
            </div>
            {layerStepRow('h-[19px] max-h-[19px] min-h-[19px]')}
          </div>
        )}
        {trailing}
      </div>
    </div>
  );
}
