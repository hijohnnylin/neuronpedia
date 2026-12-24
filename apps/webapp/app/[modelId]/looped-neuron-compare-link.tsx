'use client';

import { HoverCard, HoverCardContent, HoverCardTrigger } from '@/components/shadcn/hover-card';
import { getComparePath } from '@/lib/utils/feature-compare';
import { INKLING_MODEL_ID } from '@/lib/utils/looped-transformers';
import { emptyNeuron } from '@/lib/utils/neuron-dashboards';
import { NEURONS_SOURCESET } from '@/lib/utils/source';
import { NeuronWithPartialRelations } from '@/prisma/generated/zod';
import Link from 'next/link';
import { useEffect, useRef, useState } from 'react';
import FeatureDashboard from './[layer]/[index]/feature-dashboard';
import { useHoverLayerHandlers } from './looped-hovered-layer';

const PREVIEW_HEIGHT = 520;
// Enough for the explanations. With less space than this below the link, the preview opens above it.
const MIN_PREVIEW_HEIGHT = 120;
const PREVIEW_MARGIN = 8;

type NeuronPass = { pass: number; layer: number };

function PassLabel({ pass, layer }: NeuronPass) {
  return (
    <span className="flex flex-col items-center gap-y-1">
      Pass {pass}
      <span className="text-[9px] uppercase text-slate-400 group-hover:text-sky-100 group-data-[state=open]:text-sky-100">
        Layer {layer}
      </span>
    </span>
  );
}

// One side of the preview: the neuron on one pass, with its explanation and examples for one sign of activation.
function PassPreview({ pass, layer, index, negative }: NeuronPass & { index: number; negative: boolean }) {
  const [explanation, setExplanation] = useState('Loading...');

  // The dashboard loads its own activations from the files. Only the explanations are in the database.
  useEffect(() => {
    let cancelled = false;
    fetch(`/api/feature/${INKLING_MODEL_ID}/${layer}/${index}`)
      .then((response) => {
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        return response.json();
      })
      .then((neuron: NeuronWithPartialRelations) => {
        const match = neuron.explanations?.find((e) => (e.pole === 'NEGATIVE') === negative);
        if (!cancelled) setExplanation(match?.description || 'No explanation');
      })
      .catch((error) => {
        console.error('error loading explanations:', error);
        if (!cancelled) setExplanation('Could not load');
      });
    return () => {
      cancelled = true;
    };
  }, [layer, index, negative]);

  return (
    <div className="min-w-0 flex-1">
      <div className="px-3 pb-2 pt-2.5">
        <div className="font-mono text-[9px] font-bold uppercase text-slate-500">
          Pass {pass} · Layer {layer} · Index {index}
        </div>
        <div className="mt-0.5 line-clamp-2 min-h-8 text-xs leading-snug text-slate-700">{explanation}</div>
      </div>
      {/* The popover has its own border, so take off the dashboard's. */}
      <div className="-mt-2 [&_#activationScrollDiv>div]:rounded-none [&_#activationScrollDiv>div]:border-0 [&_#activationScrollDiv]:rounded-none [&_#activationScrollDiv]:shadow-none">
        <FeatureDashboard
          // Without an activations list, the dashboard does not load the neuron from the database again.
          initialNeuron={{
            ...emptyNeuron(INKLING_MODEL_ID, String(layer), String(index), NEURONS_SOURCESET),
            activations: undefined,
          }}
          embed
          embedTest={false}
          embedPlots={false}
          embedSteer={false}
          forceMiniStats
          activationSide={negative ? 'bottom' : 'top'}
        />
      </div>
    </div>
  );
}

// Opens the side-by-side comparison of an Inkling 2 Mini neuron on two passes. Hover or focus previews both sides. A
// touch does not open the preview: it follows the link.
export default function LoopedNeuronCompareLink({
  index,
  negative,
  left,
  right,
}: {
  index: number;
  // Preview the negative activations instead of the positive ones.
  negative: boolean;
  left: NeuronPass;
  right: NeuronPass;
}) {
  const linkRef = useRef<HTMLAnchorElement>(null);
  const [previewHeight, setPreviewHeight] = useState(PREVIEW_HEIGHT);
  const hoverHandlers = useHoverLayerHandlers(left.layer, false, right.layer);

  // The preview goes below the link, so that it doesn't cover the diagram. It's shorter if it wouldn't fit there.
  const fitPreviewBelow = () => {
    const linkBottom = linkRef.current?.getBoundingClientRect().bottom ?? 0;
    const space = window.innerHeight - linkBottom - 2 * PREVIEW_MARGIN;
    setPreviewHeight(space < MIN_PREVIEW_HEIGHT ? PREVIEW_HEIGHT : Math.min(space, PREVIEW_HEIGHT));
  };

  const neuronOn = ({ layer }: NeuronPass) => ({
    modelId: INKLING_MODEL_ID,
    layer: String(layer),
    index: String(index),
  });

  return (
    <HoverCard
      openDelay={300}
      closeDelay={150}
      onOpenChange={(open) => {
        if (open) fitPreviewBelow();
      }}
    >
      <HoverCardTrigger asChild>
        <Link
          ref={linkRef}
          {...hoverHandlers}
          href={getComparePath(neuronOn(left), neuronOn(right))}
          prefetch={false}
          className="group flex h-12 flex-row items-center justify-center gap-x-4 rounded bg-slate-100 text-xs font-medium leading-none text-sky-700 hover:bg-sky-700 hover:text-white data-[state=open]:bg-sky-700 data-[state=open]:text-white"
        >
          <PassLabel {...left} />
          <span className="text-[11px] font-normal text-slate-400 group-hover:text-sky-100 group-data-[state=open]:text-sky-100">
            vs
          </span>
          <PassLabel {...right} />
        </Link>
      </HoverCardTrigger>
      <HoverCardContent
        side="bottom"
        collisionPadding={PREVIEW_MARGIN}
        style={{ height: previewHeight }}
        className="max-h-[var(--radix-hover-card-content-available-height)] w-[720px] max-w-[calc(100vw-1rem)] overflow-y-auto bg-white p-0"
      >
        <div className="flex min-h-full flex-row divide-x divide-slate-300">
          <PassPreview {...left} index={index} negative={negative} />
          <PassPreview {...right} index={index} negative={negative} />
        </div>
      </HoverCardContent>
    </HoverCard>
  );
}
