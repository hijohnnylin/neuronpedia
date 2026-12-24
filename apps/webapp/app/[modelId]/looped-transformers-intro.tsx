import { Card, CardContent, CardHeader, CardTitle } from '@/components/shadcn/card';
import { INKLING_LAYERS, inklingLoopPosition } from '@/lib/utils/looped-transformers';
import Link from 'next/link';
import { ReactNode } from 'react';
import { HoveredLayerProvider } from './looped-hovered-layer';
import LoopedNeuronCompareLink from './looped-neuron-compare-link';
import { LayerScoreScale } from './looped-score-scale';
import LoopedTransformerDiagram from './looped-transformer-diagram';

// The layer of the model's weights that the examples follow through the loop, and its number on each pass.
const EXAMPLE_WEIGHTS_LAYER = 12;
const EXAMPLE_LAYERS = INKLING_LAYERS.passes.flatMap((layers) =>
  layers.filter((layer) => inklingLoopPosition(layer)?.physicalLayer === EXAMPLE_WEIGHTS_LAYER),
);

// `side` is the sign of the activations that the title describes. `passes` are the two passes that match best, going by
// how many of the neuron's strongest activating examples they share and whether both fit the title.
const EXAMPLE_NEURONS: { index: number; title: string; side: 'Negative' | 'Positive'; passes: [number, number] }[] = [
  { index: 11096, title: 'Food and recipes', side: 'Negative', passes: [2, 3] },
  { index: 39482, title: 'Clothing', side: 'Negative', passes: [1, 2] },
  { index: 11430, title: 'Space and astronomy', side: 'Negative', passes: [1, 3] },
  { index: 55445, title: 'Countries', side: 'Positive', passes: [2, 3] },
  { index: 94514, title: 'Percentages and rankings', side: 'Positive', passes: [1, 2] },
  { index: 11296, title: 'Date headings', side: 'Positive', passes: [1, 2] },
];

// A layer and an arrow as the diagram draws them on hover, in the text color.
function LegendSquare() {
  return <span className="h-3 w-3 rounded-sm border border-current bg-white" />;
}

function LegendArrow() {
  return (
    <svg width={16} height={8} fill="none" stroke="currentColor" strokeWidth={1.15}>
      <path d="M 0 4 H 10" />
      <polygon points="16,4 9,1 9,7" fill="currentColor" stroke="none" />
    </svg>
  );
}

export default function LoopedTransformersIntro({ jumpTo }: { jumpTo: ReactNode }) {
  return (
    <Card className="mt-1 w-full max-w-screen-lg bg-white">
      <CardHeader className="w-full pb-3">
        <CardTitle className="leading-tight">What&apos;s a Looped Transformer?</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-y-5 pb-8 text-sm leading-relaxed text-slate-600">
        <div className="flex flex-col gap-x-14 gap-y-5 lg:flex-row lg:items-start">
          <div className="flex min-w-0 max-w-screen-md flex-1 flex-col gap-y-2">
            <p>
              A looped transformer runs some of its layers multiple times. Here, we study{' '}
              <a
                href="https://huggingface.co/thinkingmachines/Inkling-2-Mini"
                target="_blank"
                rel="noreferrer"
                className="text-sky-700 hover:underline"
              >
                Inkling 2 Mini
              </a>
              : it starts with 6 &quot;prelude&quot; layers, then 12 looped layers (run as a group 3 times), and ends
              with 6 &quot;coda&quot; layers. So the model has 24 layers in terms of actual weights, but due to the
              loops, it ends up running 48 layers per token. Layers are also grouped into blocks of 6.
            </p>
            <p className="mt-2">
              <Link href="/blog/looped-transformers" className="font-semibold text-sky-700 hover:underline">
                Blog Post + Early Findings
              </Link>{' '}
              - Our post exploring the release, including all the artifacts available (J-lens, SAEs, autointerp, etc)
              and ways to use them, as well as interesting things we found along the way.
            </p>
          </div>
          <div
            id="jump-to"
            className="shrink-0 scroll-mt-16 self-start rounded-lg bg-slate-50 p-4 sm:scroll-mt-[100px]"
          >
            {jumpTo}
          </div>
        </div>

        <HoveredLayerProvider>
          <div>
            <div className="mb-1 flex flex-row flex-wrap items-center justify-between gap-x-4">
              <h4 className="font-semibold text-slate-800">Inkling 2 Mini</h4>
              <div className="flex flex-row items-center gap-x-4 text-[11px] text-slate-500">
                {/* The diagram only has arrows in its side-by-side layout. */}
                <div className="hidden flex-row items-center gap-x-1.5 lg:flex">
                  <span className="flex flex-row items-center gap-x-0.5 text-amber-500" aria-hidden>
                    <LegendSquare />
                    <LegendArrow />
                  </span>
                  Inputs From
                </div>
                <div className="hidden flex-row items-center gap-x-1.5 lg:flex">
                  <span className="flex flex-row items-center gap-x-0.5 text-sky-700" aria-hidden>
                    <LegendArrow />
                    <LegendSquare />
                  </span>
                  Outputs To
                </div>
                <LayerScoreScale />
              </div>
            </div>
            <p className="mb-3 text-xs leading-normal text-slate-500">
              Hover a layer for details, and click it to open its neuron layer. Here, explanation score is an extremely
              rough proxy for &quot;how interpretable&quot; a neuron layer is.
            </p>
            <LoopedTransformerDiagram />
          </div>

          <div>
            <h4 className="font-semibold text-slate-800">Compare the Same Neuron on Different Passes</h4>
            <div className="mt-2 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {EXAMPLE_NEURONS.map((neuron) => (
                <div key={neuron.index} className="flex flex-col rounded-lg border border-slate-200 p-4">
                  <div className="mb-2 flex flex-row items-start justify-between gap-x-2">
                    <div className="leading-snug">
                      <div className="text-[13px] font-medium text-slate-800">{neuron.title}</div>
                      <div className="mt-0.5 text-[10px] text-slate-400">{neuron.side} Activations</div>
                    </div>
                    <div className="shrink-0 pt-0.5 text-right text-[10px] leading-snug text-slate-400">
                      <div>Weights Layer {EXAMPLE_WEIGHTS_LAYER}</div>
                      <div className="mt-1">Index {neuron.index}</div>
                    </div>
                  </div>
                  <LoopedNeuronCompareLink
                    index={neuron.index}
                    negative={neuron.side === 'Negative'}
                    left={{ pass: neuron.passes[0], layer: EXAMPLE_LAYERS[neuron.passes[0] - 1] }}
                    right={{ pass: neuron.passes[1], layer: EXAMPLE_LAYERS[neuron.passes[1] - 1] }}
                  />
                </div>
              ))}
            </div>
          </div>
        </HoveredLayerProvider>
      </CardContent>
    </Card>
  );
}
