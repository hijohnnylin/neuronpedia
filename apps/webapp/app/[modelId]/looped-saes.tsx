import { Card, CardContent } from '@/components/shadcn/card';
import { inklingLoopPosition } from '@/lib/utils/looped-transformers';
import { getLayerNumFromSource, NEURONS_SOURCESET } from '@/lib/utils/source';
import { SourceReleaseWithRelations } from '@/prisma/generated/zod';
import { ArrowRight } from 'lucide-react';
import Link from 'next/link';
import LoopedPanelHeader from './looped-panel-header';

function layerLabel(layer: number) {
  const position = inklingLoopPosition(layer);
  return position?.inLoop ? `Layer ${layer} · Pass ${position.pass + 1} of ${position.numPasses}` : `Layer ${layer}`;
}

// The release's sources that have dashboards, except the model's own neurons, in layer order.
export function getReleaseSaes(release: SourceReleaseWithRelations) {
  return release.sourceSets
    .filter((sourceSet) => sourceSet.name !== NEURONS_SOURCESET && sourceSet.hasDashboards)
    .flatMap((sourceSet) =>
      sourceSet.sources
        .filter((source) => source.hasDashboards)
        .map((source) => ({
          id: source.id,
          modelId: source.modelId,
          layer: getLayerNumFromSource(source.id),
          description: sourceSet.description,
        })),
    )
    .toSorted((a, b) => a.layer - b.layer || a.id.localeCompare(b.id));
}

export default function LoopedSaes({ saes }: { saes: ReturnType<typeof getReleaseSaes> }) {
  return (
    <Card className="w-full bg-white">
      <LoopedPanelHeader
        title="Sparse Autoencoders"
        docsUrl="https://docs.neuronpedia.org/sparse-autoencoders/overview"
      />
      <CardContent className="pb-8">
        <div className="max-h-72 divide-y divide-slate-200 overflow-y-auto rounded-lg border border-slate-200">
          {saes.map((sae) => (
            <Link
              key={`${sae.modelId}/${sae.id}`}
              href={`/${sae.modelId}/${sae.id}`}
              prefetch={false}
              className="group flex min-h-12 flex-row items-center gap-x-3 py-2 pl-5 pr-3 hover:bg-sky-50"
            >
              <div className="flex min-w-0 flex-1 flex-col gap-x-6 gap-y-0.5 sm:flex-row sm:items-center sm:justify-between">
                <div className="break-words font-mono text-xs font-medium uppercase text-sky-700">{sae.id}</div>
                <div className="flex flex-row gap-x-4 text-xs text-slate-500">
                  <span className="sm:w-40">{layerLabel(sae.layer)}</span>
                  <span className="sm:w-24">{sae.description}</span>
                </div>
              </div>
              <ArrowRight className="h-3.5 w-3.5 shrink-0 text-slate-300 group-hover:text-sky-700" aria-hidden />
            </Link>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}
