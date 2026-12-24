import BreadcrumbsComponent from '@/components/breadcrumbs-component';
import ModelsDropdown from '@/components/nav/models-dropdown';
import BrowserPane from '@/components/panes/browser-pane/browser-pane';
import GraphModelPane from '@/components/panes/graph-model-pane';
import JumpToPane from '@/components/panes/jump-to-pane';
import ModelHeadMetricsPane from '@/components/panes/model-head-metrics-pane';
import ModelReleases from '@/components/panes/model-releases-pane';
import SearchExplanationsPane from '@/components/panes/search-explanations-pane';
import SearchInferenceModelPane from '@/components/panes/search-inference-model-pane';
import { BreadcrumbLink, BreadcrumbPage } from '@/components/shadcn/breadcrumbs';
import { getVisibilityBadge } from '@/components/visibility-badge';
import { prisma } from '@/lib/db';
import { getUnlistedReleasesForModel } from '@/lib/db/source';
import { SearchExplanationsType } from '@/lib/utils/general';
import { INKLING_MODEL_ID, LOOPED_TRANSFORMERS_START_LAYER } from '@/lib/utils/looped-transformers';
import {
  getBrowseStartForModel,
  getDefaultSourceForModel,
  getDefaultSourceSetForModel,
  getFirstSourceSetForModel,
} from '@/lib/utils/source';
import { ModelWithPartialRelations } from '@/prisma/generated/zod';
import { Visibility } from '@prisma/client';

export default async function PageModel({ model }: { model: ModelWithPartialRelations }) {
  const [graphMetadatas, modelHeadMetrics, unlistedReleases] = await Promise.all([
    prisma.graphMetadata.findMany({
      where: {
        modelId: model.id,
        isFeatured: true,
      },
    }),
    prisma.modelHeadMetrics.findMany({
      where: {
        modelId: model.id,
      },
      // Only the lightweight, always-displayed metrics are loaded up front. The heavy
      // per-head detail (histograms, top tokens, extra scalars) is fetched on click via
      // /api/model/head-metrics/get to keep model page loads fast for large models.
      select: {
        layer: true,
        headIndex: true,
        inductionScore: true,
        prevTokenScore: true,
        patternEntropy: true,
        selfAttentionScore: true,
      },
      orderBy: {
        updatedAt: 'desc',
      },
    }),
    getUnlistedReleasesForModel(model),
  ]);

  const firstSourceSet = getFirstSourceSetForModel(model, Visibility.PUBLIC, false, false);
  const isInkling = model.id === INKLING_MODEL_ID;
  const browseStart = getBrowseStartForModel(model, isInkling ? LOOPED_TRANSFORMERS_START_LAYER : undefined);
  const jumpToSourceSet = getDefaultSourceSetForModel(model, true);
  const jumpToSource = getDefaultSourceForModel(model, true);
  return (
    <div className="flex w-full flex-col items-center pb-10">
      <BreadcrumbsComponent
        crumbsArray={[
          <BreadcrumbPage key={0}>
            <ModelsDropdown isInBreadcrumb />
          </BreadcrumbPage>,
          <BreadcrumbLink href={`/${model.id}`} key={1}>
            {model.displayName}
          </BreadcrumbLink>,
        ]}
      />

      <div className="flex w-full flex-row items-center justify-center border-b border-slate-200 py-6">
        <div className="flex w-full max-w-screen-lg flex-col items-center justify-between gap-y-5 sm:flex-row sm:gap-y-0">
          <div className="flex flex-col items-center sm:items-start">
            {model.visibility !== Visibility.PUBLIC && (
              <div className="pb-1">{getVisibilityBadge(model.visibility)}</div>
            )}
            <div className="text-lg font-bold text-slate-900 sm:text-3xl">
              {(isInkling && model.displayName) || model.id}
            </div>
            <div className="text-xs font-normal text-slate-500 sm:mt-2 sm:text-sm">
              {model.owner}
              {isInkling && (
                <>
                  {' '}
                  · <span className="font-mono">{model.id}</span>
                </>
              )}
            </div>
          </div>
          <div className="flex flex-row justify-end gap-x-3">
            <JumpToPane
              defaultModelId={model.id}
              defaultSourceSetName={jumpToSourceSet?.name || ''}
              defaultSourceId={jumpToSource?.id || ''}
              vertical
              filterToFeaturedReleases={false}
              showRandomFeature={false}
              showTitleAndCard={false}
              showModel={false}
            />
          </div>
        </div>
      </div>

      <div className="mt-6 w-full max-w-screen-lg empty:hidden">
        <ModelReleases model={model} onlyFeatured={false} includeUnlisted={false} unlistedReleases={unlistedReleases} />
      </div>

      {modelHeadMetrics.length > 0 && (
        <div className="mt-6 w-full max-w-screen-lg">
          <div className="flex w-full flex-col items-center justify-center">
            <ModelHeadMetricsPane
              modelId={model.id}
              metrics={modelHeadMetrics}
              inferenceEnabled={model.inferenceEnabled}
            />
          </div>
        </div>
      )}

      {graphMetadatas.length > 0 && (
        <div className="mt-6 w-full max-w-screen-lg">
          <GraphModelPane model={model} graphMetadatas={graphMetadatas} />
        </div>
      )}

      {firstSourceSet?.allowInferenceSearch && (
        <div className="mt-6 w-full max-w-screen-lg">
          <SearchInferenceModelPane model={model} />
        </div>
      )}

      <div className="mt-6 flex w-full max-w-screen-lg flex-col items-center text-slate-700 xl:max-w-screen-xl 2xl:max-w-screen-2xl">
        <BrowserPane
          modelId={model.id}
          sourceSet={browseStart.sourceSet?.name || ''}
          layer={browseStart.source?.id || ''}
          showModel
          onlyListedSets
        />
      </div>

      <div className="mt-6 flex w-full max-w-screen-lg flex-col items-start justify-center gap-x-3 gap-y-5 sm:flex-row">
        <SearchExplanationsPane
          initialModelId={model.id}
          initialSourceSetName={model.sourceSets && model.sourceSets.length > 0 ? model.sourceSets[0].name : ''}
          defaultTab={SearchExplanationsType.BY_MODEL}
          showTabs
        />
      </div>
    </div>
  );
}
