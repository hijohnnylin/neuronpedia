import BreadcrumbsComponent from '@/components/breadcrumbs-component';
import PageContentsList from '@/components/page-contents-list';
import BrowserPane from '@/components/panes/browser-pane/browser-pane';
import SAEEvalsPane from '@/components/panes/sae-evals-pane/sae-evals-pane';
import SaeLensConfigPane from '@/components/panes/saelens-config-pane';
import SearchExplanationsPane from '@/components/panes/search-explanations-pane';
import SearchInferenceSourcePane from '@/components/panes/search-inference-source-pane';
import SearchTopkByTokenPane from '@/components/panes/search-topk-by-token-pane';
import SourceSimilarityMatrixPane from '@/components/panes/source-similarity-matrix-pane';
import UmapPane from '@/components/panes/umap-pane';
import { BreadcrumbLink } from '@/components/shadcn/breadcrumbs';
import { DEMO_MODE } from '@/lib/env';
import { getLoopedNeuronLayerTitle, LOOPED_TRANSFORMERS_RELEASE } from '@/lib/utils/looped-transformers';
import { getLayerNumAsStringFromSource, isNeuronLayerSource, saeHasConfig } from '@/lib/utils/source';
import {
  EvalWithPartialRelations,
  SourceReleaseWithRelations,
  SourceWithPartialRelations,
  SourceWithRelations,
} from '@/prisma/generated/zod';
import { SourceRelease } from '@prisma/client';
import Link from 'next/link';
import { PageSection, SourceHero, SourceReleasesPanel } from './source-page-parts';

export default function PageSource({
  source,
  releases,
  simMatrix,
  simMatrixDemo,
}: {
  source: SourceWithRelations;
  releases: SourceRelease[];
  simMatrix?: string;
  simMatrixDemo?: string;
}) {
  const release = source.set && source.set.releases ? source.set.releases : null;
  // Dashboards in files (R2) have no SAE evals.
  const hasExternalDashboards = Boolean(source.set?.externalDashboardsUrl);

  const title =
    release?.name === LOOPED_TRANSFORMERS_RELEASE && isNeuronLayerSource(source.id)
      ? getLoopedNeuronLayerTitle(source.set?.model.displayName || source.modelId, source.id)
      : `${source.modelId} · ${source.id}`;

  const showConfig = saeHasConfig(source as SourceWithPartialRelations);
  const showEvals = !DEMO_MODE && !hasExternalDashboards;
  // What the contents list and #links go to, in page order.
  const sections = [
    ...(releases.length > 0 ? [{ id: 'releases', label: releases.length === 1 ? 'Release' : 'Releases' }] : []),
    ...(source.set?.similarityMatrixEnabled ? [{ id: 'similarity-matrix', label: 'Similarity Matrix' }] : []),
    ...(showConfig ? [{ id: 'configuration', label: 'Configuration' }] : []),
    ...(source.inferenceEnabled
      ? [
          { id: 'search-inference', label: 'Search via Inference' },
          { id: 'search-topk-by-token', label: 'Search TopK by Token' },
        ]
      : []),
    ...(source.hasUmap ? [{ id: 'umap', label: 'UMAP' }] : []),
    ...(source.hasDashboards ? [{ id: 'browse', label: 'Browse' }] : []),
    ...(showEvals ? [{ id: 'sae-evaluations', label: 'SAE Evaluations' }] : []),
    { id: 'search-explanations', label: 'Search Explanations' },
  ];

  return (
    <div className="flex w-full flex-col items-center pb-10">
      {release && (
        <BreadcrumbsComponent
          crumbsArray={[
            [
              ...(release
                ? [
                    <BreadcrumbLink key={0} href={`/${release?.name}`}>
                      {`${release?.creatorNameShort} · ${release?.descriptionShort}`}
                    </BreadcrumbLink>,
                  ]
                : []),
            ],
            <BreadcrumbLink href={`/${source.modelId}`} key={1}>
              {source.set?.model.displayName}
            </BreadcrumbLink>,
            source.hasDashboards ? (
              <BreadcrumbLink key={2} href={`/${source.modelId}/${source.set?.name}`}>
                {source.set?.type}
              </BreadcrumbLink>
            ) : (
              source.set?.type
            ),
            <BreadcrumbLink key={3} href={`/${source.modelId}/${source.id}`}>
              {source.id.toUpperCase()}
            </BreadcrumbLink>,
          ]}
        />
      )}

      <SourceHero title={title} visibility={source.visibility}>
        {source.hasDashboards ? (
          <Link
            prefetch={false}
            href={`/${source.modelId}/${source.set?.name}`}
            className="text-sky-700 hover:text-sky-600 hover:underline"
          >
            {source.set?.type}
          </Link>
        ) : (
          source.set?.type
        )}{' '}
        · Layer {getLayerNumAsStringFromSource(source.id)}
      </SourceHero>

      {/* The width leaves a gutter once the window is narrower than the max width. */}
      <div className="relative flex w-full max-w-screen-lg flex-col items-center gap-y-6 pb-5 pt-6 text-slate-700 sm:w-[calc(100%-1.5rem)]">
        <PageContentsList sections={sections} />

        {releases.length > 0 && (
          <PageSection id="releases">
            <SourceReleasesPanel
              releases={releases}
              modelId={source.modelId}
              sourceSetName={source.set?.name || ''}
              sourceId={source.id}
              showJumpTo={source.hasDashboards}
            />
          </PageSection>
        )}

        {source.set?.similarityMatrixEnabled && (
          <PageSection id="similarity-matrix">
            <SourceSimilarityMatrixPane
              source={source}
              initialSimMatrixText={simMatrix}
              initialSimMatrixDemo={simMatrixDemo}
            />
          </PageSection>
        )}

        {showConfig && (
          <PageSection id="configuration">
            <SaeLensConfigPane inSAEPage sae={source as SourceWithPartialRelations} />
          </PageSection>
        )}

        {source.inferenceEnabled && (
          <PageSection id="search-inference">
            <SearchInferenceSourcePane
              model={source.set?.model}
              sourceSetName={source.set?.name || ''}
              initialSelectedLayers={[source.id]}
            />
          </PageSection>
        )}

        {source.inferenceEnabled && (
          <PageSection id="search-topk-by-token">
            <SearchTopkByTokenPane modelId={source.modelId} source={source.id} showResultsInNewPage hideBosAndSort />
          </PageSection>
        )}

        {source.hasUmap && (
          <PageSection id="umap" className="hidden sm:-mt-3 sm:block">
            <UmapPane
              showModel
              defaultModelId={source.modelId}
              defaultSourceSet={source.set?.name || ''}
              defaultLayer={source.id || ''}
              release={release as SourceReleaseWithRelations}
              filterToRelease={release?.name || ''}
              releaseMultipleUmapSAEs={release?.defaultUmapSourceIds || []}
              newWindowOnSaeChange={false}
            />
          </PageSection>
        )}

        {source.hasDashboards && (
          <PageSection id="browse" className="hidden sm:block">
            <BrowserPane
              modelId={source.modelId}
              sourceSet={source.set?.name || ''}
              layer={source.id || ''}
              showModel
              filterToRelease={release?.name || ''}
            />
          </PageSection>
        )}

        {showEvals && (
          <PageSection id="sae-evaluations">
            <SAEEvalsPane
              sae={source as SourceWithPartialRelations}
              evals={source.evals as EvalWithPartialRelations[]}
            />
          </PageSection>
        )}

        <PageSection id="search-explanations">
          <SearchExplanationsPane
            initialModelId={source.modelId}
            initialSourceSetName={source.set?.name || ''}
            initialSelectedLayers={[source.id]}
            filterToRelease={release as SourceReleaseWithRelations}
            defaultTab="bySource"
            showTabs={false}
          />
        </PageSection>
      </div>
    </div>
  );
}
