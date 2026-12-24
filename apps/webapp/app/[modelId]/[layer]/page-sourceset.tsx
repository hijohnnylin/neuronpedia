import BreadcrumbsComponent from '@/components/breadcrumbs-component';
import PageContentsList from '@/components/page-contents-list';
import BrowserPane from '@/components/panes/browser-pane/browser-pane';
import SearchExplanationsPane from '@/components/panes/search-explanations-pane';
import SearchInferenceSourcePane from '@/components/panes/search-inference-source-pane';
import SearchTopkByTokenPane from '@/components/panes/search-topk-by-token-pane';
import UmapPane from '@/components/panes/umap-pane';
import { BreadcrumbLink } from '@/components/shadcn/breadcrumbs';
import { externalLinkLabel } from '@/lib/utils/link-label';
import { SourceRelease } from '@prisma/client';
import Link from 'next/link';
import {
  ModelWithPartialRelations,
  SourceReleaseWithRelations,
  SourceSetWithPartialRelations,
} from 'prisma/generated/zod';
import { Fragment } from 'react';
import { PageSection, SourceHero, SourceReleasesPanel } from './source-page-parts';

export default function PageSourceSet({
  sourceSet,
  releases,
}: {
  sourceSet: SourceSetWithPartialRelations;
  releases: SourceRelease[];
}) {
  let defaultSourceId: string | undefined;
  if (sourceSet.releases?.defaultSourceId) {
    defaultSourceId = sourceSet.releases?.defaultSourceId;
  } else {
    sourceSet.sources?.every((s) => {
      if (s.hasUmap) {
        defaultSourceId = s.id;
        return false;
      }
      return true;
    });
  }
  if (!defaultSourceId) {
    defaultSourceId = sourceSet.sources?.sort((a, b) => a?.id?.localeCompare(b?.id || '') || 0)[0]?.id;
  }

  const showSearch = Boolean(sourceSet.allowInferenceSearch && sourceSet.model);
  // What the contents list and #links go to, in page order.
  const sections = [
    ...(releases.length > 0 ? [{ id: 'releases', label: releases.length === 1 ? 'Release' : 'Releases' }] : []),
    ...(showSearch
      ? [
          { id: 'search-inference', label: 'Search via Inference' },
          { id: 'search-topk-by-token', label: 'Search TopK by Token' },
        ]
      : []),
    ...(sourceSet.showUmap ? [{ id: 'umap', label: 'UMAP' }] : []),
    ...(sourceSet.hasDashboards ? [{ id: 'browse', label: 'Browse' }] : []),
    { id: 'search-explanations', label: 'Search Explanations' },
  ];

  return (
    <div className="flex w-full flex-col items-center pb-10">
      {sourceSet.releaseName && (
        <BreadcrumbsComponent
          crumbsArray={[
            [
              <BreadcrumbLink key={0} href={`/${sourceSet.releaseName}`}>
                {`${sourceSet.creatorName} · ${sourceSet.description}`}
              </BreadcrumbLink>,
            ],
            <BreadcrumbLink href={`/${sourceSet.modelId}`} key={1}>
              {sourceSet.model?.displayName}
            </BreadcrumbLink>,
            sourceSet.name.toUpperCase(),
          ]}
        />
      )}

      <SourceHero title={`${sourceSet.modelId} · ${sourceSet.name}`} visibility={sourceSet.visibility}>
        <div className="flex flex-row flex-wrap items-center gap-x-1.5">
          <span>{sourceSet.creatorName}</span>
          {sourceSet.creatorEmail && (
            <>
              <span>·</span>
              <Link
                className="text-sky-700 hover:text-sky-600 hover:underline"
                href={`mailto:${
                  sourceSet.creatorEmail
                }?subject=SAE%20Detail%20Request%3A%20${sourceSet.name.toUpperCase()}&body=I'd%20like%20to%20contact%20the%20researcher%20who%20created%20the%20${sourceSet.name.toUpperCase()}%20SAEs.%20Please%20put%20me%20in%20touch%20-%20thanks!`}
              >
                Admin Support Contact
              </Link>
            </>
          )}
          {sourceSet.urls
            ?.filter((url) => url.length > 0)
            .map((url) => (
              <Fragment key={url}>
                <span>·</span>
                <a
                  href={url}
                  target="_blank"
                  rel="noreferrer"
                  className="text-[11px] text-slate-400 hover:text-sky-700 hover:underline"
                >
                  {externalLinkLabel(url)} ↗
                </a>
              </Fragment>
            ))}
        </div>
      </SourceHero>

      {/* The width leaves a gutter once the window is narrower than the max width. */}
      <div className="relative flex w-full max-w-screen-lg flex-col items-center gap-y-6 pb-5 pt-6 text-slate-700 sm:w-[calc(100%-1.5rem)]">
        <PageContentsList sections={sections} />

        {releases.length > 0 && (
          <PageSection id="releases">
            <SourceReleasesPanel
              releases={releases}
              modelId={sourceSet.modelId}
              sourceSetName={sourceSet.name}
              sourceId={defaultSourceId}
              showJumpTo
            />
          </PageSection>
        )}

        {showSearch && (
          <PageSection id="search-inference">
            <SearchInferenceSourcePane
              model={sourceSet.model as ModelWithPartialRelations}
              sourceSetName={sourceSet.name}
            />
          </PageSection>
        )}

        {showSearch && (
          <PageSection id="search-topk-by-token">
            <SearchTopkByTokenPane
              modelId={sourceSet.modelId}
              source={defaultSourceId || ''}
              showResultsInNewPage
              hideBosAndSort
            />
          </PageSection>
        )}

        {sourceSet.showUmap && (
          <PageSection id="umap" className="hidden sm:-mt-3 sm:block">
            <UmapPane
              showModel
              defaultModelId={sourceSet.modelId}
              defaultSourceSet={sourceSet.name || ''}
              defaultLayer={defaultSourceId || ''}
              release={sourceSet.releases as SourceReleaseWithRelations}
              filterToRelease={sourceSet.releases?.name || ''}
              releaseMultipleUmapSAEs={sourceSet.releases?.defaultUmapSourceIds || []}
              newWindowOnSaeChange={false}
            />
          </PageSection>
        )}

        {sourceSet.hasDashboards && (
          <PageSection id="browse" className="hidden sm:block">
            <BrowserPane
              modelId={sourceSet.modelId}
              sourceSet={sourceSet.name}
              layer={defaultSourceId || ''}
              showModel
              filterToRelease={sourceSet.releases?.name || ''}
            />
          </PageSection>
        )}

        <PageSection id="search-explanations">
          <SearchExplanationsPane
            initialModelId={sourceSet.modelId}
            initialSourceSetName={sourceSet.name}
            initialSelectedLayers={[defaultSourceId || '']}
            filterToRelease={sourceSet.releases as SourceReleaseWithRelations}
            defaultTab="bySource"
            showTabs={false}
          />
        </PageSection>
      </div>
    </div>
  );
}
