'use client';

import FeatureSelector from '@/components/feature-selector/feature-selector';
import JumpToSAE from '@/components/jump-to-sae';
import { useGlobalContext } from '@/components/provider/global-provider';
import RandomModelFeature from '@/components/random-model-feature';
import RandomReleaseFeature from '@/components/random-release-feature';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/shadcn/card';
import { getFirstSourceForModel, getFirstSourceForRelease } from '@/lib/utils/source';
import { SourceReleaseWithPartialRelations } from '@/prisma/generated/zod';
import { Visibility } from '@prisma/client';

export default function JumpToPane({
  defaultModelId,
  release,
  defaultSourceSetName,
  defaultSourceId,
  filterToFeaturedReleases = true,
  vertical = false,
  showRandomFeature = true,
  showTitleAndCard = true,
  showModel = true,
  alignRight = false,
  initialSourceId,
  initialIndex,
}: {
  defaultModelId: string;
  release?: SourceReleaseWithPartialRelations;
  defaultSourceSetName: string;
  defaultSourceId?: string;
  vertical?: boolean;
  filterToFeaturedReleases?: boolean;
  showRandomFeature?: boolean;
  showTitleAndCard?: boolean;
  showModel?: boolean;
  // Line up the Go buttons on the right, with the random button below them in the same style
  alignRight?: boolean;
  // What both selectors start on, in place of the release's or model's default source
  initialSourceId?: string;
  initialIndex?: string;
}) {
  const { globalModels } = useGlobalContext();

  const content = (
    <div className={`flex w-full ${vertical ? 'flex-col' : 'flex-row'} gap-y-3`}>
      <JumpToSAE
        showModel={showModel}
        modelId={defaultModelId}
        layer={
          initialSourceId ||
          (release
            ? release.defaultSourceId ||
              getFirstSourceForRelease(
                release,
                release.visibility === Visibility.UNLISTED ? Visibility.UNLISTED : Visibility.PUBLIC,
                false,
                false,
              )?.id
            : defaultSourceId || defaultModelId in globalModels
              ? defaultSourceId ||
                getFirstSourceForModel(globalModels[defaultModelId], Visibility.PUBLIC, false, false)?.id
              : undefined)
        }
        filterToRelease={release?.name}
        filterToFeaturedReleases={filterToFeaturedReleases}
        pageRelease={release}
        wrapOnMobile
        fillWidth={alignRight}
      />
      <div className="flex w-full flex-col items-start">
        <div className="mb-0.5 font-sans text-[10px] font-medium uppercase text-slate-500">Jump to Feature</div>
        <FeatureSelector
          showModel={showModel}
          filterToRelease={release?.name}
          defaultModelId={defaultModelId}
          defaultSourceSet={defaultSourceSetName}
          defaultSource={initialSourceId || defaultSourceId}
          defaultIndex={initialIndex}
          filterToPublic
          filterToFeaturedReleases={false}
          openInNewTab={false}
          pageRelease={release}
          wrapOnMobile
        />
      </div>
      {showRandomFeature && (
        <div className={`flex shrink-0 flex-col ${alignRight ? 'items-end' : 'items-start'}`}>
          {!alignRight && (
            <div className="mb-1 whitespace-pre font-sans text-[10px] font-normal uppercase text-slate-500">
              Random Feature
            </div>
          )}
          {release ? (
            <RandomReleaseFeature
              release={release}
              {...(alignRight && {
                label: 'Random Feature',
                className:
                  'rounded border-0 bg-slate-200 px-3 text-[11px] font-medium uppercase text-slate-500 shadow-none hover:bg-sky-700 hover:text-white',
              })}
            />
          ) : (
            <RandomModelFeature modelId={defaultModelId} />
          )}
        </div>
      )}
    </div>
  );

  return showTitleAndCard ? (
    <Card className="w-full bg-white">
      <CardHeader className="w-full pb-0 pt-5">
        <div className="flex w-full flex-row items-center justify-between">
          <CardTitle>Jump To</CardTitle>
        </div>
      </CardHeader>
      <CardContent className="flex flex-row items-start justify-between pb-6 pt-4">{content}</CardContent>
    </Card>
  ) : (
    content
  );
}
