import JumpToPane from '@/components/panes/jump-to-pane';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/shadcn/card';
import { getVisibilityBadge } from '@/components/visibility-badge';
import { UNNAMED_AUTHOR_NAME } from '@/lib/utils/general';
import { SourceRelease, Visibility } from '@prisma/client';
import { ArrowRight } from 'lucide-react';
import Link from 'next/link';
import { ReactNode } from 'react';

// The parts that a source's page and a source set's page share. They follow the Looped Transformers release page.

export function SourceHero({
  title,
  visibility,
  children,
}: {
  title: string;
  visibility?: Visibility;
  children: ReactNode;
}) {
  return (
    <div className="flex w-full flex-row items-center justify-center border-b border-slate-200 px-3 py-6">
      <div className="flex w-full max-w-screen-lg flex-col items-start">
        {visibility && visibility !== Visibility.PUBLIC && <div className="pb-1">{getVisibilityBadge(visibility)}</div>}
        <div className="break-words text-[17px] font-bold text-slate-900">{title}</div>
        <div className="mt-1 text-sm font-normal text-slate-500">{children}</div>
      </div>
    </div>
  );
}

// A panel that the contents list and #links go to. A linked section stops below the navbar and, from `sm` up, the
// breadcrumbs.
export function PageSection({ id, className = '', children }: { id: string; className?: string; children: ReactNode }) {
  return (
    <div id={id} className={`w-full max-w-screen-lg scroll-mt-16 sm:scroll-mt-[100px] ${className}`}>
      {children}
    </div>
  );
}

// The releases that the source or source set is part of, next to Jump To.
export function SourceReleasesPanel({
  releases,
  modelId,
  sourceSetName,
  sourceId,
  showJumpTo,
}: {
  releases: SourceRelease[];
  modelId: string;
  sourceSetName: string;
  sourceId?: string;
  showJumpTo: boolean;
}) {
  return (
    <Card className="w-full bg-white">
      <CardHeader className="w-full pb-3 pt-5">
        <CardTitle>{releases.length === 1 ? 'Release' : 'Releases'}</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col items-stretch gap-4 lg:flex-row lg:items-start">
        <div className="min-w-0 flex-1 divide-y divide-slate-200 rounded-lg border border-slate-200">
          {releases.map((release) => (
            <Link
              key={release.name}
              href={`/${release.name}`}
              prefetch={false}
              className="group flex flex-row items-center gap-x-3 py-3 pl-5 pr-3 first:rounded-t-lg last:rounded-b-lg hover:bg-sky-50"
            >
              <div className="min-w-0 flex-1">
                <div className="text-sm font-medium leading-snug text-sky-700">{release.description}</div>
                <div className="mt-0.5 text-xs leading-snug text-slate-500">
                  {release.creatorName !== UNNAMED_AUTHOR_NAME ? release.creatorName : 'Anonymous Peer Review'}
                </div>
              </div>
              <ArrowRight className="h-3.5 w-3.5 shrink-0 text-slate-300 group-hover:text-sky-700" aria-hidden />
            </Link>
          ))}
        </div>
        {showJumpTo && (
          <div className="shrink-0 rounded-lg bg-slate-50 p-4">
            <JumpToPane
              defaultModelId={modelId}
              defaultSourceSetName={sourceSetName}
              defaultSourceId={sourceId}
              vertical
              filterToFeaturedReleases={false}
              showRandomFeature={false}
              showTitleAndCard={false}
              showModel={false}
              alignRight
            />
          </div>
        )}
      </CardContent>
    </Card>
  );
}
