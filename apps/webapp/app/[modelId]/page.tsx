import BreadcrumbsComponent from '@/components/breadcrumbs-component';
import ModelsDropdown from '@/components/nav/models-dropdown';
import SearchInferenceModelPane from '@/components/panes/search-inference-model-pane';
import { BreadcrumbItem, BreadcrumbLink, BreadcrumbPage } from '@/components/shadcn/breadcrumbs';
import { getModelById, getModelByIdWithSourceSets } from '@/lib/db/model';
import { getSourceRelease } from '@/lib/db/source';
import { makeAuthedUserFromSessionOrReturnNull } from '@/lib/db/user';
import { parseJsonArrayParam, parseJsonStringArrayParam } from '@/lib/utils/json-query-param';
import { INKLING_MODEL_ID, LOOPED_TRANSFORMERS_RELEASE } from '@/lib/utils/looped-transformers';
import { getLayerNumAsStringFromSource, NEURONS_RELEASE } from '@/lib/utils/source';
import { SourceReleaseWithRelations } from '@/prisma/generated/zod';
import { Metadata } from 'next';
import { notFound } from 'next/navigation';
import GemmaScope2Home from './gemmascope-2/home';
import GemmaScopeHome from './gemmascope/home';
import PageModel from './page-model';
import PageNeurons from './page-neurons';
import PageRelease from './page-release';

export async function generateMetadata(props: {
  params: Promise<{ modelId: string }>;
  searchParams: Promise<{
    q?: string;
    selectedLayers?: string;
    filter?: string;
    sortIndex?: string;
    sortIndexes?: string;
    sourceSet?: string;
    ignoreBos?: string;
  }>;
}): Promise<Metadata> {
  const searchParams = await props.searchParams;
  const params = await props.params;
  if (params.modelId === 'gemma-scope') {
    const title = 'Gemma Scope';
    const description = 'Exploring the Inner Workings of Gemma 2 2B';
    return {
      title,
      description,
      openGraph: {
        title,
        description,
        url: `/${params.modelId}`,
        images: [{ url: 'https://neuronpedia.org/gs-og.png' }],
      },
    };
  }

  let title = `${params.modelId.toUpperCase()}`;
  let description = '';

  const model = await getModelById(params.modelId);
  if (model) {
    if (searchParams?.q) {
      const selectedLayers = parseJsonStringArrayParam(searchParams.selectedLayers);
      title = `🔍 ${searchParams.q}`;
      description =
        params.modelId.toUpperCase() +
        (searchParams?.sourceSet ? ` · ${searchParams.sourceSet.toUpperCase()}` : '') +
        (selectedLayers.length > 0
          ? ` · Layer${selectedLayers.length !== 1 ? 's' : ''}${selectedLayers.map(
              (l) => ` ${getLayerNumAsStringFromSource(l)}`,
            )}`
          : ' · All Layers');
    }
  } else {
    const release = await getSourceRelease(params.modelId);
    if (release) {
      title = `${release.description}`;
      description = release.creatorName;
    } else {
      // neither model nor release
      title = '';
      description = '';
    }
  }

  return {
    title,
    description,
    // The two pages have the same content, so search engines should list only the release's.
    ...(params.modelId === INKLING_MODEL_ID &&
      !searchParams?.q && { alternates: { canonical: `/${LOOPED_TRANSFORMERS_RELEASE}` } }),
    openGraph: {
      title,
      description,
      url: `/${params.modelId}`,
    },
  };
}

export default async function Page(props: {
  params: Promise<{ modelId: string }>;
  searchParams: Promise<{
    q?: string;
    selectedLayers?: string;
    filter?: string;
    sortIndex?: string;
    sortIndexes?: string;
    sourceSet?: string;
    ignoreBos?: string;
  }>;
}) {
  const searchParams = await props.searchParams;
  const params = await props.params;
  const { modelId } = params;
  const model = await getModelByIdWithSourceSets(modelId, await makeAuthedUserFromSessionOrReturnNull());

  if (model) {
    // CASE: Search via Inference results
    if (searchParams?.q) {
      return (
        <div className="flex w-full flex-col items-center gap-y-6">
          <BreadcrumbsComponent
            crumbsArray={[
              <BreadcrumbPage key={0}>
                <ModelsDropdown isInBreadcrumb />
              </BreadcrumbPage>,
              <BreadcrumbLink href={`/${model.id}`} key={1}>
                {model.displayName}
              </BreadcrumbLink>,
              <BreadcrumbItem key={2}>Search via Inference</BreadcrumbItem>,
            ]}
          />
          <SearchInferenceModelPane
            model={model}
            searchParams={{
              ...searchParams,
              // The pane calls JSON.parse on these. Pass only values that parse.
              selectedLayers: JSON.stringify(parseJsonStringArrayParam(searchParams.selectedLayers)),
              sortIndexes: JSON.stringify(parseJsonArrayParam(searchParams.sortIndexes)),
            }}
          />
        </div>
      );
    }
    // CASE: Inkling 2 Mini, whose release page has everything its model page would, and more
    if (model.id === INKLING_MODEL_ID) {
      const loopedRelease = await getSourceRelease(
        LOOPED_TRANSFORMERS_RELEASE,
        await makeAuthedUserFromSessionOrReturnNull(),
      );
      if (loopedRelease) {
        return <PageRelease release={loopedRelease as SourceReleaseWithRelations} />;
      }
    }
    // CASE: Model page
    return <PageModel model={model} />;
  }

  const release = await getSourceRelease(modelId, await makeAuthedUserFromSessionOrReturnNull());
  if (release) {
    // CASE: Gemma Scope
    if (release.isNewUi) {
      return <GemmaScopeHome release={release} />;
    }
    if (release.name === 'gemma-scope-2') {
      return <GemmaScope2Home release={release} />;
    }
    if (release.name === NEURONS_RELEASE) {
      return <PageNeurons release={release} />;
    }
    // CASE: Release page
    return <PageRelease release={release as SourceReleaseWithRelations} />;
  }

  // CASE: Not a model, not a release
  notFound();
}
