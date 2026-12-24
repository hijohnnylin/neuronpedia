import BreadcrumbsComponent from '@/components/breadcrumbs-component';
import ReleasesDropdown from '@/components/nav/releases-dropdown';
import PageContentsList from '@/components/page-contents-list';
import BrowserPane from '@/components/panes/browser-pane/browser-pane';
import ConnectedNeuronsPane from '@/components/panes/connected-neurons-pane';
import JumpToPane from '@/components/panes/jump-to-pane';
import SearchExplanationsPane from '@/components/panes/search-explanations-pane';
import SearchInferenceReleasePane from '@/components/panes/search-inference-release-pane';
import SearchTopkByTokenPane from '@/components/panes/search-topk-by-token-pane';
import SourceSimilarityMatrixPane from '@/components/panes/source-similarity-matrix-pane';
import UmapPane from '@/components/panes/umap-pane';
import { BreadcrumbLink, BreadcrumbPage } from '@/components/shadcn/breadcrumbs';
import {
  CIRCUIT_SPARSITY_DEFAULT_INDEX,
  CIRCUIT_SPARSITY_DEFAULT_LAYER,
  CIRCUIT_SPARSITY_MODELS,
} from '@/lib/utils/circuit-sparsity';
import { SearchExplanationsType } from '@/lib/utils/general';
import {
  LOOPED_TRANSFORMERS_JUMP_TO,
  LOOPED_TRANSFORMERS_RELEASE,
  LOOPED_TRANSFORMERS_START_LAYER,
} from '@/lib/utils/looped-transformers';
import { getDefaultSourceSetAndSourceForRelease } from '@/lib/utils/source';
import {
  NeuronWithPartialRelations,
  SourceReleaseWithRelations,
  SourceWithPartialRelations,
} from '@/prisma/generated/zod';
import Hero from './gemmascope/hero';
import LoopedAttentionVisualizer from './looped-attention-visualizer';
import LoopedDataExports from './looped-data-exports';
import LoopedSaes, { getReleaseSaes } from './looped-saes';
import LoopedSteering from './looped-steering';
import LoopedTransformersIntro from './looped-transformers-intro';
import LoopedWorkspaceLenses from './looped-workspace-lenses';

export const LLAMA_SCOPE_2 = 'llama-scope-2';

// A linked section stops below the navbar and, from `sm` up, the breadcrumbs.
const SECTION_CLASS = 'scroll-mt-16 sm:scroll-mt-[100px]';

export default function PageRelease({ release }: { release: SourceReleaseWithRelations }) {
  const { defaultSourceSet, defaultSource: releaseDefaultSource } = getDefaultSourceSetAndSourceForRelease(release);
  const isLoopedTransformers = release.name === LOOPED_TRANSFORMERS_RELEASE;
  const defaultSource =
    (isLoopedTransformers &&
      (defaultSourceSet?.sources?.find((s) => s.id === LOOPED_TRANSFORMERS_START_LAYER) as
        | SourceWithPartialRelations
        | undefined)) ||
    releaseDefaultSource;
  const defaultModelId = defaultSourceSet?.modelId || '';

  let defaultUmapSourceSetName: string | undefined;
  let defaultUmapSourceId: string | undefined;
  release.sourceSets.every((ss) => {
    if (ss.showUmap) {
      defaultUmapSourceSetName = ss.name;
      ss.sources.every((s) => {
        if (s.hasUmap) {
          defaultUmapSourceId = s.id;
          return false;
        }
        return true;
      });
      return false;
    }
    return true;
  });

  const isTemporalSaeRelease = defaultSourceSet?.similarityMatrixEnabled;

  const showLoopedTopk = Boolean(isLoopedTransformers && defaultSourceSet?.allowInferenceSearch && defaultSource);
  const loopedSaes = isLoopedTransformers ? getReleaseSaes(release) : [];
  // The sections of the Looped Transformers page that its contents list and #links go to, in page order.
  const loopedSections = [
    { id: 'looped-transformer', label: 'Looped Transformers' },
    { id: 'workspace-lenses', label: 'Workspace Lenses' },
    { id: 'attention-visualizer', label: 'Attention Visualizer' },
    ...(loopedSaes.length > 0 ? [{ id: 'sparse-autoencoders', label: 'Sparse Autoencoders' }] : []),
    { id: 'steering', label: 'Steering' },
    ...(defaultSourceSet?.allowInferenceSearch ? [{ id: 'search-inference', label: 'Search via Inference' }] : []),
    ...(showLoopedTopk ? [{ id: 'search-topk-by-token', label: 'Search TopK by Token' }] : []),
    { id: 'browse', label: 'Browse' },
    { id: 'search-explanations', label: 'Search Explanations' },
    { id: 'data-exports', label: 'Data Exports' },
  ];
  const hasOneModel = new Set(release.sourceSets.map((sourceSet) => sourceSet.modelId)).size === 1;
  const jumpTo = (inIntro = false) => (
    <JumpToPane
      release={release}
      defaultModelId={defaultModelId}
      defaultSourceSetName={defaultSourceSet?.name || ''}
      defaultSourceId={defaultSource?.id || ''}
      vertical
      filterToFeaturedReleases={false}
      showTitleAndCard={!inIntro}
      showModel={!(inIntro && hasOneModel)}
      alignRight={inIntro}
      {...(isLoopedTransformers && {
        initialSourceId: LOOPED_TRANSFORMERS_JUMP_TO.layer,
        initialIndex: LOOPED_TRANSFORMERS_JUMP_TO.index,
      })}
    />
  );
  const sectionId = (id: string) => (isLoopedTransformers ? id : undefined);

  return (
    <div className="flex w-full flex-col items-center pb-10">
      <BreadcrumbsComponent
        crumbsArray={[
          <BreadcrumbPage key={0}>
            <ReleasesDropdown breadcrumb />
          </BreadcrumbPage>,
          <BreadcrumbLink href={`/${release.name}`} key={1}>
            {release.description}
          </BreadcrumbLink>,
        ]}
      />
      {isLoopedTransformers ? (
        <Hero
          release={release}
          title="Looped Transformers: Inkling 2 Mini"
          shortLinks
          note="This release, including its data and artifacts, is an independent Neuronpedia project and its contents have not been vetted or endorsed by Thinking Machines Lab."
        />
      ) : (
        <Hero release={release} />
      )}

      {/* The width leaves a gutter once the window is narrower than the max width. */}
      <div className="relative flex w-full max-w-screen-lg flex-col items-center pb-5 pt-5 text-slate-700 sm:w-[calc(100%-1.5rem)] xl:max-w-screen-xl 2xl:max-w-screen-2xl">
        {isLoopedTransformers && (
          <>
            <PageContentsList sections={loopedSections} />
            <div id="looped-transformer" className={`w-full max-w-screen-lg ${SECTION_CLASS}`}>
              <LoopedTransformersIntro jumpTo={jumpTo(true)} />
            </div>
            <div id="workspace-lenses" className={`mt-6 w-full max-w-screen-lg ${SECTION_CLASS}`}>
              <LoopedWorkspaceLenses />
            </div>
            <div id="attention-visualizer" className={`mt-6 w-full max-w-screen-lg ${SECTION_CLASS}`}>
              <LoopedAttentionVisualizer />
            </div>
            {loopedSaes.length > 0 && (
              <div id="sparse-autoencoders" className={`mt-6 w-full max-w-screen-lg ${SECTION_CLASS}`}>
                <LoopedSaes saes={loopedSaes} />
              </div>
            )}
            <div id="steering" className={`mt-6 w-full max-w-screen-lg ${SECTION_CLASS}`}>
              <LoopedSteering />
            </div>
          </>
        )}
        {release.name === LLAMA_SCOPE_2 && (
          <div className="flex w-full flex-col items-center justify-center">
            <div className="mb-4 flex max-w-screen-lg flex-col gap-y-2 text-sm text-slate-600">
              <p>
                OpenMOSS extended Anthropic&apos;s circuit tracing work to add interpretable attention in addition to
                MLP transcoders, calling them
                <a
                  href="https://interp.open-moss.com/posts/complete-replacement"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="ml-1 text-sky-700 underline hover:text-sky-900"
                >
                  Complete Replacement Models
                </a>
                {` `}
                (CRMs). Neuronpedia now supports generating CRM graphs on Qwen3-1.7B.
              </p>
              <p>
                CRM graphs have a new node type to represent attention called
                <a
                  href="https://arxiv.org/abs/2504.20938"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="ml-1 text-sky-700 underline hover:text-sky-900"
                >
                  LORSA
                </a>
                {` `}
                (Low-Rank Sparse Attention), which are displayed as triangle ▲ nodes to visually distinguish them from
                transcoder circle ⏺ nodes.
              </p>
              <p>
                Since CRM graphs incorporate both transcoders and LORSA, they refer to two sets of dashboards. When
                selecting LORSA (triangle) nodes, you&apos;ll see the LORSA dashboard, which shows attention Z patterns
                when hovering over top activation tokens.
              </p>
              <p>
                Additionally, LORSA nodes show QK tracing results under the Node Connections panel — including top
                marginal and pairwise (query-feature, key-feature) contributors. These tell us why a LORSA feature
                attends from one position to another.
              </p>
            </div>
            <iframe
              title="Circuit Tracing with Attention: Complete Replacement Models"
              src="/qwen3-1.7b/graph?slug=dallas-austin&pruningThreshold=0.6&densityThreshold=0.20&embed=true"
              className="h-[800px] w-full rounded-lg border border-slate-200 shadow-md"
            />
          </div>
        )}
        {CIRCUIT_SPARSITY_MODELS.includes(defaultModelId || '') && (
          <div className="w-full max-w-screen-md">
            <ConnectedNeuronsPane
              currentNeuron={
                {
                  modelId: defaultModelId,
                  layer: CIRCUIT_SPARSITY_DEFAULT_LAYER,
                  index: CIRCUIT_SPARSITY_DEFAULT_INDEX.toString(),
                } as NeuronWithPartialRelations
              }
              showSelectors={true}
            />
          </div>
        )}
        {isTemporalSaeRelease && defaultSource && <SourceSimilarityMatrixPane source={defaultSource} />}
        {defaultUmapSourceId && defaultUmapSourceSetName && (
          <UmapPane
            showModel
            defaultModelId={defaultModelId}
            defaultSourceSet={defaultSourceSet?.name || ''}
            defaultLayer={defaultSource?.id || ''}
            release={release}
            filterToRelease={release.name}
            releaseMultipleUmapSAEs={release.defaultUmapSourceIds}
            newWindowOnSaeChange={false}
          />
        )}

        {!isLoopedTransformers && <div className="mt-6 flex w-full max-w-screen-lg flex-col gap-y-6">{jumpTo()}</div>}
        {defaultSourceSet?.allowInferenceSearch && (
          <div id={sectionId('search-inference')} className={`mt-6 w-full max-w-screen-lg pb-0 ${SECTION_CLASS}`}>
            <SearchInferenceReleasePane release={release} />
          </div>
        )}
        {showLoopedTopk && (
          <div id="search-topk-by-token" className={`mt-6 w-full max-w-screen-lg ${SECTION_CLASS}`}>
            <SearchTopkByTokenPane
              modelId={defaultModelId}
              source={defaultSource?.id || ''}
              filterToRelease={release.name}
              showResultsInNewPage
              hideBosAndSort
            />
          </div>
        )}

        <div
          id={sectionId('browse')}
          className={`mb-6 mt-6 w-full pb-0 ${isLoopedTransformers ? 'max-w-screen-lg' : ''} ${SECTION_CLASS}`}
        >
          <BrowserPane
            modelId={defaultModelId}
            sourceSet={defaultSourceSet?.name || ''}
            layer={defaultSource?.id || ''}
            showModel
            filterToRelease={release.name}
          />
        </div>

        <div id={sectionId('search-explanations')} className={`w-full max-w-screen-lg ${SECTION_CLASS}`}>
          <SearchExplanationsPane
            filterToRelease={release}
            initialModelId={defaultModelId}
            initialSourceSetName={defaultSourceSet?.name || ''}
            defaultTab={SearchExplanationsType.BY_RELEASE}
            showTabs
          />
        </div>

        {isLoopedTransformers && (
          <div id="data-exports" className={`mt-6 w-full max-w-screen-lg ${SECTION_CLASS}`}>
            <LoopedDataExports />
          </div>
        )}
      </div>
    </div>
  );
}
