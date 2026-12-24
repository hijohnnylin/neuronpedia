'use client';

import FeatureSelector from '@/components/feature-selector/feature-selector';
import ModelSelector from '@/components/feature-selector/model-selector';
import InferenceSearcher from '@/components/inference-searcher/inference-searcher';
import JumpToSAE from '@/components/jump-to-sae';
import PageContentsList from '@/components/page-contents-list';
import BrowserPane from '@/components/panes/browser-pane/browser-pane';
import SearchExplanationsPane from '@/components/panes/search-explanations-pane';
import InferenceActivationAllProvider from '@/components/provider/inference-activation-all-provider';
import { Button } from '@/components/shadcn/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/shadcn/card';
import { SearchExplanationsType } from '@/lib/utils/general';
import {
  getJumpToFeatureIndex,
  INKLING_MODEL_ID,
  LOOPED_TRANSFORMERS_JUMP_TO,
  LOOPED_TRANSFORMERS_START_LAYER,
} from '@/lib/utils/looped-transformers';
import { NEURONS_RELEASE, NEURONS_SOURCESET } from '@/lib/utils/source';
import { SourceReleaseWithPartialRelations } from '@/prisma/generated/zod';
import { useRouter } from '@bprogress/next';
import { Shuffle } from 'lucide-react';
import { useState } from 'react';
import { LinkListPanel, PageSection } from './[layer]/source-page-parts';

export type NeuronModelRow = {
  modelId: string;
  displayName: string;
  layers: string[];
  neuronsPerLayer: number;
  searchable: boolean;
};

const LABEL_CLASS = 'mb-0.5 font-sans text-[10px] font-medium uppercase text-slate-500';
// The page starts on the first of these that it lists.
const START_MODEL_IDS = [INKLING_MODEL_ID, 'qwen3-8b'];

export default function NeuronsHome({
  release,
  models,
}: {
  release: SourceReleaseWithPartialRelations;
  models: NeuronModelRow[];
}) {
  const router = useRouter();
  const defaultModel =
    START_MODEL_IDS.map((id) => models.find((m) => m.modelId === id)).find(Boolean) ||
    models.find((m) => m.searchable) ||
    models[0];
  const startLayer = (layer: string) =>
    defaultModel?.modelId === INKLING_MODEL_ID && defaultModel.layers.includes(layer) ? layer : defaultModel?.layers[0];
  const jumpToLayer = startLayer(LOOPED_TRANSFORMERS_JUMP_TO.layer) || '';
  const searchModel = defaultModel?.searchable ? defaultModel : models.find((m) => m.searchable);
  const [jumpModelId, setJumpModelId] = useState(defaultModel?.modelId || '');
  // Search by release runs on the server, so it needs the neurons source sets to be in this release.
  const linkedRelease = (release.sourceSets?.length || 0) > 0 ? release : undefined;

  function goToRandomNeuron() {
    const model = models[Math.floor(Math.random() * models.length)];
    if (!model || model.layers.length === 0) {
      return;
    }
    const layer = model.layers[Math.floor(Math.random() * model.layers.length)];
    const index = Math.floor(Math.random() * model.neuronsPerLayer);
    router.push(`/${model.modelId}/${layer}/${index}`);
  }

  // What the contents list and #links go to, in page order.
  const sections = [
    { id: 'models', label: 'Models' },
    ...(searchModel ? [{ id: 'search-inference', label: 'Search via Inference' }] : []),
    ...(defaultModel
      ? [
          { id: 'browse', label: 'Browse' },
          { id: 'search-explanations', label: 'Search Explanations' },
        ]
      : []),
  ];

  return (
    // The width leaves a gutter once the window is narrower than the max width.
    <div className="relative flex w-full max-w-screen-lg flex-col items-center gap-y-6 pb-5 pt-6 text-slate-700 sm:w-[calc(100%-1.5rem)]">
      <PageContentsList sections={sections} />

      <PageSection id="models">
        <LinkListPanel
          title="Models"
          titleAction={
            <Button
              onClick={goToRandomNeuron}
              size="sm"
              className="flex flex-row gap-x-1.5"
              disabled={models.length === 0}
            >
              <Shuffle className="h-3.5 w-3.5" />
              Random Neuron
            </Button>
          }
          links={models.map((m) => ({
            href: `/${m.modelId}/${NEURONS_SOURCESET}`,
            title: m.displayName,
            subtitle: `${m.layers.length} ${m.layers.length === 1 ? 'layer' : 'layers'} · ${m.neuronsPerLayer.toLocaleString('en-US')} neurons per layer`,
          }))}
          side={
            defaultModel && (
              <div className="flex flex-col items-start gap-y-3">
                <div className="flex flex-col items-start">
                  <div className={LABEL_CLASS}>Jump to Model</div>
                  <div className="flex flex-row gap-x-2">
                    <ModelSelector
                      modelId={jumpModelId}
                      modelIdChangedCallback={setJumpModelId}
                      overrideModels={models.map((m) => m.modelId)}
                    />
                    <button
                      type="button"
                      onClick={() => router.push(`/${jumpModelId}`)}
                      className="flex h-10 max-h-[40px] min-h-[40px] select-none items-center justify-center rounded bg-slate-200 px-3 text-[11px] font-medium uppercase text-slate-500 hover:bg-sky-700 hover:text-white"
                    >
                      Go
                    </button>
                  </div>
                </div>
                <JumpToSAE
                  modelId={defaultModel.modelId}
                  layer={jumpToLayer}
                  filterToRelease={NEURONS_RELEASE}
                  filterToFeaturedReleases={false}
                />
                <div className="flex flex-col items-start">
                  <div className={LABEL_CLASS}>Jump to Feature</div>
                  <FeatureSelector
                    showModel
                    filterToRelease={NEURONS_RELEASE}
                    defaultModelId={defaultModel.modelId}
                    defaultSourceSet={NEURONS_SOURCESET}
                    defaultSource={jumpToLayer}
                    defaultIndex={getJumpToFeatureIndex(defaultModel.modelId, jumpToLayer)}
                    filterToPublic
                    filterToFeaturedReleases={false}
                    openInNewTab={false}
                  />
                </div>
              </div>
            )
          }
        />
      </PageSection>

      {searchModel && (
        <PageSection id="search-inference">
          <Card className="w-full bg-white">
            <CardHeader className="w-full pb-3 pt-5">
              <div className="flex w-full flex-row items-center justify-between">
                <CardTitle>Search via Inference</CardTitle>
                <a href="https://docs.neuronpedia.org/search" target="_blank" rel="noreferrer">
                  <Button
                    variant="outline"
                    size="sm"
                    className="flex flex-row gap-x-2 rounded-full text-sm font-semibold text-slate-400 shadow-sm"
                  >
                    ?
                  </Button>
                </a>
              </div>
            </CardHeader>
            <CardContent>
              <InferenceActivationAllProvider>
                <InferenceSearcher
                  initialModelId={searchModel.modelId}
                  initialSourceSet={NEURONS_SOURCESET}
                  filterToRelease={NEURONS_RELEASE}
                />
              </InferenceActivationAllProvider>
            </CardContent>
          </Card>
        </PageSection>
      )}

      {defaultModel && (
        <PageSection id="browse">
          <BrowserPane
            modelId={defaultModel.modelId}
            sourceSet={NEURONS_SOURCESET}
            layer={startLayer(LOOPED_TRANSFORMERS_START_LAYER) || ''}
            showModel
            filterToRelease={NEURONS_RELEASE}
          />
        </PageSection>
      )}

      {defaultModel && (
        <PageSection id="search-explanations">
          <SearchExplanationsPane
            filterToRelease={release}
            initialModelId={defaultModel.modelId}
            initialSourceSetName={NEURONS_SOURCESET}
            defaultTab={linkedRelease ? SearchExplanationsType.BY_RELEASE : SearchExplanationsType.BY_MODEL}
            showTabs
          />
        </PageSection>
      )}
    </div>
  );
}
