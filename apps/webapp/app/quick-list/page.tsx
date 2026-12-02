// TODO: better error handling

import UmapProvider from '@/components/provider/umap-provider';
import { getNeuronsForQuickList } from '@/lib/db/neuron';
import { parseJsonArrayParam } from '@/lib/utils/json-query-param';
import { NeuronIdentifier } from '@/lib/utils/neuron-identifier';
import { notFound } from 'next/navigation';
import { makeAuthedUserFromSessionOrReturnNull } from '../../lib/db/user';
import QuickList from './quick-list';

// One entry of the `features` query value. `index` may be a stringified array of arrays.
type FeatureParam = {
  modelId: string;
  layer: string;
  index: string;
};

export default async function Page(props: {
  searchParams?: Promise<{
    name?: string;
    features?: string; // array of objects { model, layer, index }
  }>;
}) {
  const searchParams = await props.searchParams;
  if (!searchParams || !searchParams.name || !searchParams.features) {
    notFound();
  }

  const { name } = searchParams;
  const featuresParam = searchParams.features;
  const featuresArray: NeuronIdentifier[] = [];
  const parsedFeatures = parseJsonArrayParam<FeatureParam>(featuresParam).filter(
    (feature) => feature !== null && typeof feature === 'object',
  );

  // Handle edge case where index is a stringified array of arrays
  for (const feature of parsedFeatures) {
    if (typeof feature.index === 'string' && feature.index.startsWith('[[')) {
      // Parse the nested array structure
      const nestedIndices = parseJsonArrayParam<number[]>(feature.index);
      // Create a NeuronIdentifier for each number in each inner array
      for (const indexArray of nestedIndices) {
        for (const index of indexArray) {
          featuresArray.push(new NeuronIdentifier(feature.modelId, feature.layer, String(index)));
        }
      }
    } else {
      featuresArray.push(new NeuronIdentifier(feature.modelId, feature.layer, feature.index));
    }
  }

  if (featuresArray.length === 0) {
    notFound();
  }

  if (featuresArray.length > 150) {
    notFound();
  }

  const features = await getNeuronsForQuickList(featuresArray, await makeAuthedUserFromSessionOrReturnNull());

  const featuresOriginalOrder = featuresArray.map((feature) => {
    const foundFeature = features.find(
      (f) => f.modelId === feature.modelId && f.layer === feature.layer && f.index === feature.index,
    );
    if (foundFeature) {
      return foundFeature;
    }
    // A stale link can name a feature that no longer exists.
    notFound();
  });

  return (
    <UmapProvider>
      <QuickList name={name} features={featuresOriginalOrder} />
    </UmapProvider>
  );
}
