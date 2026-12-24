// this is used to delimit the source set name in the layer string. for example: "3-res-jb__blah" = layer 3, sourceSet: res-jb, and BLAH can be anything
// this allows us to have SourceIds that are not exactly the suffix of the Source Set name

import {
  ModelWithPartialRelations,
  SourceReleaseWithPartialRelations,
  SourceSetWithPartialRelations,
  SourceWithPartialRelations,
} from '@/prisma/generated/zod';
import { Visibility } from '@prisma/client';

// if this delimiter doesn't exist, then there is no additional info
export const DELIMITER_BETWEEN_SOURCESET_AND_ADDITIONAL_INFO = '__';

export const EMBED_LAYER_STRING = 'e'; // embed for pythia-70m-deduped is "e-res-sm"
export const NEURONS_SOURCESET = 'neurons';
// The release that holds the neurons source set of each model. Its page is /neurons.
export const NEURONS_RELEASE = 'neurons';

export function isNeuronLayerSource(source: string) {
  // this just means if it's an integer
  return /^-?\d+$/.test(source);
}

// A neuron page with no Neuron row must be inside the model. A count of 0 means it is not known.
// Only the plain form passes ("7", not "07" or "-0"), so each neuron has one URL.
export function isNeuronInModelRange(
  model: { layers?: number | null; neuronsPerLayer?: number | null },
  layer: string,
  index: string,
) {
  const layerNum = Number(layer);
  const indexNum = Number(index);
  if (!/^\d+$/.test(layer) || !/^\d+$/.test(index) || String(layerNum) !== layer || String(indexNum) !== index) {
    return false;
  }
  if (model.layers && layerNum >= model.layers) {
    return false;
  }
  if (model.neuronsPerLayer && indexNum >= model.neuronsPerLayer) {
    return false;
  }
  return true;
}

// Neuron steering is on only for neuron layers with file dashboards (SourceSet.externalDashboardsUrl)
// and inference. Older neuron sets have no pod that steers neurons.
export function isSteerableNeuronLayer(
  sourceSet: { name?: string | null; externalDashboardsUrl?: string | null } | undefined,
  source: { id?: string | null; inferenceEnabled?: boolean | null } | undefined,
) {
  return Boolean(
    sourceSet?.name === NEURONS_SOURCESET &&
    sourceSet.externalDashboardsUrl &&
    source?.inferenceEnabled &&
    isNeuronLayerSource(source.id || ''),
  );
}

// ICA Lens source sets are named "icalens-<hook>", e.g. "icalens-res".
export const ICALENS_SOURCESET_PREFIX = 'icalens-';

// Neurons and ICA Lens components fire on about half of all tokens, so a density filter hides all of them.
export function sourceSetIgnoresDensity(sourceSetName: string) {
  return sourceSetName === NEURONS_SOURCESET || sourceSetName.startsWith(ICALENS_SOURCESET_PREFIX);
}

// What a selector lists: public source sets and sources, and on an unlisted model (opened by its
// link) that model's own unlisted ones too. A public model's unlisted sets stay out.
export function isListedForModel(
  visibility: string | null | undefined,
  modelVisibility: string | null | undefined,
): boolean {
  return visibility === 'PUBLIC' || (visibility === 'UNLISTED' && modelVisibility === 'UNLISTED');
}

// For release filters. The neurons release holds every neurons source set, even one with no releaseName.
export function isSourceSetInRelease(
  sourceSet: { name?: string | null; releaseName?: string | null } | undefined,
  releaseName: string,
) {
  if (releaseName === NEURONS_RELEASE) {
    return sourceSet?.name === NEURONS_SOURCESET;
  }
  return sourceSet?.releaseName === releaseName;
}

// On a model change from a neurons source set, stay on neurons if the new model has neuron layers to offer.
export function keepNeuronsOnModelChange(currentSourceSet: string, newModelNeuronLayers: string[]) {
  return currentSourceSet === NEURONS_SOURCESET && newModelNeuronLayers.length > 0;
}

// For the source dropdown, eg "Neurons Layer 6"
export function getNeuronLayerLabel(layer: string) {
  return `Neurons Layer ${layer}`;
}

// For breadcrumbs, eg "MLP Neurons - Layer 6"
export function getNeuronLayerTitle(layer: string) {
  return `MLP Neurons - Layer ${layer}`;
}

export function getLayerNumFromSource(source: string) {
  if (isNeuronLayerSource(source)) {
    return parseInt(source, 10);
  }
  const firstPart = source.split('-')[0];
  if (firstPart === EMBED_LAYER_STRING) {
    return 0;
  }
  return parseInt(source.split('-')[0], 10);
}
export function getLayerNumAsStringFromSource(source: string) {
  if (isNeuronLayerSource(source)) {
    return source;
  }
  const firstPart = source.split('-')[0];
  if (firstPart === EMBED_LAYER_STRING) {
    return 'Embed';
  }
  return source.split('-')[0];
}

export function isCanonicalSource(source: string) {
  return source.indexOf(DELIMITER_BETWEEN_SOURCESET_AND_ADDITIONAL_INFO) === -1;
}

export function getAdditionalInfoFromSource(source: string) {
  if (isCanonicalSource(source)) {
    return '';
  }
  return source.substring(
    source.indexOf(DELIMITER_BETWEEN_SOURCESET_AND_ADDITIONAL_INFO) +
      DELIMITER_BETWEEN_SOURCESET_AND_ADDITIONAL_INFO.length,
  );
}

export function getSourceSetNameFromSource(source: string) {
  if (isNeuronLayerSource(source)) {
    return NEURONS_SOURCESET;
  }
  if (source && source.indexOf('-') !== -1) {
    return source.substring(source.indexOf('-') + 1).split(DELIMITER_BETWEEN_SOURCESET_AND_ADDITIONAL_INFO)[0];
  }

  // this shouldn't happen
  return source;
}

export function getFirstLayerForSourceSet(sourceSet: SourceSetWithPartialRelations) {
  return sourceSet.sources?.sort((a, b) => getLayerNumFromSource(a.id || '') - getLayerNumFromSource(b.id || ''))[0];
}

export function getFirstSourceSetForRelease(
  release: SourceReleaseWithPartialRelations,
  visibility?: Visibility,
  onlyInferenceEnabled?: boolean,
  includeNoDashboards?: boolean,
) {
  return (
    (release.sourceSets
      ?.filter((ss) => {
        if (visibility) {
          if (visibility === Visibility.UNLISTED) {
            return ss.visibility === Visibility.UNLISTED || ss.visibility === Visibility.PUBLIC;
          }
          return ss.visibility === visibility;
        }
        return true;
      })
      .filter((ss) => {
        if (onlyInferenceEnabled) {
          // at least once of its sources needs to allow activation testing
          return ss.sources?.some((s) => s.inferenceEnabled);
        }
        return true;
      })
      .filter((ss) => {
        if (includeNoDashboards) {
          return true;
        }
        return ss.hasDashboards;
      })
      .sort((a, b) => a.name?.localeCompare(b.name || '') || 0)[0] as SourceSetWithPartialRelations) || undefined
  );
}

export function getDefaultSourceSetAndSourceForRelease(release: SourceReleaseWithPartialRelations) {
  let defaultSourceSet: SourceSetWithPartialRelations | undefined;
  let defaultSource: SourceWithPartialRelations | undefined;

  if (release.defaultSourceSetName) {
    defaultSourceSet = release.sourceSets
      ?.sort((a, b) => a.modelId?.localeCompare(b.modelId || '') || 0)
      .find((ss) => ss.name === release.defaultSourceSetName) as SourceSetWithPartialRelations;
    if (release.defaultSourceId) {
      defaultSource = defaultSourceSet?.sources?.find(
        (s) => s.id === release.defaultSourceId,
      ) as SourceWithPartialRelations;
    } else if (defaultSourceSet) {
      // No default set when the user can see none of the release's sets.
      defaultSource = getFirstLayerForSourceSet(defaultSourceSet) as SourceWithPartialRelations;
    }
  } else {
    const firstSourceSetInferenceEnabled = getFirstSourceSetForRelease(release, undefined, true);
    const firstSourceSet = firstSourceSetInferenceEnabled || getFirstSourceSetForRelease(release);
    if (firstSourceSet) {
      defaultSourceSet = firstSourceSet as SourceSetWithPartialRelations;
      defaultSource = getFirstLayerForSourceSet(
        firstSourceSet as SourceSetWithPartialRelations,
      ) as SourceWithPartialRelations;
    }
  }

  return {
    defaultSourceSet: defaultSourceSet || undefined,
    defaultSource: defaultSource || undefined,
  };
}

export function getFirstSourceForRelease(
  release: SourceReleaseWithPartialRelations,
  visibility?: Visibility,
  onlyInferenceEnabled?: boolean,
  includeNoDashboards?: boolean,
) {
  return (
    getFirstSourceSetForRelease(release, visibility, onlyInferenceEnabled, includeNoDashboards)
      ?.sources?.sort((a, b) => a?.id?.localeCompare(b?.id || '') || 0)
      ?.filter((s) => {
        if (includeNoDashboards) {
          return true;
        }
        return s.hasDashboards;
      })
      ?.find((s) => {
        if (visibility) {
          if (visibility === Visibility.UNLISTED) {
            return s.visibility === Visibility.UNLISTED || s.visibility === Visibility.PUBLIC;
          }
          return s.visibility === visibility;
        }
        return true;
      }) || undefined
  );
}

export function getFirstSourceSetForModel(
  model: ModelWithPartialRelations,
  visibility?: Visibility,
  onlyInferenceEnabled?: boolean,
  includeNoDashboards?: boolean,
  onlyInferenceSearchEnabled?: boolean,
) {
  return (
    model.sourceSets
      ?.filter((ss) => {
        if (visibility) {
          if (visibility === Visibility.UNLISTED) {
            return ss.visibility === Visibility.UNLISTED || ss.visibility === Visibility.PUBLIC;
          }
          return ss.visibility === visibility;
        }
        return true;
      })
      .filter((ss) => {
        if (onlyInferenceEnabled) {
          // at least once of its sources needs to allow activation testing
          return ss.sources?.some((s) => s.inferenceEnabled);
        }
        return true;
      })
      .filter((ss) => {
        // axbench allows inference but not inference search
        if (onlyInferenceSearchEnabled) {
          return ss.allowInferenceSearch;
        }
        return true;
      })
      .filter((ss) => {
        if (includeNoDashboards) {
          return true;
        }
        return ss.hasDashboards;
      })
      .sort((a, b) => a?.name?.localeCompare(b?.name || '') || 0)[0] || undefined
  );
}

export function getFirstSourceForModel(
  model: ModelWithPartialRelations,
  visibility?: Visibility,
  onlyInferenceEnabled?: boolean,
  includeNoDashboards?: boolean,
) {
  return (
    getFirstSourceSetForModel(model, visibility, onlyInferenceEnabled, includeNoDashboards)
      ?.sources?.sort((a, b) => a?.id?.localeCompare(b?.id || '') || 0)
      ?.filter((s) => {
        if (includeNoDashboards) {
          return true;
        }
        return s.hasDashboards;
      })
      ?.find((s) => {
        if (visibility) {
          if (visibility === Visibility.UNLISTED) {
            return s.visibility === Visibility.UNLISTED || s.visibility === Visibility.PUBLIC;
          }
          return s.visibility === visibility;
        }
        return true;
      }) || undefined
  );
}

// Where the model page's Browse starts: the first public source set and source. An unlisted model with no
// public set starts on its unlisted ones: neurons if it has them, at startSourceId when the set has it.
export function getBrowseStartForModel(model: ModelWithPartialRelations, startSourceId?: string) {
  const publicSet = getFirstSourceSetForModel(model, Visibility.PUBLIC, false, false);
  if (publicSet || model.visibility !== Visibility.UNLISTED) {
    return { sourceSet: publicSet, source: getFirstSourceForModel(model, Visibility.PUBLIC, false, false) };
  }
  const listedSets = (model.sourceSets || []).filter(
    (ss) => ss.hasDashboards && isListedForModel(ss.visibility, model.visibility),
  );
  const sourceSet = listedSets.find((ss) => ss.name === NEURONS_SOURCESET) || listedSets[0];
  const sources = (sourceSet?.sources || [])
    .filter((s) => s.hasDashboards && isListedForModel(s.visibility, model.visibility))
    .toSorted((a, b) => (a.id || '').localeCompare(b.id || '', undefined, { numeric: true }));
  return { sourceSet, source: sources.find((s) => s.id === startSourceId) || sources[0] };
}

// The source set a picker starts on: the model's defaultSourceSetName, else its neurons, else the first by name.
// Neurons ignore publicOnly, like the neurons item in the source dropdown.
export function getDefaultSourceSetForModel(model: ModelWithPartialRelations | undefined, publicOnly = false) {
  const sourceSets = (model?.sourceSets || []).filter((ss) => ss.hasDashboards);
  const listed = sourceSets.filter((ss) => !publicOnly || ss.visibility === Visibility.PUBLIC);
  return (
    listed.find((ss) => ss.name === model?.defaultSourceSetName) ||
    sourceSets.find((ss) => ss.name === NEURONS_SOURCESET) ||
    listed.toSorted((a, b) => (a.name || '').localeCompare(b.name || ''))[0]
  );
}

// The model's defaultSourceId when it is in the default source set, else that set's first source in natural order
export function getDefaultSourceForModel(model: ModelWithPartialRelations | undefined, publicOnly = false) {
  const sources = (getDefaultSourceSetForModel(model, publicOnly)?.sources || []).filter((s) => s.hasDashboards);
  return (
    sources.find((s) => s.id === model?.defaultSourceId) ||
    sources.toSorted((a, b) => (a.id || '').localeCompare(b.id || '', undefined, { numeric: true }))[0]
  );
}

// True when the source has a SAELens config, a Hugging Face folder, or SAELens load ids to show.
export function saeHasConfig(sae: SourceWithPartialRelations) {
  return Boolean(sae.saelensConfig || (sae.hfRepoId && sae.hfFolderId) || (sae.saelensSaeId && sae.saelensRelease));
}
