import {
  fetchNeuronDashboardMeta,
  LoopPosition,
  loopPositionOf,
  MoeExperts,
  moeExpertsFromMeta,
  NeuronDashboardMeta,
} from '@/lib/utils/moe-neurons';
import { useEffect, useState } from 'react';

// meta.json of a dashboard export, or null while loading, without an export, or when it fails.
function useNeuronDashboardMeta(baseUrl: string | null | undefined): NeuronDashboardMeta | null {
  const [result, setResult] = useState<{ baseUrl: string; meta: NeuronDashboardMeta } | null>(null);
  useEffect(() => {
    if (!baseUrl) {
      return undefined;
    }
    let cancelled = false;
    fetchNeuronDashboardMeta(baseUrl)
      .then((meta) => {
        if (!cancelled) {
          setResult({ baseUrl, meta });
        }
      })
      .catch((error: unknown) => console.error(`error loading dashboard meta for ${baseUrl}:`, error));
    return () => {
      cancelled = true;
    };
  }, [baseUrl]);
  return result && result.baseUrl === baseUrl ? result.meta : null;
}

type MoeNeuronInfo = {
  experts: MoeExperts | null;
  loop: LoopPosition | null;
};

// Experts and loop position of a neuron layer page. All null for models whose export has neither.
export function useMoeNeuronInfo(baseUrl: string | null | undefined, layer: string | undefined): MoeNeuronInfo {
  const meta = useNeuronDashboardMeta(baseUrl);
  const layerNum = layer !== undefined && /^\d+$/.test(layer) ? Number(layer) : null;
  const experts = moeExpertsFromMeta(meta);
  return {
    experts,
    loop: layerNum !== null ? loopPositionOf(meta, layerNum) : null,
  };
}
