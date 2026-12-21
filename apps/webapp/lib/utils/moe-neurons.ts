// Mixture-of-experts neurons and looped layers, read from a neuron dashboard export's meta.json.
// An export of MoE expert neurons numbers neuron e * d_ff + u for hidden unit u of expert e. A looped
// model runs a block of physical layers more than once, and each run of a physical layer is one
// layer (visit) of the export: meta.json maps each visit to [physical layer, pass].
// Models whose meta.json has neither field get nulls, so their pages are unchanged.

import { NeuronDashboardError } from '@/lib/utils/neuron-dashboards';

export type NeuronDashboardLoop = {
  core_start: number;
  core_end: number;
  num_passes: number;
  // visit (layer) -> [physical layer, pass], pass counted from 0
  visits: Record<string, [number, number]>;
};

export type NeuronDashboardMeta = {
  model?: string;
  layers?: number;
  neurons_per_layer?: number;
  neuron_source?: {
    source?: string;
    n_experts?: number;
    d_ff?: number;
    router_weighted?: boolean;
    loop?: NeuronDashboardLoop;
  };
};

export type MoeExperts = { numExperts: number; expertWidth: number };

type ExpertUnit = { expert: number; unit: number };

export type LoopPosition = {
  physicalLayer: number;
  // counted from 0; shown as pass + 1
  pass: number;
  numPasses: number;
  // the same physical layer in the previous and next pass, null at the ends or outside the loop
  prevLayer: number | null;
  nextLayer: number | null;
  inLoop: boolean;
};

export function moeExpertsFromMeta(meta: NeuronDashboardMeta | null | undefined): MoeExperts | null {
  const source = meta?.neuron_source;
  if (source?.source !== 'moe_experts') {
    return null;
  }
  const numExperts = source.n_experts;
  const expertWidth = source.d_ff;
  if (!Number.isInteger(numExperts) || !Number.isInteger(expertWidth) || !numExperts || !expertWidth) {
    return null;
  }
  return { numExperts, expertWidth };
}

export function expertUnitOf(index: number, experts: MoeExperts): ExpertUnit | null {
  if (!Number.isInteger(index) || index < 0 || index >= experts.numExperts * experts.expertWidth) {
    return null;
  }
  return { expert: Math.floor(index / experts.expertWidth), unit: index % experts.expertWidth };
}

export function loopPositionOf(meta: NeuronDashboardMeta | null | undefined, layer: number): LoopPosition | null {
  const loop = meta?.neuron_source?.loop;
  const here = loop?.visits?.[String(layer)];
  if (!loop || !here) {
    return null;
  }
  const [physicalLayer, pass] = here;
  const inLoop = physicalLayer >= loop.core_start && physicalLayer < loop.core_end;
  const layerAt = (p: number) => {
    const found = Object.entries(loop.visits).find(([, [phys, ps]]) => phys === physicalLayer && ps === p);
    return found ? Number(found[0]) : null;
  };
  return {
    physicalLayer,
    pass,
    numPasses: inLoop ? loop.num_passes : 1,
    prevLayer: inLoop ? layerAt(pass - 1) : null,
    nextLayer: inLoop ? layerAt(pass + 1) : null,
    inLoop,
  };
}

export function loopPositionLabel(position: LoopPosition) {
  return position.inLoop
    ? `Physical layer ${position.physicalLayer}, pass ${position.pass + 1} of ${position.numPasses}`
    : `Physical layer ${position.physicalLayer}, outside the loop`;
}

function trimSlash(url: string) {
  return url.replace(/\/+$/, '');
}

const metaCache = new Map<string, Promise<NeuronDashboardMeta>>();

export function fetchNeuronDashboardMeta(baseUrl: string): Promise<NeuronDashboardMeta> {
  const url = `${trimSlash(baseUrl)}/meta.json`;
  let meta = metaCache.get(url);
  if (!meta) {
    meta = fetch(url).then(async (response) => {
      if (!response.ok) {
        throw new NeuronDashboardError(`${url}: HTTP ${response.status}`);
      }
      return (await response.json()) as NeuronDashboardMeta;
    });
    meta.catch(() => metaCache.delete(url));
    metaCache.set(url, meta);
  }
  return meta;
}
