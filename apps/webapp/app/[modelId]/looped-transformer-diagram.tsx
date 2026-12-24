'use client';

import { INKLING_LAYERS, INKLING_MODEL_ID, inklingLoopPosition } from '@/lib/utils/looped-transformers';
import * as Tooltip from '@radix-ui/react-tooltip';
import { ArrowDown, ArrowRight, Repeat } from 'lucide-react';
import Link from 'next/link';
import { Fragment } from 'react';
import { useHoveredLayer, useHoverLayerHandlers } from './looped-hovered-layer';
import { LAYER_SCORE_SHADES } from './looped-score-scale';

// The config's n_layers_per_attn_res_block. The running sum of layer outputs starts over in each block, and later layers
// read the finished sums of earlier blocks.
const LAYERS_PER_BLOCK = 6;

const FIRST_LOOPED_LAYER = INKLING_LAYERS.passes[0][0];
const FIRST_CODA_LAYER = INKLING_LAYERS.after[0];
const LAST_LAYER = INKLING_LAYERS.after[INKLING_LAYERS.after.length - 1];
const LAST_PRELUDE_LAYER = FIRST_LOOPED_LAYER - 1;
const ALL_LAYERS = [...INKLING_LAYERS.before, ...INKLING_LAYERS.passes.flat(), ...INKLING_LAYERS.after];

// The layers that read this layer's output directly. Inside a block, that's only the next layer, which adds to the running
// sum. The sum at the end of a block is saved, and read by every layer of the blocks that can see it.
function layersReading(layer: number): number[] {
  if (layer === LAST_LAYER) {
    return [];
  }
  if ((layer + 1) % LAYERS_PER_BLOCK !== 0) {
    return [layer + 1];
  }
  if (layer === LAST_PRELUDE_LAYER) {
    return [...INKLING_LAYERS.passes.flat(), ...INKLING_LAYERS.after];
  }
  const pass = INKLING_LAYERS.passes.findIndex((layers) => layers.includes(layer));
  const laterInPass = INKLING_LAYERS.passes[pass].filter((other) => other > layer);
  return [...laterInPass, ...(INKLING_LAYERS.passes[pass + 1] ?? INKLING_LAYERS.after)];
}

// The layers whose output this layer reads directly.
function layersReadBy(layer: number): number[] {
  return ALL_LAYERS.filter((other) => layersReading(other).includes(layer));
}

// Where the tooltip covers the fewest arrows, and not the next layer. Some distance leaves the arrowheads visible.
function tooltipPlacement(layer: number): { side: 'left' | 'right' | 'top' | 'bottom'; sideOffset: number } {
  if (layer < FIRST_LOOPED_LAYER) {
    return { side: 'left', sideOffset: 5 };
  }
  if (layer >= FIRST_CODA_LAYER) {
    return { side: 'right', sideOffset: 5 };
  }
  if (layer < FIRST_LOOPED_LAYER + LAYERS_PER_BLOCK - 1) {
    // Nothing arrives from above.
    return { side: 'top', sideOffset: 5 };
  }
  const position = (layer - FIRST_LOOPED_LAYER) % (2 * LAYERS_PER_BLOCK);
  if (position === LAYERS_PER_BLOCK - 1) {
    // Its own arrows leave from below and to the right.
    return { side: 'top', sideOffset: 22 };
  }
  if (position === 2 * LAYERS_PER_BLOCK - 1 && layer !== FIRST_CODA_LAYER - 1) {
    return { side: 'right', sideOffset: 5 };
  }
  // Only layer 5's arrow arrives from below.
  return { side: 'bottom', sideOffset: 24 };
}

// While nothing is hovered, each layer is shaded by the average score of its neuron explanations.
//
// Hovering a layer puts a border on the layers that its arrows point to, and on those that point to it. Hovering a looped layer also highlights the layers
// with the same weights on the other passes, a bit lighter.
function LayerCell({ layer }: { layer: number }) {
  const { hovered } = useHoveredLayer();
  const hoverHandlers = useHoverLayerHandlers(layer, true);
  const shade = LAYER_SCORE_SHADES[layer];
  const sameWeights =
    hovered !== null && inklingLoopPosition(hovered.layer)?.physicalLayer === inklingLoopPosition(layer)?.physicalLayer;
  let ring = '';
  if (hovered?.showArrows && layersReading(hovered.layer).includes(layer)) {
    ring = 'ring-1 ring-inset ring-sky-700';
  } else if (hovered?.showArrows && layersReading(layer).includes(hovered.layer)) {
    ring = 'ring-1 ring-inset ring-amber-500';
  }
  let colors = 'bg-white text-slate-600';
  if (hovered === null) {
    // The delay keeps the shades from flashing while the mouse moves from one layer to the next.
    colors = 'text-slate-600 transition-colors delay-150';
  } else if (hovered.layer === layer || hovered.otherLayer === layer) {
    colors = 'bg-sky-700 text-white';
  } else if (sameWeights) {
    colors = 'bg-sky-500 text-white';
  }
  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>
        <Link
          href={`/${INKLING_MODEL_ID}/${layer}`}
          prefetch={false}
          aria-label={`Layer ${layer}`}
          {...hoverHandlers}
          style={hovered === null ? { backgroundColor: shade.background } : undefined}
          className={`flex h-9 w-9 items-center justify-center rounded text-xs font-semibold lg:h-10 lg:w-10 ${colors} ${ring}`}
        >
          {layer}
        </Link>
      </Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content
          {...tooltipPlacement(layer)}
          className="pointer-events-none z-50 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-center text-[11px] leading-snug text-slate-600 shadow"
        >
          <div className="font-medium">Layer {layer}</div>
          <div>{shade.note}</div>
          <div className="text-slate-400">Open Neurons</div>
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}

function LayerBlock({
  layers,
  direction = 'flex-row',
  className = '',
}: {
  layers: number[];
  direction?: string;
  className?: string;
}) {
  // Gray doesn't compete with the shades.
  return (
    <div className={`flex w-fit shrink-0 gap-0.5 rounded-xl bg-slate-200/70 p-1.5 lg:p-2 ${direction} ${className}`}>
      {layers.map((layer) => (
        <LayerCell key={layer} layer={layer} />
      ))}
    </div>
  );
}

function SingleRunLayers({ label, layers, direction }: { label: string; layers: number[]; direction: string }) {
  return (
    <div className="flex shrink-0 flex-col items-center lg:w-14">
      <div className="mb-1.5 h-5 whitespace-nowrap text-[11px] font-medium leading-5 text-slate-500">{label}</div>
      <LayerBlock layers={layers} direction={direction} />
    </div>
  );
}

// The curved arrows are only in the side-by-side layout. Everything there has a fixed size and the columns are centered on
// each other, so the arrows have fixed positions, worked out from these sizes. The classes in LayerCell, LayerBlock and
// LoopedTransformerDiagram set the same sizes, so change both together.
const CELL = 40;
const CELL_STEP = CELL + 2;
const BLOCK_PADDING = 8;
const BLOCK_WIDTH = LAYERS_PER_BLOCK * CELL_STEP - 2 + 2 * BLOCK_PADDING;
const BLOCK_HEIGHT = CELL + 2 * BLOCK_PADDING;
const BLOCK_GAP = 40;
// How much lower a pass's second block is than its first.
const SECOND_BLOCK_DROP = 38;
const PASS_HEIGHT = SECOND_BLOCK_DROP + BLOCK_HEIGHT;
const PASS_GAP = 64;
const PASS_TOPS = [0, 1, 2].map((pass) => 38 + pass * (PASS_HEIGHT + PASS_GAP));
const LOOP_BOX_BOTTOM_PADDING = 24;
const LOOP_BOX_HEIGHT = PASS_TOPS[2] + PASS_HEIGHT + LOOP_BOX_BOTTOM_PADDING;
// The prelude and the coda: a column of cells in a block, with a label above. The prelude goes down, and the coda goes up.
const SIDE_BLOCK_WIDTH = CELL + 2 * BLOCK_PADDING;
const SIDE_BLOCK_HEIGHT = LAYERS_PER_BLOCK * CELL_STEP - 2 + 2 * BLOCK_PADDING;
const SIDE_LABEL_HEIGHT = 26;
const SIDE_BLOCK_TOP = (LOOP_BOX_HEIGHT - SIDE_BLOCK_HEIGHT + SIDE_LABEL_HEIGHT) / 2;

const LOOP_BOX_LEFT = SIDE_BLOCK_WIDTH + 80;
const FIRST_BLOCK_LEFT = LOOP_BOX_LEFT + 58;
const SECOND_BLOCK_LEFT = FIRST_BLOCK_LEFT + BLOCK_WIDTH + BLOCK_GAP;
const CODA_LEFT = SECOND_BLOCK_LEFT + BLOCK_WIDTH + 12 + 68;
const CODA_CENTER_X = CODA_LEFT + SIDE_BLOCK_WIDTH / 2;
const CODA_BOTTOM = SIDE_BLOCK_TOP + SIDE_BLOCK_HEIGHT;
const DIAGRAM_WIDTH = CODA_LEFT + SIDE_BLOCK_WIDTH;
const DIAGRAM_HEIGHT = LOOP_BOX_HEIGHT + 20;

const ARROW_HEAD_LENGTH = 7;
// Between an arrow's tip and the block it points to.
const TIP_GAP = 3;

type Point = [number, number];
type Curve = [Point, Point, Point, Point];

function cellCenter(layer: number): Point {
  const middle = BLOCK_PADDING + CELL / 2;
  if (layer < FIRST_LOOPED_LAYER || layer >= FIRST_CODA_LAYER) {
    const isPrelude = layer < FIRST_LOOPED_LAYER;
    const position = layer % LAYERS_PER_BLOCK;
    const row = isPrelude ? position : LAYERS_PER_BLOCK - 1 - position;
    return [(isPrelude ? 0 : CODA_LEFT) + middle, SIDE_BLOCK_TOP + middle + row * CELL_STEP];
  }
  const block = Math.floor((layer - FIRST_LOOPED_LAYER) / LAYERS_PER_BLOCK);
  const isSecond = block % 2 === 1;
  return [
    (isSecond ? SECOND_BLOCK_LEFT : FIRST_BLOCK_LEFT) + middle + (layer % LAYERS_PER_BLOCK) * CELL_STEP,
    PASS_TOPS[Math.floor(block / 2)] + (isSecond ? SECOND_BLOCK_DROP : 0) + middle,
  ];
}

function cellEdge(layer: number, side: 'top' | 'bottom' | 'right'): Point {
  const [x, y] = cellCenter(layer);
  if (side === 'right') {
    return [x + CELL / 2, y];
  }
  return [x, y + (side === 'top' ? -CELL / 2 : CELL / 2)];
}

function mix(a: Point, b: Point, t: number): Point {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

// The part of a cubic Bezier curve before t.
function curveUntil([a, b, c, d]: Curve, t: number): Curve {
  const ab = mix(a, b, t);
  const bc = mix(b, c, t);
  const abc = mix(ab, bc, t);
  return [a, ab, abc, mix(abc, mix(bc, mix(c, d, t), t), t)];
}

function curvePath([a, b, c, d]: Curve) {
  return `M ${a} C ${b} ${c} ${d}`;
}

// Leaves and arrives level. A higher bend stays level for longer at both ends, and turns more sharply in the middle.
function levelCurve(from: Point, to: Point, bend = 0.65): Curve {
  const reach = (to[0] - from[0]) * bend;
  return [from, [from[0] + reach, from[1]], [to[0] - reach, to[1]], to];
}

// A line that ends in a filled triangle, which points the way the line arrives.
function Arrow({ curve }: { curve: Curve }) {
  const tip = curve[3];
  // Find where the line comes within a head's length of the tip.
  let before = 0;
  let after = 1;
  for (let i = 0; i < 20; i += 1) {
    const t = (before + after) / 2;
    const [x, y] = curveUntil(curve, t)[3];
    if (Math.hypot(tip[0] - x, tip[1] - y) > ARROW_HEAD_LENGTH) before = t;
    else after = t;
  }
  const line = curveUntil(curve, before);
  const base = line[3];
  const halfWidth: Point = [(tip[1] - base[1]) * 0.42, (base[0] - tip[0]) * 0.42];
  const corners: Point[] = [
    tip,
    [base[0] + halfWidth[0], base[1] + halfWidth[1]],
    [base[0] - halfWidth[0], base[1] - halfWidth[1]],
  ];
  return (
    <>
      <path d={curvePath(line)} />
      <polygon points={corners.join(' ')} fill="currentColor" stroke="none" />
    </>
  );
}

function StraightArrow({ from, to }: { from: Point; to: Point }) {
  return <Arrow curve={[from, mix(from, to, 1 / 3), mix(from, to, 2 / 3), to]} />;
}

// From layer 5 to both blocks of a pass. The arrows level off before the pass label, then run under it.
function PreludeToPassArrows({ passTop }: { passTop: number }) {
  const from = cellEdge(LAST_PRELUDE_LAYER, 'right');
  const curveEndX = LOOP_BOX_LEFT - 6;
  return [
    { y: passTop + BLOCK_HEIGHT / 2, blockLeft: FIRST_BLOCK_LEFT },
    // Runs below the first block, and arrives below the first block's own arrow to the second.
    { y: passTop + SECOND_BLOCK_DROP + BLOCK_HEIGHT / 2 + 8, blockLeft: SECOND_BLOCK_LEFT },
  ].map(({ y, blockLeft }) => (
    <Fragment key={y}>
      <path d={curvePath(levelCurve(from, [curveEndX, y]))} />
      <StraightArrow from={[curveEndX, y]} to={[blockLeft - TIP_GAP, y]} />
    </Fragment>
  ));
}

// From the last layer of each of a pass's blocks to both blocks of the next pass: each layer there reads a learned blend of
// the two. A block's two arrows land next to each other at its center.
function PassToPassArrows({ pass }: { pass: number }) {
  const layers = INKLING_LAYERS.passes[pass];
  const nextTop = PASS_TOPS[pass + 1];
  const targets = [
    { x: FIRST_BLOCK_LEFT + BLOCK_WIDTH / 2, y: nextTop - TIP_GAP },
    { x: SECOND_BLOCK_LEFT + BLOCK_WIDTH / 2, y: nextTop + SECOND_BLOCK_DROP - TIP_GAP },
  ];
  return [
    { layer: layers[LAYERS_PER_BLOCK - 1], landingOffset: -8 },
    { layer: layers[2 * LAYERS_PER_BLOCK - 1], landingOffset: 8 },
  ].flatMap(({ layer, landingOffset }) =>
    targets.map((target) => {
      const from = cellEdge(layer, 'bottom');
      const to: Point = [target.x + landingOffset, target.y];
      const reach = (to[1] - from[1]) * 0.55;
      // Arrive at a slight angle, from the side the line comes from.
      const lean = Math.max(-16, Math.min(16, (from[0] - to[0]) * 0.1));
      return (
        <Arrow
          key={`${layer}-${target.x}`}
          curve={[from, [from[0], from[1] + reach], [to[0] + lean, to[1] - reach], to]}
        />
      );
    }),
  );
}

// The coda reads the outputs of layers 5, 35 and 41. Their lines come up to the coda from below, 41's on the inside and 5's
// on the outside, so that they don't cross.
const LAST_PASS = INKLING_LAYERS.passes[INKLING_LAYERS.passes.length - 1];
const CODA_SOURCES = [
  { layer: LAST_PASS[2 * LAYERS_PER_BLOCK - 1], landingOffset: -14 },
  { layer: LAST_PASS[LAYERS_PER_BLOCK - 1], landingOffset: 0, runY: LOOP_BOX_HEIGHT - LOOP_BOX_BOTTOM_PADDING / 2 },
  { layer: LAST_PRELUDE_LAYER, landingOffset: 14, runY: LOOP_BOX_HEIGHT + 14 },
];

// The part of the line toward the coda that runs under the loop, if it has one, and where the line goes up from.
function codaLineStart({ layer, runY }: (typeof CODA_SOURCES)[number]): { run: string; start: Point } {
  if (runY === undefined) {
    return { run: '', start: cellEdge(layer, 'right') };
  }
  const from = cellEdge(layer, 'bottom');
  const drop = runY - from[1];
  const runStart: Point = [from[0] + 90, runY];
  const start: Point = [CODA_LEFT - 60, runY];
  return {
    run: `${curvePath([from, [from[0], from[1] + drop * 0.75], [from[0] + 25, runY], runStart])} L ${start}`,
    start,
  };
}

function CodaArrows() {
  return CODA_SOURCES.map((source) => {
    const { run, start } = codaLineStart(source);
    const to: Point = [CODA_CENTER_X + source.landingOffset, CODA_BOTTOM + TIP_GAP];
    return (
      <Fragment key={source.layer}>
        {run && <path d={run} />}
        <Arrow curve={[start, [to[0] - 15, start[1]], [to[0], start[1] - 10], to]} />
      </Fragment>
    );
  });
}

// From a layer to the side of a coda layer. The lines to higher layers go up first, so that they don't cross.
function LayerToCodaArrow({ source, target }: { source: (typeof CODA_SOURCES)[number]; target: number }) {
  const { run, start } = codaLineStart(source);
  const [x, y] = cellCenter(target);
  const laneX = CODA_LEFT - 10 - 6 * (target - FIRST_CODA_LAYER);
  return (
    <>
      {run && <path d={run} />}
      <Arrow curve={[start, [laneX, start[1]], [laneX, y], [x - CELL / 2 - 1, y]]} />
    </>
  );
}

// From layer 5 to a looped layer. Each line has a lane of its own below the pass, in an order in which the lines never cross:
// a line to a farther layer stays farther from the layers it passes.
function PreludeToLayerArrow({ target }: { target: number }) {
  const from = cellEdge(LAST_PRELUDE_LAYER, 'right');
  const pass = INKLING_LAYERS.passes.findIndex((layers) => layers.includes(target));
  const position = INKLING_LAYERS.passes[pass].indexOf(target);
  const [x, edgeY] = cellEdge(target, 'bottom');
  const laneStartX = FIRST_BLOCK_LEFT - 6;
  const firstBlockBottom = PASS_TOPS[pass] + BLOCK_HEIGHT;
  const secondBlockBottom = PASS_TOPS[pass] + PASS_HEIGHT;
  const positionInSecondBlock = position - LAYERS_PER_BLOCK;

  let laneY: number;
  // How far down the line goes before it turns up to the layer.
  let turnY: number;
  // The curve from layer 5 to the lane. The lines that have the farthest to go up turn one after the other.
  let gutter: [Point, Point];
  if (pass === 0) {
    laneY = firstBlockBottom + 8 + position * 7;
    turnY = laneY;
    gutter = [
      [from[0] + 4 + position * 4, laneY + (from[1] - laneY) * 0.35],
      [from[0] + 30 + position * 5, laneY],
    ];
  } else if (pass === 1) {
    laneY = firstBlockBottom + 6 + position * 7;
    turnY = positionInSecondBlock < 0 ? laneY : Math.max(laneY, secondBlockBottom + 8 + positionInSecondBlock * 5);
    gutter = [
      [from[0] + 52 + position * 3, laneY + (from[1] - laneY) * 0.6],
      [from[0] + 85 + position * 2, laneY],
    ];
  } else {
    // There's less space below the last pass.
    laneY = firstBlockBottom + 5 + position * 3.8;
    turnY = positionInSecondBlock < 0 ? laneY : secondBlockBottom + 6 + positionInSecondBlock * 2.6;
    gutter = [
      [from[0] + 70, from[1] + (laneY - from[1]) * 0.3],
      [laneStartX - 60, laneY],
    ];
  }
  const laneStart: Point = [laneStartX, laneY];
  return (
    <>
      <path d={curvePath([from, ...gutter, laneStart])} />
      <Arrow curve={[laneStart, [x - (x - laneStartX) * 0.45, laneY], [x, turnY], [x, edgeY + 1]]} />
    </>
  );
}

// From layer 5 to the hovered layer, when it's the only line from layer 5. It takes the way with the fewest other arrows.
function PreludeToHoveredArrow({ target }: { target: number }) {
  const from = cellEdge(LAST_PRELUDE_LAYER, 'right');
  const pass = INKLING_LAYERS.passes.findIndex((layers) => layers.includes(target));
  const position = INKLING_LAYERS.passes[pass].indexOf(target);
  const [x, y] = cellCenter(target);
  // Level off before the pass label.
  const curveEndX = LOOP_BOX_LEFT - 6;
  if (position === LAYERS_PER_BLOCK) {
    // The first layer of the second block: straight into its left side, below the first block.
    return (
      <>
        <path d={curvePath(levelCurve(from, [curveEndX, y]))} />
        <StraightArrow from={[curveEndX, y]} to={[x - CELL / 2 - 1, y]} />
      </>
    );
  }
  const isBlockEnd = position % LAYERS_PER_BLOCK === LAYERS_PER_BLOCK - 1;
  if (isBlockEnd && target !== FIRST_CODA_LAYER - 1) {
    // Its own arrows leave from below, so go over the top of the first block.
    const laneY = PASS_TOPS[pass] - (pass === 0 ? 6 : 10);
    const laneStart: Point = [curveEndX, laneY];
    const laneEnd: Point = [position < LAYERS_PER_BLOCK ? x - 30 : SECOND_BLOCK_LEFT, laneY];
    const tip: Point = [x, y - CELL / 2 - 1];
    return (
      <>
        <path d={`${curvePath(levelCurve(from, laneStart))} L ${laneEnd}`} />
        <Arrow curve={[laneEnd, [x - (x - laneEnd[0]) * 0.3, laneY], [x, laneY + (tip[1] - laneY) * 0.2], tip]} />
      </>
    );
  }
  return <PreludeToLayerArrow target={target} />;
}

// From the last layer of a block to a layer in a later block of the loop. Lines to farther layers run higher, so that the
// lines to a block spread out and don't cross each other.
function blockEndToLayerCurve(source: number, target: number): Curve {
  const isSamePass = inklingLoopPosition(source)?.pass === inklingLoopPosition(target)?.pass;
  const from = cellEdge(source, isSamePass ? 'right' : 'bottom');
  const [x, topY] = cellEdge(target, 'top');
  const to: Point = [x, topY - 1];
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  const position = target % LAYERS_PER_BLOCK;
  // 0 for the nearest layer of the target's block, 1 for the farthest.
  const farness = (dx > 0 ? position : LAYERS_PER_BLOCK - 1 - position) / (LAYERS_PER_BLOCK - 1);
  if (isSamePass) {
    return [from, [from[0] + dx * 0.35, from[1] - 6 - 24 * farness], [to[0] - 8, to[1] - 20 - 22 * farness], to];
  }
  if (dx > 0) {
    // From a first block to the next pass's second block: down first, to pass below its own pass's second block.
    return [from, [from[0] + 14, from[1] + dy * 0.5], [to[0] - dx * 0.06, to[1] - dy * (0.3 + 0.28 * farness)], to];
  }
  if (source % (2 * LAYERS_PER_BLOCK) === LAST_PRELUDE_LAYER) {
    // From a second block. The lines leave at different angles: the farther the layer, the flatter.
    const isToSecondBlock = x > SECOND_BLOCK_LEFT;
    return isToSecondBlock
      ? [from, [from[0] - 70 * farness, from[1] + 58], [to[0] - dx * 0.05, to[1] - 45 - 14 * farness], to]
      : [from, [from[0] - 130, from[1] + 56 - 52 * farness], [to[0] - dx * 0.04, to[1] - 20 - 40 * farness], to];
  }
  return [
    from,
    [from[0] + dx * 0.2, from[1] + dy * (0.4 - 0.25 * farness)],
    [to[0] - dx * 0.06, to[1] - dy * (0.4 + 0.35 * farness)],
    to,
  ];
}

// To the next layer in the block, whose cell almost touches this one: from the edge of the cell to just before the number.
function NextLayerArrow({ layer }: { layer: number }) {
  const from = cellCenter(layer);
  const to = cellCenter(layer + 1);
  const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
  const edge = CELL / 2 / Math.max(Math.abs(to[0] - from[0]), Math.abs(to[1] - from[1]));
  return <StraightArrow from={mix(from, to, edge)} to={mix(from, to, 1 - 10 / length)} />;
}

// From a layer to one of the layers that read it.
function LayerToLayerArrow({
  source,
  target,
  isIncoming = false,
}: {
  source: number;
  target: number;
  // Whether the target is the hovered layer, not the source.
  isIncoming?: boolean;
}) {
  if (layersReading(source).length === 1) {
    return <NextLayerArrow layer={source} />;
  }
  if (target >= FIRST_CODA_LAYER) {
    const codaSource = CODA_SOURCES.find(({ layer }) => layer === source);
    return codaSource ? <LayerToCodaArrow source={codaSource} target={target} /> : null;
  }
  if (source === LAST_PRELUDE_LAYER) {
    return isIncoming ? <PreludeToHoveredArrow target={target} /> : <PreludeToLayerArrow target={target} />;
  }
  return <Arrow curve={blockEndToLayerCurve(source, target)} />;
}

function DiagramArrows() {
  const { hovered } = useHoveredLayer();
  const showHoverArrows = hovered !== null && hovered.showArrows;
  return (
    <svg
      fill="none"
      stroke="currentColor"
      strokeWidth={1.15}
      width={DIAGRAM_WIDTH}
      height={DIAGRAM_HEIGHT}
      className="pointer-events-none absolute left-0 top-0 hidden lg:block"
      aria-hidden
    >
      <g className={`text-slate-400 transition-opacity ${showHoverArrows ? 'opacity-20' : ''}`}>
        {PASS_TOPS.map((passTop, pass) => {
          const lastOfFirstBlock = INKLING_LAYERS.passes[pass][LAYERS_PER_BLOCK - 1];
          return (
            <Fragment key={passTop}>
              <PreludeToPassArrows passTop={passTop} />
              <Arrow
                curve={levelCurve(
                  cellEdge(lastOfFirstBlock, 'right'),
                  [SECOND_BLOCK_LEFT - TIP_GAP, passTop + SECOND_BLOCK_DROP + 14],
                  0.4,
                )}
              />
              {pass < PASS_TOPS.length - 1 && <PassToPassArrows pass={pass} />}
            </Fragment>
          );
        })}
        <CodaArrows />
      </g>
      {showHoverArrows && (
        <>
          <g className="text-sky-700">
            {layersReading(hovered.layer).map((reader) => (
              <LayerToLayerArrow key={reader} source={hovered.layer} target={reader} />
            ))}
          </g>
          <g className="text-amber-500">
            {layersReadBy(hovered.layer).map((source) => (
              <LayerToLayerArrow key={source} source={source} target={hovered.layer} isIncoming />
            ))}
          </g>
        </>
      )}
    </svg>
  );
}

export default function LoopedTransformerDiagram() {
  return (
    <Tooltip.Provider delayDuration={150} disableHoverableContent>
      <div className="relative mx-auto flex w-full flex-col items-center gap-3 lg:mb-5 lg:w-fit lg:flex-row lg:gap-0">
        <SingleRunLayers label="Prelude Layers" layers={INKLING_LAYERS.before} direction="flex-row lg:flex-col" />
        <ArrowDown className="h-4 w-4 shrink-0 text-slate-400 lg:hidden" aria-hidden />
        <div className="shrink-0 rounded-lg bg-sky-50/50 p-3 lg:ml-20 lg:mr-[68px] lg:pb-6 lg:pl-[58px]">
          <div className="mb-1.5 flex h-5 flex-row items-center justify-center gap-x-1.5 text-[11px] font-medium text-sky-700 lg:-ml-[46px]">
            <Repeat className="h-3.5 w-3.5" aria-hidden />
            Looped Layers - Three Passes
          </div>
          <div className="flex flex-col gap-y-1.5 lg:gap-y-[64px]">
            {INKLING_LAYERS.passes.map((layers, pass) => (
              <Fragment key={layers[0]}>
                {pass > 0 && (
                  // The next pass doesn't continue from this one. Each of its layers reads a blend of both blocks' outputs.
                  <div className="flex h-5 flex-row items-center justify-center gap-x-1.5 text-[11px] text-slate-500 lg:hidden">
                    <ArrowDown className="h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden />
                    Both blocks send a message to every layer in pass {pass + 1}
                  </div>
                )}
                <div className="relative">
                  <div className="flex h-5 flex-row gap-x-1.5 text-[11px] leading-5 text-slate-500 lg:absolute lg:-left-[46px] lg:top-0">
                    <span className="whitespace-nowrap font-semibold uppercase text-slate-400">Pass {pass + 1}</span>
                    {/* The arrows show this in the side-by-side layout. */}
                    <span className="lg:hidden">both blocks read layer {LAST_PRELUDE_LAYER}</span>
                  </div>
                  <div className="flex flex-col items-center gap-1 sm:flex-row sm:gap-2 lg:items-start lg:gap-10">
                    <LayerBlock layers={layers.slice(0, LAYERS_PER_BLOCK)} />
                    <ArrowRight
                      className="h-3.5 w-3.5 shrink-0 rotate-90 text-slate-400 sm:rotate-0 lg:hidden"
                      aria-hidden
                    />
                    <LayerBlock layers={layers.slice(LAYERS_PER_BLOCK)} className="lg:mt-[38px]" />
                  </div>
                </div>
              </Fragment>
            ))}
          </div>
        </div>
        <div className="flex h-5 flex-row items-center gap-x-1.5 text-[11px] text-slate-500 lg:hidden">
          <ArrowDown className="h-4 w-4 shrink-0 text-slate-400" aria-hidden />
          Every coda layer also reads layers {LAST_PRELUDE_LAYER} and {LAST_PASS[LAYERS_PER_BLOCK - 1]}
        </div>
        <SingleRunLayers label="Coda Layers" layers={INKLING_LAYERS.after} direction="flex-row lg:flex-col-reverse" />
        <DiagramArrows />
      </div>
    </Tooltip.Provider>
  );
}
