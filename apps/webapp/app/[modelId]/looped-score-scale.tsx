import { INKLING_FULLY_SCORED_LAYERS, INKLING_LAYER_SCORES } from '@/lib/utils/inkling-layer-scores';

type Rgb = [number, number, number];

const WHITE: Rgb = [255, 255, 255];
// Tailwind's emerald-300 and rose-300.
const HIGH: Rgb = [110, 231, 183];
const LOW: Rgb = [253, 164, 175];

const SORTED_SCORES = INKLING_LAYER_SCORES.toSorted((a, b) => a - b);
const MIDDLE = SORTED_SCORES.length / 2;
const MEDIAN_SCORE = (SORTED_SCORES[MIDDLE - 1] + SORTED_SCORES[MIDDLE]) / 2;

// How far from the median the color is full. Layers 0 to 5 are farther, and share the full emerald, so that the
// differences between the other layers stand out.
const FULL_COLOR_DISTANCE = 0.07;

function rgb(color: Rgb) {
  return `rgb(${color.map(Math.round).join(', ')})`;
}

// White at the median.
function scoreColor(score: number) {
  const amount = Math.min(Math.abs(score - MEDIAN_SCORE) / FULL_COLOR_DISTANCE, 1);
  const end = score >= MEDIAN_SCORE ? HIGH : LOW;
  return rgb(WHITE.map((channel, i) => channel + (end[i] - channel) * amount) as Rgb);
}

// By layer: the background color, and the note in the tooltip.
export const LAYER_SCORE_SHADES = INKLING_LAYER_SCORES.map((score, layer) => ({
  background: scoreColor(score),
  note: `Average Score ${score.toFixed(3)}${INKLING_FULLY_SCORED_LAYERS.includes(layer) ? '' : ' (1% sample)'}`,
}));

// The color scale of the shades, for the legends.
export function LayerScoreScale() {
  return (
    <div className="flex flex-row items-center gap-x-1.5">
      <span
        className="h-3 w-10 rounded border border-slate-200"
        style={{ background: `linear-gradient(to right, ${rgb(LOW)}, ${rgb(WHITE)}, ${rgb(HIGH)})` }}
        aria-hidden
      />
      Explanation Score
    </div>
  );
}
