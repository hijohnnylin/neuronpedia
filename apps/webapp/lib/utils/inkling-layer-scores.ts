// The average Jev score of the neuron explanations in each layer of Inkling 2 Mini, from layer 0 to 47. A snapshot from
// 2026-12-23, not read from the database.
// prettier-ignore
export const INKLING_LAYER_SCORES = [
  0.514, 0.493, 0.491, 0.511, 0.513, 0.515,
  0.384, 0.410, 0.427, 0.418, 0.395, 0.397,
  0.354, 0.364, 0.390, 0.412, 0.440, 0.409,
  0.356, 0.390, 0.401, 0.386, 0.360, 0.360,
  0.322, 0.354, 0.373, 0.390, 0.432, 0.397,
  0.353, 0.390, 0.391, 0.372, 0.352, 0.346,
  0.325, 0.352, 0.377, 0.391, 0.425, 0.392,
  0.381, 0.388, 0.397, 0.390, 0.390, 0.361,
];

// The layers where every explanation was scored. The other averages are from a 1% sample, and are good to about 0.015.
export const INKLING_FULLY_SCORED_LAYERS = [
  1, 3, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 42, 44, 46,
];
