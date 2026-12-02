# External explanations

These scripts build the explanation and token list exports for neuron labels from five other sites:
Neuron Lens, Model Mapper, Neuron Persona Library, Persona Neurons and neuronary. They are specific
to those sites. Use them to build the rows again when a site changes its data.

- `samples.py`: the source types (`TYPES`), the rule for stable row ids, and the row builder for
  each site. `samples.py preview` prints the rows for a few sample neurons.
- `export_external.py`: builds the rows for every neuron, gets the embeddings, and writes
  `<model>/neurons/<layer>/explanations/batch-N.jsonl.gz`.
- `token_lists.py`: writes `<model>/neurons/<layer>/token-lists/batch-N.jsonl.gz`.

A row id comes from the row's content, so a new build gives the same ids. An import then skips the
rows that the database already has.

## Inputs

The scripts read the site data from `/data/external` and `cache/` (not in git), and write under
`/data/exports`. Change `EXTERNAL`, `CACHE` and `EXPORTS` in `samples.py` for other folders.

| Site | Data |
| --- | --- |
| Neuron Lens | `/data/external/neuron-lens/<model>/` (labels, reads, drivers), from the neuron-lens release |
| Neuron Persona Library | `/data/external/neuron-personas/<model>/`, the layer files of neuronpersonas.com |
| Model Mapper | `cache/mm_labels.json.gz` (`modelmapper/data/labels/Qwen3-8B_v3.json.gz` in jphoenix-dev/ModelMapper) and `cache/mm_concepts.json` (concepts.json of the v2 site) |
| Persona Neurons | `cache/mayner_top.parquet` (`split/top_neurons.parquet` in the HF dataset wmayner/persona-neurons) |
| neuronary | `cache/neuronary_recipes.json` (the `/recipes` API), and `export_external.py fetch-neuronary` |

## Steps

1. `export_external.py check` compares the rows with `samples.py`.
2. `export_external.py count` prints the totals.
3. `export_external.py embed` gets the embeddings (`text-embedding-3-large`, 256 dimensions). It
   keeps them in `cache/embeddings.sqlite`, so a second run gets only new text.
4. `export_external.py write` writes the files. It does not write over a file that is already there.
   `add <model>` writes only the rows that the files do not have yet, as new batch files.
5. `token_lists.py write [model]` writes the token lists.
6. Load the rows with `../load-exports.py`: Neuron rows first (`neurons --only-needed`), then
   `token-lists`, then `explanations`. The source types in `TYPES` must be in the database first.
