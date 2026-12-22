# neuronpedia-utils

Scripts for Neuronpedia data that are not part of a service.

To release an SAE or a set of MLP neurons to Neuronpedia (dashboards, explanations, the S3 and R2
uploads and the database import), use SAEDashboard's release pipeline instead:
[Releasing to Neuronpedia](https://github.com/jbloomAus/SAEDashboard#releasing-to-neuronpedia). It replaces `batch-autointerp.py`,
`convert-saedashboard-to-neuronpedia-export.py`, the `aws s3 sync --delete` of the exports folder,
the neuron dashboard scripts that used to be here, and `generate-dashboards-as-vectors.py` (the
pipeline's `kind: vectors` sources). The HeadVis scripts moved there too, as
`python -m sae_dashboard.headvis` (or a `headvis:` section in a release spec); see SAEDashboard's
[docs/headvis.md](https://github.com/jbloomAus/SAEDashboard/blob/main/docs/headvis.md).

What is still here, in `neuronpedia_utils/`:

- `export-data.py`: dumps the database (models, sources, features, activations, explanations) to
  `./exports`, so that others can import it into their own instance.
- `load-exports.py`: loads export files from a local folder into Postgres, one table, source or
  explanation type at a time. Much faster than the webapp's admin import for millions of rows, but
  it does not load activations.
- `neuron-dashboards/build_percentiles.py`: the per-neuron |activation| percentile table for
  neuron ablation (`NEURON_PERCENTILES_PATH`, on the `feat/neuron-magnitude-ablate` branch). The
  rest of the neuron dashboard tooling (corpus, act range table, R2 checks) is in SAEDashboard's
  `sae_dashboard.neuron_v2`.
- `icalens/`, `jlens/`: data for those features. Each has its own README.
- `np_model_to_hf.json`: Neuronpedia model id to Hugging Face model id, for `jlens/` (and for
  `python -m sae_dashboard.headvis run-all --models-json`).
