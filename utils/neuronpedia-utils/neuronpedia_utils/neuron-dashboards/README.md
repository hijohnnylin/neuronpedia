# Neuron dashboards

The MLP neuron dashboards (Qwen3-32B, Qwen3-8B, Qwen3.5-4B, Gemma 4 31B IT, Gemma 4 12B base and
IT, Llama 3.3 70B) are served from `https://dashboards.neuronpedia.org/v2/<model>/` (R2 key
`neuron-dashboards/v2/<model>/`). They are made by `sae_dashboard.neuron_v2` in SAEDashboard
([docs](https://github.com/jbloomAus/SAEDashboard/blob/main/docs/neuron-v2.md)), or by its release
pipeline with a `kind: neurons` source, which also writes the database exports and uploads to R2
([Releasing to Neuronpedia](https://github.com/jbloomAus/SAEDashboard#releasing-to-neuronpedia)).

`neuron_v2` also has what used to be here: `corpus` (the shared corpus, already in R2),
`act-range` (the act range table for `NEURON_ACT_RANGE_PATH`, checked against the records),
`verify` (the R2 upload) and `check-rank` (an inference server's neuron search order).

v2 has 7,621 code documents removed for their licenses (`corpus/removed_docs.json`). For Qwen3-32B,
Gemma 4 31B and Llama 3.3 70B, the v1 output was edited to remove them; that step is not here.
Newer runs do not read them at all (`--exclude-docs`).

## Percentile table for neuron ablation

`build_percentiles.py RAW_DIR OUT.safetensors`: the |activation| percentile table for neuron
ablation (`NEURON_PERCENTILES_PATH`, used by the `feat/neuron-magnitude-ablate` branch), from a
`neuron_v2` run's `raw/` folder. Upload it to `neuron-dashboards/v2/<model>/`.
