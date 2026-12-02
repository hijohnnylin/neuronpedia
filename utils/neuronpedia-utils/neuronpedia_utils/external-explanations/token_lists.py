"""Build NeuronTokenList export files from Neuron Lens, Model Mapper and Persona Neurons.

Usage: uv run --no-project --with pandas --with pyarrow --with tokenizers python token_lists.py count|write [model] [--replace]

model is qwen3-8b (the default), gemma-4-12b or qwen3-14b. Model Mapper and Persona Neurons have only
qwen3-8b. The Gemma tokenizer is gated, so HF_TOKEN must be set for it.

Neuron Lens: for each pole, the first read that its label card shows on each side at this depth
(the reading plan of scripts/10_labels.py), with the lens in metadata; and the exact drivers at the token. Model Mapper: the generative check words of the gate and of each side,
where the check passed. Persona Neurons: the persona vectors that hold the neuron in their top 100.

write puts <model>/neurons/<layer>/token-lists/batch-N.jsonl.gz under /data/exports, and refuses to
start if any token-lists folder of the model is already there. With --replace it swaps in new folders.
"""

import functools
import gzip
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict

import pandas as pd
import samples
from samples import CACHE, EXPORTS, EXTERNAL

# The first read that the label card shows on each side, by last layer of the band (PLANS in
# scripts/10_labels.py), and the other sources that have the model.
MODELS = {
    "qwen3-8b": {
        "hf": "Qwen/Qwen3-8B",
        "layers": 36,
        "first_read": {
            "in": [(3, "read_S"), (35, "read_R")],
            "out": [(35, "write_R")],
        },
        "others": True,
    },
    "gemma-4-12b": {
        "hf": "google/gemma-4-12B",
        "layers": 48,
        "first_read": {"in": [(47, "read_R")], "out": [(47, "write_R")]},
        "others": False,
    },
    "qwen3-14b": {
        "hf": "Qwen/Qwen3-14B",
        "layers": 40,
        "first_read": {
            "in": [(8, "read_S"), (39, "read_R")],
            "out": [(39, "write_R")],
        },
        "others": False,
    },
}
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen3-8b"
if MODEL not in MODELS:
    sys.exit(f"unknown model: {MODEL}")
HF_MODEL = MODELS[MODEL]["hf"]
LAYERS = MODELS[MODEL]["layers"]
FIRST_READ = MODELS[MODEL]["first_read"]
TOP = 16
BATCH_SIZE = 4096
CREATOR_ID = "clkht01d40000jv08hvalcvly"  # bot-neuronpedia
LENS = os.path.join(EXTERNAL, "neuron-lens", MODEL)
COLUMNS = [
    "id",
    "modelId",
    "layer",
    "index",
    "typeName",
    "creatorId",
    "name",
    "pole",
    "aspect",
    "tokens",
    "values",
    "metadata",
]

# One name for each side, so that the menu is the same at each layer. The lens goes in metadata.
SIDE_NAME = {"in": "Input Read", "out": "Output Read"}
POLE = {1: "POSITIVE", -1: "NEGATIVE"}


@functools.cache
def tokenizer():
    """The model's tokenizer, to decode token ids one at a time."""
    from tokenizers import Tokenizer

    return Tokenizer.from_pretrained(HF_MODEL, token=os.environ.get("HF_TOKEN"))


@functools.cache
def token(i: int) -> str:
    """One token id as text, with its leading space, as the Neuron rows show logits."""
    return tokenizer().decode([int(i)], skip_special_tokens=False)


def score(v) -> float:
    """A rounded score. Small R-lens probabilities (about 1e-5 in Gemma's middle layers) keep 3 significant digits."""
    v = float(v)
    return round(v, 5) if abs(v) >= 1e-3 else float(f"{v:.3g}")


def row(
    layer: int,
    index: int,
    type_name: str,
    name: str,
    pole: str,
    aspect: str,
    tokens,
    values,
    metadata,
) -> dict:
    """A NeuronTokenList row with an id that is the same on each run."""
    key = json.dumps([MODEL, layer, index, type_name, name, pole], ensure_ascii=False)
    return {
        "id": "tl" + hashlib.sha1(key.encode()).hexdigest()[:23],
        "modelId": MODEL,
        "layer": str(layer),
        "index": str(index),
        "typeName": type_name,
        "creatorId": CREATOR_ID,
        "name": name,
        "pole": pole,
        "aspect": aspect,
        "tokens": list(tokens),
        "values": [score(v) for v in values],
        "metadata": metadata,
    }


def first_read(side: str, layer: int) -> str:
    """The first read of a side that the label card shows at this layer."""
    return next(read for last, read in FIRST_READ[side] if layer <= last)


def neuron_lens(layer: int) -> list[dict]:
    """The first input and output read of each pole, and its exact drivers."""
    reads = pd.read_parquet(os.path.join(LENS, "reads", f"L{layer:02d}.parquet"))
    drivers = pd.read_parquet(os.path.join(LENS, "drivers", f"L{layer:02d}.parquet"))
    rows = []
    for side, aspect in (("in", "ACTIVATION"), ("out", "STEERING")):
        read = first_read(side, layer)
        for r in reads[["neuron", "pole", f"{read}_ids", f"{read}_val"]].itertuples(
            index=False
        ):
            rows.append(
                row(
                    layer,
                    int(r.neuron),
                    "neuron-lens",
                    SIDE_NAME[side],
                    POLE[int(r.pole)],
                    aspect,
                    [token(i) for i in r[2][:TOP]],
                    r[3][:TOP],
                    {"lens": read},
                )
            )
    for r in drivers[["neuron", "pole", "drivers_ids", "drivers_val"]].itertuples(
        index=False
    ):
        rows.append(
            row(
                layer,
                int(r.neuron),
                "neuron-lens",
                "Drivers",
                POLE[int(r.pole)],
                "ACTIVATION",
                [token(i) for i in r[2][:TOP]],
                r[3][:TOP],
                None,
            )
        )
    return rows


@functools.cache
def mm_by_layer() -> dict[int, dict[int, dict]]:
    """Model Mapper records, by layer and neuron."""
    out = defaultdict(dict)
    for key, rec in samples.load_json("mm_labels.json.gz")["neurons"].items():
        layer, index = key[1:].split(":")
        out[int(layer)][int(index)] = rec
    return out


def modelmapper(layer: int) -> list[dict]:
    """The words written from the label for the generative check, where the neuron passed it. No scores."""
    rows = []
    for index, rec in sorted(mm_by_layer()[layer].items()):
        for part, pole in (
            ("gate", "BOTH"),
            ("apos", "POSITIVE"),
            ("aneg", "NEGATIVE"),
        ):
            words = rec[part].get("gen_words") or []
            if words and rec[part].get("gen_pass") is True:
                rows.append(
                    row(
                        layer,
                        index,
                        "modelmapper",
                        "Generated Words",
                        pole,
                        "ACTIVATION",
                        words[:TOP],
                        [],
                        {"part": part, "genAuc": rec[part].get("gen_auc")},
                    )
                )
    return rows


@functools.cache
def mayner() -> pd.DataFrame:
    """Persona Neurons rows in the top 100 of a persona vector."""
    top = pd.read_parquet(os.path.join(CACHE, "mayner_top.parquet"))
    return top[top["rank"] <= 100]


def persona_neurons(layer: int) -> list[dict]:
    """The persona vectors that hold the neuron in their top 100, by contribution, for each sign of delta."""
    rows = []
    part = mayner()[mayner().layer == layer]
    for (index, positive), hits in part.groupby([part.neuron, part.delta > 0]):
        hits = hits.sort_values("contribution", ascending=False)
        rows.append(
            row(
                layer,
                int(index),
                "persona-neurons",
                "Persona Vectors",
                "POSITIVE" if positive else "NEGATIVE",
                "STEERING",
                [r.replace("_", " ") for r in hits.role[:TOP]],
                hits.contribution[:TOP],
                {"count": len(hits)},
            )
        )
    return rows


def layer_rows(layer: int) -> list[dict]:
    """Every source's rows of one layer."""
    rows = neuron_lens(layer)
    if MODELS[MODEL]["others"]:
        rows += modelmapper(layer) + persona_neurons(layer)
    return rows


def all_rows():
    """Yield (layer, rows) for every layer."""
    for layer in range(LAYERS):
        rows = layer_rows(layer)
        rows.sort(key=lambda r: (int(r["index"]), r["typeName"], r["name"], r["pole"]))
        yield layer, rows


def count() -> None:
    """Print the rows by type and name for a few layers, and one neuron's rows."""
    for layer in (0, 8, 16, 30):
        rows = dict(all_rows_at(layer))
        print(layer, {k: v for k, v in rows.items() if k != "sample"})
    for r in neuron_lens(16):
        if r["index"] == "1744":
            print(
                r["name"],
                r["pole"],
                r["aspect"],
                r["tokens"][:8],
                r["values"][:3],
                r["metadata"],
            )


def all_rows_at(layer: int):
    """Counts of one layer's rows by type and name."""
    counts = defaultdict(int)
    for r in layer_rows(layer):
        counts[(r["typeName"], r["name"])] += 1
    return counts.items()


def write() -> None:
    """Write the token-list batches. Stop before any write if a token-lists folder is already there.

    With --replace, each layer folder is written as .new and then put in place of the old one.
    """
    replace = "--replace" in sys.argv
    dirs = [
        os.path.join(EXPORTS, MODEL, "neurons", str(n), "token-lists")
        for n in range(LAYERS)
    ]
    existing = [d for d in dirs if os.path.exists(d + (".new" if replace else ""))]
    if existing:
        sys.exit(
            f"refusing to write: {len(existing)} folders are already there, e.g. {existing[0]}"
        )
    files = total = 0
    for layer, rows in all_rows():
        out_dir = dirs[layer] + (".new" if replace else "")
        os.makedirs(out_dir)
        for n in range(0, len(rows), BATCH_SIZE):
            path = os.path.join(out_dir, f"batch-{n // BATCH_SIZE}.jsonl.gz")
            tmp = path + ".tmp"
            with gzip.open(tmp, "wt", compresslevel=5) as f:
                for r in rows[n : n + BATCH_SIZE]:
                    f.write(
                        json.dumps(
                            {k: r[k] for k in COLUMNS},
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        + "\n"
                    )
            os.link(tmp, path)  # fails if the file appeared since the check
            os.unlink(tmp)
            files += 1
        if replace and os.path.exists(dirs[layer]):
            for name in os.listdir(
                dirs[layer]
            ):  # files of other sources, such as jlens
                if not name.startswith("batch-"):
                    os.rename(
                        os.path.join(dirs[layer], name), os.path.join(out_dir, name)
                    )
            os.rename(dirs[layer], dirs[layer] + ".old")
            os.rename(out_dir, dirs[layer])
            shutil.rmtree(dirs[layer] + ".old")
        elif replace:
            os.rename(out_dir, dirs[layer])
        total += len(rows)
        print(f"L{layer}: {len(rows):,} rows", flush=True)
    print(f"wrote {files} files, {total:,} rows")


if __name__ == "__main__":
    modes = {"count": count, "write": write}
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in modes:
        sys.exit(__doc__)
    modes[mode]()
