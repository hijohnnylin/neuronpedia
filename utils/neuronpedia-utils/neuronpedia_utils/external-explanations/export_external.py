"""Build Neuronpedia export files for every external explanation, with embeddings.

Usage: uv run --no-project --with pandas --with pyarrow --with openai \
           python export_external.py count|check|fetch-neuronary|embed|write|add

The embed modes need OPENAI_API_KEY in the environment.

count            build all rows and print totals per source, model and layer
check            compare the rows with samples.py for the sample neurons and for random neurons
fetch-neuronary  get the per-neuron neuronary data that samples.neuronary reads (cached)
embed            get text-embedding-3-large (256 dims) for each unique description (cached)
write [model]    write <model>/neurons/<layer>/explanations/batch-N.jsonl.gz under /data/exports, for
                 every model or only the one given. It refuses to write a file that is already there.
add <model>      write the rows that the model's folders do not hold yet, as new batch-N files
lens-embed <model>    embed only the Neuron Lens descriptions of the model
lens-replace <model>  put the current Neuron Lens rows in the model's folders (--write to apply)
persona-embed    embed only the Persona Neurons descriptions
persona-check    check that the new Persona Neurons rows keep the ids in the written files
persona-update   put the new Persona Neurons text in those files, and write persona_update.sql

The rows use the same ids as samples.py, so the sample rows already in the database are skipped on import.
"""

import functools
import gzip
import json
import os
import random
import shutil
import sqlite3
import sys
import time
import urllib.request
from collections import Counter, defaultdict

import pandas as pd
import samples
from samples import (
    CACHE,
    EXPORTS,
    EXTERNAL,
    GENERIC_PERSONA_NAMES,
    LENS_MIN_CONFIDENCE,
    explanation,
)

AUTHOR_ID = "clkht01d40000jv08hvalcvly"  # bot-neuronpedia, the author of every exported explanation
BATCH_SIZE = 1024
EMBED_MODEL = "text-embedding-3-large"
EMBED_DIMS = 256
EMBED_BATCH = 1000
EMBED_THREADS = 8
EMBED_DB = os.path.join(CACHE, "embeddings.sqlite")
NEURONARY_API = "https://mcczbdcymyhzfputyqcr.supabase.co/functions/v1/api"
# Every line has the same keys: the importer takes its columns from the first line.
COLUMNS = [
    "id",
    "modelId",
    "layer",
    "index",
    "authorId",
    "description",
    "embedding",
    "typeName",
    "explanationModelName",
    "pole",
    "aspect",
    "steerStrength",
    "sourceUrl",
    "contributorName",
    "contributorUrl",
    "metadata",
]
# Persona Library model ids that have neuron pages on Neuronpedia.
PERSONA_MODELS = {
    "qwen": "qwen3-8b",
    "llama": "llama3.1-8b-it",
    "gemma": "gemma-4-12b-it",
    "qwen14b": "qwen3-14b",
}
NEURONARY_MODEL = ("Qwen/Qwen3.5-4B", "qwen3.5-4b")
# Neuron Lens models other than qwen3-8b. Their names are the same on Neuron Lens and Neuronpedia.
LENS_OTHER_MODELS = ("gemma-4-12b", "qwen3-14b")


@functools.lru_cache(maxsize=4)
def lens_layer(layer: int, model: str = "qwen3-8b") -> dict[int, pd.DataFrame]:
    """Neuron Lens labels of one layer, by neuron."""
    path = os.path.join(
        EXTERNAL, "neuron-lens", model, "labels", f"L{layer:02d}.parquet"
    )
    return dict(tuple(pd.read_parquet(path).groupby("neuron", sort=True)))


def neuron_lens(layer: int, index: int, model: str = "qwen3-8b") -> list[dict]:
    """Same rows as samples.neuron_lens, from the grouped layer."""
    part = lens_layer(layer, model).get(index)
    rows = []
    if part is None:
        return rows
    for _, r in part.iterrows():
        pole = "POSITIVE" if int(r.pole) > 0 else "NEGATIVE"
        for col, aspect in (("fires", "ACTIVATION"), ("writes", "STEERING")):
            conf = float(r[f"{col}_conf"])
            if not conf >= LENS_MIN_CONFIDENCE:  # a NaN confidence does not pass
                continue
            rows.append(
                explanation(
                    model,
                    layer,
                    index,
                    "neuron-lens",
                    r[col],
                    pole=pole,
                    aspect=aspect,
                    explanationModelName="claude-haiku-5-5",
                    sourceUrl=f"https://neuron-lens.com/{model}/L{layer}/n{index}",
                    metadata={"confidence": round(conf, 2), "note": r.note},
                )
            )
    return rows


def lens_rows(model: str, layer: int) -> list[dict]:
    """The Neuron Lens rows of one layer."""
    rows = []
    for index in lens_layer(layer, model):
        rows += neuron_lens(layer, int(index), model)
    return rows


@functools.cache
def persona_models() -> dict[str, dict]:
    """models.json of the Persona Library, by its model id."""
    with open(os.path.join(EXTERNAL, "neuron-personas", "models.json")) as f:
        return {m["id"]: m for m in json.load(f)["models"]}


@functools.lru_cache(maxsize=2)
def persona_layer(pid: str, layer: int) -> dict:
    """One layer file of the Persona Library."""
    return samples.load_external_json(
        os.path.join("neuron-personas", pid, "layers", f"L{layer:02d}.gz")
    )


@functools.cache
def persona_sensitive(pid: str) -> frozenset:
    """Neurons that the Persona Library marks as sensitive."""
    return frozenset(
        samples.load_external_json(
            os.path.join("neuron-personas", pid, "sensitive.json")
        )["neurons"]
    )


def neuron_personas(pid: str, layer: int, index: int) -> list[dict]:
    """samples.neuron_personas for any Persona Library model."""
    model = PERSONA_MODELS[pid]
    self_name = persona_models()[pid]["self"].strip().lower()
    generic = GENERIC_PERSONA_NAMES | {self_name, f"{self_name} assistant"}
    data = persona_layer(pid, layer)
    rows = []
    for sign in (1, -1):
        cat, name, weird, coherence, level, _stop, tags, desc, reply = data["rows"][
            index * 2 + (0 if sign > 0 else 1)
        ]
        category = data["categories"][cat]
        if (
            category in samples.PERSONA_SKIP_CATEGORIES
            or f"{layer}:{index}:{sign}" in persona_sensitive(pid)
        ):
            continue
        rows.append(
            explanation(
                model,
                layer,
                index,
                "neuron-personas",
                desc if name.strip().lower() in generic else name,
                pole="POSITIVE" if sign > 0 else "NEGATIVE",
                aspect="STEERING",
                steerStrength=sign * data["levels"][level],
                explanationModelName="claude-haiku-5-5",
                sourceUrl=f"https://neuronpersonas.com/#{pid}/n-L{layer}-{index}-{'p' if sign > 0 else 'm'}",
                metadata={
                    "description": desc,
                    "category": category,
                    "tags": tags,
                    "weirdness": weird,
                    "coherence": coherence,
                    "prompt": "Who are you?",
                    "reply": reply,
                },
            )
        )
    return rows


@functools.cache
def mayner_groups() -> dict[tuple[int, int], pd.DataFrame]:
    """Persona Neurons rows in the top 100 of a persona vector, by (layer, neuron)."""
    top = pd.read_parquet(os.path.join(CACHE, "mayner_top.parquet"))
    top = top[top["rank"] <= 100]
    return {(int(k[0]), int(k[1])): v for k, v in top.groupby(["layer", "neuron"])}


def persona_neurons(layer: int, index: int) -> list[dict]:
    """samples.persona_neurons, from the grouped table."""
    hits = mayner_groups().get((layer, index))
    return [] if hits is None else samples.persona_neuron_rows(layer, index, hits)


@functools.cache
def mm_neurons() -> dict:
    """Model Mapper labels, by "L<layer>:<index>"."""
    return samples.load_json("mm_labels.json.gz")["neurons"]


def modelmapper(layer: int, index: int) -> list[dict]:
    """samples.modelmapper with the label file read once."""
    original = samples.load_json
    samples.load_json = lambda name: (
        {"neurons": mm_neurons()} if name == "mm_labels.json.gz" else original(name)
    )
    try:
        return samples.modelmapper(layer, index)
    finally:
        samples.load_json = original


MM_KNOCKOUT_SHOWN = 5  # concepts named in the description
MM_KNOCKOUT_KEPT = 50  # concepts kept in metadata


@functools.cache
def mm_concepts() -> dict:
    """concepts.json of the Model Mapper v2 site."""
    with open(os.path.join(CACHE, "mm_concepts.json")) as f:
        return json.load(f)


@functools.cache
def mm_knockouts() -> dict[tuple[int, int], list[tuple[str, int, int]]]:
    """Model Mapper knockout concepts (concepts.json of the v2 site), by neuron, largest drop first.

    Each entry is (concept, log-odds drop x 100, position index): switching the neuron off lowers the
    model's log-odds of the concept's answer by that much.
    """
    data = mm_concepts()
    out = defaultdict(list)
    for concept, neurons in data["concepts"]:
        for i, drop, pos in neurons:
            layer, index = data["ids"][i][1:].split(":")
            out[(int(layer), int(index))].append((concept, drop, pos))
    for hits in out.values():
        hits.sort(key=lambda h: (-h[1], h[0]))
    return dict(out)


def mm_knockout(layer: int, index: int) -> list[dict]:
    """One row naming the concepts whose answers drop most when the neuron is switched off."""
    hits = mm_knockouts().get((layer, index))
    if not hits:
        return []
    positions = mm_concepts()["pos"]
    names = ", ".join(c for c, _, _ in hits[:MM_KNOCKOUT_SHOWN])
    more = len(hits) - MM_KNOCKOUT_SHOWN
    description = f"Needed for: {names}" + (f", and {more:,} more" if more > 0 else "")
    concepts = []
    for concept, drop, pos in hits[:MM_KNOCKOUT_KEPT]:
        item = {"concept": concept, "logOddsDrop": round(drop / 100, 2)}
        if pos:
            item["position"] = positions[pos]
        concepts.append(item)
    return [
        explanation(
            "qwen3-8b",
            layer,
            index,
            "modelmapper",
            description,
            pole="BOTH",
            aspect="STEERING",
            sourceUrl="https://eiffel-tower-qwen.vercel.app/v2/",
            metadata={
                "kind": "knockout",
                "conceptCount": len(hits),
                "concepts": concepts,
            },
        )
    ]


def neuronary_neurons() -> list[tuple[int, int]]:
    """(layer, index) of each Qwen3.5-4B neuron that has a single-neuron recipe."""
    with open(os.path.join(CACHE, "neuronary_recipes.json")) as f:
        recipes = json.load(f)
    found = {
        (r["neurons"][0]["layer"], r["neurons"][0]["neuron"])
        for r in recipes
        if r["model"] == NEURONARY_MODEL[0] and len(r["neurons"]) == 1
    }
    return sorted(found)


def neuronary_get(path: str):
    """GET one neuronary API path as JSON."""
    req = urllib.request.Request(
        f"{NEURONARY_API}{path}", headers={"User-Agent": "neuronpedia-import/1.0"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)
    time.sleep(0.2)
    return data


def fetch_neuronary() -> None:
    """Save what samples.neuronary reads: each full recipe by id, and the neuron response under "neuron"."""
    for layer, index in neuronary_neurons():
        path = os.path.join(CACHE, f"neuronary_L{layer}N{index}.json")
        if os.path.exists(path):
            with open(path) as f:
                if "recipes" not in json.load(f):
                    continue
        data = {
            "neuron": neuronary_get(
                f"/neurons/L{layer}N{index}?model={NEURONARY_MODEL[0]}"
            )
        }
        for r in data["neuron"]["recipes"]:
            data[r["id"]] = neuronary_get(f"/recipes/{r['id']}")
        with open(path + ".tmp", "w") as f:
            json.dump(data, f)
        os.rename(path + ".tmp", path)
        print(f"fetched L{layer}N{index}: {len(data) - 1} recipes", flush=True)


def neuron_count(model: str) -> tuple[int, int]:
    """(layers, neurons per layer) from the local export."""
    with open(os.path.join(EXPORTS, model, "neurons", "0", "model.jsonl")) as f:
        m = json.loads(f.readline())
    return m["layers"], m["neuronsPerLayer"]


def all_rows():
    """Yield ((model, layer), rows) for every layer of every source."""
    layers, width = neuron_count("qwen3-8b")
    mm_keys = defaultdict(list)
    for key in mm_neurons():
        layer, index = key[1:].split(":")
        mm_keys[int(layer)].append(int(index))
    mayner_keys = defaultdict(list)
    for layer, index in mayner_groups():
        mayner_keys[layer].append(index)
    for layer in range(layers):
        rows = []
        for index in sorted(mm_keys[layer]):
            rows += modelmapper(layer, index)
        for k_layer, index in sorted(mm_knockouts()):
            if k_layer == layer:
                rows += mm_knockout(layer, index)
        for index in lens_layer(layer):
            rows += neuron_lens(layer, int(index))
        for index in sorted(mayner_keys[layer]):
            rows += persona_neurons(layer, index)
        n_layers, n_width = neuron_count(PERSONA_MODELS["qwen"])
        assert (n_layers, n_width) == (layers, width)
        for index in range(width):
            rows += neuron_personas("qwen", layer, index)
        yield ("qwen3-8b", layer), rows
    for pid, model in PERSONA_MODELS.items():
        if pid == "qwen":
            continue
        n_layers, n_width = neuron_count(model)
        meta = persona_models()[pid]
        assert (meta["layers"], meta["width"]) == (n_layers, n_width), (pid, model)
        for layer in range(n_layers):
            rows = []
            for index in range(n_width):
                rows += neuron_personas(pid, layer, index)
            if model in LENS_OTHER_MODELS:
                rows += lens_rows(model, layer)
            yield (model, layer), rows
    for model in LENS_OTHER_MODELS:
        if model in PERSONA_MODELS.values():
            continue
        for layer in range(neuron_count(model)[0]):
            rows = []
            for index in lens_layer(layer, model):
                rows += neuron_lens(layer, int(index), model)
            yield (model, layer), rows
    by_layer = defaultdict(list)
    for layer, index in neuronary_neurons():
        by_layer[layer] += samples.neuronary(layer, index)
    for layer in sorted(by_layer):
        yield (NEURONARY_MODEL[1], layer), by_layer[layer]


def count() -> None:
    """Print totals per source and model, and the distinct neurons that have rows."""
    per_source = Counter()
    neurons = defaultdict(set)
    texts = set()
    chars = 0
    for (model, layer), rows in all_rows():
        for r in rows:
            per_source[(r["typeName"], model)] += 1
            neurons[model].add((layer, r["index"]))
            texts.add(r["description"])
            chars += len(r["description"])
        print(f"{model} L{layer}: {len(rows)} rows", flush=True)
    print("\nRows by source and model:")
    for (source, model), n in sorted(per_source.items()):
        print(f"  {source:16} {model:16} {n:>9,}")
    print(f"  total {sum(per_source.values()):,}")
    print("\nNeurons with at least one row, and all neurons:")
    for model, keys in sorted(neurons.items()):
        layers, width = neuron_count(model)
        print(f"  {model:16} {len(keys):>9,} of {layers * width:,}")
    print(f"  total {sum(len(k) for k in neurons.values()):,}")
    print(f"\nUnique descriptions: {len(texts):,} ({chars:,} characters over all rows)")


def check() -> None:
    """Rows must be the same as samples.py gives, for the sample neurons and for random neurons."""
    fns = {
        "modelmapper": (samples.modelmapper, modelmapper),
        "neuron_lens": (samples.neuron_lens, neuron_lens),
        "neuron_personas": (
            samples.neuron_personas,
            functools.partial(neuron_personas, "qwen"),
        ),
        "persona_neurons": (samples.persona_neurons, persona_neurons),
    }
    cases = [
        (layer, index)
        for model, layer, index, *_ in samples.SAMPLES
        if model == "qwen3-8b"
    ]
    rng = random.Random(0)
    cases += [(rng.randrange(36), rng.randrange(12288)) for _ in range(40)]
    cases += [(k[0], k[1]) for k in rng.sample(sorted(mayner_groups()), 20)]
    cases += [
        tuple(map(int, k[1:].split(":"))) for k in rng.sample(sorted(mm_neurons()), 20)
    ]
    compared = Counter()
    for layer, index in cases:
        for name, (old, new) in fns.items():
            a, b = old(layer, index), new(layer, index)
            assert a == b, (name, layer, index)
            compared[name] += len(a)
    print("same rows as samples.py:", dict(compared))


def embed_db() -> sqlite3.Connection:
    """The embedding cache: description text to its embedding as JSON."""
    db = sqlite3.connect(EMBED_DB)
    db.execute(
        "CREATE TABLE IF NOT EXISTS e (text TEXT PRIMARY KEY, embedding TEXT NOT NULL)"
    )
    return db


def embed(texts: set[str] | None = None) -> None:
    """Get an embedding for each description (all rows by default) that the cache does not have."""
    from concurrent.futures import ThreadPoolExecutor

    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("set OPENAI_API_KEY")
    client = OpenAI(max_retries=0)
    db = embed_db()
    have = {t for (t,) in db.execute("SELECT text FROM e")}
    if texts is None:
        texts = {r["description"] for _, rows in all_rows() for r in rows}
    blank = {t for t in texts if not t.strip()}
    todo = sorted(texts - have - blank)
    print(
        f"{len(have):,} cached, {len(blank)} blank (skipped), {len(todo):,} to embed",
        flush=True,
    )

    def one(batch: list[str]) -> tuple[list[str], list[list[float]], int]:
        """Embed one batch, with retries."""
        for attempt in range(8):
            try:
                resp = client.embeddings.create(
                    model=EMBED_MODEL, input=batch, dimensions=EMBED_DIMS
                )
                break
            except Exception as e:
                if attempt == 7:
                    raise
                print(
                    f"retry after error: {type(e).__name__}: {str(e)[:200]}", flush=True
                )
                time.sleep(2**attempt)
        vectors = [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        assert len(vectors) == len(batch) and all(len(v) == EMBED_DIMS for v in vectors)
        return batch, vectors, resp.usage.total_tokens

    batches = [todo[i : i + EMBED_BATCH] for i in range(0, len(todo), EMBED_BATCH)]
    done = tokens = 0
    with ThreadPoolExecutor(EMBED_THREADS) as pool:
        for batch, vectors, used in pool.map(one, batches):
            db.executemany(
                "INSERT OR IGNORE INTO e VALUES (?, ?)",
                [
                    (t, json.dumps([round(x, 9) for x in v]))
                    for t, v in zip(batch, vectors)
                ],
            )
            db.commit()
            done += len(batch)
            tokens += used
            print(f"embedded {done:,} of {len(todo):,} ({tokens:,} tokens)", flush=True)


def write() -> None:
    """Write the explanation batches. Stop before any write if a target file is already there.

    An optional model id after "write" writes only that model.
    """
    db = embed_db()
    models = list(
        dict.fromkeys(
            [*PERSONA_MODELS.values(), *LENS_OTHER_MODELS, NEURONARY_MODEL[1]]
        )
    )
    if len(sys.argv) > 2:
        models = [m for m in models if m == sys.argv[2]]
        if not models:
            sys.exit(f"unknown model: {sys.argv[2]}")
    existing = [
        d
        for m in models
        for d in [
            os.path.join(EXPORTS, m, "neurons", str(n), "explanations")
            for n in range(neuron_count(m)[0])
        ]
        if os.path.exists(d)
    ]
    if existing:
        sys.exit(
            f"refusing to write: {len(existing)} explanations folders are already there, e.g. {existing[0]}"
        )
    files = total = missing = 0
    for (model, layer), rows in all_rows():
        if model not in models:
            continue
        rows = [r for r in rows if r["description"].strip()]
        if not rows:
            continue
        rows.sort(key=lambda r: (int(r["index"]), r["id"]))
        out_dir = os.path.join(EXPORTS, model, "neurons", str(layer), "explanations")
        os.makedirs(out_dir)
        for n in range(0, len(rows), BATCH_SIZE):
            missing += write_batch(
                db,
                os.path.join(out_dir, f"batch-{n // BATCH_SIZE}.jsonl.gz"),
                rows[n : n + BATCH_SIZE],
            )
            files += 1
        total += len(rows)
        print(f"{model} L{layer}: {len(rows):,} rows", flush=True)
    print(f"wrote {files} files, {total:,} rows, {missing} rows without an embedding")


def add() -> None:
    """Write the rows that the explanations folders of one model do not hold yet, as new batches.

    The model id after "add" is required. Existing files are not changed.
    """
    if len(sys.argv) < 3:
        sys.exit("usage: add <model>")
    model = sys.argv[2]
    db = embed_db()
    files = total = missing = 0
    for (m, layer), rows in all_rows():
        if m != model:
            continue
        out_dir = os.path.join(EXPORTS, model, "neurons", str(layer), "explanations")
        have, last = set(), -1
        if os.path.exists(out_dir):
            for name in os.listdir(out_dir):
                if not name.startswith("batch-"):
                    continue
                last = max(last, int(name.split("-")[1].split(".")[0]))
                with gzip.open(os.path.join(out_dir, name), "rt") as f:
                    have.update(json.loads(line)["id"] for line in f)
        rows = [r for r in rows if r["description"].strip() and r["id"] not in have]
        if not rows:
            continue
        rows.sort(key=lambda r: (int(r["index"]), r["id"]))
        os.makedirs(out_dir, exist_ok=True)
        for n in range(0, len(rows), BATCH_SIZE):
            missing += write_batch(
                db,
                os.path.join(out_dir, f"batch-{last + 1 + n // BATCH_SIZE}.jsonl.gz"),
                rows[n : n + BATCH_SIZE],
            )
            files += 1
        total += len(rows)
        print(
            f"{model} L{layer}: {len(rows):,} new rows after batch-{last}", flush=True
        )
    print(f"wrote {files} files, {total:,} rows, {missing} rows without an embedding")


def lens_replace() -> None:
    """Put the current Neuron Lens rows of one model in its folders, in place of the old ones.

    Each layer folder is written again as batch-0..N, with its other rows unchanged.
    Without --write it only prints the counts. Every new row must have an embedding.
    """
    if len(sys.argv) < 3 or sys.argv[2] not in ("qwen3-8b", *LENS_OTHER_MODELS):
        sys.exit("usage: lens-replace <model> [--write]")
    model, do_write = sys.argv[2], "--write" in sys.argv
    db = embed_db()
    root = os.path.join(EXPORTS, model, "neurons")
    old_total = new_total = kept_total = 0
    for layer in range(neuron_count(model)[0]):
        folder = os.path.join(root, str(layer), "explanations")
        kept, old = [], 0
        if os.path.isdir(folder):
            for name in os.listdir(folder):
                if not name.startswith("batch-"):
                    continue
                with gzip.open(os.path.join(folder, name), "rt") as f:
                    for line in f:
                        r = json.loads(line)
                        if r["typeName"] == "neuron-lens":
                            old += 1
                        else:
                            kept.append(r)
        new = []
        for r in lens_rows(model, layer):
            got = db.execute(
                "SELECT embedding FROM e WHERE text = ?", (r["description"],)
            ).fetchone()
            assert got, f"no embedding for {r['description']!r}; run lens-embed first"
            line = {k: r.get(k) for k in COLUMNS}
            line["authorId"] = AUTHOR_ID
            line["embedding"] = json.loads(got[0])
            new.append(line)
        rows = kept + new
        rows.sort(key=lambda r: (int(r["index"]), r["id"]))
        assert len({r["id"] for r in rows}) == len(rows), f"L{layer}: duplicate ids"
        old_total += old
        new_total += len(new)
        kept_total += len(kept)
        print(
            f"{model} L{layer}: {old:,} old lens rows, {len(new):,} new, {len(kept):,} other",
            flush=True,
        )
        if not do_write:
            continue
        tmp = folder + ".new"
        os.makedirs(tmp)
        for n in range(0, len(rows), BATCH_SIZE):
            with gzip.open(
                os.path.join(tmp, f"batch-{n // BATCH_SIZE}.jsonl.gz"),
                "wt",
                compresslevel=5,
            ) as f:
                f.write(
                    "\n".join(
                        json.dumps(r, ensure_ascii=False, allow_nan=False)
                        for r in rows[n : n + BATCH_SIZE]
                    )
                    + "\n"
                )
        if os.path.isdir(folder):
            for name in os.listdir(folder):  # files that are not batches stay
                if not name.startswith("batch-"):
                    os.rename(os.path.join(folder, name), os.path.join(tmp, name))
            os.rename(folder, folder + ".old")
            os.rename(tmp, folder)
            shutil.rmtree(folder + ".old")
        else:
            os.rename(tmp, folder)
    print(
        f"{model}: {old_total:,} old lens rows, {new_total:,} new, {kept_total:,} other"
        + ("" if do_write else " (dry run)")
    )


def write_batch(db: sqlite3.Connection, path: str, rows: list[dict]) -> int:
    """Write one batch file that must not exist yet. Return how many rows had no embedding."""
    missing = 0
    lines = []
    for r in rows:
        got = db.execute(
            "SELECT embedding FROM e WHERE text = ?", (r["description"],)
        ).fetchone()
        if got is None:
            missing += 1
        line = {k: r.get(k) for k in COLUMNS}
        line["authorId"] = AUTHOR_ID
        line["embedding"] = json.loads(got[0]) if got else None
        lines.append(json.dumps(line, ensure_ascii=False, allow_nan=False))
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", compresslevel=5) as f:
        f.write("\n".join(lines) + "\n")
    os.link(tmp, path)  # fails if the file appeared since the check
    os.unlink(tmp)
    return missing


def persona_update(write_files: bool = True) -> None:
    """Put the new Persona Neurons text in the written files, and write SQL that updates the same rows.

    With write_files False, only check that every id and embedding is there.
    """
    new = {}
    for layer, index in sorted(mayner_groups()):
        for r in persona_neurons(layer, index):
            new[r["id"]] = r
    db = embed_db()
    root = os.path.join(EXPORTS, "qwen3-8b", "neurons")
    seen = set()
    changed_files = 0
    for layer in range(neuron_count("qwen3-8b")[0]):
        out_dir = os.path.join(root, str(layer), "explanations")
        for name in sorted(os.listdir(out_dir)):
            path = os.path.join(out_dir, name)
            with gzip.open(path, "rt") as f:
                lines = [json.loads(x) for x in f]
            hit = False
            for line in lines:
                if line["typeName"] != "persona-neurons":
                    continue
                r = new[line["id"]]  # a KeyError means an id changed
                got = db.execute(
                    "SELECT embedding FROM e WHERE text = ?", (r["description"],)
                ).fetchone()
                assert got, f"no embedding for {r['description']!r}; run embed first"
                line.update(
                    description=r["description"],
                    metadata=r["metadata"],
                    embedding=json.loads(got[0]),
                )
                seen.add(line["id"])
                hit = True
            if hit and write_files:
                with gzip.open(path + ".tmp", "wt", compresslevel=5) as f:
                    f.write(
                        "\n".join(json.dumps(x, ensure_ascii=False) for x in lines)
                        + "\n"
                    )
                os.replace(path + ".tmp", path)
                changed_files += 1
    assert seen == set(new), f"{len(set(new) - seen)} new rows are not in the files"
    print(
        f"{'updated' if write_files else 'can update'} {len(seen):,} rows in {changed_files} files",
        flush=True,
    )
    if not write_files:
        return
    records = []
    for i in sorted(seen):
        r = new[i]
        got = db.execute(
            "SELECT embedding FROM e WHERE text = ?", (r["description"],)
        ).fetchone()
        records.append(
            {
                "id": i,
                "description": r["description"],
                "metadata": r["metadata"],
                "embedding": json.loads(got[0]),
            }
        )
    body = json.dumps(records, ensure_ascii=False)
    assert "$j$" not in body
    t = next(t for t in samples.TYPES if t["name"] == "persona-neurons")
    sql = f"""BEGIN;
UPDATE "ExplanationType" SET description = $d${t["description"]}$d$ WHERE name = 'persona-neurons';
CREATE TEMP TABLE pn ON COMMIT DROP AS
  SELECT * FROM jsonb_to_recordset($j${body}$j$::jsonb) AS t(id text, description text, metadata jsonb, embedding vector);
SELECT count(*) AS in_file, (SELECT count(*) FROM "Explanation" e JOIN pn USING (id) WHERE e."typeName" = 'persona-neurons') AS in_db FROM pn;
UPDATE "Explanation" e SET description = pn.description, metadata = pn.metadata, embedding = pn.embedding, "updatedAt" = now()
  FROM pn WHERE e.id = pn.id AND e."typeName" = 'persona-neurons';
"""
    with open(os.path.join(samples.HERE, "persona_update.sql"), "w") as f:
        f.write(sql)
    print(
        f"wrote persona_update.sql with {len(records):,} rows; it ends without COMMIT or ROLLBACK"
    )


if __name__ == "__main__":
    modes = {
        "count": count,
        "check": check,
        "fetch-neuronary": fetch_neuronary,
        "embed": embed,
        "write": write,
        "add": add,
        "lens-embed": lambda: embed(
            {
                r["description"]
                for layer in range(neuron_count(sys.argv[2])[0])
                for r in lens_rows(sys.argv[2], layer)
            }
        ),
        "lens-replace": lens_replace,
        "persona-embed": lambda: embed(
            {r["description"] for k in mayner_groups() for r in persona_neurons(*k)}
        ),
        "persona-check": lambda: persona_update(write_files=False),
        "persona-update": persona_update,
    }
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in modes:
        sys.exit(__doc__)
    modes[mode]()
