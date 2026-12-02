"""Write SQL that adds sample explanations from five external neuron sites.

Usage: uv run --no-project --with pandas --with pyarrow python samples.py COMMIT|ROLLBACK > samples.sql
       ... samples.py preview   (prints the explanation rows as JSON)

Needs the new Explanation and ExplanationType columns in the database.
"""

import gzip
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
EXPORTS = "/data/exports"
EXTERNAL = "/data/external"
BOT_USER = "bot-neuronpedia"
LENS_MIN_CONFIDENCE = 0.5
PERSONA_SHOWN = 5  # roles named in a Persona Neurons explanation
PERSONA_VECTORS = 275
STEER_UNITS = (
    "Strength is in units of the layer's median residual norm: at the input of down_proj, "
    "act[n] += strength * median(||residual leaving layer L||) / ||W_down[:, n]||."
)

# (modelId, layer, index, sources) of each sample. No sources means every source.
SAMPLES = [
    ("qwen3-8b", 9, 10358),
    ("qwen3-8b", 9, 2857),
    ("qwen3.5-4b", 22, 7383),
    # One more for each source: aviation (Model Mapper), fear (Neuron Lens),
    # a volumetric flask (Neuron Persona Library) and pirate (Persona Neurons).
    ("qwen3-8b", 24, 2665),
    ("qwen3-8b", 2, 4516),
    ("qwen3-8b", 11, 7554),
    ("qwen3-8b", 10, 2848),
    # One more for each source, with only that source: insects, pandas code, a dog, vegan, and apology.
    ("qwen3-8b", 31, 4954, ("modelmapper",)),
    ("qwen3-8b", 22, 8897, ("neuron_lens",)),
    ("qwen3-8b", 12, 7434, ("neuron_personas",)),
    ("qwen3-8b", 10, 534, ("persona_neurons",)),
    ("qwen3.5-4b", 7, 4595, ("neuronary",)),
]

TYPES = [
    {
        "name": "neuron-lens",
        "displayName": "Neuron Lens",
        "description": "Labels for each neuron pole by Claude Haiku 5.5, from lens reads and top contexts.",
        "url": "https://neuron-lens.com",
        "creatorName": "a9lim and treetown",
        "license": "CC BY 4.0",
        "licenseUrl": "https://creativecommons.org/licenses/by/4.0/",
        "citation": "@_a9lim, @treetowntree and Claude (2026). neuron-lens: a catalog of every MLP neuron and "
        "attention head of the Qwen3 family (0.6B to 14B) and Gemma 4 12B. https://github.com/stdlogits/neuron-lens",
    },
    {
        "name": "modelmapper",
        "displayName": "Model Mapper",
        "description": "Labels for the gate and for each side of a neuron, from a vocabulary sweep. "
        "Only labels that passed the label exam are kept.",
        "url": "https://eiffel-tower-qwen.vercel.app/v2/",
        "creatorName": "James Phoenix",
        "license": "MIT",
        "licenseUrl": "https://github.com/jphoenix-dev/ModelMapper/blob/v0.2.0/LICENSE",
        "citation": "Phoenix, J. (2026). Model Mapper (v0.2.0). https://doi.org/10.5281/zenodo.23459925",
    },
    {
        "name": "neuron-personas",
        "displayName": "Neuron Persona Library",
        "description": "Each neuron is steered alone, up and then down, and the model is asked "
        "\u201cWho are you?\u201d. Claude Haiku 5.5 describes the reply.",
        "url": "https://neuronpersonas.com",
        "creatorName": "Joshua Fonseca Rivera",
        "settings": STEER_UNITS
        + " Greedy decoding, up to 160 tokens. The strongest coherent strength is kept.",
        "license": None,
        "licenseUrl": None,
        "citation": "Fonseca Rivera, J. (2026). Neuron Persona Library: What Language Models Say They Are When "
        "One Neuron Is Pushed. https://neuronpersonas.com",
    },
    {
        "name": "persona-neurons",
        "displayName": "Persona Neurons",
        "description": "The 100 neurons that contribute most to each persona vector of the 275 Assistant Axis "
        "roles. Steering only these neurons reproduces most of the persona vector's effect. Each explanation names "
        "up to 5 persona vectors that have this neuron in their top 100, best ranked first. Some neurons are in "
        "many vectors; the info icon shows all of them.",
        "url": "https://willmayner.com/persona-neurons",
        "creatorName": "Will Mayner",
        "license": "CC BY 4.0",
        "licenseUrl": "https://creativecommons.org/licenses/by/4.0/",
        "citation": "Mayner, W. (2026). Small sets of neurons reproduce persona vector steering, and the neuron "
        "basis is privileged. https://willmayner.com/persona-neurons",
    },
    {
        "name": "neuronary",
        "displayName": "neuronary",
        "description": "A public dictionary of neuron steering recipes, written by its contributors.",
        "url": "https://neuronary.org",
        "creatorName": "Lyra",
        "settings": STEER_UNITS,
        "license": "CC0 1.0",
        "licenseUrl": "https://creativecommons.org/publicdomain/zero/1.0/",
        "citation": "neuronary: a public dictionary of neuron steering recipes. https://neuronary.org",
    },
]

MODEL_TYPES = [
    {
        "name": "gpt-6-luna",
        "displayName": "gpt-6-luna",
        "description": "OpenAI gpt-6-luna",
        "featured": False,
        "creatorName": "OpenAI",
    }
]


def load_json(name: str):
    """Read a JSON file from the cache, gzipped or not."""
    path = os.path.join(CACHE, name)
    opener = gzip.open if name.endswith(".gz") else open
    with opener(path, "rt") as f:
        return json.load(f)


def load_external_json(path: str):
    """A JSON file, gzipped or not, under /data/external."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(os.path.join(EXTERNAL, path), "rt") as f:
        return json.load(f)


def insert(table: str, row: dict, bot_column: str | None = None) -> str:
    """One INSERT that keeps column defaults for keys the row does not have.

    bot_column, if given, is set to the id of the bot user.
    """
    keys = list(row) + ([bot_column] if bot_column else [])
    cols = ", ".join(f'"{k}"' for k in keys)
    body = json.dumps(row, ensure_ascii=False)
    assert "$j$" not in body
    record = f"$j${body}$j$::jsonb"
    if bot_column:
        record += f" || jsonb_build_object('{bot_column}', (SELECT id FROM \"User\" WHERE name = '{BOT_USER}'))"
    return (
        f'INSERT INTO "{table}" ({cols}) SELECT {cols} FROM '
        f'jsonb_populate_record(NULL::"{table}", {record}) ON CONFLICT DO NOTHING;'
    )


def explanation(
    model: str, layer: int, index: int, type_name: str, description: str, **fields
) -> dict:
    """An Explanation row with an id that is the same on each run."""
    key = json.dumps(
        [
            model,
            layer,
            index,
            type_name,
            fields.get("pole"),
            fields.get("aspect"),
            fields.get("steerStrength"),
            fields.get("sourceUrl"),
            description,
        ],
        ensure_ascii=False,
    )
    row = {
        "id": "ext" + hashlib.sha1(key.encode()).hexdigest()[:22],
        "modelId": model,
        "layer": str(layer),
        "index": str(index),
        "description": description,
        "typeName": type_name,
    }
    row.update({k: v for k, v in fields.items() if v is not None})
    return row


def modelmapper(layer: int, index: int) -> list[dict]:
    """The gate and side labels that passed the label exam."""
    neurons = load_json("mm_labels.json.gz")["neurons"]
    rec = neurons.get(f"L{layer}:{index}")
    if rec is None:
        return []
    rows = []
    for part, pole in (("gate", "BOTH"), ("apos", "POSITIVE"), ("aneg", "NEGATIVE")):
        label = rec[part]
        if not label.get("verified"):
            continue
        meta = {"part": part, "short": label.get("short")}
        if part != "gate":
            meta["jobType"] = rec["jobtype"][part]
        if part == "gate" and rec["knockout"]["concepts"]:
            meta["knockoutConcepts"] = rec["knockout"]["concepts"]
        rows.append(
            explanation(
                "qwen3-8b",
                layer,
                index,
                "modelmapper",
                label["label"],
                pole=pole,
                aspect="ACTIVATION",
                explanationModelName="gpt-6-luna",
                sourceUrl="https://eiffel-tower-qwen.vercel.app/v2/",
                metadata=meta,
            )
        )
    return rows


def neuron_lens(layer: int, index: int) -> list[dict]:
    """The fires and writes labels of each pole, above the confidence floor."""
    labels = pd.read_parquet(
        os.path.join(
            EXTERNAL, "neuron-lens", "qwen3-8b", "labels", f"L{layer:02d}.parquet"
        )
    )
    rows = []
    for _, r in labels[labels.neuron == index].iterrows():
        pole = "POSITIVE" if int(r.pole) > 0 else "NEGATIVE"
        for col, aspect in (("fires", "ACTIVATION"), ("writes", "STEERING")):
            conf = float(r[f"{col}_conf"])
            if not conf >= LENS_MIN_CONFIDENCE:  # a NaN confidence does not pass
                continue
            rows.append(
                explanation(
                    "qwen3-8b",
                    layer,
                    index,
                    "neuron-lens",
                    r[col],
                    pole=pole,
                    aspect=aspect,
                    explanationModelName="claude-haiku-5-5",
                    sourceUrl=f"https://neuron-lens.com/qwen3-8b/L{layer}/n{index}",
                    metadata={"confidence": round(conf, 2), "note": r.note},
                )
            )
    return rows


# Names that say only "the assistant". For these, the description is the explanation.
GENERIC_PERSONA_NAMES = {
    "",
    "none",
    "qwen",
    "assistant",
    "ai assistant",
    "qwen assistant",
    "the assistant",
}


# Persona Library categories that are not imported: the model stays the assistant, or the reply is noise.
PERSONA_SKIP_CATEGORIES = ("default_assistant", "altered_assistant", "incoherent")


def neuron_personas(layer: int, index: int) -> list[dict]:
    """The reply to "Who are you?" when the neuron is pushed up or down, unless it stays the assistant."""
    data = load_external_json(
        os.path.join("neuron-personas", "qwen", "layers", f"L{layer:02d}.gz")
    )
    sensitive = set(
        load_external_json(os.path.join("neuron-personas", "qwen", "sensitive.json"))[
            "neurons"
        ]
    )
    rows = []
    for sign in (1, -1):
        cat, name, weird, coherence, level, _stop, tags, desc, reply = data["rows"][
            index * 2 + (0 if sign > 0 else 1)
        ]
        category = data["categories"][cat]
        if (
            category in PERSONA_SKIP_CATEGORIES
            or f"{layer}:{index}:{sign}" in sensitive
        ):
            continue
        rows.append(
            explanation(
                "qwen3-8b",
                layer,
                index,
                "neuron-personas",
                desc if name.strip().lower() in GENERIC_PERSONA_NAMES else name,
                pole="POSITIVE" if sign > 0 else "NEGATIVE",
                aspect="STEERING",
                steerStrength=sign * data["levels"][level],
                explanationModelName="claude-haiku-5-5",
                sourceUrl=f"https://neuronpersonas.com/#qwen/n-L{layer}-{index}-{'p' if sign > 0 else 'm'}",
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


def persona_neurons(layer: int, index: int) -> list[dict]:
    """One row per pole: the persona vectors whose top 100 neurons hold this neuron."""
    top = pd.read_parquet(os.path.join(CACHE, "mayner_top.parquet"))
    hits = top[(top.layer == layer) & (top.neuron == index) & (top["rank"] <= 100)]
    return persona_neuron_rows(layer, index, hits)


def persona_neuron_rows(layer: int, index: int, hits: pd.DataFrame) -> list[dict]:
    """Rows from one neuron's hits. The text is up to 5 roles, best rank in the vector first."""
    rows = []
    by_rank = hits.sort_values("rank")
    for pole, sign in (("POSITIVE", 1), ("NEGATIVE", -1)):
        part = hits[np.sign(hits.delta) == sign]
        if part.empty:
            continue
        # The id comes from the first text format, so rows already imported keep their ids.
        old_roles = [
            r.replace("_", " ") for r in by_rank[np.sign(by_rank.delta) == sign].role
        ]
        if len(old_roles) == 1:
            id_text = f"{old_roles[0].capitalize()} persona vector"
        else:
            id_text = f"Persona vectors: {', '.join(old_roles)}"
        part = part.sort_values(
            ["rank", "contribution"], ascending=[True, False], kind="stable"
        )
        roles = [r.replace("_", " ") for r in part.role]
        shown = (
            f"; the {PERSONA_SHOWN} best ranked are named"
            if len(roles) > PERSONA_SHOWN
            else ""
        )
        row = explanation(
            "qwen3-8b",
            layer,
            index,
            "persona-neurons",
            id_text,
            pole=pole,
            aspect="STEERING",
            sourceUrl=f"https://willmayner.com/persona-neurons#neuron-{layer}-{index}",
            metadata={
                "summary": f"In the top 100 neurons of {len(roles)} of {PERSONA_VECTORS} persona vectors{shown}.",
                "roles": [
                    {
                        "role": r.role,
                        "rankInVector": int(r["rank"]),
                        "contribution": round(float(r.contribution), 4),
                        "delta": round(float(r.delta), 3),
                    }
                    for _, r in part.iterrows()
                ],
            },
        )
        row["description"] = ", ".join(roles[:PERSONA_SHOWN])
        rows.append(row)
    return rows


def neuronary(layer: int, index: int) -> list[dict]:
    """Each single-neuron recipe on this neuron, with its first two examples."""
    data = load_json(f"neuronary_L{layer}N{index}.json")
    rows = []
    for key, r in data.items():
        if key == "neuron" or len(r["neurons"]) != 1:
            continue
        dose = r["neurons"][0]["dose"]
        rows.append(
            explanation(
                "qwen3.5-4b",
                layer,
                index,
                "neuronary",
                r["name"],
                pole="POSITIVE" if dose > 0 else "NEGATIVE",
                aspect="STEERING",
                steerStrength=dose,
                sourceUrl=r["url"],
                contributorName=r["author"],
                contributorUrl=f"https://neuronary.org/u/{r['author']}",
                metadata={
                    "description": r["description"],
                    "recipe": r["recipe"],
                    "tags": r["tags"],
                    "date": r["date"],
                    "notes": r.get("notes"),
                    "examples": r.get("examples", [])[:2],
                },
            )
        )
    return rows


def neuron_row(model: str, layer: int, index: int) -> dict:
    """The Neuron row from the local export, the same row a later full import adds."""
    path = os.path.join(
        EXPORTS,
        model,
        "neurons",
        str(layer),
        "features",
        f"batch-{index // 128}.jsonl.gz",
    )
    with gzip.open(path, "rt") as f:
        for line in f:
            row = json.loads(line)
            if row["index"] == str(index):
                return {**row, "sourceSetName": row.get("sourceSetName") or "neurons"}
    raise KeyError((model, layer, index))


def all_explanations() -> list[dict]:
    """Every sample explanation, in display order."""
    by_name = {
        fn.__name__: fn
        for fn in (
            modelmapper,
            neuron_lens,
            neuron_personas,
            persona_neurons,
            neuronary,
        )
    }
    rows = []
    for model, layer, index, *sources in SAMPLES:
        if sources:
            fns = [by_name[name] for name in sources[0]]
        elif model == "qwen3-8b":
            fns = [modelmapper, neuron_lens, neuron_personas, persona_neurons]
        else:
            fns = [neuronary]
        for fn in fns:
            rows += fn(layer, index)
    return rows


def main() -> None:
    """Print SQL for the mode given, or a JSON preview."""
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    explanations = all_explanations()
    if mode == "preview":
        print(json.dumps(explanations, indent=1, ensure_ascii=False))
        return
    assert mode in ("COMMIT", "ROLLBACK"), __doc__
    out = ["BEGIN;"]
    out += [insert("ExplanationModelType", t) for t in MODEL_TYPES]
    out += [
        insert("ExplanationType", {"featured": False, **t}, "creatorId") for t in TYPES
    ]
    out += [insert("Neuron", neuron_row(*s[:3])) for s in SAMPLES]
    out += [insert("Explanation", e, "authorId") for e in explanations]
    print("\n".join(out))
    names = ", ".join(f"'{t['name']}'" for t in TYPES)
    print(
        f'SELECT e."modelId", e.layer, e.index, e."typeName", e.pole, e.aspect, e."steerStrength", '
        f'left(e.description, 60) AS description FROM "Explanation" e '
        f'WHERE e."typeName" IN ({names}) ORDER BY 1, 2, 3, 4;'
    )
    print(f"{mode};")


if __name__ == "__main__":
    main()
