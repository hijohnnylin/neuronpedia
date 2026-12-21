"""Turn one source of a SAEDashboard export into feature dashboard files, and optionally upload them to R2.

A source set with SourceSet.externalDashboardsFormat "feature" keeps its Activation rows out of the
database: the webapp reads each feature's dashboard from these files instead (see
apps/webapp/lib/utils/neuron-dashboards.ts). For an export source directory

  <exports>/<model>/<source id>/{features,activations}/batch-N.jsonl.gz

this writes

  <out>/features/<source id>.json.gz   one gzip member per feature, in index order
  <out>/features/<source id>.idx       N + 1 byte offsets, little-endian uint64

where member n is the record {"v", "source", "index", "neuron", "activations"} of feature n. The
Neuron and Explanation rows still go to the database as usual; only the activations are not imported.

Usage:
  python convert_export_to_files.py EXPORT_SOURCE_DIR OUT_DIR [--upload R2_PREFIX]

R2_PREFIX is the key of the source set's folder, eg neuron-dashboards/v2/gemma-2-2b/openaudit-plt-16k,
which the dashboards worker serves at https://dashboards.neuronpedia.org/v2/gemma-2-2b/openaudit-plt-16k.
Uploading needs R2_S3_ENDPOINT, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY.
"""

import argparse
import glob
import gzip
import json
import os
import struct
import sys

FORMAT_VERSION = 1
BUCKET = "neuronpedia"

# Neuron fields the dashboard reads. The rest of the row (ids, vector, creator) stays in the database.
NEURON_FIELDS = [
    "maxActApprox",
    "pos_str",
    "pos_values",
    "neg_str",
    "neg_values",
    "frac_nonzero",
    "freq_hist_data_bar_values",
    "freq_hist_data_bar_heights",
    "logits_hist_data_bar_heights",
    "logits_hist_data_bar_values",
    "neuron_alignment_indices",
    "neuron_alignment_values",
    "neuron_alignment_l1",
    "correlated_neurons_indices",
    "correlated_neurons_pearson",
    "correlated_neurons_l1",
    "correlated_features_indices",
    "correlated_features_pearson",
    "correlated_features_l1",
    "decoder_weights_dist",
]

# Activation fields the path or the database already gives, or that the webapp never reads from a file.
ACTIVATION_DROP = {"modelId", "layer", "index", "creatorId", "createdAt"}


def read_jsonl_gz(path):
    """Yield the rows of a gzipped JSON lines file."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def batch_files(source_dir, kind):
    """The batch files of one kind (features or activations), in batch order."""
    files = glob.glob(os.path.join(source_dir, kind, "batch-*.jsonl.gz"))
    return sorted(files, key=lambda p: int(os.path.basename(p).split("-")[1].split(".")[0]))


def neuron_fields(row):
    """The dashboard fields of a Neuron row."""
    return {k: row[k] for k in NEURON_FIELDS if k in row and row[k] is not None}


def activation_fields(row):
    """An Activation row without the ids that the path gives, and without empty optional fields."""
    out = {}
    for k, v in row.items():
        if k in ACTIVATION_DROP or v is None or v == []:
            continue
        out[k] = v
    return out


def convert(source_dir, out_dir):
    """Write the .json.gz and .idx files for one source. Returns (source id, feature count, byte size)."""
    with open(os.path.join(source_dir, "source.jsonl"), encoding="utf-8") as f:
        source = json.loads(f.readline())["id"]
    neurons = {}
    for path in batch_files(source_dir, "features"):
        for row in read_jsonl_gz(path):
            neurons[int(row["index"])] = neuron_fields(row)
    n = len(neurons)
    if sorted(neurons) != list(range(n)):
        raise SystemExit(f"{source}: feature indexes are not 0 .. {n - 1}")

    activations = {i: [] for i in range(n)}
    for path in batch_files(source_dir, "activations"):
        for row in read_jsonl_gz(path):
            activations[int(row["index"])].append(activation_fields(row))

    os.makedirs(os.path.join(out_dir, "features"), exist_ok=True)
    stem = os.path.join(out_dir, "features", source)
    offsets = [0]
    with open(f"{stem}.json.gz.tmp", "wb") as out:
        for i in range(n):
            rows = sorted(activations.pop(i), key=lambda a: -(a.get("maxValue") or 0))
            record = {"v": FORMAT_VERSION, "source": source, "index": i, "neuron": neurons[i], "activations": rows}
            member = gzip.compress(json.dumps(record, separators=(",", ":")).encode("utf-8"), compresslevel=6)
            out.write(member)
            offsets.append(offsets[-1] + len(member))
    with open(f"{stem}.idx.tmp", "wb") as out:
        out.write(struct.pack(f"<{len(offsets)}Q", *offsets))
    os.replace(f"{stem}.json.gz.tmp", f"{stem}.json.gz")
    os.replace(f"{stem}.idx.tmp", f"{stem}.idx")
    return source, n, offsets[-1]


def check(out_dir, source, source_dir, samples=(0, 1)):
    """Read a few records back through the offsets and compare them with the export rows."""
    stem = os.path.join(out_dir, "features", source)
    with open(f"{stem}.idx", "rb") as f:
        raw = f.read()
    offsets = struct.unpack(f"<{len(raw) // 8}Q", raw)
    n = len(offsets) - 1
    picks = sorted({i % n for i in samples} | {n - 1})
    expected = {i: 0 for i in picks}
    for path in batch_files(source_dir, "activations"):
        for row in read_jsonl_gz(path):
            if int(row["index"]) in expected:
                expected[int(row["index"])] += 1
    with open(f"{stem}.json.gz", "rb") as f:
        for i in picks:
            f.seek(offsets[i])
            record = json.loads(gzip.decompress(f.read(offsets[i + 1] - offsets[i])))
            if record["index"] != i or record["source"] != source:
                raise SystemExit(f"{source}: member {i} holds {record['source']}/{record['index']}")
            if len(record["activations"]) != expected[i]:
                raise SystemExit(f"{source}/{i}: {len(record['activations'])} activations, export has {expected[i]}")
    return picks


def upload(out_dir, source, prefix):
    """Upload the two files of one source under prefix/features/."""
    import boto3  # only needed for uploads

    client = boto3.client(
        "s3",
        endpoint_url=os.environ["R2_S3_ENDPOINT"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )
    for ext, content_type in ((".idx", "application/octet-stream"), (".json.gz", "application/octet-stream")):
        path = os.path.join(out_dir, "features", source + ext)
        key = f"{prefix.rstrip('/')}/features/{source}{ext}"
        client.upload_file(path, BUCKET, key, ExtraArgs={"ContentType": content_type})


def main():
    """Convert one export source, check it, and upload it if asked."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--upload", metavar="R2_PREFIX")
    args = parser.parse_args()
    source, n, size = convert(args.source_dir, args.out_dir)
    picks = check(args.out_dir, source, args.source_dir)
    print(f"{source}: {n} features, {size / 1e6:.1f} MB, checked {picks}", flush=True)
    if args.upload:
        upload(args.out_dir, source, args.upload)
        print(f"{source}: uploaded to {args.upload}/features/", flush=True)


if __name__ == "__main__":
    sys.exit(main())
