"""Load Neuronpedia export files from a local folder into Postgres.

This is the local-file counterpart of export-data.py. The webapp's admin import (/api/admin/import)
reads exports from S3 and also loads activations; use it for a normal import. This script is for
large local exports (millions of rows): it is much faster, and it can load one table, source or
explanation type at a time.

Each batch is copied into a temporary table as raw JSON lines, then inserted with
jsonb_populate_record, so Postgres converts enums, arrays and vectors by the table's own column
types. Rows that are already there are skipped (ON CONFLICT DO NOTHING). Activations are not loaded.

Each batch is rolled back unless --write is given. The database URL comes from the environment
variable that --db-env names (POSTGRES_URL_NON_POOLING by default), and is never printed.

A source is <model>/<source>/ (for example an SAE), or <model>/neurons/<layer>/ for MLP neurons.
Load Neuron rows before the explanations and token lists that refer to them.

Usage:
  uv run --no-project --with 'psycopg[binary]' python load-exports.py neurons \\
      --exports /data/exports --model qwen3-8b --sources all [--only-needed] [--write]
  uv run --no-project --with 'psycopg[binary]' python load-exports.py explanations \\
      --exports /data/exports --model qwen3-8b --sources 9,10 --type-name neuron-lens --write
"""

import argparse
import contextlib
import gzip
import json
import os
import queue
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TextIO

import psycopg

TABLES = {
    "neurons": "Neuron",
    "token-lists": "NeuronTokenList",
    "explanations": "Explanation",
}
FOLDERS = {
    "neurons": "features",
    "token-lists": "token-lists",
    "explanations": "explanations",
}
# Tables whose rows have an id, so --upsert can match them.
UPSERT_KINDS = ("token-lists", "explanations")

# A JSON \u0000 escape, not one after an escaped backslash such as "\\u0000". Postgres rejects the null.
NULL_ESCAPE = re.compile(r"(?<!\\)((?:\\\\)*)\\u0000")


def drop_nulls(line: str) -> str:
    """Replace each JSON null-character escape in a line with a space."""
    return NULL_ESCAPE.sub(r"\1 ", line)


def source_dirs(exports: Path, model: str, sources: str) -> list[tuple[str, Path, bool]]:
    """Return (source id, folder, is MLP neurons) for each source, or for all of them."""
    model_dir = exports / model
    neurons_dir = model_dir / "neurons"
    if not model_dir.is_dir():
        sys.exit(f"no folder for model {model} in {exports}")
    if sources == "all":
        found = []
        if neurons_dir.is_dir():
            layers = [p for p in neurons_dir.iterdir() if p.is_dir()]
            for p in sorted(
                layers, key=lambda p: (not p.name.isdigit(), int(p.name) if p.name.isdigit() else 0, p.name)
            ):
                found.append((p.name, p, True))
        for p in sorted(model_dir.iterdir()):
            if p.is_dir() and p.name != "neurons" and any((p / f).is_dir() for f in FOLDERS.values()):
                found.append((p.name, p, False))
        return found
    found = []
    for name in sources.split(","):
        if (neurons_dir / name).is_dir():
            found.append((name, neurons_dir / name, True))
        elif (model_dir / name).is_dir():
            found.append((name, model_dir / name, False))
        else:
            sys.exit(f"no folder for source {name} of model {model}")
    return found


def batch_files(folder: Path) -> list[Path]:
    """Return every .jsonl.gz file of one folder, as the admin import does: batch-N in order, then the rest."""

    def key(p: Path) -> tuple[int, int, str]:
        m = re.fullmatch(r"batch-(\d+)\.jsonl\.gz", p.name)
        return (0, int(m.group(1)), "") if m else (1, 0, p.name)

    return sorted(folder.glob("*.jsonl.gz"), key=key)


def needed_neurons(source: Path) -> set[str]:
    """Return the neuron indexes in a source that have a token list or an explanation."""
    needed: set[str] = set()
    for folder in ("token-lists", "explanations"):
        for path in batch_files(source / folder):
            with gzip.open(path, "rt") as f:
                for line in f:
                    needed.add(json.loads(line)["index"])
    return needed


def rows(kind: str, sources: list[tuple[str, Path, bool]], only_needed: bool, type_name: str) -> Iterator[str]:
    """Yield the raw JSON line of each row to load."""
    for _name, source, is_neurons in sources:
        needed = needed_neurons(source) if kind == "neurons" and only_needed else None
        for path in batch_files(source / FOLDERS[kind]):
            with gzip.open(path, "rt") as f:
                for line in f:
                    line = drop_nulls(line).strip()
                    if not line:
                        continue
                    if kind == "neurons":
                        row = json.loads(line)
                        if needed is not None and row["index"] not in needed:
                            continue
                        if is_neurons and not row.get("sourceSetName"):
                            row["sourceSetName"] = "neurons"
                            line = json.dumps(row, ensure_ascii=False)
                    if type_name and json.loads(line).get("typeName") != type_name:
                        continue
                    yield line


def table_columns(conn: psycopg.Connection, table: str) -> set[str]:
    """Return the column names of a table."""
    with conn.cursor() as cur:
        cur.execute("SELECT column_name FROM information_schema.columns WHERE table_name = %s", (table,))
        return {r[0] for r in cur.fetchall()}


def insert_sql(table: str, columns: list[str], upsert: bool, has_updated_at: bool) -> str:
    """Return the INSERT that moves the staged JSON rows into the table.

    With upsert, a row with the same id gets the new values, and only rows that change are counted.
    """
    cols = ", ".join(f'"{c}"' for c in columns)
    picked = ", ".join(f'r."{c}"' for c in columns)
    conflict = "ON CONFLICT DO NOTHING"
    if upsert:
        changed = [c for c in columns if c != "id"]
        sets = ", ".join(f'"{c}" = EXCLUDED."{c}"' for c in changed)
        if has_updated_at and "updatedAt" not in changed:
            sets += ', "updatedAt" = now()'
        olds = ", ".join(f't."{c}"' for c in changed)
        news = ", ".join(f'EXCLUDED."{c}"' for c in changed)
        conflict = f"ON CONFLICT (id) DO UPDATE SET {sets} WHERE ({olds}) IS DISTINCT FROM ({news})"
    return (
        f'INSERT INTO "{table}" AS t ({cols}) '
        f'SELECT {picked} FROM _stage s, jsonb_populate_record(NULL::"{table}", s.j) r ' + conflict
    )


def worker(
    url: str,
    sql: str,
    work: queue.Queue,
    log: Callable[[str], None],
    lock: threading.Lock,
    totals: dict,
    write: bool,
) -> None:
    """Insert batches from the queue on one connection until it gets None. Stop the process on error."""
    try:
        with psycopg.connect(url, autocommit=False) as conn:
            while (item := work.get()) is not None:
                number, lines = item
                start = time.time()
                with conn.cursor() as cur:
                    cur.execute("CREATE TEMP TABLE _stage (j jsonb) ON COMMIT DROP")
                    with cur.copy("COPY _stage (j) FROM STDIN") as cp:
                        for line in lines:
                            cp.write_row((line,))
                    cur.execute(sql)
                    inserted = cur.rowcount
                if write:
                    conn.commit()
                else:
                    conn.rollback()
                seconds = max(time.time() - start, 1e-9)
                with lock:
                    totals["rows"] += len(lines)
                    totals["inserted"] += inserted
                    log(f"batch {number}: {len(lines)} rows, {inserted} inserted, {seconds:.1f}s")
    except Exception as e:  # noqa: BLE001
        log(f"ERROR: {type(e).__name__}: {e}")
        os._exit(1)


def main() -> None:
    """Parse arguments and load the rows."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=sorted(TABLES))
    parser.add_argument("--exports", required=True, type=Path, help="the folder that holds <model>/")
    parser.add_argument("--model", required=True)
    parser.add_argument("--sources", required=True, help="comma-separated source ids or layers, or 'all'")
    parser.add_argument("--write", action="store_true", help="commit the rows (otherwise each batch is rolled back)")
    parser.add_argument("--db-env", default="POSTGRES_URL_NON_POOLING", help="environment variable with the URL")
    parser.add_argument("--batch", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip", type=int, default=0, help="skip this many rows first")
    parser.add_argument("--limit", type=int, default=0, help="load at most this many rows")
    parser.add_argument(
        "--only-needed",
        action="store_true",
        help="neurons: load only the rows that have a token list or an explanation in the same source",
    )
    parser.add_argument("--type-name", default="", help="load only rows of this typeName")
    parser.add_argument(
        "--upsert", action="store_true", help="update rows with the same id (token lists, explanations)"
    )
    parser.add_argument("--log", default="", help="also append the log to this file")
    args = parser.parse_args()
    if args.upsert and args.kind not in UPSERT_KINDS:
        parser.error(f"--upsert is only for {', '.join(UPSERT_KINDS)}")
    url = os.environ.get(args.db_env)
    if not url:
        parser.error(f"set {args.db_env} to the database URL")

    with open(args.log, "a") if args.log else contextlib.nullcontext() as log_file:
        load(args, url, log_file)


def load(args: argparse.Namespace, url: str, log_file: TextIO | None) -> None:
    """Load the rows that the arguments select."""

    def log(message: str) -> None:
        stamped = f"{time.strftime('%H:%M:%S')} {message}"
        print(stamped, flush=True)
        if log_file:
            log_file.write(stamped + "\n")
            log_file.flush()

    sources = source_dirs(args.exports, args.model, args.sources)
    source = rows(args.kind, sources, args.only_needed, args.type_name)
    for _ in range(args.skip):
        if next(source, None) is None:
            break
    first = next(source, None)
    if first is None:
        log("no rows to load")
        return

    table = TABLES[args.kind]
    with psycopg.connect(url) as conn:
        existing = table_columns(conn, table)
    # Every line of an export has the same keys, so the first line names the columns.
    columns = [c for c in json.loads(first) if c in existing]
    sql = insert_sql(table, columns, args.upsert, "updatedAt" in existing)
    log(
        f"{args.kind} {args.model} sources={len(sources)} batch={args.batch} workers={args.workers} "
        f"skip={args.skip} limit={args.limit} upsert={args.upsert} write={args.write} -> {table}"
    )

    work: queue.Queue = queue.Queue(maxsize=args.workers * 2)
    lock = threading.Lock()
    totals = {"rows": 0, "inserted": 0}
    threads = [
        threading.Thread(target=worker, args=(url, sql, work, log, lock, totals, args.write), daemon=True)
        for _ in range(args.workers)
    ]
    for t in threads:
        t.start()

    start = time.time()
    lines = [first]
    count = 1
    number = 0
    for line in source:
        if args.limit and count >= args.limit:
            break
        lines.append(line)
        count += 1
        if len(lines) >= args.batch:
            work.put((number, lines))
            number += 1
            lines = []
    if lines:
        work.put((number, lines))
    for _ in threads:
        work.put(None)
    for t in threads:
        t.join()
    seconds = max(time.time() - start, 1e-9)
    verb = "inserted" if args.write else "would insert (rolled back)"
    log(f"done: {totals['rows']} rows, {totals['inserted']} {verb}, {seconds:.0f}s")


if __name__ == "__main__":
    main()
