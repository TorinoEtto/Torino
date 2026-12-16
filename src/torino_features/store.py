"""Parquet storage for one scene, including column definitions and provenance."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq

METADATA_KEY = b"torino.scene"


def read_metadata(table):
    encoded = (table.schema.metadata or {}).get(METADATA_KEY)
    if encoded is None:
        raise ValueError("This Parquet file has no Torino scene metadata.")
    metadata = json.loads(encoded)
    if metadata.get("schema_version") != 1:
        raise ValueError("Unsupported Torino scene schema version.")
    return metadata


def write_metadata(table, metadata):
    fields = dict(table.schema.metadata or {})
    fields[METADATA_KEY] = json.dumps(metadata, ensure_ascii=False, sort_keys=True).encode()
    return table.replace_schema_metadata(fields)


@contextmanager
def atomic_output(output):
    """Stage an output alongside its destination and replace it on success."""
    output = Path(output)
    with NamedTemporaryFile(dir=output.parent, suffix=output.suffix, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(value, output):
    with atomic_output(output) as temporary:
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def save_scene(table, output):
    """Write the scene atomically and retain its schema metadata."""
    read_metadata(table)
    if Path(output).suffix.lower() != ".parquet":
        raise ValueError("The output filename must end in .parquet.")
    with atomic_output(output) as temporary:
        pq.write_table(table, temporary, compression="zstd")


def load_scene(source):
    table = pq.read_table(source)
    read_metadata(table)
    return table


def export_features(table, columns):
    """Select previously computed feature columns, in the supplied order."""
    metadata = read_metadata(table)
    columns = list(columns)
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("Choose at least one feature column without repeating names.")
    missing = [name for name in columns if name not in metadata["features"]]
    if missing:
        raise ValueError(f"Features are not cached: {', '.join(missing)}. Run compute first.")
    attributes = [name for name in table.column_names if name not in metadata["features"]]
    metadata["features"] = {name: metadata["features"][name] for name in columns}
    return write_metadata(table.select([*attributes, *columns]), metadata)
