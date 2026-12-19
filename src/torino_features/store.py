"""Parquet storage for one scene, including column definitions and provenance."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

METADATA_KEY = b"torino.scene"
COORDINATE_FINGERPRINT_KEY = b"torino.coordinates.blake2b128.0p1mm.v1"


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


def feature_field(name, dtype):
    return pa.field(name, dtype, metadata={b"storage_dtype": str(np.dtype(dtype.to_pandas_dtype())).encode()})


def store_feature_column(table, name, values, dtype):
    with np.errstate(over="ignore", invalid="ignore"):
        values = values.astype(dtype.to_pandas_dtype(), copy=False)
    return table.append_column(feature_field(name, dtype), pa.array(values, mask=~np.isfinite(values)))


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
        if COORDINATE_FINGERPRINT_KEY in (table.schema.metadata or {}):
            # Persist Arrow field metadata without duplicating coordinate fingerprints.
            schema_only = table.replace_schema_metadata({
                key: value for key, value in table.schema.metadata.items() if key != COORDINATE_FINGERPRINT_KEY
            })
            with pq.ParquetWriter(temporary, schema_only.schema, compression="zstd") as writer:
                writer.add_key_value_metadata(table.schema.metadata)
                writer.write_table(schema_only)
        else:
            pq.write_table(table, temporary, compression="zstd")


def load_scene(source):
    with pq.ParquetFile(source) as parquet:
        table = parquet.read()
        footer = {key: value for key, value in (parquet.metadata.metadata or {}).items() if key != b"ARROW:schema"}
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **footer})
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
