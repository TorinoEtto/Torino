"""Parquet storage for one scene, including column definitions and provenance."""

import json
import os
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .specification_schema import ENGINE, LEGACY_ENGINE, canonical_feature, upgrade_specification

METADATA_KEY = b"computo.scene"
LEGACY_METADATA_KEY = b"torino.scene"
COORDINATE_FINGERPRINT_KEY = b"computo.coordinates.blake2b128.0p1mm.v1"
LEGACY_FINGERPRINT_KEY = b"torino.coordinates.blake2b128.0p1mm.v1"
POINT_ORDER_KEY = b"computo.coordinates.point_order.v1"
LEGACY_POINT_ORDER_KEY = b"torino.coordinates.point_order.v1"



def read_metadata(table):
    fields = table.schema.metadata or {}
    encoded = fields.get(METADATA_KEY, fields.get(LEGACY_METADATA_KEY))
    if encoded is None:
        raise ValueError("This Parquet file has no CompuTO Features scene metadata.")
    metadata = json.loads(encoded)
    if metadata.get("schema_version") != 1:
        raise ValueError("Unsupported CompuTO Features scene schema version.")
    if METADATA_KEY not in fields:
        metadata["features"] = {name: canonical_feature(spec) for name, spec in metadata["features"].items()}
        dataset = metadata.get("dataset")
        if dataset and "recipe" in dataset:
            dataset["dataset_specification"] = upgrade_specification(dataset.pop("recipe"))
            for change in dataset.get("engine_changes", {}).values():
                if change.get("actual") == LEGACY_ENGINE:
                    change["actual"] = ENGINE
    return metadata


def write_metadata(table, metadata):
    fields = dict(table.schema.metadata or {})
    fields.pop(LEGACY_METADATA_KEY, None)
    if LEGACY_FINGERPRINT_KEY in fields:
        fields.setdefault(COORDINATE_FINGERPRINT_KEY, fields.pop(LEGACY_FINGERPRINT_KEY))
    if LEGACY_POINT_ORDER_KEY in fields:
        fields.setdefault(POINT_ORDER_KEY, fields.pop(LEGACY_POINT_ORDER_KEY))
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
    table = write_metadata(table, read_metadata(table))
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
    if METADATA_KEY not in footer and LEGACY_METADATA_KEY in footer:
        warnings.warn("Legacy scene metadata. Save the scene to migrate it.", FutureWarning, stacklevel=2)
    return write_metadata(table, read_metadata(table))


def export_features(table: pa.Table, columns: Iterable[str]) -> pa.Table:
    """Select computed columns in the supplied order.

    Parameters
    ----------
    table : pyarrow.Table
        Scene or dataset containing stored features.
    columns : iterable of str
        Feature column names.

    Returns
    -------
    pyarrow.Table
        Selected features, source attributes and point geometry when available.
    """
    metadata = read_metadata(table)
    columns = list(columns)
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("Choose at least one feature column without repeating names.")
    missing = [name for name in columns if name not in metadata["features"]]
    if missing:
        raise ValueError(f"Features are missing from the feature store: {', '.join(missing)}. Run compute first.")
    attributes = [name for name in table.column_names if name not in metadata["features"]]
    metadata["features"] = {name: metadata["features"][name] for name in columns}
    return write_metadata(table.select([*attributes, *columns]), metadata)
