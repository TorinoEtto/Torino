"""Define and reproduce the ordered model columns of a dataset."""

from collections.abc import Callable, Iterable
import json
from pathlib import Path
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from scipy.spatial import cKDTree

from .compute import REFERENCE_ENGINE, Neighborhood, compute_requests, describe_request
from .derived import derive_feature
from .overlap import attach_fingerprint
from .feature_groups import column_group, same_definition, with_group
from .specification_schema import SPECIFICATION_VERSION, upgrade_specification
from .store import feature_field, read_metadata, save_json, write_metadata

COORDINATES = ("x", "y", "z")

SAMPLE_SIZE = 8192
SAMPLE_SEED = 0


def _scalar_token(value):
    if type(value) not in (str, int, float, bool) or (
        type(value) is float and not np.isfinite(value)
    ):
        raise ValueError("Label values must be finite JSON scalars or strings.")
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _mapping(spec):
    if not isinstance(spec, dict) or not isinstance(spec.get("field"), str) or not spec["field"]:
        raise ValueError("A label mapping requires a nonempty field name.")
    entries = spec.get("mapping")
    if not isinstance(entries, list) or not entries:
        raise ValueError("A label mapping requires an array of value/class entries.")
    mapping = {}
    for entry in entries:
        if not isinstance(entry, dict) or not {"value", "class"} <= entry.keys():
            raise ValueError("Each mapping entry requires a raw value and a canonical class.")
        token = _scalar_token(entry["value"])
        label = entry["class"]
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValueError("Each class must be a nonempty string or null (ignored).")
        if token in mapping:
            raise ValueError(f"Duplicate raw label in mapping: {token}.")
        mapping[token] = label
    return mapping


def _label_classes(labels):
    if labels is None:
        return set()
    default = _mapping(labels)
    scenes = labels.get("scenes", {})
    if not isinstance(scenes, dict):
        raise ValueError("The scene label overrides must be an object keyed by scene ID or filename.")
    mappings = [default, *(_mapping(spec) for spec in scenes.values())]
    classes = {name for name in mappings[0].values() if name is not None}
    if not classes:
        raise ValueError("Define at least one class in the default label map.")
    for mapping in mappings[1:]:
        unknown = set(mapping.values()) - classes - {None}
        if unknown:
            raise ValueError(f"Scene mappings contain undeclared classes: {', '.join(sorted(unknown))}.")
    return classes


def _field(table, name):
    if name in table.column_names:
        return name
    candidate = f"attr__{name}"
    if candidate in table.column_names:
        return candidate
    raise ValueError(f"Missing field {name!r}.")


def _values(column):
    return column.to_numpy().astype(np.float64, copy=False)


def _column_type(table, name):
    dtype = table.schema.field(name).type
    if str(dtype) not in (
        "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
        "float", "double", "bool",
    ):
        raise ValueError(f"Model column {name!r} must be a numeric scalar.")
    return str(dtype)


def _feature_request(definition):
    support = definition["parameters"].get("plane_support") if definition["feature"] == "offset" else None
    return (
        definition["feature"], Neighborhood(**definition["neighborhood"]) if definition["neighborhood"] else None,
        Neighborhood(**support) if support else None,
    )


def validate_specification(specification):
    specification = upgrade_specification(specification)
    if not isinstance(specification, dict) or specification.get("specification_version") != SPECIFICATION_VERSION:
        raise ValueError("Unsupported dataset specification version.")
    columns = specification["columns"]
    if not isinstance(columns, list) or not all(
        isinstance(entry, dict) and isinstance(entry.get("name"), str)
        and isinstance(entry.get("type"), str) for entry in columns
    ):
        raise ValueError("Recipe columns must be an ordered list of names and types.")
    names = [entry["name"] for entry in columns]
    if not names or len(set(names)) != len(names) or set(names) & {"point_id", "label"}:
        raise ValueError("Recipe model columns must have unique, non-reserved names.")
    features = specification["features"]
    if not isinstance(features, dict) or not features or not set(features) <= set(names):
        raise ValueError("The specification must define the selected feature columns.")
    _label_classes(specification["labels"])
    for column in columns:
        name = column["name"]
        if name not in features and name not in COORDINATES and not name.startswith("attr__"):
            raise ValueError(f"Column {name!r} is neither a feature, a coordinate nor a source attribute.")
        pa.type_for_alias(column["type"])
        expected_group = with_group(features[name])["group"] if name in features else column_group(name)
        if "group" not in column or column["group"] != expected_group:
            raise ValueError(f"Column {name!r} has an inconsistent feature group.")
        parameters = column.get("z_score_standardisation")
        if parameters is not None and (
            name not in features or column["type"] not in ("float", "double")
            or not np.isfinite(parameters["mean"]) or not np.isfinite(parameters["scale"])
            or parameters["scale"] <= 0
        ):
            raise ValueError(f"Invalid z-score standardisation for {name!r}.")
    return specification


def load_dataset_specification(path: str | Path) -> dict:
    """Read and validate a JSON dataset specification.

    Parameters
    ----------
    path : str or pathlib.Path
        Current or legacy specification file.

    Returns
    -------
    dict
        Canonical field names with the original model column order.
    """
    specification = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    result = validate_specification(specification)
    if result is not specification:
        warnings.warn("Legacy dataset specification format. Save the specification to migrate it.", FutureWarning,
                      stacklevel=2)
    return result


def save_dataset_specification(specification: dict, path: str | Path) -> None:
    """Validate a specification and write JSON atomically.

    Parameters
    ----------
    specification : dict
        Dataset specification, optionally using legacy keys.
    path : str or pathlib.Path
        Output JSON path.
    """
    save_json(validate_specification(specification), path)


def create_dataset_specification(
    table: pa.Table, features: Iterable[str], *, attributes: Iterable[str] = (),
    coordinates: bool = False, labels: dict | None = None, z_score_standardisation: bool = False,
) -> dict:
    """Define reproducible model columns from a training scene.

    Parameters
    ----------
    table : pyarrow.Table
        Feature store for the training scene.
    features, attributes : iterable of str
        Ordered computed features and source attributes, respectively.
    coordinates : bool
        Include the original XYZ as model columns.
    labels : dict, optional
        Source fields and canonical class mappings.
    z_score_standardisation : bool
        Fit feature means and population standard deviations on finite
        training values. Transformed values are dimensionless.

    Returns
    -------
    dict
        Ordered model columns, feature definitions and fitted parameters.
    """
    metadata = read_metadata(table)
    if "dataset" in metadata:
        raise ValueError("Create a specification from a computed scene before applying transformations.")
    features = list(features)
    if not features or len(set(features)) != len(features):
        raise ValueError("Choose distinct stored features for the specification.")
    missing = set(features) - metadata["features"].keys()
    if missing:
        raise ValueError(f"Compute these features before creating the specification: {', '.join(sorted(missing))}.")
    attributes = [_field(table, name) for name in attributes]
    if any(not name.startswith("attr__") for name in attributes):
        raise ValueError("Choose source attributes separately from features and coordinates.")
    names = [*features, *(COORDINATES if coordinates else ()), *attributes]
    definitions = {name: with_group(metadata["features"][name]) for name in features}
    columns = [
        {"name": name, "type": _column_type(table, name),
         "group": definitions[name]["group"] if name in definitions else column_group(name)}
        for name in names
    ]
    if z_score_standardisation:
        for column in columns[:len(features)]:
            name = column["name"]
            values = _values(table[name])
            values = values[np.isfinite(values)]
            if not len(values):
                raise ValueError(f"Cannot fit z-score standardisation for {name!r}: no valid values.")
            if column["type"] != "float":
                column["type"] = "double"
            column["z_score_standardisation"] = {"mean": float(values.mean()), "scale": float(values.std()) or 1.0}

    units = {metadata.get("coordinate_unit")}
    for definition in definitions.values():
        units.add((definition["neighborhood"] or {}).get("unit"))
        units.add(definition["parameters"].get("plane_support", {}).get("unit"))
    units.discard(None)
    if len(units) > 1:
        raise ValueError("The selected features declare conflicting coordinate units.")
    specification = validate_specification({
        "specification_version": SPECIFICATION_VERSION,
        "columns": columns,
        "features": definitions,
        "coordinate_unit": next(iter(units), None),
        "labels": labels,
    })
    if labels is not None:
        _encode_labels(table, labels, metadata)
    return specification


def _label_spec(labels, metadata):
    spec = labels.get("scenes", {}).get(metadata["scene_id"])
    if spec is None:
        spec = labels.get("scenes", {}).get(metadata["source_name"], labels)
    return spec


def _encode_labels(table, labels, metadata):
    spec = _label_spec(labels, metadata)
    field = _field(table, spec["field"])
    mapping = _mapping(spec)
    encoded_chunks, unknown = [], set()
    for chunk in table[field].dictionary_encode().chunks:
        tokens = [_scalar_token(value) for value in chunk.dictionary.to_pylist()]
        unknown.update(set(tokens) - mapping.keys())
        vocabulary = pa.array([mapping.get(token) for token in tokens], type=pa.string())
        encoded_chunks.append(pc.take(vocabulary, chunk.indices))
    if unknown:
        raise ValueError(f"Unmapped labels in {field!r}: {', '.join(sorted(unknown)[:10])}.")
    return pa.chunked_array(encoded_chunks, type=pa.string()), field


def class_raw_values(spec, observed=None):
    """Keep the original typed values associated with each canonical class."""
    tokens = None if observed is None else {_scalar_token(value) for value in observed if value is not None}
    result = {}
    for entry in spec["mapping"]:
        raw, name = entry["value"], entry["class"]
        if name is not None and (tokens is None or _scalar_token(raw) in tokens):
            result.setdefault(name, []).append(raw)
    return result


def positions(table):
    return np.column_stack([table[name].to_numpy() for name in COORDINATES])


def sample_indices(size):
    if size <= SAMPLE_SIZE:
        return np.arange(size)
    return np.sort(np.random.default_rng(SAMPLE_SEED).choice(size, SAMPLE_SIZE, replace=False))


def point_spacing(table):
    if table.num_rows < 2:
        return None
    points = positions(table)
    distances, _ = cKDTree(points).query(points[sample_indices(len(points))], k=2)
    return float(np.median(distances[:, 1]))


def _uses_legacy_engine(definition):
    return definition["engine"] == "jakteristics" or any(
        _uses_legacy_engine(spec) for spec in definition.get("dependencies", {}).values()
    )


def matches_engine_migration(actual, expected):
    """Recognize the legacy engine change while keeping the feature contract intact."""
    if actual is None or not _uses_legacy_engine(expected):
        return False
    expected_dependencies = expected.get("dependencies")
    actual_dependencies = actual.get("dependencies")
    if expected_dependencies is not None:
        if actual_dependencies is None or actual_dependencies.keys() != expected_dependencies.keys():
            return False
        for name, spec in expected_dependencies.items():
            computed = actual_dependencies[name]
            if not (same_definition(computed, spec) or matches_engine_migration(computed, spec)):
                return False
    elif actual_dependencies is not None:
        return False
    normalized = dict(expected)
    if expected["engine"] == "jakteristics":
        if actual["engine"] != REFERENCE_ENGINE:
            return False
        normalized.update(engine=REFERENCE_ENGINE, engine_version=actual["engine_version"], versions=actual["versions"])
        normalized["parameters"] = {
            key: value for key, value in expected["parameters"].items()
            if key not in {"adapter_version", "neighbor_cap", "normal_repair"}
        }
    if expected_dependencies is not None:
        normalized["dependencies"] = actual_dependencies
    return same_definition(actual, normalized)


def engine_change_message(name, change):
    return f"Engine changed for {name}: {change['expected']} → {change['actual']} (recomputed with CompuTO Features)."


def build_dataset(
    table: pa.Table, specification: dict, *, unlabeled: bool = False, workers: int | None = None,
    progress: Callable[[int, int], None] | None = None, cancelled: Callable[[], bool] | None = None,
) -> pa.Table:
    """Build the declared model columns for a source scene.

    Parameters
    ----------
    table : pyarrow.Table
        Source scene or feature store.
    specification : dict
        Dataset specification with column order, units and feature definitions.
    unlabeled : bool
        Emit null labels when the specification declares a label column.
    workers : int, optional
        CPU workers used when features must be computed.
    progress, cancelled : callable, optional
        Receive completed and total rows, or return True to cancel.

    Returns
    -------
    pyarrow.Table
        Dataset with the declared ordering and portable overlap fingerprints.
    """
    specification = validate_specification(specification)
    metadata = read_metadata(table)
    if "dataset" in metadata:
        raise ValueError("Build the dataset from a source scene or an untransformed feature store.")
    if specification["coordinate_unit"] and metadata.get("coordinate_unit") and (
        specification["coordinate_unit"] != metadata["coordinate_unit"]
    ):
        raise ValueError("Scene and specification coordinate units differ.")
    definitions = specification["features"]
    pending = dict(definitions)
    derived = {}
    for name, definition in definitions.items():
        if "dependencies" in definition and (name not in metadata["features"] or _uses_legacy_engine(definition)):
            derived[name] = definition
            del pending[name]
            for dependency, spec in definition["dependencies"].items():
                if "dependencies" in spec or not same_definition(pending.get(dependency, spec), spec):
                    raise ValueError(f"Inconsistent base feature definition for {dependency!r}.")
                pending[dependency] = spec
    discard = [
        name for name, definition in {**pending, **derived}.items()
        if _uses_legacy_engine(definition) and name in metadata["features"]
    ]
    if discard:
        for name in discard:
            del metadata["features"][name]
        table = write_metadata(table.drop(discard), metadata)
    requests = []
    for expected_name, expected_definition in pending.items():
        cached = metadata["features"].get(expected_name)
        if cached is not None:
            if not same_definition(cached, expected_definition) or expected_name not in table.column_names:
                raise ValueError(f"Stored feature definition differs from the specification for {expected_name!r}.")
            continue
        request = _feature_request(expected_definition)
        actual_name, actual_definition, _ = describe_request(*request, metadata.get("coordinate_unit"))
        if actual_name != expected_name or not (
            same_definition(actual_definition, expected_definition)
            or matches_engine_migration(actual_definition, expected_definition)
        ):
            raise ValueError(f"Installed engine or scale differs from the specification for {expected_name!r}.")
        requests.append(request)
    if requests:
        table = compute_requests(table, requests, storage_dtype="float64", workers=workers,
                                 progress=progress, cancelled=cancelled)
    for name, definition in derived.items():
        parameters = definition["parameters"]
        source = definition["dependencies"][parameters["source_columns"][0]]
        scale = Neighborhood(**definition["neighborhood"]) if source["neighborhood"] is None else None
        table = derive_feature(
            table, parameters["operation"], parameters["source_columns"], neighborhood=scale, storage_dtype="float64",
            progress=progress, cancelled=cancelled,
        )
        actual = read_metadata(table)["features"].get(name)
        if not (same_definition(actual, definition) or matches_engine_migration(actual, definition)):
            raise ValueError(f"Computed derived feature does not match specification for {name!r}.")
    output = {"point_id": table["point_id"]}
    for column in specification["columns"]:
        name = column["name"]
        if name not in table.column_names:
            raise ValueError(f"Missing model column {name!r}.")
        array = table[name]
        standard = column.get("z_score_standardisation")
        if standard is not None:
            _column_type(table, name)
            values = (_values(array) - standard["mean"]) / standard["scale"]
            array = pa.array(values, mask=~np.isfinite(values))
        expected_type = pa.type_for_alias(column["type"])
        if array.type != expected_type:
            if name in definitions and pa.types.is_floating(array.type) and pa.types.is_floating(expected_type):
                values = _values(array).astype(expected_type.to_pandas_dtype())
                array = pa.array(values, mask=~np.isfinite(values))
            else:
                raise ValueError(f"Model column {name!r} has type {array.type}, expected {column['type']}.")
        output[name] = array
    field = None
    raw_labels = {}
    label_mode = "none"
    if specification["labels"] is not None:
        if unlabeled:
            output["label"] = pa.nulls(table.num_rows, type=pa.string())
            label_mode = "unlabeled"
        else:
            output["label"], field = _encode_labels(table, specification["labels"], metadata)
            raw_labels = class_raw_values(_label_spec(specification["labels"], metadata), table[field].unique().to_pylist())
            label_mode = "labeled"
    if cancelled is not None and cancelled():
        raise InterruptedError("Recipe application cancelled.")
    results = read_metadata(table)["features"]
    metadata["features"] = {
        name: with_group(results[name]) for name in definitions
    }
    replacements = {
        name: {"expected": "jakteristics", "actual": REFERENCE_ENGINE}
        for name in definitions if _uses_legacy_engine(definitions[name])
    }
    metadata["coordinate_unit"] = specification["coordinate_unit"] or metadata.get("coordinate_unit")
    metadata["dataset"] = {
        "dataset_specification": specification, "label_mode": label_mode, "source_label_field": field,
        "median_point_spacing": point_spacing(table), "spacing_sample_size": min(table.num_rows, SAMPLE_SIZE),
        "sample_seed": SAMPLE_SEED, "class_raw_values": raw_labels,
    }
    if replacements:
        metadata["dataset"]["engine_changes"] = replacements
    schema = pa.schema([
        feature_field(name, values.type) if name in definitions else pa.field(name, values.type)
        for name, values in output.items()
    ])
    dataset = write_metadata(pa.table(output, schema=schema), metadata)
    return attach_fingerprint(dataset, positions(table), metadata["coordinate_unit"])
