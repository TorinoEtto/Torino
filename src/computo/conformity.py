"""Check dataset structure, domain warnings, and overlap between splits."""

from math import isfinite
import re

import numpy as np
import pyarrow as pa
from pyproj import CRS
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp

from .specification import (
    COORDINATES, _label_classes, _scalar_token, engine_change_message, matches_engine_migration,
    positions, sample_indices, validate_specification,
)
from .store import read_metadata
from .feature_groups import column_group, same_definition, with_group
from .overlap import STEP_M, matching_rows, read_fingerprint


def _layout(table):
    return [(field.name, str(field.type)) for field in table.schema]


def _expected_layout(specification):
    layout = [("point_id", "int64"), *((entry["name"], entry["type"]) for entry in specification["columns"])]
    if specification["labels"] is not None:
        layout.append(("label", "string"))
    return layout


def _check_labels(table, specification, metadata, report):
    labels = specification["labels"]
    if labels is None:
        report["skipped"].append("Class validation: the specification has no label column.")
        return
    if "label" not in table.column_names or str(table["label"].type) != "string":
        return
    dataset = metadata.get("dataset", {})
    if dataset.get("label_mode") == "unlabeled":
        if table["label"].null_count != table.num_rows:
            report["errors"].append("An unlabeled dataset contains non-null labels.")
        report["skipped"].append("Class validation: the dataset was explicitly built in unlabeled mode.")
        return
    if dataset.get("label_mode") != "labeled":
        report["errors"].append("The dataset has no valid label mode.")
        return
    expected_spec = labels.get("scenes", {}).get(metadata["scene_id"])
    if expected_spec is None:
        expected_spec = labels.get("scenes", {}).get(metadata["source_name"], labels)
    field = expected_spec["field"]
    if dataset.get("source_label_field") not in {field, f"attr__{field}"}:
        report["errors"].append("The source label field differs from the scene mapping.")
    expected = _label_classes(labels)
    observed = set(table["label"].unique().to_pylist()) - {None}
    report["label_null_fraction"] = table["label"].null_count / table.num_rows if table.num_rows else None
    unknown, missing = observed - expected, expected - observed
    if unknown:
        report["errors"].append(f"Unknown classes: {', '.join(sorted(unknown))}.")
    if missing:
        report["warnings"].append(f"Expected classes absent: {', '.join(sorted(missing))}.")
    numeric = {}
    for spec in (labels, *labels.get("scenes", {}).values()):
        for entry in spec["mapping"]:
            value = entry["value"]
            if type(value) is int or (isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value)):
                numeric.setdefault(int(value), set()).add(_scalar_token(value))
    for tokens in numeric.values():
        if len(tokens) > 1:
            report["warnings"].append(
                f"Similar raw labels kept as distinct values: {', '.join(sorted(tokens))}."
            )


def _comparable_specification(specification, strict_storage):
    if strict_storage or not specification:
        return specification
    return {
        **specification,
        "columns": [
            {**column, "type": "floating"} if column["name"] in specification["features"] and
            column["type"] in ("float", "double") else column
            for column in specification["columns"]
        ],
    }


def _check_one(table, specification, missing_threshold, strict_storage):
    metadata = read_metadata(table)
    report = {"scene_id": metadata["scene_id"], "errors": [], "warnings": [], "skipped": []}
    if not table.num_rows:
        report["errors"].append("The dataset is empty.")
    layout, expected_layout = _layout(table), _expected_layout(specification)
    if [name for name, _ in layout] != [name for name, _ in expected_layout] or any(
        actual != expected and (
            strict_storage or name not in specification["features"]
            or not all(dtype in ("float", "double") for dtype in (actual, expected))
        ) for (name, actual), (_, expected) in zip(layout, expected_layout)
    ):
        report["errors"].append("Dataset column names, order or types differ from the specification.")
    definitions = metadata.get("features", {})
    mismatched = definitions.keys() != specification["features"].keys()
    for name, expected in specification["features"].items():
        actual = definitions.get(name)
        if same_definition(actual, expected):
            continue
        if matches_engine_migration(actual, expected):
            report["warnings"].append(engine_change_message(name, {
                "expected": "jakteristics", "actual": "computo.scipy_ckdtree",
            }))
        else:
            mismatched = True
    if mismatched:
        report["errors"].append("Feature definitions differ from the specification, including scales or engine.")
    if specification["coordinate_unit"] and metadata.get("coordinate_unit") != specification["coordinate_unit"]:
        report["errors"].append("Dataset coordinate unit differs from the specification.")
    embedded = metadata.get("dataset", {}).get("dataset_specification")
    if _comparable_specification(embedded, strict_storage) != _comparable_specification(specification, strict_storage):
        report["errors"].append("Embedded specification differs from the expected specification.")
    _check_labels(table, specification, metadata, report)

    missing_values = {}
    for column in specification["columns"]:
        name = column["name"]
        if name not in table.column_names or not str(table[name].type) in ("double", "float", "int8", "int16", "int32", "int64",
                                         "uint8", "uint16", "uint32", "uint64", "bool") or not table.num_rows:
            continue
        fraction = float(np.mean(~np.isfinite(table[name].to_numpy().astype("float64"))))
        missing_values[name] = fraction
        if fraction > missing_threshold:
            report["warnings"].append(f"{name} has {fraction:.1%} missing or non-finite values.")
    report["missing_fraction"] = missing_values

    positions_as_inputs = [name for name, _ in _expected_layout(specification) if name in COORDINATES]
    if positions_as_inputs:
        report["warnings"].append("Raw coordinates are model inputs. A model may learn locations.")
    radiometric = []
    for column in specification["columns"]:
        name = column["name"]
        feature = specification["features"].get(name)
        group = with_group(feature)["group"] if feature else column_group(name)
        if group == "radiometric":
            radiometric.append(name)
    if radiometric:
        report["warnings"].append(
            "Radiometric model inputs depend on lighting, sensor and surface conditions. "
            f"Validate transfer to other sites: {', '.join(radiometric)}."
        )
    spacing = metadata.get("dataset", {}).get("median_point_spacing")
    report["median_point_spacing"] = spacing
    if spacing is not None:
        for name, feature in specification["features"].items():
            support = feature["parameters"].get("plane_support", feature["neighborhood"])
            scales = (feature["neighborhood"], support) if support != feature["neighborhood"] else (support,)
            for scale in scales:
                if scale is not None and scale["kind"] == "radius" and float(scale["value"]) < spacing:
                    report["warnings"].append(f"{name}: radius {scale['value']} is below median point spacing.")
    else:
        report["skipped"].append("Point-spacing comparison requires at least two source points.")
    return report


def matching_geometry(dataset, source=None):
    """Get full coordinates in dataset order from the dataset or its verified source."""
    if source is None:
        return positions(dataset) if all(name in dataset.column_names for name in COORDINATES) else None
    dataset_metadata, source_metadata = read_metadata(dataset), read_metadata(source)
    if any(dataset_metadata[key] != source_metadata[key] for key in ("scene_id", "source_sha256")):
        raise ValueError("The supplied geometry does not match the dataset's source scene.")
    source_ids = source["point_id"].to_numpy()
    dataset_ids = dataset["point_id"].to_numpy()
    if not np.array_equal(source_ids, dataset_ids):
        order = np.argsort(source_ids)
        selected = np.searchsorted(source_ids, dataset_ids, sorter=order)
        if np.any(selected >= len(order)) or not np.array_equal(source_ids[order[selected]], dataset_ids):
            raise ValueError("The geometry does not contain every dataset point ID.")
        return positions(source)[order[selected]]
    return positions(source)


def _shared_frame(left, right, asserted):
    left_unit, right_unit = left.get("coordinate_unit"), right.get("coordinate_unit")
    if left_unit and right_unit and left_unit != right_unit:
        return False
    left_crs, right_crs = left.get("crs_wkt"), right.get("crs_wkt")
    if left_crs and right_crs:
        a, b = CRS.from_wkt(left_crs), CRS.from_wkt(right_crs)
        return a.equals(b) and (a.is_projected or a.is_geocentric or asserted)
    left_frame, right_frame = left.get("coordinate_frame"), right.get("coordinate_frame")
    if left_frame and right_frame:
        return left_frame == right_frame
    return asserted


def _check_overlap(table, against, report, left_geometry, right_geometry, tolerance, shared_frame, strict):
    findings = report["errors" if strict else "warnings"]
    left, right = read_metadata(table), read_metadata(against)
    same_source = left["source_sha256"] == right["source_sha256"]
    left_ids, right_ids = table["point_id"].to_numpy(), against["point_id"].to_numpy()
    overlap = np.intersect1d(left_ids, right_ids) if same_source else np.empty(0, dtype=np.int64)
    if same_source:
        if len(overlap):
            report["errors"].append(f"Leakage: {len(overlap):,} point IDs from one source occur in both datasets.")
        report["overlap"] = {"shared_source_point_ids": len(overlap), "example_point_ids": overlap[:5].tolist()}
    confirmed = same_source or _shared_frame(left, right, shared_frame)
    left_xyz = matching_geometry(table, left_geometry)
    right_xyz = matching_geometry(against, right_geometry)
    left_hash, right_hash = read_fingerprint(table, left_xyz), read_fingerprint(against, right_xyz)
    exact_rows = np.empty(0, dtype=np.intp)
    exact_available = left_hash is not None and right_hash is not None
    extra_matches = 0
    if exact_available:
        exact_rows, matched = matching_rows(left_hash, right_hash)
        report.setdefault("overlap", {}).update({
            "exact": len(exact_rows), "grid_m": STEP_M, "frame_confirmed": confirmed,
            "exact_examples": [
                {"point_id": int(left_ids[a]), "against_point_id": int(right_ids[b])}
                for a, b in zip(exact_rows[:5], matched[:5])
            ],
        })
        extra_matches = np.count_nonzero(~np.isin(left_ids[exact_rows], overlap))
        if extra_matches:
            message = f"{extra_matches:,} points have matching XYZ on the 0.1 mm grid."
            if confirmed:
                report["errors"].append(f"Leakage: {message}")
            else:
                message = f"Strong possible leakage: {message} The common frame is unverified."
                if tolerance:
                    message += " Tolerance-based overlap was skipped."
                findings.append(message)
    else:
        findings.append(
            "Coordinate overlap could not be checked. Build the dataset again from its specification or supply the source geometries."
        )
    if not tolerance:
        return
    if not confirmed:
        if not extra_matches:
            findings.append("Tolerance-based overlap was skipped because the common frame is unverified.")
        return
    if left_xyz is None or right_xyz is None:
        if exact_available:
            findings.append("Tolerance-based overlap requires XYZ from both source geometries.")
        return
    tree = cKDTree(right_xyz)
    exact = np.zeros(len(left_xyz), dtype=bool)
    exact[exact_rows] = True
    total, examples = 0, []
    for start in range(0, len(left_xyz), 65536):
        xyz = left_xyz[start:start + 65536]
        distances, indices = tree.query(xyz)
        mask = ~exact[start:start + len(xyz)] & (distances <= tolerance)
        total += int(mask.sum())
        for idx in np.flatnonzero(mask)[:5 - len(examples)]:
            examples.append({
                "point_id": int(left_ids[start + idx]),
                "against_point_id": int(right_ids[indices[idx]]),
                "distance": float(distances[idx]),
            })
    if total:
        findings.append(f"Possible leakage: {total:,} points match within tolerance {tolerance:g}.")
    report.setdefault("overlap", {}).update(
        within_tolerance_excluding_exact=total, nearby_examples=examples, tolerance=tolerance,
    )


def _distribution_shift(table, against, specification, report, threshold):
    result = {}
    left = table.take(sample_indices(table.num_rows))
    right = against.take(sample_indices(against.num_rows))
    for column in specification["columns"]:
        name = column["name"]
        a, b = (part[name].to_numpy().astype("float64") for part in (left, right))
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < 2 or len(b) < 2:
            continue
        distance = float(ks_2samp(a, b).statistic)
        result[name] = {"ks_distance": distance, "left_valid_sample": len(a), "right_valid_sample": len(b)}
        if distance >= threshold:
            report["warnings"].append(f"{name}: distribution shift (KS distance {distance:.3f}).")
    report["distribution_shift"] = result


def validate_dataset(
    table: pa.Table, specification: dict | None = None, *, against: pa.Table | None = None,
    left_geometry: pa.Table | None = None, right_geometry: pa.Table | None = None,
    shared_frame: bool = False, overlap_tolerance: float = 0.0, missing_threshold: float = .05,
    shift_threshold: float = .2, strict: bool = False, strict_storage: bool = False,
) -> dict:
    """Produce a dataset conformity report.

    Parameters
    ----------
    table : pyarrow.Table
        Built dataset to validate.
    specification : dict, optional
        Expected dataset specification. Defaults to the embedded specification.
    against : pyarrow.Table, optional
        Second dataset for distribution and overlap checks.
    left_geometry, right_geometry : pyarrow.Table, optional
        Source geometries when XYZ are unavailable in the datasets.
    shared_frame : bool
        Assert common units and coordinate frame for the supplied geometries.
    overlap_tolerance : float
        Additional coordinate-distance threshold in common scene units.
        The exact comparison uses a fixed 0.1 mm quantization grid.
    missing_threshold, shift_threshold : float
        Warning thresholds for missing fraction and two-sample KS distance.
    strict, strict_storage : bool
        Promote overlap warnings to errors or require exact storage types,
        respectively.

    Returns
    -------
    dict
        Errors, warnings, skipped checks and comparison results.
    """
    if not isfinite(overlap_tolerance) or overlap_tolerance < 0:
        raise ValueError("Overlap tolerance must be finite and nonnegative.")
    if not 0 <= missing_threshold <= 1 or not 0 < shift_threshold <= 1:
        raise ValueError("Missingness and shift thresholds must be fractions between zero and one.")
    if specification is None:
        specification = read_metadata(table).get("dataset", {}).get("dataset_specification")
    specification = validate_specification(specification)
    report = _check_one(table, specification, missing_threshold, strict_storage)
    if against is not None:
        other = _check_one(against, specification, missing_threshold, strict_storage)
        report["against"] = other
        spacings = (report["median_point_spacing"], other["median_point_spacing"])
        if all(spacing is not None for spacing in spacings) and max(spacings) > 2 * min(spacings):
            report["warnings"].append(
                f"Median point spacing differs by more than a factor of two ({spacings[0]:.6g} vs {spacings[1]:.6g})."
            )
        if report["errors"] or other["errors"]:
            report["skipped"].append("Distribution comparison requires both datasets to conform to the specification.")
        else:
            _distribution_shift(table, against, specification, report, shift_threshold)
        _check_overlap(table, against, report, left_geometry, right_geometry, overlap_tolerance, shared_frame, strict)
    report["ok"] = not report["errors"] and not report.get("against", {}).get("errors")
    return report
