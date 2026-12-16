"""Check dataset structure, domain warnings, and overlap between splits."""

from math import isfinite
import re

import numpy as np
from pyproj import CRS
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp

from .recipe import COORDINATES, _label_classes, _scalar_token, positions, sample_indices, validate_recipe
from .store import read_metadata


def _layout(table):
    return [(field.name, str(field.type)) for field in table.schema]


def _expected_layout(recipe):
    layout = [("point_id", "int64"), *((entry["name"], entry["type"]) for entry in recipe["columns"])]
    if recipe["labels"] is not None:
        layout.append(("label", "string"))
    return layout


def _check_labels(table, recipe, metadata, report):
    labels = recipe["labels"]
    if labels is None:
        report["skipped"].append("Class checks: the recipe has no label column.")
        return
    if "label" not in table.column_names or str(table["label"].type) != "string":
        return
    dataset = metadata.get("dataset", {})
    if dataset.get("label_mode") == "unlabeled":
        if table["label"].null_count != table.num_rows:
            report["errors"].append("An unlabeled dataset contains non-null labels.")
        report["skipped"].append("Class checks: the dataset was explicitly applied in unlabeled mode.")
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


def _check_one(table, recipe, missing_threshold):
    metadata = read_metadata(table)
    report = {"scene_id": metadata["scene_id"], "errors": [], "warnings": [], "skipped": []}
    if not table.num_rows:
        report["errors"].append("The dataset is empty.")
    if _layout(table) != _expected_layout(recipe):
        report["errors"].append("Dataset column names, order or types differ from the recipe.")
    if metadata.get("features") != recipe["features"]:
        report["errors"].append("Feature definitions differ from the recipe, including scales or engine.")
    if recipe["coordinate_unit"] and metadata.get("coordinate_unit") != recipe["coordinate_unit"]:
        report["errors"].append("Dataset coordinate unit differs from the recipe.")
    if metadata.get("dataset", {}).get("recipe") != recipe:
        report["errors"].append("Embedded recipe differs from the expected recipe.")
    _check_labels(table, recipe, metadata, report)

    missing_values = {}
    for column in recipe["columns"]:
        name = column["name"]
        if name not in table.column_names or str(table[name].type) != column["type"] or not table.num_rows:
            continue
        fraction = float(np.mean(~np.isfinite(table[name].to_numpy().astype("float64"))))
        missing_values[name] = fraction
        if fraction > missing_threshold:
            report["warnings"].append(f"{name} has {fraction:.1%} missing or non-finite values.")
    report["missing_fraction"] = missing_values

    positions_as_inputs = [name for name, _ in _expected_layout(recipe) if name in COORDINATES]
    if positions_as_inputs:
        report["warnings"].append("Raw coordinates are model inputs. A model may learn locations.")
    spacing = metadata.get("dataset", {}).get("median_point_spacing")
    report["median_point_spacing"] = spacing
    if spacing is not None:
        for name, feature in recipe["features"].items():
            support = feature["parameters"].get("plane_support", feature["neighborhood"])
            scales = (feature["neighborhood"], support) if support != feature["neighborhood"] else (support,)
            for scale in scales:
                if scale["kind"] == "radius" and float(scale["value"]) < spacing:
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
    return asserted


def _check_overlap(table, against, report, left_geometry, right_geometry, tolerance, shared_frame):
    left, right = read_metadata(table), read_metadata(against)
    if left["source_sha256"] == right["source_sha256"]:
        overlap = np.intersect1d(table["point_id"].to_numpy(), against["point_id"].to_numpy())
        if len(overlap):
            report["errors"].append(f"Leakage: {len(overlap):,} point IDs from one source occur in both datasets.")
        report["overlap"] = {"shared_source_point_ids": len(overlap), "example_point_ids": overlap[:5].tolist()}
        return
    if not _shared_frame(left, right, shared_frame):
        report["skipped"].append("Coordinate overlap requires verified matching coordinate units and frame.")
        return
    left_xyz = matching_geometry(table, left_geometry)
    right_xyz = matching_geometry(against, right_geometry)
    if left_xyz is None or right_xyz is None or not len(left_xyz) or not len(right_xyz):
        report["skipped"].append("Coordinate overlap requires coordinates or the matching source scenes.")
        return
    tree = cKDTree(right_xyz)
    exact_total, nearby_total, exact_examples, near_examples = 0, 0, [], []
    left_ids, right_ids = table["point_id"].to_numpy(), against["point_id"].to_numpy()
    for start in range(0, len(left_xyz), 65536):
        xyz = left_xyz[start:start + 65536]
        distances, indices = tree.query(xyz)
        exact = np.all(xyz == right_xyz[indices], axis=1)
        nearby = ~exact & (distances <= tolerance)
        exact_total += int(exact.sum())
        nearby_total += int(nearby.sum())
        for mask, examples in ((exact, exact_examples), (nearby, near_examples)):
            for idx in np.flatnonzero(mask)[:5 - len(examples)]:
                examples.append({
                    "point_id": int(left_ids[start + idx]),
                    "against_point_id": int(right_ids[indices[idx]]),
                    "distance": float(distances[idx]),
                })
    if exact_total:
        report["errors"].append(f"Leakage: {exact_total:,} points have exact XYZ matches in the other dataset.")
    if nearby_total:
        report["warnings"].append(f"Possible leakage: {nearby_total:,} points match within tolerance {tolerance:g}.")
    report["overlap"] = {
        "exact": exact_total, "within_tolerance_excluding_exact": nearby_total,
        "tolerance": tolerance, "exact_examples": exact_examples, "nearby_examples": near_examples,
    }


def _distribution_shift(table, against, recipe, report, threshold):
    result = {}
    left = table.take(sample_indices(table.num_rows))
    right = against.take(sample_indices(against.num_rows))
    for column in recipe["columns"]:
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


def check_conformity(
    table, recipe=None, *, against=None, left_geometry=None, right_geometry=None,
    shared_frame=False, overlap_tolerance=0.0, missing_threshold=.05, shift_threshold=.2,
):
    """Return a structured report. Only errors mark a dataset nonconformant."""
    if not isfinite(overlap_tolerance) or overlap_tolerance < 0:
        raise ValueError("Overlap tolerance must be finite and nonnegative.")
    if not 0 <= missing_threshold <= 1 or not 0 < shift_threshold <= 1:
        raise ValueError("Missingness and shift thresholds must be fractions between zero and one.")
    if recipe is None:
        recipe = read_metadata(table).get("dataset", {}).get("recipe")
    validate_recipe(recipe)
    report = _check_one(table, recipe, missing_threshold)
    if against is not None:
        other = _check_one(against, recipe, missing_threshold)
        report["against"] = other
        spacings = (report["median_point_spacing"], other["median_point_spacing"])
        if all(spacing is not None for spacing in spacings) and max(spacings) > 2 * min(spacings):
            report["warnings"].append(
                f"Median point spacing differs by more than a factor of two ({spacings[0]:.6g} vs {spacings[1]:.6g})."
            )
        if report["errors"] or other["errors"]:
            report["skipped"].append("Distribution comparison requires both datasets to conform to the recipe.")
        else:
            _distribution_shift(table, against, recipe, report, shift_threshold)
        _check_overlap(table, against, report, left_geometry, right_geometry, overlap_tolerance, shared_frame)
    report["ok"] = not report["errors"] and not report.get("against", {}).get("errors")
    return report
