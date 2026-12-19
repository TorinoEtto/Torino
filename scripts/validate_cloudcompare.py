"""Compare computed spherical features against the Scene 11 reference CSV."""

import argparse
import csv
from decimal import Decimal
import gzip
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from torino_features import Neighborhood, compute_features, import_cloud
from torino_features.store import read_metadata

REFERENCE_FEATURES = {
    "Roughness": "roughness",
    "Number_of_neighbors": "number_of_neighbors",
    "Eigenvalues_sum": "eigenvalue_sum",
    "Omnivariance": "omnivariance",
    "Eigenentropy": "eigenentropy",
    "Anisotropy": "anisotropy",
    "Planarity": "planarity",
    "Linearity": "linearity",
    "PCA1": "pca1",
    "PCA2": "pca2",
    "Surface_variation": "surface_variation",
    "Normal_change_rate": "surface_variation",
    "Sphericity": "sphericity",
    "Verticality": "verticality",
    "1st_eigenvalue": "eigenvalue_1",
    "2nd_eigenvalue": "eigenvalue_2",
    "3rd_eigenvalue": "eigenvalue_3",
}
COLUMN = re.compile(r"(.+)_\((?:r=)?(\d+(?:\.\d+)?)\)")
METRICS = (
    "reference_column", "feature", "radius_m", "points", "reference_valid",
    "computed_valid", "paired_valid", "valid_both_fraction", "pearson_r",
    "mae", "bias_computed_minus_reference", "p95_absolute_error",
    "exact_agreement_fraction",
    "interior_points", "interior_paired_valid", "interior_pearson_r",
    "interior_mae", "interior_bias_computed_minus_reference",
)


def match_points(cloud_xyz, reference_xyz, scales):
    """Match reference coordinates to unique LAS locations within quantization error."""
    scales = np.asarray(scales)
    if np.any(~np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("LAS coordinate scales must be positive and finite.")
    origin = cloud_xyz[0]
    cloud_grid = (cloud_xyz - origin) / scales
    ref_grid = (reference_xyz - origin) / scales
    # Tolerate floating-point cancellation in coordinates and six-decimal CSV rounding.
    rounding = 0.0000005 / scales
    arithmetic = 8 * np.abs(np.spacing(np.max(np.abs(cloud_xyz), axis=0))) / scales
    limits = 0.5 + rounding + arithmetic
    candidates = cKDTree(cloud_grid / limits).query_ball_point(ref_grid / limits, 1, p=np.inf)
    missing = sum(not row for row in candidates)
    duplicates = {}
    ambiguous = 0
    for row_index, matches in enumerate(candidates):
        if len(matches) > 1:
            if not np.all(cloud_xyz[matches] == cloud_xyz[matches[0]]):
                ambiguous += 1
            else:
                duplicates[row_index] = sorted(matches)
    if missing or ambiguous:
        raise ValueError(
            f"Reference matching failed: {missing} missing, {ambiguous} ambiguous locations."
        )
    indices = np.fromiter((min(row) for row in candidates), dtype=np.int64, count=len(candidates))
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Multiple reference points matched the same LAS point.")
    return indices, duplicates


def _metrics(computed, reference):
    ref_valid = np.isfinite(reference)
    computed_valid = np.isfinite(computed)
    paired = ref_valid & computed_valid
    left, right = computed[paired], reference[paired]
    errors = left - right
    n = len(errors)
    correlation = (
        float(np.corrcoef(left, right)[0, 1]) if n > 1 and np.ptp(left) > 0 and np.ptp(right) > 0
        else None
    )
    return {
        "points": len(reference),
        "reference_valid": int(ref_valid.sum()),
        "computed_valid": int(computed_valid.sum()),
        "paired_valid": n,
        "valid_both_fraction": n / len(reference) if len(reference) else None,
        "pearson_r": correlation,
        "mae": float(np.abs(errors).mean()) if n else None,
        "bias_computed_minus_reference": float(errors.mean()) if n else None,
        "p95_absolute_error": float(np.quantile(np.abs(errors), .95)) if n else None,
        "exact_agreement_fraction": float(np.mean(errors == 0)) if n else None,
    }


def compare(scene, reference):
    table = import_cloud(scene)
    metadata = read_metadata(table)
    if metadata["format"] not in ("las", "laz"):
        raise ValueError("The reference comparison requires the full LAS or LAZ scene.")
    opener = gzip.open if reference.suffix == ".gz" else open
    with opener(reference, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"X", "Y", "Z"}.issubset(reader.fieldnames):
            raise ValueError("The reference CSV must provide X, Y and Z columns.")
        headers, rows = reader.fieldnames, list(reader)
    if not rows:
        raise ValueError("The reference CSV contains no points.")
    comparisons, excluded = [], []
    for header in headers:
        match = COLUMN.fullmatch(header)
        if not match:
            continue
        label, radius = match.groups()
        if label in REFERENCE_FEATURES:
            comparisons.append((header, REFERENCE_FEATURES[label], Neighborhood("radius", radius, "m")))
        else:
            excluded.append(header)
    if not comparisons:
        raise ValueError("The reference CSV contains no supported feature columns.")

    xyz = np.column_stack([table[axis].to_numpy() for axis in ("x", "y", "z")])
    reference_xyz = np.asarray([[float(row[axis]) for axis in ("X", "Y", "Z")] for row in rows])
    indices, duplicates = match_points(xyz, reference_xyz, metadata["coordinate_scale"])
    if "Classification" in headers and "attr__classification" in table.column_names:
        labels = table["attr__classification"].to_numpy()
        reference_labels = np.asarray([float(row["Classification"]) for row in rows])
        if not np.array_equal(labels[indices], reference_labels) or any(
            np.any(labels[matches] != reference_labels[row]) for row, matches in duplicates.items()
        ):
            raise ValueError("Classification differs between the reference and matched LAS points.")
    distances = np.linalg.norm(xyz[indices] - reference_xyz, axis=1)
    print(
        f"Matched {len(indices):,} reference points to {len(xyz):,} LAS points. "
        f"Maximum XYZ distance {distances.max():.8g} m."
    )

    radii = sorted({scale for _, _, scale in comparisons}, key=lambda scale: Decimal(scale.value))
    features = list(dict.fromkeys(feature for _, feature, _ in comparisons))
    result = compute_features(table, radii, features, engine="torino")
    matched = result.take(indices)
    border_distance = np.minimum(xyz[indices] - xyz.min(axis=0), xyz.max(axis=0) - xyz[indices]).min(axis=1)
    tree = cKDTree(xyz)
    quantization_margin = np.linalg.norm(np.asarray(metadata["coordinate_scale"]) + 0.000001)
    metrics = []
    for header, feature, scale in comparisons:
        reference_values = np.asarray([float(row[header] or "nan") for row in rows])
        column = f"{feature}__{scale.suffix}"
        computed = matched[column].to_numpy()
        for row, matches in duplicates.items():
            alternatives = result[column].take(matches).to_numpy()
            if not np.allclose(alternatives, computed[row], rtol=1e-10, atol=1e-13, equal_nan=True):
                raise ValueError(f"{column} differs between coincident LAS points at reference row {row}.")
        interior = border_distance >= float(scale.value)
        interior_metrics = _metrics(computed[interior], reference_values[interior])
        metrics.append({
            "reference_column": header, "feature": feature, "radius_m": scale.value,
            **_metrics(computed, reference_values),
            **{
                f"interior_{key}": interior_metrics[key]
                for key in ("points", "paired_valid", "pearson_r", "mae", "bias_computed_minus_reference")
            },
        })
        if feature == "number_of_neighbors":
            upper = tree.query_ball_point(
                xyz[indices], float(scale.value) + quantization_margin, return_length=True,
            )
            excess = reference_values > upper
            print(
                f"Radius {scale.value} m: reference count exceeds the quantization bound "
                f"at {np.count_nonzero(excess)} points "
                f"({np.count_nonzero(excess & interior)} in the bounding-box interior)."
            )
    if duplicates:
        print(f"Verified feature equivalence at {len(duplicates)} location(s) with coincident LAS points.")
    return metrics, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    if args.output_csv.resolve() in (args.scene.resolve(), args.reference.resolve()):
        parser.error("Choose an output CSV path different from both inputs.")
    started = perf_counter()
    metrics, excluded = compare(args.scene, args.reference)
    with args.output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRICS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(metrics)
    print(f"Compared {len(metrics)} feature/radius columns in {perf_counter() - started:.2f} s.")
    if excluded:
        print("Excluded reference features: " + ", ".join(sorted({
            COLUMN.fullmatch(name)[1] for name in excluded
        })))


if __name__ == "__main__":
    main()
