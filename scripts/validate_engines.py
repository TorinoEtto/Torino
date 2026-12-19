"""Compare the radius engines on the same LAS points and measure a mixed workload."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from torino_features import Neighborhood, compute_features, import_cloud
from torino_features.compute import FAST_FEATURES, require_fast_engine
from torino_features.store import save_json

RADII = ("0.02", "0.03", "0.04", "0.06")
FEATURES = sorted(FAST_FEATURES - {"eigenvalue_1", "eigenvalue_2", "eigenvalue_3"})
FEATURES.append("number_of_neighbors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("timings", type=Path)
    args = parser.parse_args()
    require_fast_engine()
    table = import_cloud(args.scene, coordinate_unit="m")
    scales = [*(Neighborhood("radius", radius, "m") for radius in RADII), Neighborhood("knn", 32)]
    results, seconds, radii_seconds = {}, {}, {}
    for engine in ("torino", "jakteristics"):
        start = perf_counter()
        results[engine] = compute_features(table, scales, FEATURES, engine=engine)
        seconds[engine] = round(perf_counter() - start, 3)
        start = perf_counter()
        compute_features(table, scales[:-1], FEATURES[:-1], engine=engine)
        radii_seconds[engine] = round(perf_counter() - start, 3)

    rows = []
    for scale in scales[:-1]:
        for feature in FEATURES:
            name = f"{feature}__{scale.suffix}"
            a, b = [result[name].to_numpy() for result in results.values()]
            valid = np.isfinite(a) & np.isfinite(b)
            pearson = (
                float(np.corrcoef(a[valid], b[valid])[0, 1])
                if valid.sum() > 1 and np.ptp(a[valid]) and np.ptp(b[valid]) else None
            )
            rows.append({
                "feature": feature, "radius_m": scale.value, "valid_pairs": int(valid.sum()),
                "torino_valid": int(np.isfinite(a).sum()), "jakteristics_valid": int(np.isfinite(b).sum()),
                "pearson_r": pearson, "mae": float(np.abs(a[valid] - b[valid]).mean()) if valid.any() else None,
            })
    with args.csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    save_json({
        "scene": args.scene.name, "points": table.num_rows, "radii_m": list(RADII),
        "knn": 32, "features": FEATURES, "mixed_seconds": seconds, "radius_covariance_seconds": radii_seconds,
        "jakteristics": require_fast_engine().__version__,
    }, args.timings)
    print({"mixed": seconds, "radius_covariance_only": radii_seconds})


if __name__ == "__main__":
    main()
