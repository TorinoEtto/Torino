"""Measure the import, feature calculation and export of a deterministic synthetic LAS."""

import argparse
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import laspy
import numpy as np
import scipy

from torino_features import Neighborhood, compute_features, export_features, import_cloud
from torino_features.store import load_scene, read_metadata, save_json, save_scene

FEATURES = ("number_of_neighbors", "planarity", "surface_variation")
SCALES = (Neighborhood("radius", ".018", "m"), Neighborhood("knn", 12))
SEED = 117
SPACING = .01


def generate_fixture(path, count):
    width = int(np.ceil(np.sqrt(count)))
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = np.full(3, .00001)
    rng = np.random.default_rng(SEED)
    with laspy.open(path, mode="w", header=header) as writer:
        for start in range(0, count, 200_000):
            index = np.arange(start, min(start + 200_000, count))
            cloud = laspy.ScaleAwarePointRecord.zeros(len(index), header=header)
            x, y = (index % width) * SPACING, (index // width) * SPACING
            cloud.x = x + rng.uniform(-.001, .001, len(index))
            cloud.y = y + rng.uniform(-.001, .001, len(index))
            cloud.z = .03 * np.sin(x) * np.cos(y) + rng.normal(0, .0004, len(index))
            writer.write_points(cloud)


def maximum_rss_mib():
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if platform.system() == "Darwin" else 1024)


def benchmark(count):
    with TemporaryDirectory(prefix="torino-benchmark-") as directory:
        path = Path(directory)
        source = path / "synthetic.las"
        times = {}
        started = perf_counter()
        generate_fixture(source, count)
        times["generate_las"] = perf_counter() - started
        started = perf_counter()
        scene = import_cloud(source, coordinate_unit="m")
        times["import_las"] = perf_counter() - started
        source.unlink()
        started = perf_counter()
        computed = compute_features(scene, SCALES, FEATURES, engine="torino")
        times["compute"] = perf_counter() - started
        del scene
        selected = [f"{feature}__{scale.suffix}" for scale in SCALES for feature in FEATURES]
        started = perf_counter()
        cache = path / "cache.parquet"
        save_scene(computed, cache)
        times["write_cache"] = perf_counter() - started
        del computed
        started = perf_counter()
        cached = load_scene(cache)
        reused = compute_features(cached, SCALES, FEATURES, engine="torino") is cached
        export = export_features(cached, selected)
        destination = path / "selected.parquet"
        save_scene(export, destination)
        times["read_cache_and_export"] = perf_counter() - started
        reloaded = load_scene(destination)
        if not reused or reloaded.num_rows != count or reloaded.column_names[-len(selected):] != selected:
            raise RuntimeError("Benchmark did not reproduce the expected dataset from cached features.")
        if read_metadata(reloaded)["features"] != read_metadata(export)["features"]:
            raise RuntimeError("Feature definitions changed during export.")
        valid = {name: count - reloaded[name].null_count for name in selected}
        if any(rows < .99 * count for rows in valid.values()):
            raise RuntimeError("Fewer than 99% of rows have a result in at least one benchmark column.")
        return {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "points": count, "fixture_seed": SEED, "nominal_spacing_m": SPACING,
            "columns": selected, "valid_values": valid,
            "elapsed_seconds": {phase: round(value, 3) for phase, value in times.items()},
            "peak_process_rss_mib": maximum_rss_mib(),
            "cache_bytes": cache.stat().st_size, "export_bytes": destination.stat().st_size,
            "unchanged_cache_reused": reused,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=3_000_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.points < 12:
        parser.error("--points must be at least 12")
    result = benchmark(args.points)
    if args.output:
        save_json(result, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
