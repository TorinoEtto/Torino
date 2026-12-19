"""Measure import, descriptor computation and Parquet writing for one scene."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import platform
from time import perf_counter

FEATURES = (
    "planarity", "linearity", "sphericity", "surface_variation",
    "omnivariance", "anisotropy", "eigenvalue_sum", "eigenentropy",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="Destination Parquet file.")
    parser.add_argument("--radius", action="append", required=True, help="Radius in metres; repeat for each scale.")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--storage-dtype", choices=("float32", "float64"))
    parser.add_argument("--module", choices=("computo", "torino_features"), default="computo",
                        help="Use torino_features with the Revision 2 Python environment.")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Choose an output path distinct from the source.")
    if args.module == "torino_features" and (args.workers is not None or args.storage_dtype is not None):
        parser.error("Revision 2 uses one worker and float64 storage.")
    tool = import_module(args.module)
    store = import_module(f"{args.module}.store")
    started = perf_counter()
    scene = tool.import_cloud(args.source, coordinate_unit="m")
    imported = perf_counter()
    radii = [tool.Neighborhood("radius", radius, "m") for radius in args.radius]
    options = {name: getattr(args, name) for name in ("workers", "storage_dtype") if getattr(args, name) is not None}
    computed = tool.compute_features(scene, radii, FEATURES, **options)
    calculated = perf_counter()
    store.save_scene(computed, args.output)
    print(json.dumps({
        "module": args.module, "platform": platform.platform(), "python": platform.python_version(),
        "points": scene.num_rows, "features": FEATURES, "radii_m": args.radius,
        "workers": 1 if args.module == "torino_features" else (args.workers or "automatic"),
        "storage_dtype": args.storage_dtype or ("float64" if args.module == "torino_features" else "float32"),
        "import_seconds": imported - started, "compute_seconds": calculated - imported,
        "write_seconds": perf_counter() - calculated, "parquet_bytes": args.output.stat().st_size,
    }, indent=2))


if __name__ == "__main__":
    main()
