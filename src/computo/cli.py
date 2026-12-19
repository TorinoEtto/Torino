"""Command line entry points for the point-cloud workflow."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

from filelock import FileLock, Timeout

from .cloud_export import export_cloud
from .compute import FEATURES, Neighborhood, compute_features
from .conformity import validate_dataset
from .derived import OPERATIONS, derive_feature
from .feature_groups import GROUPS
from .io import import_cloud
from .specification import build_dataset, create_dataset_specification, engine_change_message, load_dataset_specification, save_dataset_specification
from .report import write_report
from .statistics import DEFAULT_SAMPLE_SIZE, analyze
from .store import export_features, load_scene, read_metadata, save_scene
from .text_conversion import convert_text


def _sample_size(value):
    if value == "all":
        return None
    try:
        return int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use a point count or 'all'.") from error


def _parser():
    parser = argparse.ArgumentParser(description="Compute multi-scale point-cloud features.")
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser("import", help="Import LAS, LAZ, PLY or E57 into Parquet.")
    calculator = commands.add_parser("compute", help="Calculate missing feature columns.")
    exporter = commands.add_parser("export", help="Export selected columns from a feature store.")
    inspector = commands.add_parser("inspect", help="Print scene and feature metadata as JSON.")
    for command in (importer, calculator, exporter, inspector):
        command.add_argument("source", type=Path)
    for command in (importer, calculator, exporter):
        command.add_argument("output", type=Path)
    importer.add_argument("--coordinate-unit", metavar="UNIT", help="Declare the unit without rescaling coordinates.")
    importer.add_argument("--coordinate-frame", help="Declare a stable name for a local coordinate frame.")
    calculator.add_argument("--workers", type=int, help="Number of calculation workers. Defaults to available CPUs.")
    calculator.add_argument("--storage-dtype", choices=("float32", "float64"), default="float32")
    calculator.add_argument("--radius", action="append", default=[], metavar="DECIMAL")
    calculator.add_argument("--radius-unit", metavar="UNIT")
    calculator.add_argument("--knn", action="append", type=int, default=[], metavar="K")
    calculator.add_argument("--feature", action="append", choices=FEATURES)
    calculator.add_argument("--group", choices=GROUPS, help="Select all features in a group, or constrain --feature.")
    support = calculator.add_mutually_exclusive_group()
    support.add_argument("--offset-radius", metavar="DECIMAL", help="Radius of the offset support plane.")
    support.add_argument("--offset-knn", type=int, metavar="K", help="Neighbor count of the offset support plane.")
    exporter.add_argument("--column", action="append", required=True)

    specification = commands.add_parser("spec", help="Create a dataset specification from a computed training scene.")
    specification.add_argument("source", type=Path)
    specification.add_argument("output", type=Path)
    specification.add_argument("--column", action="append", required=True)
    specification.add_argument("--attribute", action="append", default=[])
    specification.add_argument("--coordinates", action="store_true")
    specification.add_argument("--labels", type=Path, help="JSON file with the raw-to-canonical label mappings.")
    specification.add_argument("--z-score-standardisation", action="store_true")
    build = commands.add_parser("build", help="Build a dataset from a specification.")
    build.add_argument("source", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("--specification", type=Path, required=True)
    build.add_argument("--unlabeled", action="store_true")
    build.add_argument("--workers", type=int, help="Number of calculation workers.")
    validate = commands.add_parser("validate", help="Produce a conformity report for one or two datasets.")
    validate.add_argument("source", type=Path)
    validate.add_argument("--specification", type=Path)
    validate.add_argument("--against", type=Path)
    validate.add_argument("--left-geometry", type=Path)
    validate.add_argument("--right-geometry", type=Path)
    validate.add_argument("--shared-frame", action="store_true", help="Confirm matching units and coordinate frame.")
    validate.add_argument("--strict-storage", action="store_true", help="Require the declared floating-point storage types.")
    validate.add_argument("--strict", action="store_true", help="Treat overlap warnings as errors.")
    validate.add_argument("--overlap-tolerance", type=float, default=0.0)
    validate.add_argument("--missing-threshold", type=float, default=.05)
    validate.add_argument("--shift-threshold", type=float, default=.2)
    cloud = commands.add_parser("export-cloud", help="Export a built dataset to LAS, LAZ, PLY or E57.")
    cloud.add_argument("source", type=Path)
    cloud.add_argument("output", type=Path)
    cloud.add_argument("--geometry", type=Path, help="Source scene if the dataset excludes coordinates.")
    derive = commands.add_parser("derive", help="Compute a contrast, scale gradient or normal angle.")
    derive.add_argument("source", type=Path)
    derive.add_argument("output", type=Path)
    derive.add_argument("--operation", choices=OPERATIONS, required=True)
    derive.add_argument("--column", action="append", required=True)
    derive_scale = derive.add_mutually_exclusive_group()
    derive_scale.add_argument("--radius", metavar="DECIMAL", help="Contrast radius for an unscaled column.")
    derive_scale.add_argument("--knn", type=int, metavar="K", help="Contrast neighbors for an unscaled column.")
    derive.add_argument("--radius-unit", metavar="UNIT")
    derive.add_argument("--storage-dtype", choices=("float32", "float64"), default="float32")
    converter = commands.add_parser("convert-text", help="Convert explicitly declared text columns to binary PLY.")
    converter.add_argument("source", type=Path)
    converter.add_argument("output", type=Path)
    converter.add_argument("--columns", required=True, help="Comma-separated name:type declarations in source order.")
    converter.add_argument("--delimiter", default="whitespace", help="whitespace, tab or one literal character.")
    statistics = commands.add_parser("analyze", help="Analyze feature columns and write HTML, CSV and figures.")
    statistics.add_argument("scenes", type=Path, nargs="+")
    statistics.add_argument("--output", type=Path, required=True)
    statistics.add_argument("--column", action="append")
    statistics.add_argument("--label-field", help="Source field for a scene without a canonical label column.")
    statistics.add_argument("--labels", type=Path, help="Raw-to-canonical label mappings.")
    statistics.add_argument("--specification", type=Path, help="Use the dataset specification class mapping by default.")
    statistics.add_argument("--unlabeled", action="store_true")
    statistics.add_argument("--class", dest="classes", action="append")
    statistics.add_argument("--ignore-class", action="append", default=[])
    statistics.add_argument("--positive")
    statistics.add_argument("--sample-size", type=_sample_size, default=DEFAULT_SAMPLE_SIZE, metavar="N|all")
    statistics.add_argument("--group", choices=GROUPS)
    statistics.add_argument("--cross-correlation", action="store_true")
    statistics.add_argument("--seed", type=int, default=0)
    statistics.add_argument("--redundancy-threshold", type=float, default=.95)
    return parser


def _scene(path):
    return load_scene(path) if path.suffix.lower() == ".parquet" else import_cloud(path)


def _run_validate(args):
    if args.against is None and (args.left_geometry or args.right_geometry or args.shared_frame
                                 or args.overlap_tolerance):
        raise ValueError("Coordinate-comparison options require --against.")
    report = validate_dataset(
        load_scene(args.source), load_dataset_specification(args.specification) if args.specification else None,
        against=load_scene(args.against) if args.against else None,
        left_geometry=_scene(args.left_geometry) if args.left_geometry else None,
        right_geometry=_scene(args.right_geometry) if args.right_geometry else None,
        shared_frame=args.shared_frame, overlap_tolerance=args.overlap_tolerance,
        missing_threshold=args.missing_threshold, shift_threshold=args.shift_threshold, strict=args.strict, strict_storage=args.strict_storage,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


def _run(args):
    if args.command == "inspect":
        print(json.dumps(read_metadata(load_scene(args.source)), indent=2))
        return
    same_path = args.source.resolve() == args.output.resolve()
    if same_path and args.command not in ("compute", "derive"):
        raise ValueError("Choose an output path different from the source.")
    input_options = ("labels", "specification", "geometry")
    destinations = {args.output.resolve()}
    if args.command == "export-cloud":
        destinations.add(args.output.with_name(args.output.name + ".json").resolve())
    if args.source.resolve() in destinations and not same_path:
        raise ValueError("Choose an output whose sidecar is different from the source.")
    for option in input_options:
        path = getattr(args, option, None)
        if path is not None and path.resolve() in destinations:
            raise ValueError(f"Choose an output path different from the {option} input.")
    if args.command == "export-cloud":
        manifest = export_cloud(
            load_scene(args.source), args.output,
            geometry=_scene(args.geometry) if args.geometry else None,
        )
        print(json.dumps({
            "output": str(args.output), "omitted_columns": manifest.get("omitted_columns", []),
        }), file=sys.stderr)
        return
    with FileLock(f"{args.output.resolve()}.lock", timeout=10):
        if args.command == "spec":
            if args.output.suffix.lower() != ".json":
                raise ValueError("The specification filename must end in .json.")
            label_spec = json.loads(args.labels.read_text(encoding="utf-8")) if args.labels else None
            specification = create_dataset_specification(
                load_scene(args.source), args.column, attributes=args.attribute,
                coordinates=args.coordinates, labels=label_spec, z_score_standardisation=args.z_score_standardisation,
            )
            save_dataset_specification(specification, args.output)
            return
        if args.command == "build":
            table = build_dataset(
                _scene(args.source), load_dataset_specification(args.specification), unlabeled=args.unlabeled, workers=args.workers,
            )
            save_scene(table, args.output)
            return read_metadata(table)
        if args.command == "import":
            table = import_cloud(args.source, coordinate_unit=args.coordinate_unit, coordinate_frame=args.coordinate_frame)
        else:
            table = load_scene(args.source)
            if args.command == "compute":
                neighborhoods = [Neighborhood("radius", value, args.radius_unit) for value in args.radius]
                neighborhoods.extend(Neighborhood("knn", value) for value in args.knn)
                offset_support = None
                if args.offset_radius is not None:
                    offset_support = Neighborhood("radius", args.offset_radius, args.radius_unit)
                elif args.offset_knn is not None:
                    offset_support = Neighborhood("knn", args.offset_knn)
                updated = compute_features(
                    table, neighborhoods, args.feature, offset_support=offset_support,
                    group=args.group, storage_dtype=args.storage_dtype, workers=args.workers,
                )
                if updated is table and same_path:
                    return read_metadata(table)
                table = updated
            elif args.command == "derive":
                neighborhood = None
                if args.radius is not None:
                    neighborhood = Neighborhood("radius", args.radius, args.radius_unit)
                elif args.knn is not None:
                    neighborhood = Neighborhood("knn", args.knn)
                table = derive_feature(table, args.operation, args.column, neighborhood=neighborhood,
                                       storage_dtype=args.storage_dtype)
            else:
                table = export_features(table, args.column)
        save_scene(table, args.output)
        return read_metadata(table)


def _compatibility_arguments(argv):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        return arguments
    aliases = {"recipe": "spec", "apply": "build", "check": "validate"}
    previous = arguments[0]
    if previous in aliases:
        arguments[0] = aliases[previous]
        print(f"Deprecated command {previous!r}. Use {arguments[0]!r}.", file=sys.stderr)
    options = {
        "spec": {"--standardize": "--z-score-standardisation"},
        "build": {"--recipe": "--specification"},
        "validate": {"--recipe": "--specification"},
        "analyze": {"--recipe": "--specification"},
    }.get(arguments[0], {})
    for index in range(1, len(arguments)):
        if arguments[index] == "--":
            break
        option, separator, value = arguments[index].partition("=")
        if option in options:
            print(f"Deprecated option {option!r}. Use {options[option]!r}.", file=sys.stderr)
            arguments[index] = options[option] + separator + value
    return arguments


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(_compatibility_arguments(argv))
    started = perf_counter()
    try:
        if args.command == "convert-text":
            columns = [field.strip().split(":") for field in args.columns.split(",")]
            if any(len(field) != 2 for field in columns):
                raise ValueError("Declare each text column as name:type.")
            delimiter = {"whitespace": None, "tab": "\t"}.get(args.delimiter, args.delimiter)
            with FileLock(f"{args.output.resolve()}.lock", timeout=10):
                convert_text(args.source, args.output, columns, delimiter=delimiter)
            return 0
        if args.command == "validate":
            return _run_validate(args)
        if args.command == "analyze":
            result = analyze(
                [load_scene(path) for path in args.scenes], args.column,
                label_field=args.label_field, unlabeled=args.unlabeled, classes=args.classes,
                ignore=args.ignore_class, positive=args.positive, sample_size=args.sample_size,
                seed=args.seed, redundancy_threshold=args.redundancy_threshold,
                group=args.group, cross_correlation=args.cross_correlation,
                labels=json.loads(args.labels.read_text(encoding="utf-8")) if args.labels else None,
                specification=load_dataset_specification(args.specification) if args.specification else None,
            )
            print(write_report(result, args.output))
            return 0
        metadata = _run(args)
    except (ValueError, KeyError, OSError, RuntimeError, Timeout) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Operation cancelled.", file=sys.stderr)
        return 130
    if metadata is not None:
        changes = metadata.get("dataset", {}).get("engine_changes", {}) if args.command == "build" else {}
        print(json.dumps({
            "operation": args.command,
            "source": str(args.source),
            "output": str(args.output),
            "elapsed_seconds": round(perf_counter() - started, 3),
            "scene_id": metadata["scene_id"],
            "source_sha256": metadata["source_sha256"],
            "reader": metadata["reader"],
            "reader_version": metadata["reader_version"],
            "features": metadata["features"],
            **({"engine_changes": changes, "warnings": [
                engine_change_message(name, change) for name, change in changes.items()
            ]} if changes else {}),
        }), file=sys.stderr)
    return 0
