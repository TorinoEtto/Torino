import laspy
import numpy as np
import pyarrow as pa
import pytest

from computo import Neighborhood, build_dataset, validate_dataset, compute_features, create_dataset_specification, import_cloud
from computo.cli import main
from computo.io import FormatMismatchWarning
from computo.store import load_scene, save_scene


def test_import_detects_format_and_reports_bad_extension(tmp_path, capsys):
    source = tmp_path / "source.las"
    cloud = laspy.create(point_format=3)
    cloud.x, cloud.y, cloud.z = [0, 1], [1, 0], [1, 1]
    cloud.write(source)
    renamed = tmp_path / "points.e57"
    source.rename(renamed)
    with pytest.warns(FormatMismatchWarning, match="detected LAS"):
        parsed = import_cloud(renamed, coordinate_unit="m")
    assert parsed["x"].to_pylist() == [0, 1]

    from computo import export_cloud
    e57 = tmp_path / "actual.e57"
    export_cloud(parsed, e57)
    wrong = tmp_path / "DEBY_LOD2_4906972.las"
    e57.rename(wrong)
    with pytest.warns(FormatMismatchWarning, match="detected E57"):
        assert import_cloud(wrong).num_rows == 2

    compressed = tmp_path / "compressed.laz"
    cloud.write(compressed)
    wrong = tmp_path / "compressed.las"
    compressed.rename(wrong)
    with pytest.warns(FormatMismatchWarning, match="detected LAZ"):
        assert import_cloud(wrong).num_rows == 2
    source.write_bytes(b"unknown stream")
    assert main(["import", str(source), str(tmp_path / "out.parquet")]) == 1
    assert "unrecognized point cloud signature" in capsys.readouterr().err


def test_text_converter_arch_schema_and_atomic_failure(tmp_path):
    source, output = tmp_path / "chapel.txt", tmp_path / "chapel.ply"
    source.write_text("0.123456789012 0 0 255.0 0 0 3 0 0 1\n1 2 3 0 255 0 9 0 1 0\n")
    columns = "x:double,y:double,z:double,red:uchar,green:uchar,blue:uchar,class:uchar,nx:float,ny:float,nz:float"
    args = ["convert-text", str(source), str(output), "--columns", columns]
    assert main(args) == 0
    table = import_cloud(output)
    assert table["x"][0].as_py() == .123456789012
    assert table["attr__class"].to_pylist() == [3, 9]
    assert table["attr__red"].type == pa.uint8()
    assert table["attr__nz"].type == pa.float32()
    original = output.read_bytes()
    source.write_text("0 0 0 256 0 0 3 0 0 1\n")
    assert main(args) == 1
    assert output.read_bytes() == original


def test_precision_workers_and_conformity(tmp_path):
    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(520, 3))
    from computo.ply_codec import write_vertices
    path = tmp_path / "points.ply"
    write_vertices(path, dict(zip("xyz", xyz.T)))
    scene = import_cloud(path, coordinate_unit="m")
    scales = [Neighborhood("knn", 12), Neighborhood("radius", ".5", "m")]
    features = ["planarity", "roughness", "number_of_neighbors"]
    sequential = compute_features(scene, scales, features, workers=1, storage_dtype="float64")
    parallel = compute_features(scene, scales, features, workers=2, storage_dtype="float64")
    assert sequential.equals(parallel, check_metadata=True)
    table = compute_features(scene, scales, features, workers=2)
    assert table["x"].equals(scene["x"])
    column = "planarity__knn_12"
    assert table[column].equals(sequential[column].cast(pa.float32()))
    assert table.schema.field(column).metadata[b"storage_dtype"] == b"float32"
    assert table["number_of_neighbors__knn_12"].type == pa.int64()
    specification = create_dataset_specification(table, [column], z_score_standardisation=True)
    data = build_dataset(scene, specification, workers=2)
    path = tmp_path / "dataset.parquet"
    save_scene(data, path)
    data = load_scene(path)
    assert data.schema.field(column).metadata[b"storage_dtype"] == b"float32"
    promoted = data.set_column(1, column, data[column].cast(pa.float64()))
    assert validate_dataset(promoted)["ok"]
    assert not validate_dataset(promoted, strict_storage=True)["ok"]


def test_legacy_cli_and_file_metadata_transition(tmp_path, capsys):
    import json
    import pyarrow.parquet as pq

    from computo import create_recipe, load_dataset_specification
    from computo.store import read_metadata

    source = tmp_path / "source.ply"
    source.write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty double x\nproperty double y\n"
        "property double z\nend_header\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n"
    )
    table = compute_features(import_cloud(source), [Neighborhood("knn", 4)], ["planarity"], workers=1)
    column = "planarity__knn_4"
    store_path, spec_path, dataset_path = [str(tmp_path / name) for name in (
        "store.parquet", "dataset_spec.json", "dataset.parquet",
    )]
    save_scene(table, store_path)
    assert main(["recipe", store_path, spec_path, "--column", column, "--standardize"]) == 0
    assert "Deprecated command 'recipe'" in capsys.readouterr().err
    assert main(["apply", store_path, dataset_path, "--recipe", spec_path]) == 0
    assert "Deprecated command 'apply'" in capsys.readouterr().err
    assert main(["check", dataset_path, "--recipe", spec_path]) == 0
    assert "Deprecated command 'check'" in capsys.readouterr().err

    data = load_scene(dataset_path)
    current = read_metadata(data)
    legacy = current["dataset"].pop("dataset_specification")
    legacy["recipe_version"] = 2
    del legacy["specification_version"]
    entry, = legacy["columns"]
    entry["standardization"] = entry.pop("z_score_standardisation")
    current["dataset"]["recipe"] = legacy
    for specs in (current["features"], legacy["features"]):
        specs[column]["engine"] = "torino.scipy_ckdtree"
    file = tmp_path / "revision-2.parquet"
    fields = {
        key.replace(b"computo.", b"torino."): value for key, value in data.schema.metadata.items()
    }
    fields[b"torino.scene"] = json.dumps(current).encode()
    pq.write_table(data.replace_schema_metadata(fields), file)
    spec_file = tmp_path / "revision-2.json"
    spec_file.write_text(json.dumps(legacy))
    with pytest.warns(FutureWarning, match="Legacy scene metadata"):
        migrated = load_scene(file)
    with pytest.warns(FutureWarning, match="Legacy dataset specification"):
        specification = load_dataset_specification(spec_file)
    assert b"computo.scene" in migrated.schema.metadata
    assert b"computo.coordinates.blake2b128.0p1mm.v1" in migrated.schema.metadata
    assert validate_dataset(migrated, specification)["ok"]
    assert validate_dataset(migrated, against=migrated)["overlap"]["exact"] == 4
    with pytest.warns(DeprecationWarning, match="create_recipe"):
        assert create_recipe(table, [column], standardize=True)["specification_version"] == 3
