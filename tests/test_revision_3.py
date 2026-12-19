import laspy
import numpy as np
import pyarrow as pa
import pytest

from torino_features import Neighborhood, apply_recipe, check_conformity, compute_features, create_recipe, import_cloud
from torino_features.cli import main
from torino_features.io import FormatMismatchWarning
from torino_features.store import load_scene, save_scene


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

    from torino_features import export_cloud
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
    from torino_features.ply_codec import write_vertices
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
    specification = create_recipe(table, [column], standardize=True)
    data = apply_recipe(scene, specification, workers=2)
    path = tmp_path / "dataset.parquet"
    save_scene(data, path)
    data = load_scene(path)
    assert data.schema.field(column).metadata[b"storage_dtype"] == b"float32"
    promoted = data.set_column(1, column, data[column].cast(pa.float64()))
    assert check_conformity(promoted)["ok"]
    assert not check_conformity(promoted, strict_storage=True)["ok"]
