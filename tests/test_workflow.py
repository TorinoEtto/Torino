import json

import laspy
import numpy as np
import pyarrow.parquet as pq
import pye57
import pytest

from torino_features import Neighborhood, compute_features, import_cloud
from torino_features.cli import main
from torino_features.store import read_metadata


def _write_ply(path, points):
    header = (
        "ply\r\nformat ascii 1.0\r\n"
        f"element vertex {len(points)}\r\n"
        "property double x\r\nproperty double y\r\nproperty double z\r\n"
        "property int scalar_Classification\r\nend_header\r\n"
    )
    path.write_bytes(header.encode() + b"".join(
        f"{x} {y} {z} {index % 2}\r\n".encode() for index, (x, y, z) in enumerate(points)
    ))


@pytest.mark.parametrize("extension", ["las", "laz"])
def test_las_variants_keep_coordinates_and_attributes(tmp_path, extension):
    source = tmp_path / f"cloud.{extension}"
    cloud = laspy.create(point_format=3)
    cloud.x = [42, 42.04]
    cloud.y = [0, 0]
    cloud.z = [6, 6]
    cloud.classification = [0, 1]
    cloud.red = [1000, 2000]
    cloud.write(source)
    table = import_cloud(source)
    assert table["x"].to_pylist() == pytest.approx([42, 42.04])
    assert table["attr__red"].to_pylist() == [1000, 2000]
    assert read_metadata(table)["label_candidates"] == ["attr__classification"]


def test_e57_combines_scans_and_preserves_pose_metadata(tmp_path):
    source = tmp_path / "scans.e57"
    coordinates = {"cartesianX": np.array([1., 2.]), "cartesianY": np.zeros(2),
                   "cartesianZ": np.zeros(2)}
    with pye57.E57(str(source), mode="w") as e57:
        e57.write_scan_raw({**coordinates, "intensity": np.array([4., 8.])})
        angle = np.sqrt(.5)
        e57.write_scan_raw(coordinates, rotation=np.array([angle, 0., 0., angle]),
                           translation=np.array([10., 20., 30.]))
    table = import_cloud(source)
    assert table["point_id"].to_pylist() == [0, 1, 2, 3]
    assert table["scan_id"].to_pylist() == [0, 0, 1, 1]
    assert table["x"].to_pylist() == pytest.approx([1., 2., 10., 10.])
    assert table["y"].to_pylist() == pytest.approx([0., 0., 21., 22.])
    assert table["attr__intensity"].to_pylist() == [4., 8., None, None]
    assert read_metadata(table)["scans"][1]["translation"] == [10., 20., 30.]


def test_round_trip_exports_cached_columns_in_requested_order(tmp_path, capsys, monkeypatch):
    source = tmp_path / "cloud.ply"
    imported = tmp_path / "imported.parquet"
    cache = tmp_path / "cache.parquet"
    selected = tmp_path / "selected.parquet"
    _write_ply(source, [(0, 0, 0), (0.015, 0, 0), (0, 0.02, 0), (1, 1, 1)])
    assert main(["import", str(source), str(imported)]) == 0
    assert main(["compute", str(imported), str(cache), "--radius", "0.015",
                 "--radius", "0.020", "--knn", "3", "--feature", "number_of_neighbors",
                 "--feature", "planarity"]) == 0
    counts_small = "number_of_neighbors__radius_0p015_coord"
    counts_large = "number_of_neighbors__radius_0p02_coord"
    planarity = "planarity__knn_3"
    table = pq.read_table(cache)
    assert table[counts_small].to_pylist() == [2, 2, 1, 1]
    assert table[counts_large].to_pylist() == [3, 2, 2, 1]
    # The nonzero covariance eigenvalues of (0,0), (a,0), (0,b) are
    # (a² + b² ± sqrt((a² - b²)² + a²b²)) / 9.
    a, b = 0.015, 0.02
    total = a**2 + b**2
    gap = np.sqrt((a**2 - b**2)**2 + (a*b)**2)
    assert table[planarity][0].as_py() == pytest.approx((total - gap) / (total + gap))
    assert table["planarity__radius_0p015_coord"].null_count == 4

    def unexpected_index(*args, **kwargs):
        pytest.fail("A warm cache and export should not build a spatial index")

    monkeypatch.setattr("torino_features.compute.cKDTree", unexpected_index)
    assert main(["compute", str(cache), str(cache), "--radius", "0.02",
                 "--feature", "number_of_neighbors"]) == 0
    source.unlink()
    assert main(["export", str(cache), str(selected), "--column", planarity, "--column", counts_small]) == 0
    exported = pq.read_table(selected)
    assert exported.column_names[-2:] == [planarity, counts_small]
    assert exported[planarity].equals(table[planarity])
    assert read_metadata(exported)["features"][counts_small]["neighborhood"]["value"] == "0.015"
    assert read_metadata(exported)["label_candidates"] == ["attr__scalar_Classification"]
    assert main(["inspect", str(selected)]) == 0
    assert json.loads(capsys.readouterr().out)["features"][planarity]["dtype"] == "float64"
    assert main(["export", str(cache), str(selected), "--column", "absent"]) == 1
    assert pq.read_table(selected).equals(exported)


def test_knn_ties_and_cancellation(tmp_path):
    source = tmp_path / "cloud.ply"
    _write_ply(source, [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0)])
    table = import_cloud(source)
    with pytest.raises(InterruptedError):
        compute_features(table, [Neighborhood("knn", 3)], ["linearity"], cancelled=lambda: True)
    computed = compute_features(table, [Neighborhood("knn", 3)], ["linearity"])
    assert computed["linearity__knn_3"][0].as_py() == 1


def test_covariance_features_and_normals_on_horizontal_square(tmp_path):
    source = tmp_path / "square.ply"
    _write_ply(source, [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)])
    table = import_cloud(source)
    expected = {
        "eigenvalue_1": 1, "eigenvalue_2": 1, "eigenvalue_3": 0, "eigenvalue_sum": 2,
        "omnivariance": 0, "eigenentropy": 0, "anisotropy": 1, "planarity": 1,
        "linearity": 0, "pca1": .5, "pca2": .5, "surface_variation": 0, "sphericity": 0,
        "nx": 0, "ny": 0, "nz": 1, "verticality": 0,
    }
    computed = compute_features(table, [Neighborhood("knn", 4)], expected)
    for feature, value in expected.items():
        assert computed[f"{feature}__knn_4"].to_pylist() == pytest.approx([value] * 4)


def test_offset_at_larger_support_and_roughness_excluding_query(tmp_path):
    source = tmp_path / "offset.ply"
    imported = tmp_path / "imported.parquet"
    cache = tmp_path / "cache.parquet"
    plane = [(x * .02, y * .02, 0) for x in range(-2, 3) for y in range(-2, 3)]
    _write_ply(source, [(0, 0, .03), *plane])
    assert main(["import", str(source), str(imported)]) == 0
    assert main([
        "compute", str(imported), str(cache), "--radius", ".04", "--radius", ".05",
        "--offset-radius", ".08", "--radius-unit", "m",
        "--feature", "offset", "--feature", "roughness",
    ]) == 0
    table = pq.read_table(cache)
    metadata = read_metadata(table)["features"]
    for scale in ("0p04", "0p05"):
        column = f"offset__radius_{scale}_m__support_radius_0p08_m"
        assert table[column][0].as_py() == pytest.approx(.03 * 25 / 26)
        assert metadata[column]["parameters"]["plane_support"]["value"] == "0.08"
        assert metadata[column]["parameters"]["include_query_point"] is True
        roughness = f"roughness__radius_{scale}_m"
        assert table[roughness][0].as_py() == pytest.approx(.03)
        assert metadata[roughness]["parameters"]["include_query_point"] is False
    assert table["offset__radius_0p04_m__support_radius_0p08_m"].equals(
        table["offset__radius_0p05_m__support_radius_0p08_m"]
    )


def test_underdetermined_plane_has_no_normal_or_offset(tmp_path):
    source = tmp_path / "line.ply"
    _write_ply(source, [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)])
    table = compute_features(
        import_cloud(source), [Neighborhood("knn", 4)], ["nx", "offset", "roughness", "linearity"],
    )
    for feature in ("nx", "offset", "roughness"):
        assert table[f"{feature}__knn_4"].null_count == 4
    assert table["linearity__knn_4"].to_pylist() == pytest.approx([1.] * 4)
