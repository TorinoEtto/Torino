import numpy as np
import pytest

from computo import (
    Neighborhood, analyze, build_dataset, compute_features, create_dataset_specification, derive_feature, import_cloud,
)
from computo.compute import compute_requests
from computo.store import read_metadata


def _cloud(tmp_path, points, colors=None):
    path = tmp_path / "geometry.ply"
    properties = "property double x\nproperty double y\nproperty double z\n"
    if colors is not None:
        properties += "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty float intensity\n"
    rows = (points if colors is None else [(*p, *c) for p, c in zip(points, colors)])
    path.write_text(
        f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n{properties}end_header\n"
        + "\n".join(" ".join(map(str, row)) for row in rows) + "\n"
    )
    return import_cloud(path, coordinate_unit="m")


def test_curvature_at_paraboloid_vertex_and_local_density(tmp_path):
    points = [(0., 0., 0.), *[(x/10, y/10, (x*x + y*y)/100)
                              for x in range(-2, 3) for y in range(-2, 3) if x or y]]
    scene = _cloud(tmp_path, points)
    computed = compute_features(
        scene, [Neighborhood("radius", ".5", "m")],
        ["mean_curvature", "gaussian_curvature", "surface_density", "volume_density", "z_std"],
    )
    assert computed["mean_curvature__radius_0p5_m"][0].as_py() == pytest.approx(2)
    assert computed["gaussian_curvature__radius_0p5_m"][0].as_py() == pytest.approx(4)
    assert computed["surface_density__radius_0p5_m"][0].as_py() == pytest.approx(24 / (np.pi * .5**2))
    assert computed["volume_density__radius_0p5_m"][0].as_py() == pytest.approx(24 / (4/3 * np.pi * .5**3))
    assert computed["z_std__radius_0p5_m"][0].as_py() == pytest.approx(np.std(np.asarray(points)[:, 2]))


def test_hue_statistics_wrap_and_grayscale_has_no_hue(tmp_path):
    scene = _cloud(tmp_path, [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                   [(255, 15, 0, 1), (255, 0, 15, 3), (120, 120, 120, 9)])
    computed = compute_features(
        scene, [Neighborhood("knn", 3)],
        ["hue_raw", "hue_median", "hue_iqr", "red_raw", "intensity_median"],
    )
    assert computed["hue_raw"].to_pylist()[-1] is None
    h = computed["hue_median__knn_3"][0].as_py()
    assert min(h, 1 - h) == pytest.approx(0, abs=1e-14)
    assert computed["hue_iqr__knn_3"][0].as_py() < .02
    assert computed["red_raw"][2].as_py() == pytest.approx(120/255)
    assert computed["intensity_median__knn_3"].to_pylist() == [3., 3., 3.]


def test_raw_radiometry_is_unscaled_and_legacy_aliases_replay(tmp_path, monkeypatch):
    scene = _cloud(tmp_path, [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                   [(255, 0, 0, 1), (100, 0, 0, 3), (120, 120, 120, 9)])

    def reject_spatial_index(*args, **kwargs):
        pytest.fail("Raw feature computation must not build a neighborhood index.")

    monkeypatch.setattr("computo.compute.cKDTree", reject_spatial_index)
    raw = compute_features(scene, [], ["red_raw", "intensity_raw"])
    assert raw.column_names[-2:] == ["red_raw", "intensity_raw"]
    assert read_metadata(raw)["features"]["red_raw"]["neighborhood"] is None
    assert raw["intensity_raw"].to_pylist() == [1, 3, 9]
    scales = [Neighborhood("knn", 2), Neighborhood("knn", 3)]
    legacy = compute_requests(scene, [("red_raw", scale, None) for scale in scales])
    names = ["red_raw__knn_2", "red_raw__knn_3"]
    replayed = build_dataset(scene, create_dataset_specification(legacy, names))
    assert replayed.column_names == ["point_id", *names]
    assert all(replayed[name].equals(raw["red_raw"]) for name in names)
    info, = analyze([replayed], unlabeled=True).features
    assert info["feature"] == "red_raw" and info["neighborhood"] is None


def test_gradients_angles_and_contrasts_replay_through_recipe(tmp_path):
    scene = _cloud(tmp_path, [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
    cache = compute_features(scene, [Neighborhood("knn", 3), Neighborhood("knn", 4)],
                             ["number_of_neighbors", "nx", "ny", "nz"])
    gradient = "number_of_neighbors__knn_3__gradient_to_knn_4"
    cache = derive_feature(cache, "gradient", ["number_of_neighbors__knn_3", "number_of_neighbors__knn_4"])
    assert cache[gradient].to_pylist() == pytest.approx([1 / np.log(4/3)] * 4)
    cache = derive_feature(cache, "contrast", ["number_of_neighbors__knn_3"])
    for operation in ("normal_change", "normal_mean_angle"):
        cache = derive_feature(cache, operation, ["nx__knn_4", "ny__knn_4", "nz__knn_4"])
        assert cache[f"{operation}__knn_4"].to_pylist() == pytest.approx([0.] * 4)
    columns = [gradient, "normal_mean_angle__knn_4", "number_of_neighbors__knn_3__contrast"]
    dataset = build_dataset(scene, create_dataset_specification(cache, columns))
    assert dataset.column_names == ["point_id", *columns]
    for name in columns:
        assert dataset[name].equals(cache[name])
    assert read_metadata(dataset)["features"][gradient]["parameters"]["source_columns"] == [
        "number_of_neighbors__knn_3", "number_of_neighbors__knn_4"
    ]
