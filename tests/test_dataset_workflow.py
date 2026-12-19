import json
from hashlib import sha256

import numpy as np
import pytest

from computo import (
    Neighborhood, build_dataset, validate_dataset, compute_features, create_dataset_specification, export_cloud,
    import_cloud, load_dataset_specification, save_dataset_specification,
)
from computo.cli import main
from computo.store import read_metadata, save_scene, write_metadata

FEATURE = "planarity__knn_4"
LABELS = {
    "field": "class",
    "mapping": [{"value": 0, "class": None}, {"value": 1, "class": "wall"}, {"value": 2, "class": "floor"}],
    "scenes": {
        "inverted.ply": {
            "field": "class",
            "mapping": [{"value": 0, "class": None}, {"value": 1, "class": "floor"}, {"value": 2, "class": "wall"}],
        },
    },
}


def _scene(tmp_path, name, xyz, labels=None):
    properties = "property double x\nproperty double y\nproperty double z\n"
    if labels is not None:
        properties += "property int class\n"
    body = [
        " ".join(map(str, (*point, labels[i]) if labels is not None else point))
        for i, point in enumerate(xyz)
    ]
    path = tmp_path / name
    path.write_text(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\n{properties}end_header\n"
                    + "\n".join(body) + "\n")
    return import_cloud(path, coordinate_unit="m")


@pytest.fixture
def training(tmp_path):
    source = _scene(
        tmp_path, "train.ply",
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1)],
        [0, 1, 2, 1, 2],
    )
    computed = compute_features(source, [Neighborhood("knn", 4)], ["planarity"])
    return source, computed


def test_specification_round_trip_and_scene_specific_and_unlabeled_build(tmp_path, training, monkeypatch):
    _, computed = training
    specification = create_dataset_specification(computed, [FEATURE], labels=LABELS, z_score_standardisation=True)
    path = tmp_path / "specification.json"
    save_dataset_specification(specification, path)
    specification = load_dataset_specification(path)

    with monkeypatch.context() as cache_test:
        def unexpected_index(*args, **kwargs):
            pytest.fail("Using a stored feature should not build a geometry index")
        cache_test.setattr("computo.compute.cKDTree", unexpected_index)
        train = build_dataset(computed, specification)

    assert train["label"].to_pylist() == [None, "wall", "floor", "wall", "floor"]
    assert train[FEATURE].to_numpy().mean() == pytest.approx(0, abs=1e-14)
    points = [(2, 2, 2), (3, 2, 2), (2, 3, 2), (3, 3, 2)]
    scene = _scene(tmp_path, "inverted.ply", points, [2, 1, 2, 0])
    inverted = build_dataset(scene, specification)
    assert inverted["label"].to_pylist() == ["wall", "floor", "wall", None]
    blind_scene = _scene(tmp_path, "test.ply", points)
    with pytest.raises(ValueError, match="Missing field"):
        build_dataset(blind_scene, specification)
    blind = build_dataset(blind_scene, specification, unlabeled=True)
    assert blind.schema.equals(train.schema, check_metadata=False)
    assert blind["label"].null_count == blind.num_rows
    report = validate_dataset(train, against=blind)
    assert report["ok"]
    assert "explicitly built in unlabeled mode" in report["against"]["skipped"][0]


def test_conformity_catches_wrong_column_order_engine_and_unknown_labels(tmp_path, training):
    _, computed = training
    specification = create_dataset_specification(computed, [FEATURE], labels=LABELS)
    train = build_dataset(computed, specification)
    metadata = read_metadata(train)
    metadata["features"][FEATURE]["engine_version"] = "other"
    table = write_metadata(train.select([FEATURE, "point_id", "label"]), metadata)
    report = validate_dataset(table, specification)
    assert not report["ok"]
    assert any("order" in error for error in report["errors"])
    assert any("engine" in error for error in report["errors"])

    invalid = _scene(tmp_path, "unknown.ply", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [9, 1, 1])
    with pytest.raises(ValueError, match="Unmapped labels"):
        build_dataset(invalid, specification)


def test_leakage_detects_same_source_exact_and_approximate_matches(tmp_path, training):
    source, computed = training
    specification = create_dataset_specification(computed, [FEATURE])
    train = build_dataset(computed, specification)
    assert validate_dataset(train, against=train)["overlap"]["shared_source_point_ids"] == 5

    new_cloud = _scene(tmp_path, "another.ply", [(0, 0, 0), (1.001, 0, 0), (3, 2, 2), (3, 3, 2)])
    test = build_dataset(new_cloud, specification)
    excluded = validate_dataset(train, against=test)
    assert excluded["ok"]
    assert sum("unverified" in message for group in ("warnings", "skipped") for message in excluded[group]) == 1
    strict = validate_dataset(train, against=test, overlap_tolerance=.002, strict=True)
    assert not strict["ok"]
    assert len(strict["errors"]) == 1
    assert "The common frame is unverified" in strict["errors"][0]
    assert "Tolerance-based overlap was skipped" in strict["errors"][0]

    disjoint = build_dataset(_scene(tmp_path, "disjoint.ply", [(20, 0, 0), (21, 0, 0)]), specification)
    clean = validate_dataset(train, against=disjoint, strict=True)
    assert clean["ok"]
    assert clean["overlap"]["exact"] == 0
    assert not any("frame" in item.lower() for group in ("warnings", "skipped") for item in clean[group])
    report = validate_dataset(
        train, against=test, left_geometry=source, right_geometry=new_cloud,
        shared_frame=True, overlap_tolerance=.002,
    )
    assert not report["ok"]
    assert report["overlap"]["exact"] == 1
    assert report["overlap"]["within_tolerance_excluding_exact"] == 1
    assert report["overlap"]["exact_examples"][0]["point_id"] == 0


@pytest.mark.parametrize("ext", ["las", "laz", "ply", "e57"])
def test_cloud_export_round_trip_and_hashed_sidecar(tmp_path, training, ext):
    source, computed = training
    specification = create_dataset_specification(computed, [FEATURE], labels=LABELS)
    dataset = build_dataset(computed, specification)
    path = tmp_path / f"export.{ext}"
    manifest = export_cloud(dataset, path, geometry=source)
    imported = import_cloud(path)
    assert imported.num_rows == dataset.num_rows
    assert np.allclose(imported["x"].to_numpy(), source["x"].to_numpy())
    assert manifest["sha256"] == sha256(path.read_bytes()).hexdigest()
    assert json.loads(path.with_name(path.name + ".json").read_text()) == manifest
    assert read_metadata(imported)["export_manifest"]["scene"]["features"] == specification["features"]
    if ext == "e57":
        assert FEATURE in manifest["omitted_columns"]
    else:
        feature_alias = manifest["columns"][FEATURE]["field"]
        label_alias = manifest["columns"]["label"]["field"]
        assert imported[f"attr__{feature_alias}"].to_numpy() == pytest.approx(dataset[FEATURE].to_numpy())
        assert imported[f"attr__{label_alias}"].to_pylist() == [-1, 1, 0, 1, 0]


def test_check_cli_reports_leakage_with_nonzero_exit_status(tmp_path, training, capsys):
    _, computed = training
    specification = create_dataset_specification(computed, [FEATURE])
    table = build_dataset(computed, specification)
    output = tmp_path / "dataset.parquet"
    save_scene(table, output)
    assert main(["check", str(output), "--against", str(output)]) == 1
    assert "Leakage:" in json.loads(capsys.readouterr().out)["errors"][0]


def test_recipe_reuses_a_matching_cache_even_when_engine_is_unavailable(training):
    source, computed = training
    older = read_metadata(computed)
    older["features"][FEATURE]["engine_version"] = "previous"
    old_cache = write_metadata(computed, older)
    specification = create_dataset_specification(old_cache, [FEATURE])
    assert build_dataset(old_cache, specification)[FEATURE].equals(old_cache[FEATURE])
    with pytest.raises(ValueError, match="Installed engine or scale differs"):
        build_dataset(source, specification)


@pytest.mark.parametrize("frame", [None, "gravina-local"])
def test_subset_las_overlap_survives_without_original_files(tmp_path, frame):
    import laspy

    original = laspy.create(point_format=3)
    original.x, original.y, original.z = [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 0]
    paths = [tmp_path / "train.las", tmp_path / "test.las"]
    original.write(paths[0])
    subset = laspy.LasData(original.header)
    subset.points = original.points[::2].copy()
    subset.write(paths[1])
    sources = [import_cloud(path, coordinate_unit="m", coordinate_frame=frame) for path in paths]
    computed = compute_features(sources[0], [Neighborhood("knn", 4)], ["planarity"])
    specification = create_dataset_specification(computed, [FEATURE])
    datasets = []
    for path, source in zip(paths, sources):
        target = path.with_suffix(".parquet")
        save_scene(build_dataset(source, specification), target)
        path.unlink()
        from computo.store import load_scene
        datasets.append(load_scene(target))
    report = validate_dataset(datasets[1], against=datasets[0])
    assert report["overlap"]["exact"] == 2
    assert report["ok"] == (frame is None)
    if frame is None:
        assert any("Strong possible leakage" in warning for warning in report["warnings"])
    else:
        assert any("Leakage:" in error for error in report["errors"])


def test_overlap_checks_duplicate_coordinates_even_with_disjoint_source_ids(tmp_path):
    source = _scene(tmp_path, "coincident.ply", [(0, 0, 0), (0, 0, 0), (1, 0, 0), (0, 1, 0)])
    cached = compute_features(source, [Neighborhood("knn", 4)], ["planarity"])
    specification = create_dataset_specification(cached, [FEATURE])
    left = build_dataset(source.take([0, 2]), specification)
    right = build_dataset(source.take([1, 3]), specification)
    report = validate_dataset(left, against=right)
    assert not report["ok"]
    assert report["overlap"]["shared_source_point_ids"] == 0
    assert report["overlap"]["exact"] == 1
