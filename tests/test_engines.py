import pytest

from torino_features import Neighborhood, analyze, apply_recipe, check_conformity, compute_features, create_recipe, import_cloud
from torino_features.compute import FAST_ENGINE, compute_requests
from torino_features.store import read_metadata


@pytest.fixture
def cloud(tmp_path):
    path = tmp_path / "square.ply"
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty double x\nproperty double y\n"
        "property double z\nend_header\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n"
    )
    return import_cloud(path, coordinate_unit="m")


def test_fast_engine_metadata_and_explicit_fallback(cloud, monkeypatch):
    pytest.importorskip("jakteristics")
    scales = [Neighborhood("radius", "2", "m"), Neighborhood("knn", 4)]
    names = ["planarity", "eigenvalue_sum", "nz"]
    fast = compute_features(cloud, scales, names)
    reference = compute_features(cloud, scales, names, engine="torino")
    assert fast.column_names == reference.column_names
    meta = read_metadata(fast)["features"]
    for column, spec in meta.items():
        assert spec["engine"] == (FAST_ENGINE if "__radius_" in column else "torino.scipy_ckdtree")
        assert fast[column].to_pylist() == pytest.approx(reference[column].to_pylist())
    with pytest.raises(ValueError, match="Cached definition differs"):
        compute_features(fast, scales, names, engine="torino")
    column = "planarity__radius_2_m"
    recipe = create_recipe(fast, [column])
    assert check_conformity(apply_recipe(cloud, recipe), recipe)["ok"]
    monkeypatch.setattr("torino_features.compute._jakteristics", lambda: None)
    automatic = compute_features(cloud, scales, names)
    assert automatic.column_names == fast.column_names
    assert automatic[column].equals(reference[column])
    with pytest.raises(ValueError, match="requires jakteristics"):
        apply_recipe(fast, recipe)
    fallback = apply_recipe(fast, recipe, allow_engine_fallback=True)
    assert fallback[column].equals(reference[column])
    report = check_conformity(fallback, recipe)
    assert not report["ok"]
    assert any("Engine fallback" in message for message in report["errors"])


def test_legacy_fixed_offset_recipe_keeps_columns_but_analysis_deduplicates(cloud):
    support = Neighborhood("radius", "2", "m")
    scales = [Neighborhood("radius", value, "m") for value in ("1.5", "1.6")]
    legacy = compute_requests(cloud, [("offset", scale, support, "torino") for scale in scales])
    expected = [name for name in legacy.column_names if name.startswith("offset__")]
    assert len(expected) == 2
    recipe = create_recipe(legacy, expected)
    recipe["recipe_version"] = 1
    for column in recipe["columns"]:
        del column["group"]
    for definition in recipe["features"].values():
        del definition["group"]
    applied = apply_recipe(cloud, recipe)
    assert applied.column_names == ["point_id", *expected]
    analysis = analyze([applied], unlabeled=True)
    assert len(analysis.features) == 1
