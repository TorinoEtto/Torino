import pyarrow as pa
import pytest

from computo import Neighborhood, analyze, build_dataset, validate_dataset, compute_features, create_dataset_specification, import_cloud
from computo.compute import REFERENCE_ENGINE, compute_requests
from computo.derived import derive_feature
from computo.store import load_scene, read_metadata, save_scene, write_metadata


@pytest.fixture
def cloud(tmp_path):
    path = tmp_path / "square.ply"
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty double x\nproperty double y\n"
        "property double z\nend_header\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n"
    )
    return import_cloud(path, coordinate_unit="m")


def test_legacy_engine_cache_and_recipe_migrate(cloud, tmp_path):
    column, derived = "planarity__radius_2_m", "planarity__radius_2_m__contrast"
    reference = compute_features(cloud, [Neighborhood("radius", "2", "m")], ["planarity"], storage_dtype="float64")
    metadata = read_metadata(reference)
    spec = metadata["features"][column]
    spec.update(engine="jakteristics", engine_version="0.6.2")
    spec["parameters"].update(adapter_version=1, neighbor_cap=50_000)
    legacy = write_metadata(reference.set_column(reference.column_names.index(column), column,
                                                pa.array([.25] * reference.num_rows)), metadata)
    legacy = derive_feature(legacy, "contrast", [column])
    path = tmp_path / "revision-1.parquet"
    save_scene(legacy, path)
    legacy = load_scene(path)
    assert legacy[column].to_pylist() == [.25] * legacy.num_rows
    specification = create_dataset_specification(legacy, [column, derived])
    computed = build_dataset(legacy, specification)
    assert computed.column_names == ["point_id", column, derived]
    assert computed[column].equals(reference[column])
    assert computed[derived].equals(derive_feature(reference, "contrast", [column])[derived])
    assert build_dataset(cloud, specification).equals(computed)
    changes = read_metadata(computed)["dataset"]["engine_changes"]
    assert changes == {name: {"expected": "jakteristics", "actual": REFERENCE_ENGINE}
                       for name in (column, derived)}
    report = validate_dataset(computed, strict=True)
    assert report["ok"]
    assert len([message for message in report["warnings"] if "Engine changed" in message]) == 2


def test_legacy_fixed_offset_recipe_keeps_columns_but_analysis_deduplicates(cloud):
    support = Neighborhood("radius", "2", "m")
    scales = [Neighborhood("radius", value, "m") for value in ("1.5", "1.6")]
    legacy = compute_requests(cloud, [("offset", scale, support) for scale in scales])
    expected = [name for name in legacy.column_names if name.startswith("offset__")]
    assert len(expected) == 2
    specification = create_dataset_specification(legacy, expected)
    del specification["specification_version"]
    specification["recipe_version"] = 1
    for column in specification["columns"]:
        del column["group"]
    for definition in specification["features"].values():
        del definition["group"]
    applied = build_dataset(cloud, specification)
    assert applied.column_names == ["point_id", *expected]
    analysis = analyze([applied], unlabeled=True)
    assert len(analysis.features) == 1
