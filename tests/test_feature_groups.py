import csv

from computo import (
    Neighborhood, analyze, build_dataset, validate_dataset, compute_features, create_dataset_specification,
    derive_feature, import_cloud, write_report,
)
from computo.store import read_metadata


def _scene(path, shift):
    path.parent.mkdir()
    content = "\n".join(
        f"{x + shift} {y} {z} {100 + n * 10} 110 150 {n % 2}"
        for n, (x, y, z) in enumerate([(0, 0, 0), (1, 0, .1), (0, 1, .2), (1, 1, 0), (2, 0, .3), (2, 1, .1)])
    )
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 6\nproperty double x\nproperty double y\nproperty double z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar class\nend_header\n"
        + content + "\n"
    )
    return import_cloud(path, coordinate_unit="m")


def test_groups_sampling_and_ranked_identity_in_report(tmp_path):
    a = _scene(tmp_path / "a" / "scene.ply", 0)
    b = _scene(tmp_path / "b" / "scene.ply", 10)
    geo = ["anisotropy", "sphericity", "offset"]
    columns = ["anisotropy__knn_6", "sphericity__knn_6", "offset__radius_4_m", "red_raw"]
    mapped = {"field": "class", "mapping": [{"value": 0, "class": "crack"}, {"value": 1, "class": "intact"}]}
    scales = [Neighborhood("knn", 6)]
    support = Neighborhood("radius", "4", "m")
    first = compute_features(a, scales, geo, offset_support=support, group="geometric")
    first = compute_features(first, scales, ["red_raw"], group="radiometric")
    first = derive_feature(first, "contrast", ["red_raw"], neighborhood=scales[0])
    assert read_metadata(first)["features"]["red_raw__contrast__knn_6"]["group"] == "radiometric"
    specification = create_dataset_specification(first, columns, labels=mapped)
    assert specification["specification_version"] == 3
    assert [entry["group"] for entry in specification["columns"]] == ["geometric"] * 3 + ["radiometric"]
    left, right = build_dataset(first, specification), build_dataset(b, specification)
    report = validate_dataset(left)
    assert report["ok"]
    assert any("Radiometric model inputs" in warning for warning in report["warnings"])
    result = analyze([left, right], sample_size="all", positive="crack", cross_correlation=True)
    assert result.settings["sample_size"] is None
    assert [scene["name"] for scene in result.settings["scenes"]] == ["scene.ply", "scene.ply (2)"]
    ranks = result.tables["rankings"]
    grouped = next(row for row in ranks if row["feature"] == "anisotropy")
    assert set(grouped["equivalent_columns"].split(", ")) == set(columns[:2])
    assert not any(row["feature"] == "sphericity" for row in ranks)
    assert len(result.tables["cross_correlations"]) == 9
    output = tmp_path / "report"
    html = write_report(result, output).read_text(encoding="utf-8")
    assert "Geometric features" in html and "Radiometric features" in html and "Cross-correlation" in html
    assert "All points. Seed 0." in html
    assert "offset, support r = 4 m" in html
    assert "crack vs intact" in html
    assert (output / "geometric-correlation.svg").is_file()
    assert (output / "radiometric-auc-heatmap.svg").is_file()
    assert "Unscaled" in html
    assert not (output / "radiometric-auc-curves.svg").exists()
    with (output / "separability.csv").open(newline="", encoding="utf-8") as stream:
        comparisons = list(csv.DictReader(stream))
    assert {row["scene_name"] for row in comparisons if row["scope"] == "scene"} == {"scene.ply", "scene.ply (2)"}
    assert all(":" in row["scene"] for row in comparisons if row["scope"] == "scene")

    only_rgb = analyze([left, right], group="radiometric")
    assert [info["column"] for info in only_rgb.features] == ["red_raw"]
    assert not only_rgb.tables["cross_correlations"]
