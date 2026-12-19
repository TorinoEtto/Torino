import csv

import numpy as np
import pyarrow as pa
import pytest

from torino_features import Neighborhood, analyze, compute_features, import_cloud, write_report

COLUMNS = ["planarity__knn_4", "linearity__knn_4"]


def _scene(tmp_path, name, first, second, classes):
    path = tmp_path / name
    body = "\n".join(f"{i} 0 0 {label}" for i, label in enumerate(classes))
    path.write_text(
        f"ply\nformat ascii 1.0\nelement vertex {len(classes)}\nproperty double x\nproperty double y\n"
        "property double z\nproperty int class\nend_header\n" + body + "\n"
    )
    table = compute_features(import_cloud(path), [Neighborhood("knn", 4)], ["planarity", "linearity"])
    metadata = table.schema.metadata
    for name, values in zip(COLUMNS, [first, second]):
        table = table.set_column(table.column_names.index(name), name, pa.array(values, type=pa.float64()))
    return table.replace_schema_metadata(metadata)


def test_auc_effect_size_orientation_and_scene_ranking(tmp_path):
    a = _scene(tmp_path, "up.ply", [0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2])
    b = _scene(tmp_path, "down.ply", [2, 2, 1, 1, 0, 0], [1, 0, 1, 0, 1, 0], [0, 0, 1, 1, 2, 2])
    result = analyze([a, b], COLUMNS, label_field="class", positive="2")
    separation = result.tables["separability"]
    contrasts = {(row["kind"], row["positive"], row["negative"]) for row in separation}
    assert contrasts == {("pairwise", "0", "1"), ("pairwise", "2", "0"),
                         ("pairwise", "2", "1"), ("one_vs_rest", "0", None),
                         ("one_vs_rest", "1", None), ("one_vs_rest", "2", None)}
    output = tmp_path / "multiclass"
    html = write_report(result, output).read_text(encoding="utf-8")
    assert "One-vs-rest overview" in html
    assert "Best feature and scale per class" in html
    assert "Pooled ROC AUC" in (output / "auc-heatmap.svg").read_text(encoding="utf-8")
    assert "one vs rest" in (output / "auc-curves.svg").read_text(encoding="utf-8")

    pair = [row for row in separation if row["positive"] == "2" and row["negative"] == "0"
            and row["column"] == COLUMNS[0]]
    assert [row["auc"] for row in pair] == [.5, 1., 0.]
    assert [row["cliffs_delta"] for row in pair] == [0., 1., -1.]
    assert [row["direction"] for row in pair] == ["tie", "higher_is_positive", "lower_is_positive"]
    assert all(row["q_value"] >= row["p_value"] for row in pair)
    rank = next(row for row in result.tables["rankings"]
                if row["column"] == COLUMNS[0] and row["positive"] == "2" and row["negative"] == "0")
    assert rank["scene_auc_median"] == 1
    assert rank["pooled_auc"] == .5
    assert rank["scenes_valid"] == 2
    assert rank["scenes_positive_high"] == rank["scenes_positive_low"] == 1


def test_unlabeled_report_includes_standalone_plotly_and_figures(tmp_path):
    table = _scene(tmp_path, "one.ply", [1, 2, 3, 4], [4, 3, 2, 1], [1, 2, 3, 0])
    result = analyze([table], unlabeled=True)
    assert not result.tables["separability"]
    assert result.tables["correlations"][0]["rho"] == pytest.approx(-1)
    assert len(result.tables["redundancy"]) == 4  # One group of two features in both populations.
    output = tmp_path / "report"
    path = write_report(result, output)
    html = path.read_text(encoding="utf-8")
    assert "Unlabeled analysis" in html and "Plotly.newPlot" in html
    assert "cdn.plot.ly/plotly-" not in html.split("<main>", 1)[0]
    assert (output / "correlation.svg").exists()
    assert (output / "distribution.png").exists()
    assert not (output / "auc-heatmap.svg").exists()
    with (output / "descriptives.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 4


def test_seeded_sampling_retains_small_strata(tmp_path):
    labels = [0] * 30 + [1] * 9 + [2]
    values = np.arange(len(labels))
    scene = _scene(tmp_path, "sample.ply", values, values, labels)
    first = analyze([scene], label_field="class", sample_size=12, seed=4)
    other = analyze([scene], label_field="class", sample_size=12, seed=4)
    assert first.tables == other.tables
    counts = [row for row in first.tables["sample_counts"] if row["scope"] == "pooled"]
    assert sum(row["sample_n"] for row in counts if row["group"] == "class") == 12
    assert next(row for row in counts if row["class"] == "2")["sample_n"] == 1
    rare = [row for row in first.tables["separability"] if "2" in (row["positive"], row["negative"])]
    assert all(row["auc"] is None for row in rare if row["kind"] == "pairwise")


def test_analysis_maps_labels_and_reports_typed_codes_per_scene(tmp_path):
    a = _scene(tmp_path, "up.ply", [1, 1, 0, 0, 2, 2], [1, 1, 0, 0, 2, 2], [0, 0, 1, 1, 2, 2])
    b = _scene(tmp_path, "down.ply", [0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2])
    mapping = {"field": "class", "mapping": [
        {"value": 0, "class": "crack"}, {"value": 1, "class": "intact"}, {"value": 2, "class": None},
    ]}
    with pytest.raises(ValueError, match="several names"):
        analyze([a, b], labels={**mapping, "scenes": {
            "down.ply": {**mapping, "mapping": [
                {"value": 0, "class": "intact"}, {"value": 1, "class": "crack"}, {"value": 2, "class": None},
            ]},
        }}, positive="0")
    result = analyze([a], labels=mapping, positive="0")
    rows = result.tables["separability"]
    assert {row["positive_class_name"] for row in rows} == {"crack"}
    assert {row["negative_class_name"] for row in rows} == {"intact"}
    assert {row["positive_raw_value"] for row in rows} == {0}
    assert {row["negative_raw_value"] for row in rows} == {1}
    assert {row["class_name"] for row in result.tables["descriptives"]} == {None, "crack", "intact"}
