"""Interactive standalone HTML and archival CSV, PNG and SVG reports."""

import csv
from html import escape
import json
from pathlib import Path

import numpy as np

from .store import atomic_output, save_json

HEADERS = {
    "descriptives": (
        "scope", "scene", "group", "class", "raw_value", "class_name", "column", "sample_n", "valid_n", "missing_n",
        "missing_fraction", "min", "q1", "median", "q3", "max", "iqr",
    ),
    "sample_counts": ("scope", "scene", "group", "class", "raw_value", "class_name", "population_n", "sample_n"),
    "separability": (
        "scope", "scene", "kind", "positive", "positive_raw_value", "positive_class_name",
        "negative", "negative_raw_value", "negative_class_name", "column", "positive_valid_n",
        "negative_valid_n", "auc", "oriented_auc", "direction", "cliffs_delta", "p_value", "q_value",
    ),
    "rankings": (
        "kind", "positive", "positive_raw_value", "positive_class_name",
        "negative", "negative_raw_value", "negative_class_name", "rank", "column", "feature", "scene_auc_median",
        "scene_auc_iqr", "scenes_valid", "scenes_total", "scenes_positive_high", "scenes_positive_low",
        "pooled_auc", "pooled_direction", "best_scale",
    ),
    "correlations": ("scope", "scene", "left", "right", "valid_n", "rho", "same_feature", "same_scale"),
    "redundancy": ("scope", "scene", "group", "column"),
    "identities": ("kind", "value", "unit", "identity", "columns"),
}
HEADERS["best_scales"] = HEADERS["rankings"]


def _csv(path, rows, fields):
    with atomic_output(path) as staged:
        with staged.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def _contrast(row):
    return row["kind"], row["positive"], row["negative"]


def _contrast_title(key):
    kind, positive, negative = key
    return f"{positive} vs {negative}" if kind == "pairwise" else f"{positive} vs rest"


def _scale(info):
    item = info["neighborhood"]
    return f"k={item['value']}" if item["kind"] == "knn" else f"r={item['value']} {item['unit'] or 'coord'}"


def _feature_label(info):
    if info["parameters"].get("operation") == "gradient":
        return f"{info['feature']} → {info['parameters']['source_columns'][1].split('__', 1)[1]}"
    return (info["feature"] if "__support_" not in info["column"] else
            f"{info['feature']} ({info['column'].split('__support_', 1)[1]})")


def _auc_matrix(rows, features):
    feature_labels = sorted({_feature_label(info) for info in features.values()})
    scales = sorted(
        {(info["neighborhood"]["kind"], float(info["neighborhood"]["value"]), _scale(info))
         for info in features.values()},
    )
    scale_names = [name for _, _, name in scales]
    matrix = np.full((len(feature_labels), len(scale_names)), np.nan)
    for row in rows:
        info = features[row["column"]]
        if row["oriented_auc"] is not None:
            matrix[feature_labels.index(_feature_label(info)), scale_names.index(_scale(info))] = row["oriented_auc"]
    return scale_names, feature_labels, matrix


def _correlation_matrix(rows, names, descriptions):
    matrix = np.full((len(names), len(names)), np.nan)
    for index, name in enumerate(names):
        bounds = descriptions[name]
        if bounds["valid_n"] >= 3 and bounds["min"] < bounds["max"]:
            matrix[index, index] = 1
    for row in rows:
        if row["rho"] is not None:
            a, b = names.index(row["left"]), names.index(row["right"])
            matrix[a, b] = matrix[b, a] = row["rho"]
    return matrix


def _tables_html(rows, fields):
    if not rows:
        return "<p>No eligible results.</p>"
    head = "".join(f"<th>{escape(field.replace('_', ' ').capitalize())}</th>" for field in fields)
    lines = []
    for row in rows:
        cells = []
        for field in fields:
            value = row.get(field)
            text = "" if value is None else f"{value:.5g}" if isinstance(value, float) else str(value)
            cells.append(f"<td>{escape(text)}</td>")
        lines.append("<tr>" + "".join(cells) + "</tr>")
    return "<table><thead><tr>" + head + "</tr></thead><tbody>" + "".join(lines) + "</tbody></table>"


def _heatmap_static(Figure, output, stem, title, labels_x, labels_y, data, bounds, palette):
    fig = Figure(figsize=(max(6, min(18, .4 * len(labels_x))), max(4, min(16, .32 * len(labels_y)))))
    axis = fig.subplots()
    drawn = axis.imshow(data, vmin=bounds[0], vmax=bounds[1], cmap=palette, aspect="auto")
    axis.set_xticks(range(len(labels_x)), labels_x, rotation=45, ha="right", fontsize=8)
    axis.set_yticks(range(len(labels_y)), labels_y, fontsize=8)
    axis.set_title(title)
    fig.colorbar(drawn, ax=axis)
    _save_figure(fig, output, stem)


def _save_figure(fig, output, name):
    fig.tight_layout()
    for extension in ("png", "svg"):
        with atomic_output(output / f"{name}.{extension}") as temporary:
            fig.savefig(temporary, dpi=160)


def _distributions(plotly, Figure, output, descriptions):
    groups = {}
    for row in descriptions:
        if row["valid_n"]:
            groups.setdefault(row["column"], []).append(row)
    figure = plotly.Figure()
    names = list(groups)
    for index, (column, rows) in enumerate(groups.items()):
        figure.add_trace(plotly.Box(
            name=column, x=[row["class"] or "All points" for row in rows], boxpoints=False,
            lowerfence=[row["min"] for row in rows], q1=[row["q1"] for row in rows],
            median=[row["median"] for row in rows], q3=[row["q3"] for row in rows],
            upperfence=[row["max"] for row in rows], visible=index == 0,
        ))
    if names:
        figure.update_layout(
            title=f"Distribution of {names[0]}",
            updatemenus=[{"buttons": [
                {"label": column, "method": "update",
                 "args": [{"visible": [name == column for name in names]}, {"title": f"Distribution of {column}"}]}
                for column in names
            ]}],
        )
        fig = Figure(figsize=(max(6, len(groups[names[0]])), 4.5))
        axis = fig.subplots()
        stats = [
            {"label": row["class"] or "All points", "med": row["median"], "q1": row["q1"],
             "q3": row["q3"], "whislo": row["min"], "whishi": row["max"], "fliers": []}
            for row in groups[names[0]]
        ]
        axis.bxp(stats, showfliers=False)
        axis.set_title(f"Distribution of {names[0]}")
        axis.tick_params(axis="x", labelrotation=25)
        _save_figure(fig, output, "distribution")
    return figure


def _auc_figures(plotly, Figure, output, rows, features):
    by_contrast = {}
    for row in rows:
        by_contrast.setdefault(_contrast(row), []).append(row)
    heatmaps, curves = plotly.Figure(), plotly.Figure()
    if not by_contrast:
        return heatmaps, curves
    choices, curve_groups, heat_groups = [], [], []
    for index, (contrast, group) in enumerate(by_contrast.items()):
        title = _contrast_title(contrast)
        choices.append(title)
        x, y, matrix = _auc_matrix(group, features)
        heatmaps.add_trace(plotly.Heatmap(
            x=x, y=y, z=matrix, zmin=.5, zmax=1, colorscale="Viridis", visible=index == 0,
        ))
        heat_groups.append(index)
        series = {}
        for row in group:
            scale = features[row["column"]]["neighborhood"]
            label = f"{_feature_label(features[row['column']])} · {scale['kind']}"
            series.setdefault(label, []).append((float(scale["value"]), _scale(features[row["column"]]), row["oriented_auc"]))
        if index == 0:
            _heatmap_static(Figure, output, "auc-heatmap", f"Pooled AUC: {title}", x, y, matrix, (.5, 1), "viridis")
            fig = Figure(figsize=(8, 5))
            axis = fig.subplots()
        for name, points in sorted(series.items()):
            points = sorted(points)
            scales = [point[1] for point in points]
            aucs = [point[2] for point in points]
            curves.add_trace(plotly.Scatter(
                x=scales, y=aucs, mode="lines+markers", name=name, visible=index == 0,
            ))
            curve_groups.append(index)
            if index == 0:
                axis.plot(scales, aucs, "o-", label=name)
        if index == 0:
            axis.set(ylim=(.5, 1), ylabel="Oriented AUC", title=f"Pooled AUC by scale: {title}")
            axis.tick_params(axis="x", labelrotation=30)
            axis.legend(fontsize=7)
            _save_figure(fig, output, "auc-curves")
    for figure, groups, title in (
        (heatmaps, heat_groups, "Pooled AUC heatmap"),
        (curves, curve_groups, "Pooled AUC by scale"),
    ):
        figure.update_layout(
            title=f"{title}: {choices[0]}",
            updatemenus=[{"buttons": [
                {"label": choice, "method": "update",
                 "args": [{"visible": [group == index for group in groups]}, {"title": f"{title}: {choice}"}]}
                for index, choice in enumerate(choices)
            ]}],
        )
    curves.update_yaxes(range=[.5, 1])
    curves.update_xaxes(type="category")
    return heatmaps, curves


def write_report(analysis, output):
    """Write all tables and a standalone interactive report to a directory."""
    # Import plotting backends only when the caller requests a report.
    from matplotlib.figure import Figure
    import plotly.graph_objects as go

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in analysis.tables.items():
        _csv(output / f"{name}.csv", rows, HEADERS[name])
    save_json({"settings": analysis.settings, "features": analysis.features}, output / "analysis.json")
    features = {info["column"]: info for info in analysis.features}
    names = list(features)
    descriptions = [row for row in analysis.tables["descriptives"] if row["scope"] == "pooled"]
    pooled_auc = [row for row in analysis.tables["separability"] if row["scope"] == "pooled"]
    all_rows = {row["column"]: row for row in descriptions if row["group"] == "all"}
    correlations = [row for row in analysis.tables["correlations"] if row["scope"] == "pooled"]
    corr_values = _correlation_matrix(correlations, names, all_rows)
    correlation_figure = go.Figure(go.Heatmap(x=names, y=names, z=corr_values, zmin=-1, zmax=1, colorscale="RdBu"))
    correlation_figure.update_layout(title="Pooled Spearman correlations")
    _heatmap_static(
        Figure, output, "correlation", "Pooled Spearman correlations",
        names, names, corr_values, (-1, 1), "RdBu",
    )
    distribution = _distributions(go, Figure, output, descriptions)
    auc_heatmaps, auc_curves = _auc_figures(go, Figure, output, pooled_auc, features)
    charts = [figure for figure in (distribution, correlation_figure, auc_heatmaps, auc_curves) if figure.data]
    fragments = [figure.to_html(full_html=False, include_plotlyjs=(i == 0)) for i, figure in enumerate(charts)]
    scene_rows = analysis.settings["scenes"]
    links = " · ".join(f'<a href="{name}.csv">{name.replace("_", " ")}</a>' for name in analysis.tables)
    labels = "Unlabeled analysis" if not analysis.settings["classes"] else "Class analysis and feature ranking"
    sections = [
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>Torino feature analysis</title>",
        "<style>body{font:16px system-ui;margin:2rem auto;max-width:95%;color:#17232c}"
        "table{border-collapse:collapse;font-size:.88rem}td,th{padding:.35rem .7rem;border:1px solid #d5dadf}"
        "thead{background:#edf1f4}summary{cursor:pointer;font-weight:600;margin:.8rem 0}"
        "details{overflow:auto}footer{margin-top:1.5rem}</style><main>",
        "<h1>Torino feature analysis</h1>",
        f"<p>{labels}. Up to {analysis.settings['sample_size']:,} points per population with seed "
        f"{analysis.settings['seed']}. Aggregate and per-scene populations are sampled separately.</p>",
        _tables_html(scene_rows, ("file", "points")),
        *fragments,
        "<details open><summary>Feature ranking</summary>",
        _tables_html(analysis.tables["rankings"], HEADERS["rankings"]),
        "</details><details><summary>Per-scene and pooled separability</summary>",
        _tables_html(analysis.tables["separability"], HEADERS["separability"]),
        "</details><details><summary>Descriptive statistics</summary>",
        _tables_html(analysis.tables["descriptives"], HEADERS["descriptives"]),
        "</details><details><summary>Redundant and algebraically related features</summary>",
        _tables_html(analysis.tables["redundancy"], HEADERS["redundancy"]),
        _tables_html(analysis.tables["identities"], HEADERS["identities"]),
        "</details><details><summary>Sample counts and settings</summary>",
        _tables_html(analysis.tables["sample_counts"], HEADERS["sample_counts"]),
        f"<pre>{escape(json.dumps(analysis.settings, indent=2, ensure_ascii=False))}</pre></details>",
        "<p>AUC orientation uses the same sample as effect size. Rank-test p-values are exploratory on "
        "spatially correlated points. Each population and contrast is a separate false-discovery-rate family.</p>",
        f"<footer>CSV exports · {links}</footer></main></html>",
    ]
    with atomic_output(output / "report.html") as temporary:
        temporary.write_text("\n".join(sections), encoding="utf-8")
    return output / "report.html"
