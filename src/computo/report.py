"""Interactive standalone HTML and archival CSV, PNG and SVG reports."""

import csv
from html import escape
import json
from pathlib import Path

import numpy as np

from .statistics import Analysis
from .store import atomic_output, save_json

HEADERS = {
    "descriptives": (
        "scope", "scene", "scene_name", "group", "class", "raw_value", "class_name", "column", "sample_n", "valid_n", "missing_n",
        "missing_fraction", "min", "q1", "median", "q3", "max", "iqr",
    ),
    "sample_counts": ("scope", "scene", "scene_name", "group", "class", "raw_value", "class_name", "population_n", "sample_n"),
    "separability": (
        "scope", "scene", "scene_name", "kind", "positive", "positive_raw_value", "positive_class_name",
        "negative", "negative_raw_value", "negative_class_name", "column", "positive_valid_n",
        "negative_valid_n", "auc", "oriented_auc", "direction", "cliffs_delta", "p_value", "q_value",
    ),
    "rankings": (
        "kind", "positive", "positive_raw_value", "positive_class_name",
        "negative", "negative_raw_value", "negative_class_name", "rank", "column", "feature",
        "group", "equivalent_columns", "scene_auc_median",
        "scene_auc_iqr", "scenes_valid", "scenes_total", "scenes_positive_high", "scenes_positive_low",
        "pooled_auc", "pooled_direction", "best_scale",
    ),
    "correlations": ("scope", "scene", "scene_name", "left", "right", "valid_n", "rho", "same_feature", "same_scale"),
    "redundancy": ("scope", "scene", "scene_name", "group", "column"),
    "identities": ("kind", "value", "unit", "identity", "columns"),
}
HEADERS["best_scales"] = HEADERS["rankings"]
HEADERS["cross_correlations"] = HEADERS["correlations"]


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


def _effective_scale(info):
    return (info["parameters"].get("plane_support", info["neighborhood"])
            if info["feature"] == "offset" else info["neighborhood"])


def _scale(info):
    item = _effective_scale(info)
    if item is None:
        return "Unscaled"
    return f"k={item['value']}" if item["kind"] == "knn" else f"r={item['value']} {item['unit'] or 'coord'}"


def _feature_label(info):
    if info["feature"] == "offset":
        return "offset, support " + _scale(info).replace("=", " = ")
    if info["parameters"].get("operation") == "gradient":
        return f"{info['feature']} → {info['parameters']['source_columns'][1].split('__', 1)[1]}"
    return (info["feature"] if "__support_" not in info["column"] else
            f"{info['feature']} ({info['column'].split('__support_', 1)[1]})")


def _display_columns(features):
    return {
        name: _feature_label(info) for name, info in features.items()
        if info["feature"] == "offset" or info["neighborhood"] is None
    }


def _auc_matrix(rows, features):
    feature_labels = sorted({_feature_label(info) for info in features.values()})
    scales = sorted({
        (scale["kind"], float(scale["value"]), _scale(info))
        for info in features.values() if (scale := _effective_scale(info)) is not None
    })
    scale_names = [name for _, _, name in scales]
    if any(_effective_scale(info) is None for info in features.values()):
        scale_names.insert(0, "Unscaled")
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


def _tables_html(rows, fields, display=None):
    if not rows:
        return "<p>No eligible results.</p>"
    head = "".join(f"<th>{escape(field.replace('_', ' ').capitalize())}</th>" for field in fields)
    lines = []
    for row in rows:
        cells = []
        for field in fields:
            value = row.get(field)
            if display and field == "equivalent_columns" and value:
                value = ", ".join(display.get(name, name) for name in value.split(", "))
            elif display and field in ("column", "left", "right"):
                value = display.get(value, value)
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


def _distributions(plotly, Figure, output, descriptions, stem="", display=None):
    display = display or {}
    groups = {}
    for row in descriptions:
        if row["valid_n"]:
            groups.setdefault(row["column"], []).append(row)
    figure = plotly.Figure()
    names = list(groups)
    for index, (column, rows) in enumerate(groups.items()):
        figure.add_trace(plotly.Box(
            name=display.get(column, column), x=[row["class"] or "All points" for row in rows], boxpoints=False,
            lowerfence=[row["min"] for row in rows], q1=[row["q1"] for row in rows],
            median=[row["median"] for row in rows], q3=[row["q3"] for row in rows],
            upperfence=[row["max"] for row in rows], visible=index == 0,
        ))
    if names:
        figure.update_layout(
            title=f"Distribution of {display.get(names[0], names[0])}",
            updatemenus=[{"buttons": [
                {"label": display.get(column, column), "method": "update",
                 "args": [{"visible": [name == column for name in names]}, {"title": f"Distribution of {display.get(column, column)}"}]}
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
        axis.set_title(f"Distribution of {display.get(names[0], names[0])}")
        axis.tick_params(axis="x", labelrotation=25)
        _save_figure(fig, output, stem + "distribution")
    return figure


def _class_overview(rows, features):
    classes = sorted({row["positive"] for row in rows if row["kind"] == "one_vs_rest"})
    names = list(features)
    values = np.full((len(classes), len(names)), np.nan)
    class_index = {name: index for index, name in enumerate(classes)}
    column_index = {name: index for index, name in enumerate(names)}
    best = {}
    for row in rows:
        if row["kind"] != "one_vs_rest" or row["auc"] is None:
            continue
        label, name = row["positive"], row["column"]
        values[class_index[label], column_index[name]] = row["auc"]
        previous = best.get(label)
        if previous is None or (-row["oriented_auc"], name) < (-previous["oriented_auc"], previous["column"]):
            best[label] = row
    columns = [f"{_feature_label(features[name])} · {_scale(features[name])}" for name in names]
    summary = [{
        "class": label, "feature": _feature_label(features[best[label]["column"]]) if label in best else None,
        "scale": _scale(features[best[label]["column"]]) if label in best else None,
        **{key: best.get(label, {}).get(key) for key in ("auc", "oriented_auc", "direction")},
    } for label in classes]
    return classes, columns, values, summary


def _auc_figures(plotly, Figure, output, rows, features, stem=""):
    by_contrast = {}
    for row in rows:
        by_contrast.setdefault(_contrast(row), []).append(row)
    heatmaps, curves = plotly.Figure(), plotly.Figure()
    if not by_contrast:
        return heatmaps, curves, []
    choices, curve_groups, heat_groups = [], [], []
    classes, columns, auc, summary = _class_overview(rows, features)
    if classes:
        choices.append("One-vs-rest overview")
        heat_groups.append(0)
        curve_groups.append(0)
        heatmaps.add_trace(plotly.Heatmap(
            x=columns, y=classes, z=auc, zmin=0, zmax=1, colorscale="RdBu", colorbar={"title": "ROC AUC"},
        ))
        _heatmap_static(Figure, output, stem + "auc-heatmap", "Pooled ROC AUC · one vs rest",
                        columns, classes, auc, (0, 1), "RdBu")
        labels = [row["class"] for row in summary]
        scores = [row["oriented_auc"] for row in summary]
        choices_per_class = [
            f"{row['feature']} · {row['scale']}" if row["feature"] is not None else "" for row in summary
        ]
        curves.add_trace(plotly.Scatter(
            x=labels, y=scores, mode="markers", text=choices_per_class, name="Best feature per class",
        ))
        fig = Figure(figsize=(max(7, len(labels) * .8), 5))
        axis = fig.subplots()
        axis.scatter(labels, [np.nan if score is None else score for score in scores])
        for label, score, choice in zip(labels, scores, choices_per_class):
            if score is not None:
                axis.annotate(choice, (label, score), xytext=(3, -12), textcoords="offset points", fontsize=7)
        axis.set(ylim=(.5, 1.04), ylabel="Oriented AUC", title="Best feature per class · one vs rest")
        axis.tick_params(axis="x", labelrotation=30)
        _save_figure(fig, output, stem + "auc-curves")
    for index, (contrast, group) in enumerate(by_contrast.items(), start=int(bool(classes))):
        title = _contrast_title(contrast)
        choices.append(title)
        x, y, matrix = _auc_matrix(group, features)
        heatmaps.add_trace(plotly.Heatmap(
            x=x, y=y, z=matrix, zmin=.5, zmax=1, colorscale="Viridis", visible=index == 0,
        ))
        heat_groups.append(index)
        series = {}
        for row in group:
            scale = _effective_scale(features[row["column"]])
            if scale is None:
                continue
            label = f"{_feature_label(features[row['column']])} · {scale['kind']}"
            series.setdefault(label, []).append((float(scale["value"]), _scale(features[row["column"]]), row["oriented_auc"]))
        if index == 0:
            _heatmap_static(Figure, output, stem + "auc-heatmap", f"Pooled AUC: {title}", x, y, matrix, (.5, 1), "viridis")
            if series:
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
        if index == 0 and series:
            axis.set(ylim=(.5, 1), ylabel="Oriented AUC", title=f"Pooled AUC by scale: {title}")
            axis.tick_params(axis="x", labelrotation=30)
            axis.legend(fontsize=7)
            _save_figure(fig, output, stem + "auc-curves")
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
    return heatmaps, curves, summary


def write_report(analysis: Analysis, output: str | Path) -> Path:
    """Write a standalone interactive report, CSV tables and static figures.

    Parameters
    ----------
    analysis : Analysis
        Results from `analyze`.
    output : str or pathlib.Path
        Report directory, created if needed.

    Returns
    -------
    pathlib.Path
        Path of the HTML report.
    """
    # Import plotting backends only when the caller requests a report.
    from matplotlib.figure import Figure
    import plotly.graph_objects as go

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in analysis.tables.items():
        _csv(output / f"{name}.csv", rows, HEADERS[name])
    save_json({"settings": analysis.settings, "features": analysis.features}, output / "analysis.json")
    features = {info["column"]: info for info in analysis.features}
    display = _display_columns(features)
    descriptions = [row for row in analysis.tables["descriptives"] if row["scope"] == "pooled"]
    pooled_auc = [row for row in analysis.tables["separability"] if row["scope"] == "pooled"]
    correlations = [row for row in analysis.tables["correlations"] if row["scope"] == "pooled"]
    groups = {
        group: {name: info for name, info in features.items() if info["group"] == group}
        for group in ("geometric", "radiometric")
    }
    groups = {group: definitions for group, definitions in groups.items() if definitions}
    script_embedded = False

    def fragment(figure):
        nonlocal script_embedded
        if not figure.data:
            return ""
        html = figure.to_html(full_html=False, include_plotlyjs=not script_embedded)
        script_embedded = True
        return html

    group_sections = []
    for group, definitions in groups.items():
        names = list(definitions)
        stem = f"{group}-" if len(groups) > 1 else ""
        by_column = [row for row in descriptions if row["column"] in definitions]
        all_rows = {row["column"]: row for row in by_column if row["group"] == "all"}
        rows = [row for row in correlations if row["left"] in definitions and row["right"] in definitions]
        corr_values = _correlation_matrix(rows, names, all_rows)
        axis_labels = [display.get(name, name) for name in names]
        correlation = go.Figure(go.Heatmap(
            x=axis_labels, y=axis_labels, z=corr_values, zmin=-1, zmax=1, colorscale="RdBu",
        ))
        correlation.update_layout(title="Pooled Spearman correlations")
        _heatmap_static(
            Figure, output, stem + "correlation", "Pooled Spearman correlations",
            axis_labels, axis_labels, corr_values, (-1, 1), "RdBu",
        )
        distribution = _distributions(go, Figure, output, by_column, stem, display)
        heatmaps, curves, best_by_class = _auc_figures(
            go, Figure, output, [row for row in pooled_auc if row["column"] in definitions],
            definitions, stem,
        )
        group_sections.extend([
            f"<h2>{group.capitalize()} features</h2>",
            *(fragment(figure) for figure in (heatmaps, curves, distribution, correlation)),
            *(["<h3>Best feature and scale per class</h3>", _tables_html(
                best_by_class, ("class", "feature", "scale", "auc", "oriented_auc", "direction"),
            )] if best_by_class else []),
            "<details open><summary>Feature ranking</summary>",
            _tables_html([row for row in analysis.tables["rankings"] if row["group"] == group], HEADERS["rankings"], display),
            "</details><details><summary>Per-scene and pooled separability</summary>",
            _tables_html(
                [row for row in analysis.tables["separability"] if row["column"] in definitions],
                [key for key in HEADERS["separability"] if key != "scene"], display,
            ),
            "</details><details><summary>Descriptive statistics</summary>",
            _tables_html(
                [row for row in analysis.tables["descriptives"] if row["column"] in definitions],
                [key for key in HEADERS["descriptives"] if key != "scene"], display,
            ),
            "</details>",
        ])
    if analysis.settings["cross_correlation"] and len(groups) == 2:
        x, y = list(groups["radiometric"]), list(groups["geometric"])
        values = np.full((len(y), len(x)), np.nan)
        for row in analysis.tables["cross_correlations"]:
            if row["scope"] != "pooled" or row["rho"] is None:
                continue
            left, right = row["left"], row["right"]
            if left in x:
                left, right = right, left
            values[y.index(left), x.index(right)] = row["rho"]
        x, y = ([display.get(name, name) for name in names] for names in (x, y))
        cross = go.Figure(go.Heatmap(x=x, y=y, z=values, zmin=-1, zmax=1, colorscale="RdBu"))
        cross.update_layout(title="Geometric and radiometric Spearman cross-correlations")
        group_sections.extend(["<h2>Cross-correlation</h2>", fragment(cross)])
        _heatmap_static(
            Figure, output, "cross-correlation", "Geometric and radiometric cross-correlations",
            x, y, values, (-1, 1), "RdBu",
        )
    scene_rows = analysis.settings["scenes"]
    links = " · ".join(f'<a href="{name}.csv">{name.replace("_", " ")}</a>' for name in analysis.tables)
    labels = "Unlabeled analysis" if not analysis.settings["classes"] else "Class analysis and feature ranking"
    limit = analysis.settings["sample_size"]
    sampling = "All points" if limit is None else f"Up to {limit:,} points per population"
    sections = [
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>CompuTO Features analysis</title>",
        "<style>body{font:16px system-ui;margin:2rem auto;max-width:95%;color:#17232c}"
        "table{border-collapse:collapse;font-size:.88rem}td,th{padding:.35rem .7rem;border:1px solid #d5dadf}"
        "thead{background:#edf1f4}summary{cursor:pointer;font-weight:600;margin:.8rem 0}"
        "details{overflow:auto}footer{margin-top:1.5rem}</style><main>",
        "<h1>CompuTO Features analysis</h1>",
        f"<p>{labels}. {sampling}. Seed {analysis.settings['seed']}. "
        "Aggregate and per-scene populations are evaluated separately.</p>",
        _tables_html(scene_rows, ("name", "points")),
        *group_sections,
        "<details><summary>Redundant and algebraically related features</summary>",
        _tables_html(analysis.tables["redundancy"], [key for key in HEADERS["redundancy"] if key != "scene"], display),
        _tables_html(analysis.tables["identities"], HEADERS["identities"]),
        "</details><details><summary>Sample counts and settings</summary>",
        _tables_html(analysis.tables["sample_counts"], [key for key in HEADERS["sample_counts"] if key != "scene"]),
        f"<pre>{escape(json.dumps(analysis.settings, indent=2, ensure_ascii=False))}</pre></details>",
        "<details><summary>Full scene identifiers</summary>",
        _tables_html(scene_rows, ("name", "id")),
        "</details>",
        "<p>AUC orientation uses the same sample as effect size. Rank-test p-values are exploratory on "
        "spatially correlated points. Each population and contrast is a separate false-discovery-rate family.</p>",
        f"<footer>CSV exports · {links}</footer></main></html>",
    ]
    with atomic_output(output / "report.html") as temporary:
        temporary.write_text("\n".join(sections), encoding="utf-8")
    return output / "report.html"
