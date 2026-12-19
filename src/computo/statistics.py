"""Descriptive and class-separability statistics for one or more scenes."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import combinations
import json
import warnings

import numpy as np
import pyarrow as pa
from scipy.stats import ConstantInputWarning, mannwhitneyu, spearmanr

from .local_features import RAW_RADIOMETRIC_FEATURES
from .specification import _encode_labels, _field, _label_classes, _label_spec, _scalar_token, class_raw_values, validate_specification
from .store import read_metadata
from .feature_groups import GROUPS, same_definition, with_group

DEFAULT_SAMPLE_SIZE = 20000
IDENTITIES = {
    ("anisotropy", "sphericity"): "anisotropy = 1 - sphericity",
    ("anisotropy", "planarity", "linearity"): "anisotropy = planarity + linearity",
    ("pca1", "pca2", "surface_variation"): "pca1 + pca2 + surface_variation = 1",
}


@dataclass
class Analysis:
    settings: dict
    features: list
    tables: dict


def _labels(table, field):
    if field is None and "label" not in table.column_names:
        return np.full(table.num_rows, None, dtype=object)
    field = field or "label"
    if field not in table.column_names and f"attr__{field}" in table.column_names:
        field = f"attr__{field}"
    if field not in table.column_names:
        raise ValueError(f"Label field {field!r} is missing. Use unlabeled mode for unlabelled scenes.")
    dtype = table[field].type
    if not any(test(dtype) for test in (
        pa.types.is_string, pa.types.is_large_string, pa.types.is_integer,
        pa.types.is_floating, pa.types.is_boolean, pa.types.is_null,
    )):
        raise ValueError(f"Label field {field!r} must contain scalar categorical values.")
    return np.asarray([
        str(value) if value is not None and not (
            isinstance(value, float) and not np.isfinite(value)
        ) else None for value in table[field].to_pylist()
    ], dtype=object)


def _scene_classes(table, metadata, field, mapping):
    dataset = metadata.get("dataset", {})
    embedded = dataset.get("dataset_specification", {}).get("labels")
    if dataset.get("label_mode") == "unlabeled":
        return _labels(table, None), {}
    if "label" in table.column_names and embedded is not None and field is None:
        if mapping is not None and _label_spec(mapping, metadata) != _label_spec(embedded, metadata):
            raise ValueError("To change a mapped dataset's classes, analyze its feature store or build from a new specification.")
        raw = dataset.get("class_raw_values")
        if raw is None:
            raw = {name: values for name, values in class_raw_values(_label_spec(embedded, metadata)).items()
                   if len(values) == 1}
        return _labels(table, None), raw
    if mapping is not None:
        encoded, chosen = _encode_labels(table, mapping, metadata)
        raw = class_raw_values(_label_spec(mapping, metadata), table[chosen].unique().to_pylist())
        return np.asarray(encoded.to_pylist(), dtype=object), raw
    chosen = _field(table, field) if field else "label" if "label" in table.column_names else None
    raw = {} if chosen is None else {
        str(value): [value] for value in table[chosen].unique().to_pylist()
        if value is not None and not (isinstance(value, float) and not np.isfinite(value))
    }
    return _labels(table, field), raw


def _merge_raw(mappings):
    combined = {}
    for mapping in mappings:
        for name, values in mapping.items():
            tokens = combined.setdefault(name, {})
            for value in values:
                tokens[_scalar_token(value)] = value
    return {name: [tokens[token] for token in sorted(tokens)] for name, tokens in combined.items()}


def _resolve_class(value, names, raw):
    text = str(value)
    matches = {name for name, values in raw.items() if any(text == str(code) for code in values)}
    if text in names:
        matches.add(text)
    if len(matches) > 1:
        raise ValueError(f"Class {text!r} maps to several names. Select the canonical class name.")
    return next(iter(matches), text)


def _raw_value(mapping, name):
    values = mapping.get(name, [])
    if len(values) == 1:
        return values[0]
    return json.dumps(values, ensure_ascii=False) if values else None


def _contrast_labels(raw, positive, negative):
    return {
        "positive_class_name": positive, "positive_raw_value": _raw_value(raw, positive),
        "negative_class_name": negative, "negative_raw_value": _raw_value(raw, negative),
    }


def _sample(labels, limit, rng):
    n = len(labels)
    if limit is None or n <= limit:
        return np.arange(n)
    classes = sorted({label for label in labels if label is not None})
    strata = [np.flatnonzero(labels == label) for label in [*classes, None]]
    strata = [indices for indices in strata if len(indices)]
    if len(strata) > limit:
        raise ValueError("Increase sample size to retain at least one observation per stratum.")
    sizes = np.asarray([len(indices) for indices in strata])
    # Reserve one per stratum, then allocate by largest remainder over remaining rows.
    remaining = (sizes - 1) * (limit - len(strata)) / (n - len(strata))
    quotas = np.floor(remaining).astype(int) + 1
    order = np.argsort(-(remaining - np.floor(remaining)), kind="stable")
    quotas[order[:limit - quotas.sum()]] += 1
    return np.sort(np.concatenate([
        rng.choice(indices, count, replace=False) for indices, count in zip(strata, quotas)
    ]))


def _population(tables, all_labels, columns, limit, seed):
    labels = np.concatenate(all_labels)
    sampled = _sample(labels, limit, np.random.default_rng(seed))
    offsets = np.cumsum([0, *(table.num_rows for table in tables)])
    parts = []
    for table, start, end in zip(tables, offsets[:-1], offsets[1:]):
        selected = sampled[np.searchsorted(sampled, start):np.searchsorted(sampled, end)] - start
        if not len(selected):
            continue
        taken = table.select(columns).take(selected)
        parts.append(np.column_stack([taken[name].to_numpy().astype("float64") for name in columns]))
    return np.concatenate(parts), labels[sampled], labels


def _summary(values):
    clean = values[np.isfinite(values)]
    ordered = np.quantile(clean, [0, .25, .5, .75, 1]).tolist() if len(clean) else [None] * 5
    low, q1, median, q3, high = ordered
    return {
        "sample_n": len(values), "valid_n": len(clean), "missing_n": len(values) - len(clean),
        "missing_fraction": (len(values) - len(clean)) / len(values) if len(values) else None,
        "min": low, "q1": q1, "median": median, "q3": q3, "max": high,
        "iqr": q3 - q1 if q1 is not None else None,
    }


def _contrasts(classes, positive):
    for a, b in combinations(classes, 2):
        if b == positive:
            a, b = b, a
        yield "pairwise", a, b
    if len(classes) > 2:
        for a in classes:
            yield "one_vs_rest", a, None


def _separability(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    row = {
        "positive_valid_n": len(a), "negative_valid_n": len(b), "auc": None,
        "oriented_auc": None, "direction": None, "cliffs_delta": None,
        "p_value": None,
    }
    if min(len(a), len(b)) >= 2:
        test = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
        auc = float(test.statistic / (len(a) * len(b)))
        row.update(
            auc=auc, oriented_auc=max(auc, 1 - auc), cliffs_delta=2 * auc - 1,
            direction="higher_is_positive" if auc > .5 else "lower_is_positive" if auc < .5 else "tie",
            p_value=float(test.pvalue),
        )
    return row


def _adjust(rows):
    ordered = sorted((row for row in rows if row["p_value"] is not None), key=lambda row: row["p_value"])
    previous = 1.0
    for rank in range(len(ordered), 0, -1):
        row = ordered[rank - 1]
        previous = min(previous, row["p_value"] * len(ordered) / rank)
        row["q_value"] = previous


def _correlation(left, right):
    finite = np.isfinite(left) & np.isfinite(right)
    a, b = left[finite], right[finite]
    if len(a) < 3 or np.ptp(a) <= 0 or np.ptp(b) <= 0:
        return len(a), None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        return len(a), float(spearmanr(a, b).statistic)


def _redundancy(columns, edges, threshold):
    groups = {name: {name} for name in columns}
    for row in edges:
        if row["rho"] is not None and abs(row["rho"]) >= threshold:
            together = groups[row["left"]] | groups[row["right"]]
            for name in together:
                groups[name] = together
    unique = sorted({tuple(sorted(group)) for group in groups.values() if len(group) > 1})
    return [{"group": i, "column": name} for i, group in enumerate(unique, 1) for name in group]


def _rank(rows, feature_info, aliases):
    grouped = {}
    for row in rows:
        name = row["column"]
        if name in aliases and aliases[name][0] != name:
            continue
        key = (row["kind"], row["positive"], row["negative"], name)
        grouped.setdefault(key, []).append(row)
    result = []
    for (kind, positive, negative, name), entries in grouped.items():
        scene_aucs = [
            row["oriented_auc"] for row in entries if row["scope"] == "scene" and row["oriented_auc"] is not None
        ]
        scene_directions = [
            row["direction"] for row in entries if row["scope"] == "scene" and row["direction"] is not None
        ]
        pool = next(row for row in entries if row["scope"] == "pooled")
        quantiles = np.quantile(scene_aucs, [.25, .5, .75]).tolist() if scene_aucs else [None] * 3
        result.append({
            "kind": kind, "positive": positive, "negative": negative,
            "column": name, "feature": feature_info[name]["feature"],
            "group": feature_info[name]["group"],
            "equivalent_columns": ", ".join(aliases.get(name, [name])),
            **{key: pool[key] for key in ("positive_class_name", "positive_raw_value",
                                         "negative_class_name", "negative_raw_value")},
            "scene_auc_median": quantiles[1],
            "scene_auc_iqr": quantiles[2] - quantiles[0] if scene_aucs else None,
            "scenes_valid": len(scene_aucs), "scenes_total": len(entries) - 1,
            "scenes_positive_high": scene_directions.count("higher_is_positive"),
            "scenes_positive_low": scene_directions.count("lower_is_positive"),
            "pooled_auc": pool["oriented_auc"], "pooled_direction": pool["direction"],
        })
    result.sort(key=lambda row: (
        row["group"], row["kind"], row["positive"], row["negative"] or "",
        row["scene_auc_median"] is None, -(row["scene_auc_median"] or 0),
        -row["scenes_valid"], -(row["pooled_auc"] or 0), row["column"],
    ))
    rank_all, best = {}, set()
    for row in result:
        contrast = (row["group"], row["kind"], row["positive"], row["negative"])
        valid = row["scene_auc_median"] is not None
        rank_all[contrast] = rank_all.get(contrast, 0) + int(valid)
        row["rank"] = rank_all[contrast] if valid else None
        key = (*contrast, row["feature"])
        row["best_scale"] = valid and feature_info[row["column"]]["neighborhood"] is not None and key not in best
        if valid:
            best.add(key)
    return result


def _original_values(table, spec):
    values = table[spec["column"]].to_numpy().astype("float64", copy=False)
    transform = spec["z_score_standardisation"]
    return values if transform is None else values * transform["scale"] + transform["mean"]


def _ranking_aliases(tables, info):
    """Collapse only the known pairwise identity, verified on the selected data."""
    keys = {}
    for spec in info.values():
        if spec["feature"] in ("anisotropy", "sphericity"):
            signature = {
                name: value for name, value in spec.items()
                if name not in ("column", "feature", "z_score_standardisation")
            }
            keys.setdefault(json.dumps(signature, sort_keys=True), {})[spec["feature"]] = spec
    aliases = {}
    for pair in keys.values():
        if len(pair) != 2:
            continue
        a, b = pair["anisotropy"], pair["sphericity"]
        verified, observed = True, False
        for table in tables:
            left, right = _original_values(table, a), _original_values(table, b)
            finite = np.isfinite(left)
            observed |= bool(finite.any())
            tolerance = sum(
                np.finfo(np.float32).eps * (spec["z_score_standardisation"] or {}).get("scale", 1)
                for spec in (a, b) if table[spec["column"]].type == pa.float32()
            )
            if not np.array_equal(finite, np.isfinite(right)) or not np.allclose(
                left[finite], 1 - right[finite], rtol=0, atol=max(1e-12, tolerance),
            ):
                verified = False
                break
        if verified and observed:
            names = [a["column"], b["column"]]
            aliases.update({name: names for name in names})
    return aliases


def _scene_names(metadata):
    names, used = {}, set()
    for item in metadata:
        file = item["source_name"]
        name, number = file, 1
        while name in used:
            number += 1
            name = f"{file} ({number})"
        names[item["scene_id"]] = name
        used.add(name)
    return names


def _identities(info):
    by_scale = {}
    for name, spec in info.items():
        if spec["z_score_standardisation"] is None and spec["neighborhood"] is not None:
            scale = spec["neighborhood"]
            key = (scale["kind"], scale["value"], scale["unit"])
            by_scale.setdefault(key, {})[spec["feature"]] = name
    for (kind, value, unit), available in by_scale.items():
        for features, formula in IDENTITIES.items():
            if all(feature in available for feature in features):
                yield {
                    "kind": kind, "value": value, "unit": unit, "identity": formula,
                    "columns": ", ".join(available[feature] for feature in features),
                }


def _unique_columns(names, info):
    seen = set()
    for name in names:
        spec = info[name]
        feature = spec["feature"]
        if feature == "offset" or feature in RAW_RADIOMETRIC_FEATURES:
            # Legacy raw columns repeat the value and legacy fixed offsets repeat the plane.
            signature = {key: value for key, value in spec.items() if key not in {"neighborhood", "column"}}
            key = json.dumps(signature, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
        yield name


def analyze(
    tables: Iterable[pa.Table], columns: Iterable[str] | None = None, *, label_field: str | None = None,
    unlabeled: bool = False, classes: Iterable[str | int] | None = None, ignore: Iterable[str | int] = (),
    positive: str | int | None = None, sample_size: int | str | None = DEFAULT_SAMPLE_SIZE, seed: int = 0,
    redundancy_threshold: float = .95, labels: dict | None = None, specification: dict | None = None,
    group: str | None = None, cross_correlation: bool = False,
    progress: Callable[[int, int], None] | None = None, cancelled: Callable[[], bool] | None = None,
    recipe: dict | None = None,
) -> Analysis:
    """Analyze pooled and per-scene feature populations.

    Parameters
    ----------
    tables : iterable of pyarrow.Table
        Feature stores or datasets with matching feature definitions.
    columns : iterable of str, optional
        Feature columns, in display order.
    label_field : str, optional
        Source attribute containing labels for scenes without mapped classes.
    unlabeled : bool
        Restrict the analysis to descriptive statistics and correlations.
    classes, ignore : iterable, optional
        Included and excluded class names or raw codes.
    positive : str or int, optional
        Orient pairwise comparisons involving this class.
    sample_size, seed : int or str or None, int
        Maximum observations per population, or "all" for no limit, and the
        pseudorandom sampling seed.
    redundancy_threshold : float
        Minimum absolute Spearman correlation for grouping columns.
    labels, specification : dict, optional
        Explicit canonical labels or a dataset specification supplying them.
    group : str, optional
        Restrict analysis to one feature group.
    cross_correlation : bool
        Include correlations between geometric and radiometric features.
    progress, cancelled : callable, optional
        Receive completed and total populations, or return True to cancel.
    recipe : dict, optional
        Deprecated spelling of `specification`.

    Returns
    -------
    Analysis
        Settings, feature definitions, and statistical result tables.

    Notes
    -----
    AUC and rank effect sizes are dimensionless. Sampling, assumptions and
    statistical references are described in docs/statistics.md.
    """
    if recipe is not None:
        if specification is not None:
            raise TypeError("Specify the dataset specification once.")
        warnings.warn("recipe is deprecated. Use specification.", DeprecationWarning, stacklevel=2)
        specification = recipe
    if specification is not None:
        specification = validate_specification(specification)
    tables = list(tables)
    if not tables or any(not table.num_rows for table in tables):
        raise ValueError("Analysis requires one or more nonempty scenes.")
    if sample_size == "all":
        sample_size = None
    if group is not None and group not in GROUPS:
        raise ValueError(f"Unknown feature group {group!r}.")
    if group is not None and cross_correlation:
        raise ValueError("Cross-correlation requires both feature groups.")
    if (sample_size is not None and (type(sample_size) is not int or sample_size < 2)) or seed < 0 or not 0 < redundancy_threshold <= 1:
        raise ValueError("Use a sample size of at least two, a nonnegative seed and a threshold in (0, 1].")
    if unlabeled and (label_field or classes or ignore or positive is not None or labels):
        raise ValueError("Label selection options cannot be used in unlabeled mode.")
    metadata = [read_metadata(table) for table in tables]
    ids = [meta["scene_id"] for meta in metadata]
    if len(set(ids)) != len(ids):
        raise ValueError("Each input scene can be analyzed only once.")
    scene_names = _scene_names(metadata)
    definitions = metadata[0]["features"]
    names = list(columns) if columns is not None else [name for name in tables[0].column_names if name in definitions]
    if group is not None:
        names = [name for name in names if name in definitions and with_group(definitions[name])["group"] == group]
    if not names or len(set(names)) != len(names):
        raise ValueError("Choose distinct feature columns for analysis.")
    info = {}
    for name in names:
        if name not in definitions:
            raise ValueError(f"{name!r} is not a computed feature.")
        transforms = []
        for table, meta in zip(tables, metadata):
            if name not in table.column_names or not same_definition(meta["features"].get(name), definitions[name]):
                raise ValueError(f"Column {name!r} has a missing or different definition in {meta['source_name']}.")
            spec = meta.get("dataset", {}).get("dataset_specification", {}).get("columns", [])
            transform = next((entry.get("z_score_standardisation") for entry in spec if entry["name"] == name), None)
            transforms.append(transform)
        if any(value != transforms[0] for value in transforms[1:]):
            raise ValueError(f"Column {name!r} has different z-score standardisation between scenes.")
        info[name] = {"column": name, **with_group(definitions[name]), "z_score_standardisation": transforms[0]}
        if info[name]["feature"] in RAW_RADIOMETRIC_FEATURES:
            info[name]["neighborhood"] = None
    names = list(_unique_columns(names, info))
    info = {name: info[name] for name in names}
    mapping = labels if labels is not None else (specification or {}).get("labels")
    _label_classes(mapping)
    class_data = [
        (np.full(table.num_rows, None, dtype=object), {}) if unlabeled
        else _scene_classes(table, meta, label_field, mapping)
        for table, meta in zip(tables, metadata)
    ]
    class_arrays, raw_maps = zip(*class_data)
    pooled_raw = _merge_raw(raw_maps)
    available = {value for array in class_arrays for value in array if value is not None}
    vocabulary = available | pooled_raw.keys()
    ignore = [_resolve_class(value, vocabulary, pooled_raw) for value in ignore]
    classes = None if classes is None else [_resolve_class(value, vocabulary, pooled_raw) for value in classes]
    if positive is not None:
        positive = _resolve_class(positive, vocabulary, pooled_raw)
    selected = (set(classes) if classes is not None else available) - set(ignore)
    if selected - available:
        raise ValueError(f"Selected classes absent from all scenes: {', '.join(sorted(selected - available))}.")
    if positive is not None and positive not in selected:
        raise ValueError("The chosen positive class is outside the classes selected for analysis.")
    filtered = [np.asarray([value if value in selected else None for value in array], dtype=object) for array in class_arrays]
    selected = sorted(selected)
    contrasts = list(_contrasts(selected, positive))
    summary, separation, correlations, redundancy, samples, cross = [], [], [], [], [], []
    populations = [("pooled", None, tables, filtered)]
    populations.extend(("scene", scene_id, [table], [array]) for scene_id, table, array in zip(ids, tables, filtered))
    scene_raw = dict(zip(ids, raw_maps))
    for completed, (scope, scene, parts, input_labels) in enumerate(populations, 1):
        raw = pooled_raw if scene is None else scene_raw[scene]
        if cancelled is not None and cancelled():
            raise InterruptedError("Feature analysis cancelled.")
        values, sampled_labels, full_labels = _population(parts, input_labels, names, sample_size, seed)
        prefix = {"scope": scope, "scene": scene, "scene_name": scene_names.get(scene)}
        valid_labels = np.fromiter((label is not None for label in sampled_labels), dtype=bool)
        groups = [("all", None, np.ones(len(values), dtype=bool), len(full_labels))]
        groups += [("class", label, sampled_labels == label, int(np.count_nonzero(full_labels == label))) for label in selected]
        for group, label, mask, full_count in groups:
            group_info = {"group": group, "class": label, "class_name": label, "raw_value": _raw_value(raw, label)}
            samples.append({
                **prefix, **group_info, "population_n": full_count,
                "sample_n": int(mask.sum()),
            })
            for index, name in enumerate(names):
                summary.append({**prefix, **group_info, "column": name, **_summary(values[mask, index])})
        for kind, a, b in contrasts:
            if cancelled is not None and cancelled():
                raise InterruptedError("Feature analysis cancelled.")
            positive_mask = sampled_labels == a
            negative_mask = sampled_labels == b if b is not None else valid_labels & ~positive_mask
            family = []
            for index, name in enumerate(names):
                family.append({
                    **prefix, "kind": kind, "positive": a, "negative": b, "column": name, "q_value": None,
                    **_contrast_labels(raw, a, b),
                    **_separability(values[positive_mask, index], values[negative_mask, index]),
                })
            _adjust(family)
            separation.extend(family)
        edges = []
        for i, j in combinations(range(len(names)), 2):
            left, right = names[i], names[j]
            same_group = info[left]["group"] == info[right]["group"]
            if not same_group and not cross_correlation:
                continue
            rows, rho = _correlation(values[:, i], values[:, j])
            target = edges if same_group else cross
            target.append({
                **prefix, "left": left, "right": right, "valid_n": rows, "rho": rho,
                "same_feature": info[left]["feature"] == info[right]["feature"],
                "same_scale": info[left]["neighborhood"] is not None and info[left]["neighborhood"] == info[right]["neighborhood"],
            })
        correlations.extend(edges)
        redundancy.extend({**prefix, **row} for row in _redundancy(names, edges, redundancy_threshold))
        if progress is not None:
            progress(completed, len(populations))
    rankings = _rank(separation, info, _ranking_aliases(tables, info))
    return Analysis(
        settings={
            "sample_size": sample_size, "seed": seed, "classes": selected, "positive": positive,
            "ignored_classes": sorted(set(ignore)), "label_field": label_field,
            "redundancy_threshold": redundancy_threshold, "group": group, "cross_correlation": cross_correlation,
            "scenes": [{"id": scene_id, "file": meta["source_name"], "name": scene_names[scene_id], "points": table.num_rows}
                       for scene_id, meta, table in zip(ids, metadata, tables)],
        },
        features=list(info.values()),
        tables={
            "descriptives": summary, "sample_counts": samples, "separability": separation,
            "rankings": rankings, "best_scales": [row for row in rankings if row["best_scale"]],
            "correlations": correlations, "cross_correlations": cross,
            "redundancy": redundancy, "identities": list(_identities(info)),
        },
    )
