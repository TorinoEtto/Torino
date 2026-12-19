"""Gradients and neighborhood contrasts from untransformed cached columns."""

from collections.abc import Callable, Iterable
from decimal import Decimal
from typing import Literal

import numpy as np
import pyarrow as pa
from scipy.spatial import cKDTree

from .compute import Neighborhood, _blocks, _knn, _radius, _scale_details, _scene_neighborhood, feature_storage_type
from .feature_groups import same_definition, with_group
from .store import read_metadata, store_feature_column, write_metadata

OPERATIONS = ("gradient", "contrast", "normal_change", "normal_mean_angle")


def _wrapped(values):
    return (values + .5) % 1 - .5


def _setup(table, operation, columns, neighborhood):
    expected = {"gradient": 2, "contrast": 1, "normal_change": 3, "normal_mean_angle": 3}
    if operation not in expected or len(columns) != expected[operation] or len(set(columns)) != len(columns):
        raise ValueError(f"{operation!r} requires {expected.get(operation, 'a supported number of')} distinct columns.")
    metadata = read_metadata(table)
    if "dataset" in metadata:
        raise ValueError("Derive features from an untransformed scene or a feature store.")
    cached = metadata["features"]
    if any(name not in cached or name not in table.column_names or "dependencies" in cached[name] for name in columns):
        raise ValueError("Derivation requires stored base features in the input scene.")
    definitions = [with_group(cached[name]) for name in columns]
    first = definitions[0]
    unscaled = first["neighborhood"] is None
    if unscaled:
        if operation != "contrast" or neighborhood is None:
            raise ValueError("An unscaled column supports contrast with an explicit neighborhood.")
        scale = _scene_neighborhood(neighborhood, metadata.get("coordinate_unit"))
    else:
        if neighborhood is not None:
            raise ValueError("An explicit neighborhood is only supported for contrast on an unscaled column.")
        scale = Neighborhood(**first["neighborhood"])
    if operation == "gradient":
        second = definitions[1]
        if second["neighborhood"] is None:
            raise ValueError("Gradient requires one feature at two increasing scales.")
        other = Neighborhood(**second["neighborhood"])
        signature = {key: value for key, value in first.items() if key != "neighborhood"}
        if (signature != {key: value for key, value in second.items() if key != "neighborhood"}
                or (scale.kind, scale.unit) != (other.kind, other.unit)
                or Decimal(scale.value) >= Decimal(other.value)):
            raise ValueError("Gradient requires one feature at two increasing scales with matching conventions.")
        name = f"{columns[0]}__gradient_to_{other.suffix}"
        feature = f"{first['feature']}_scale_gradient"
    elif operation == "contrast":
        name = f"{columns[0]}__contrast"
        if unscaled:
            name += f"__{scale.suffix}"
        feature = f"{first['feature']}_contrast"
    else:
        if [item["feature"] for item in definitions] != ["nx", "ny", "nz"] or any(
            item["neighborhood"] != first["neighborhood"] for item in definitions
        ):
            raise ValueError("Normal angles require nx, ny and nz, in that order, at the same scale.")
        name = f"{operation}__{scale.suffix}"
        feature = operation
    definition = {
        **first, "feature": feature, "dtype": "float64", "neighborhood": _scale_details(scale),
        "unit": first["unit"] if operation in ("gradient", "contrast") else "radian",
        "parameters": {
            "operation": operation, "source_columns": list(columns),
            "minimum_neighbors": 2 if operation.startswith("normal_") else 1,
            "formula_version": 1, "angle_wrap": first["unit"] == "turn",
        },
        "dependencies": dict(zip(columns, definitions)),
    }
    return name, definition, scale


def _contrast_at(values, indices, row, circular):
    population = values[indices]
    population = population[np.isfinite(population)]
    if not len(population) or not np.isfinite(values[row]):
        return np.nan
    if not circular:
        return values[row] - population.mean()
    resultant = np.exp(2j * np.pi * population).mean()
    return _wrapped(values[row] - np.angle(resultant) / (2 * np.pi)) if abs(resultant) > 1e-14 else np.nan


def _angle_at(normals, indices, row, operation):
    anchor = normals[row]
    others = normals[indices[indices != row]]
    others = others[np.isfinite(others).all(axis=1)]
    if not np.isfinite(anchor).all() or not len(others):
        return np.nan
    dots = others @ anchor
    if operation == "normal_change":
        return np.arccos(np.clip(np.abs(dots), 0, 1)).mean()
    aligned = others * np.where(dots < 0, -1, 1)[:, None]
    average = aligned.mean(axis=0)
    norm = np.linalg.norm(average)
    return np.arccos(np.clip((average @ anchor) / norm, 0, 1)) if norm > 1e-14 else np.nan


def derive_feature(
    table: pa.Table, operation: str, columns: Iterable[str], *, neighborhood: Neighborhood | None = None,
    storage_dtype: Literal["float32", "float64"] = "float32",
    progress: Callable[[int, int], None] | None = None, cancelled: Callable[[], bool] | None = None,
) -> pa.Table:
    """Append a scale gradient, local contrast or normal angle.

    Parameters
    ----------
    table : pyarrow.Table
        Feature store with input columns and coordinates.
    operation : str
        Gradient, contrast, normal change or mean normal angle.
    columns : iterable of str
        Input column names, in operation order.
    neighborhood : Neighborhood, optional
        Required for contrast on unscaled radiometry. Units match the scene.
    storage_dtype : {"float32", "float64"}
        Floating-point storage precision.
    progress, cancelled : callable, optional
        Receive completed and total rows, or return True to cancel.

    Returns
    -------
    pyarrow.Table
        Feature store with the new column and its dependency definitions.

    Notes
    -----
    Normal angles are in radians. Other derived columns retain the input
    unit. The formulas and neighborhood conventions are in docs/geometry.md.
    """
    storage_type = feature_storage_type(storage_dtype)
    columns = list(columns)
    name, definition, scale = _setup(table, operation, columns, neighborhood)
    metadata = read_metadata(table)
    existing = metadata["features"].get(name)
    if existing is not None:
        if not same_definition(existing, definition) or name not in table.column_names:
            raise ValueError(f"Stored feature definition differs for {name!r}.")
        if storage_dtype != "float64" or table[name].type == storage_type:
            return table
        table = table.drop([name])
    if cancelled is not None and cancelled():
        raise InterruptedError("Feature derivation cancelled.")
    arrays = [table[column].to_numpy().astype("float64", copy=False) for column in columns]
    circular = definition["parameters"]["angle_wrap"]
    if operation == "gradient":
        other = definition["dependencies"][columns[1]]["neighborhood"]["value"]
        slope = arrays[1] - arrays[0]
        if circular:
            slope = _wrapped(slope)
        lower, upper = Decimal(scale.value), Decimal(other)
        ratio_delta = float((upper - lower) / lower)
        spacing = np.log1p(ratio_delta) if np.isfinite(ratio_delta) else float(upper.ln() - lower.ln())
        if spacing <= 0:
            raise ValueError("Gradient scales are outside the representable numerical range.")
        values = slope / spacing
    else:
        points = np.column_stack([table[axis].to_numpy() for axis in ("x", "y", "z")])
        points -= points[0]
        ids = table["point_id"].to_numpy()
        tree = cKDTree(points)
        largest_radius = float(scale.value) if scale.kind == "radius" else 0
        largest_k = int(scale.value) if scale.kind == "knn" else 0
        normals = np.column_stack(arrays) if operation.startswith("normal_") else None
        values = np.empty(len(points))
        for start, end in _blocks(tree, points, largest_radius, largest_k):
            if cancelled is not None and cancelled():
                raise InterruptedError("Feature derivation cancelled.")
            rows = (
                _radius(tree, points, start, end, [largest_radius])[largest_radius] if largest_radius
                else _knn(tree, points, ids, start, end, largest_k)
            )
            for row, indices in enumerate(rows, start):
                values[row] = (
                    _angle_at(normals, indices, row, operation) if normals is not None
                    else _contrast_at(arrays[0], indices, row, circular)
                )
            if progress is not None:
                progress(end, len(points))
    if cancelled is not None and cancelled():
        raise InterruptedError("Feature derivation cancelled.")
    metadata["features"][name] = definition
    result = store_feature_column(table, name, values, storage_type)
    return write_metadata(result, metadata)
