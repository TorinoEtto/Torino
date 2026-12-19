"""Reference geometry over spherical and k-nearest neighborhoods."""

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import isfinite
import os
from typing import Literal

import numpy as np
import pyarrow as pa
import scipy
from scipy.spatial import cKDTree

from .feature_groups import GROUPS, feature_group, same_definition
from .local_features import LOCAL_FEATURES, evaluate_local, load_attributes
from .store import read_metadata, write_metadata

ENGINE_VERSION = "1"
REFERENCE_ENGINE = "torino.scipy_ckdtree"
FAST_ENGINE = "jakteristics"
ENGINE_CHOICES = ("auto", "torino", FAST_ENGINE)
FAST_CAP = 50_000
FAST_FEATURES = {
    "eigenvalue_sum", "eigenvalue_1", "eigenvalue_2", "eigenvalue_3",
    "omnivariance", "eigenentropy", "anisotropy", "linearity", "planarity",
    "pca1", "pca2", "surface_variation", "sphericity", "verticality", "nx", "ny", "nz",
}


def _jakteristics():
    try:
        import jakteristics
    except (ImportError, OSError):
        return None
    return jakteristics


def fast_engine_available():
    return _jakteristics() is not None


def require_fast_engine():
    module = _jakteristics()
    if module is None:
        raise ValueError("This operation requires jakteristics. Install Torino with the [fast] extra.")
    return module

BLOCK_SIZE = 256
NEIGHBOR_BUDGET = 250_000


@dataclass(frozen=True)
class Neighborhood:
    kind: Literal["radius", "knn"]
    value: str | int
    unit: str | None = None

    def __post_init__(self):
        if self.kind == "radius":
            self._set_radius()
        elif self.kind != "knn" or type(self.value) is not int or self.value < 1:
            raise ValueError("A kNN neighborhood requires a positive integer k.")
        elif self.unit is not None:
            raise ValueError("A kNN neighborhood has no distance unit.")

    def _set_radius(self):
        try:
            value = Decimal(str(self.value))
        except InvalidOperation as error:
            raise ValueError("A radius must be a positive decimal distance.") from error
        if not isfinite(float(value)) or float(value) <= 0:
            raise ValueError("A radius must be a finite positive decimal distance.")
        canonical = format(value, "f")
        if "." in canonical:
            canonical = canonical.rstrip("0").rstrip(".")
        object.__setattr__(self, "value", canonical)
        if self.unit is not None and not self.unit.strip():
            raise ValueError("A radius unit cannot be empty.")

    @property
    def suffix(self):
        if self.kind == "knn":
            return f"knn_{self.value}"
        unit = self.unit or "coord"
        return f"radius_{self.value.replace('.', 'p')}_{unit}"


@dataclass(frozen=True)
class Geometry:
    eigenvalues: np.ndarray
    normals: np.ndarray | None = None
    offsets: np.ndarray | None = None


@dataclass(frozen=True)
class Feature:
    evaluate: Callable[[Geometry | None, np.ndarray], np.ndarray] | None
    unit: str
    minimum_neighbors: int = 3
    requires_covariance: bool = True
    dtype: str = "float64"
    requires_normals: bool = False
    exclude_query_from_fit: bool = False


def _divide(top, bottom):
    return np.divide(
        top, bottom, out=np.full_like(bottom, np.nan), where=bottom > 0,
    )


def _entropy(eigenvalues):
    log_values = np.log(
        eigenvalues, out=np.zeros_like(eigenvalues), where=eigenvalues > 0,
    )
    return -(eigenvalues * log_values).sum(axis=1)


FEATURES = {
    "number_of_neighbors": Feature(
        lambda e, n: n, "count", minimum_neighbors=1, requires_covariance=False, dtype="int64",
    ),
    "eigenvalue_sum": Feature(lambda g, n: g.eigenvalues.sum(axis=1), "distance_squared"),
    "eigenvalue_1": Feature(lambda g, n: g.eigenvalues[:, 0], "distance_squared"),
    "eigenvalue_2": Feature(lambda g, n: g.eigenvalues[:, 1], "distance_squared"),
    "eigenvalue_3": Feature(lambda g, n: g.eigenvalues[:, 2], "distance_squared"),
    "omnivariance": Feature(
        lambda g, n: np.prod(np.cbrt(g.eigenvalues), axis=1), "distance_squared",
    ),
    "eigenentropy": Feature(lambda g, n: _entropy(g.eigenvalues), "engine_defined"),
    "anisotropy": Feature(lambda g, n: 1 - _divide(g.eigenvalues[:, 2], g.eigenvalues[:, 0]), "1"),
    "linearity": Feature(
        lambda g, n: _divide(g.eigenvalues[:, 0] - g.eigenvalues[:, 1], g.eigenvalues[:, 0]), "1",
    ),
    "planarity": Feature(
        lambda g, n: _divide(g.eigenvalues[:, 1] - g.eigenvalues[:, 2], g.eigenvalues[:, 0]), "1",
    ),
    "pca1": Feature(lambda g, n: _divide(g.eigenvalues[:, 0], g.eigenvalues.sum(axis=1)), "1"),
    "pca2": Feature(lambda g, n: _divide(g.eigenvalues[:, 1], g.eigenvalues.sum(axis=1)), "1"),
    "surface_variation": Feature(
        lambda g, n: _divide(g.eigenvalues[:, 2], g.eigenvalues.sum(axis=1)), "1",
    ),
    "sphericity": Feature(lambda g, n: _divide(g.eigenvalues[:, 2], g.eigenvalues[:, 0]), "1"),
    "verticality": Feature(lambda g, n: 1 - np.abs(g.normals[:, 2]), "1", requires_normals=True),
    "nx": Feature(lambda g, n: g.normals[:, 0], "1", requires_normals=True),
    "ny": Feature(lambda g, n: g.normals[:, 1], "1", requires_normals=True),
    "nz": Feature(lambda g, n: g.normals[:, 2], "1", requires_normals=True),
    "roughness": Feature(
        lambda g, n: g.offsets, "distance", minimum_neighbors=4,
        requires_normals=True, exclude_query_from_fit=True,
    ),
    "offset": Feature(lambda g, n: g.offsets, "distance", requires_normals=True),
    **{
        name: Feature(
            None, spec.unit, minimum_neighbors=spec.minimum_neighbors,
            requires_covariance=spec.family == "curvature",
            requires_normals=spec.family == "curvature",
        )
        for name, spec in LOCAL_FEATURES.items()
    },
}


def _scale_details(neighborhood):
    return {"kind": neighborhood.kind, "value": neighborhood.value, "unit": neighborhood.unit}


def _details(feature, neighborhood, support):
    definition = FEATURES[feature]
    details = {
        "feature": feature,
        "group": feature_group(feature),
        "feature_version": 1,
        "unit": definition.unit,
        "neighborhood": _scale_details(neighborhood),
        "engine": REFERENCE_ENGINE,
        "engine_version": ENGINE_VERSION,
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "parameters": {
            "include_query_point": not definition.exclude_query_from_fit,
            "knn_ties": "point_id",
            "radius_boundary": "inclusive",
            "covariance_divisor": "n",
            "minimum_neighbors": definition.minimum_neighbors,
        },
        "dtype": definition.dtype,
    }
    if definition.requires_normals:
        details["parameters"]["normal_orientation"] = "largest_absolute_component_positive_first_axis_wins"
        details["parameters"]["normal_eigengap_rtol"] = NORMAL_EIGENGAP_RTOL
    if feature == "eigenentropy":
        details["parameters"]["entropy"] = "unnormalized_natural_log_zero_limit"
    if feature in ("roughness", "offset"):
        details["parameters"]["plane_support"] = _scale_details(support)
        details["parameters"]["plane_fit"] = "unweighted_pca"
        details["parameters"]["distance"] = "unsigned"
    if feature in LOCAL_FEATURES:
        details["parameters"]["local_convention"] = LOCAL_FEATURES[feature].convention
    return details


NORMAL_EIGENGAP_RTOL = 64 * np.finfo(np.float64).eps


def _geometry(points, queries, neighborhoods, *, normals_required):
    covariances = np.zeros((len(neighborhoods), 3, 3))
    center_deltas = np.zeros((len(neighborhoods), 3)) if normals_required else None
    for row, neighbors in enumerate(neighborhoods):
        if len(neighbors) < 3:
            continue
        anchor = points[neighbors[0]]
        neighborhood = points[neighbors] - anchor
        center = neighborhood.mean(axis=0)
        centered = neighborhood - center
        covariances[row] = centered.T @ centered / len(neighbors)
        if normals_required:
            center_deltas[row] = (queries[row] - anchor) - center
    if not normals_required:
        return Geometry(np.maximum(np.linalg.eigvalsh(covariances)[:, ::-1], 0))
    normal_eigenvalues, eigenvectors = np.linalg.eigh(covariances)
    normals = eigenvectors[:, :, 0]
    # Resolve sign by the largest component; argmax prefers x, then y, then z for ties.
    orientation = normals[np.arange(len(normals)), np.argmax(np.abs(normals), axis=1)]
    normals *= np.where(orientation < 0, -1, 1)[:, None]
    undefined = (
        normal_eigenvalues[:, 1] - normal_eigenvalues[:, 0]
        <= NORMAL_EIGENGAP_RTOL * normal_eigenvalues[:, 2]
    )
    normals[undefined] = np.nan
    offsets = np.abs(np.einsum("ij,ij->i", center_deltas, normals))
    # Keep scalar columns identical when a later run also requests normals.
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariances)[:, ::-1], 0)
    return Geometry(eigenvalues, normals, offsets)


def _fast_geometry(module, fast_tree, reference_tree, points, radius, normals_required, cancelled):
    names = ["eigenvalue1", "eigenvalue2", "eigenvalue3", "number_of_neighbors"]
    if normals_required:
        names += ["eigenvector3x", "eigenvector3y", "eigenvector3z"]
    values = module.compute_features(
        points, radius, kdtree=fast_tree, max_k_neighbors=FAST_CAP,
        num_threads=min(os.cpu_count() or 1, 4), feature_names=names,
    ).astype(np.float64)
    counts = np.nan_to_num(values[:, 3], nan=0).astype(np.int64)
    if np.any(counts > FAST_CAP):
        raise ValueError(f"A radius neighborhood exceeded jakteristics' {FAST_CAP:,}-point limit. Use engine=torino.")
    # Convert sample covariance to the population covariance used by Torino.
    factor = np.divide(counts - 1, counts, out=np.zeros(len(counts)), where=counts > 1)
    eigenvalues = np.maximum(values[:, :3] * factor[:, None], 0)
    if not normals_required:
        return Geometry(eigenvalues), counts
    normals = values[:, 4:7]
    norm = np.linalg.norm(normals, axis=1)
    orientation = normals[np.arange(len(normals)), np.argmax(np.abs(normals), axis=1)]
    normals = np.divide(
        normals * np.where(orientation < 0, -1, 1)[:, None], norm[:, None],
        out=np.full_like(normals, np.nan), where=norm[:, None] > 0,
    )
    # The upstream eigensolver associates eigenvectors within an absolute
    # 1e-5 gap in sample covariance. Repair these normals with the reference fit.
    gap = values[:, 1] - values[:, 2]
    repair = np.flatnonzero((counts >= 3) & ((gap < 1.01e-5) | ~np.isfinite(normals).all(axis=1)))
    if len(repair):
        tree = reference_tree()  # Built lazily and reused across scales.
        for index in range(0, len(repair), BLOCK_SIZE):
            if cancelled is not None and cancelled():
                raise InterruptedError("Feature computation cancelled.")
            rows = repair[index:index + BLOCK_SIZE]
            queries = points[rows]
            neighbors = tree.query_ball_point(queries, np.nextafter(radius, np.inf), return_sorted=True)
            selected = []
            for point, items in zip(queries, neighbors):
                items = np.asarray(items, dtype=np.intp)
                selected.append(items[np.linalg.norm(points[items] - point, axis=1) <= radius])
            normals[rows] = _geometry(points, queries, selected, normals_required=True).normals
    return Geometry(eigenvalues, normals), counts


def _knn(tree, points, point_ids, start, end, size):
    size = min(size, len(points))
    if size == 1:
        return [np.array([index]) for index in range(start, end)]
    distances, indices = tree.query(points[start:end], k=min(size + 1, len(points)))
    result = []
    for index, row_distances, row_indices in zip(range(start, end), distances, indices):
        # The query point always occupies the first slot, including at duplicate XYZ.
        cutoff = row_distances[size - 1]
        if len(row_indices) > size and row_distances[size] == cutoff:
            row_indices = np.asarray(tree.query_ball_point(points[index], np.nextafter(cutoff, np.inf)))
            row_distances = np.linalg.norm(points[row_indices] - points[index], axis=1)
        order = np.lexsort((point_ids[row_indices], row_distances))
        ordered = row_indices[order]
        result.append(np.concatenate(([index], ordered[ordered != index][:size - 1])))
    return result


def _radius(tree, points, start, end, radii):
    largest = max(radii)
    rows = tree.query_ball_point(points[start:end], np.nextafter(largest, np.inf), return_sorted=True)
    distances = [
        np.linalg.norm(points[neighbors] - point, axis=1)
        for neighbors, point in zip(rows, points[start:end])
    ]
    arrays = [np.asarray(neighbors, dtype=np.intp) for neighbors in rows]
    return {
        radius: [neighbors[distance <= radius] for neighbors, distance in zip(arrays, distances)]
        for radius in radii
    }


def _blocks(tree, points, largest_radius, largest_k):
    start = 0
    size = min(BLOCK_SIZE, max(1, NEIGHBOR_BUDGET // max(1, min(largest_k + 1, len(points)))))
    while start < len(points):
        end = min(start + size, len(points))
        if largest_radius:
            counts = tree.query_ball_point(
                points[start:end], np.nextafter(largest_radius, np.inf), return_length=True,
            )
            end = start + max(1, np.searchsorted(np.cumsum(counts), NEIGHBOR_BUDGET, side="right"))
        yield start, end
        start = end


def _scene_neighborhood(neighborhood, unit):
    if neighborhood.kind == "knn":
        return neighborhood
    if unit and neighborhood.unit and unit != neighborhood.unit:
        raise ValueError(f"Radius unit {neighborhood.unit!r} differs from scene unit {unit!r}.")
    return Neighborhood("radius", neighborhood.value, neighborhood.unit or unit)


def compute_features(
    table, neighborhoods, features=None, *, offset_support=None, engine="auto", group=None,
    progress=None, cancelled=None,
):
    """Compute missing columns, fitting offset planes at an optional separate scale."""
    if group is not None and group not in GROUPS:
        raise ValueError(f"Unknown feature group {group!r}.")
    if features is None:
        features = [name for name in FEATURES if group is not None and feature_group(name) == group]
    features = list(dict.fromkeys(features))
    neighborhoods = list(neighborhoods)
    if engine not in ENGINE_CHOICES:
        raise ValueError(f"Unknown calculation engine {engine!r}.")
    if engine == FAST_ENGINE:
        require_fast_engine()
    if not features or not neighborhoods:
        raise ValueError("Choose at least one feature and one neighborhood.")
    unknown = set(features) - FEATURES.keys()
    if unknown:
        raise ValueError(f"Unknown features: {', '.join(sorted(unknown))}.")
    if group is not None and any(feature_group(name) != group for name in features):
        raise ValueError(f"Choose features in the {group} group.")
    if offset_support is not None and "offset" not in features:
        raise ValueError("An offset support neighborhood requires the offset feature.")
    requests = [
        (feature, neighborhood, None, engine)
        for neighborhood in neighborhoods for feature in features
        if feature != "offset" or offset_support is None
    ]
    if offset_support is not None:
        if offset_support.kind == "radius" and offset_support.unit is None:
            units = {scale.unit for scale in neighborhoods if scale.kind == "radius" and scale.unit}
            if len(units) > 1:
                raise ValueError("Declare the unit for the fixed offset radius.")
            offset_support = Neighborhood("radius", offset_support.value, next(iter(units), None))
        requests.append(("offset", offset_support, None, engine))
    return compute_requests(table, requests, progress=progress, cancelled=cancelled)


def describe_request(feature, neighborhood, offset_support, unit, engine="torino"):
    """Resolve a feature request to its canonical name, definition and support."""
    neighborhood = _scene_neighborhood(neighborhood, unit)
    support = neighborhood
    name = f"{feature}__{neighborhood.suffix}"
    if offset_support is not None:
        if feature != "offset":
            raise ValueError("A separate support is only available for offset.")
        support = _scene_neighborhood(offset_support, unit or neighborhood.unit)
        if support != neighborhood:
            name += f"__support_{support.suffix}"
    definition = _details(feature, neighborhood, support)
    if feature in FAST_FEATURES and neighborhood.kind == "radius" and engine != "torino":
        module = require_fast_engine() if engine == FAST_ENGINE else _jakteristics()
        if module is not None:
            definition["engine"] = FAST_ENGINE
            definition["engine_version"] = module.__version__
            definition["parameters"].update(adapter_version=1, neighbor_cap=FAST_CAP)
            if FEATURES[feature].requires_normals:
                definition["parameters"]["normal_repair"] = "reference_fit_for_close_eigenvalues"
    return name, definition, support


def compute_requests(table, requests, *, progress=None, cancelled=None):
    """Compute a selection of individual feature and scale pairs with one index."""
    metadata = read_metadata(table)
    unit = metadata["coordinate_unit"]
    missing, fast = {}, {}
    output_order = []
    for feature, neighborhood, support, engine in requests:
        name, definition, support = describe_request(feature, neighborhood, support, unit, engine)
        cached = metadata["features"].get(name)
        if cached is not None:
            if not same_definition(cached, definition) or name not in table.column_names:
                raise ValueError(f"Cached definition differs for {name}. Compute from the imported scene.")
            continue
        groups = fast if definition["engine"] == FAST_ENGINE else missing
        support_columns = groups.setdefault(support, {})
        if name not in support_columns:
            output_order.append((name, definition))
            support_columns[name] = definition
    if not output_order:
        return table
    if cancelled is not None and cancelled():
        raise InterruptedError("Feature computation cancelled.")

    points = np.column_stack([table[axis].to_numpy() for axis in ("x", "y", "z")])
    point_ids = table["point_id"].to_numpy()
    points -= points[0]
    tree = None

    def reference_tree():
        nonlocal tree
        if tree is None:
            tree = cKDTree(points)
        return tree

    total = len(points) * (len(fast) + bool(missing))
    completed = 0
    outputs = {}
    if fast:
        module = require_fast_engine()
        fast_tree = module.cKDTree(points)
        for scale, columns in fast.items():
            if cancelled is not None and cancelled():
                raise InterruptedError("Feature computation cancelled.")
            names = [definition["feature"] for definition in columns.values()]
            geometry, counts = _fast_geometry(
                module, fast_tree, reference_tree, points, float(scale.value),
                any(FEATURES[name].requires_normals for name in names), cancelled,
            )
            for name, definition in columns.items():
                spec = FEATURES[definition["feature"]]
                values = spec.evaluate(geometry, counts)
                values[counts < spec.minimum_neighbors] = np.nan
                outputs[name] = values
            completed += len(points)
            if progress is not None:
                progress(completed, total)

    attributes = load_attributes(table, {
        definition["feature"] for _, definition in output_order
        if definition["feature"] in LOCAL_FEATURES
    })
    radii = [float(item.value) for item in missing if item.kind == "radius"]
    largest_k = max((item.value for item in missing if item.kind == "knn"), default=0)
    for name, definition in output_order:
        if name not in outputs:
            outputs[name] = np.empty(len(points), dtype=definition["dtype"])
    blocks = _blocks(reference_tree(), points, max(radii, default=0), largest_k) if missing else ()
    for start, end in blocks:
        if cancelled is not None and cancelled():
            raise InterruptedError("Feature computation cancelled.")
        by_radius = _radius(tree, points, start, end, radii) if radii else {}
        nearest = _knn(tree, points, point_ids, start, end, largest_k) if largest_k else []
        for neighborhood, columns in missing.items():
            neighbors = (by_radius[float(neighborhood.value)] if neighborhood.kind == "radius"
                         else [row[:neighborhood.value] for row in nearest])
            counts = np.asarray([len(row) for row in neighbors])
            definitions = [
                FEATURES[column["feature"]] for column in columns.values()
                if not FEATURES[column["feature"]].exclude_query_from_fit
            ]
            geometry = None
            if any(feature.requires_covariance for feature in definitions):
                geometry = _geometry(
                    points, points[start:end], neighbors,
                    normals_required=any(feature.requires_normals for feature in definitions),
                )
            roughness_geometry = None
            if any(FEATURES[column["feature"]].exclude_query_from_fit for column in columns.values()):
                support = [row[row != index] for index, row in enumerate(neighbors, start)]
                roughness_geometry = _geometry(points, points[start:end], support, normals_required=True)
            local = {column["feature"] for column in columns.values() if column["feature"] in LOCAL_FEATURES}
            calculated = evaluate_local(
                local, neighborhood, points, start, neighbors,
                geometry.normals if geometry is not None else None, attributes,
            ) if local else {}
            for name, definition in columns.items():
                feature = definition["feature"]
                if feature not in calculated:
                    spec = FEATURES[feature]
                    fit = roughness_geometry if spec.exclude_query_from_fit else geometry
                    calculated[feature] = spec.evaluate(fit, counts)
                output_block = outputs[name][start:end]
                output_block[:] = calculated[feature]
                minimum = definition["parameters"]["minimum_neighbors"]
                if minimum > 1:
                    output_block[counts < minimum] = np.nan
        if progress is not None:
            progress(completed + end, total)

    if cancelled is not None and cancelled():
        raise InterruptedError("Feature computation cancelled.")
    for name, definition in output_order:
        values = outputs[name]
        table = table.append_column(name, pa.array(values, mask=~np.isfinite(values)))
        metadata["features"][name] = definition
    return write_metadata(table, metadata)
