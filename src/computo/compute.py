"""Reference geometry over spherical and k-nearest neighborhoods."""

from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import multiprocessing
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import isfinite
from typing import Literal

import numpy as np
import pyarrow as pa
import scipy
from scipy.spatial import cKDTree

from .feature_groups import GROUPS, feature_group, same_definition
from .local_features import LOCAL_FEATURES, RAW_RADIOMETRIC_FEATURES, evaluate_local, load_attributes
from .specification_schema import ENGINE as REFERENCE_ENGINE
from .store import read_metadata, store_feature_column, write_metadata

ENGINE_VERSION = "1"

BLOCK_SIZE = 256
NEIGHBOR_BUDGET = 250_000


@dataclass(frozen=True)
class Neighborhood:
    """Define an inclusive radius or a maximum neighbor count.

    Parameters
    ----------
    kind : {"radius", "knn"}
        Neighborhood selection rule. Both include the query by default.
    value : str or int
        Positive decimal distance in scene units for radius, or positive k.
    unit : str, optional
        Radius unit. Use the scene coordinate unit when omitted.
    """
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
        "neighborhood": _scale_details(neighborhood) if neighborhood is not None else None,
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
    arrays = [np.asarray(neighbors, dtype=np.intp) for neighbors in rows]
    distances = [
        np.linalg.norm(points[neighbors] - point, axis=1)
        for neighbors, point in zip(arrays, points[start:end])
    ]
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
    table: pa.Table, neighborhoods: Iterable[Neighborhood], features: Iterable[str] | None = None, *,
    offset_support: Neighborhood | None = None, group: str | None = None,
    storage_dtype: Literal["float32", "float64"] = "float32", workers: int | None = None,
    progress: Callable[[int, int], None] | None = None, cancelled: Callable[[], bool] | None = None,
) -> pa.Table:
    """Compute geometric and radiometric descriptors.

    Parameters
    ----------
    table : pyarrow.Table
        Scene coordinates, point identifiers and optional source attributes.
    neighborhoods : iterable of Neighborhood
        Scales in scene units or kNN counts. Raw radiometry is unscaled.
    features : iterable of str, optional
        Requested descriptors. A group can supply the feature selection.
    offset_support : Neighborhood, optional
        Neighborhood for the unsigned PCA plane offset.
    group : str, optional
        Geometric or radiometric group filter.
    storage_dtype : {"float32", "float64"}
        Floating-point storage precision. Computations use float64.
    workers : int, optional
        Number of CPU workers. Defaults to detected CPUs for larger scenes.
    progress, cancelled : callable, optional
        Receive completed and total rows, or return True to cancel.

    Returns
    -------
    pyarrow.Table
        Scene with descriptor columns and their provenance.

    See Also
    --------
    Neighborhood
    derive_feature

    Notes
    -----
    Covariance conventions and references are in docs/geometry.md.
    """
    if group is not None and group not in GROUPS:
        raise ValueError(f"Unknown feature group {group!r}.")
    if features is None:
        features = [name for name in FEATURES if group is not None and feature_group(name) == group]
    features = list(dict.fromkeys(features))
    neighborhoods = list(neighborhoods)
    if not features:
        raise ValueError("Choose at least one feature.")
    scaled = [
        feature for feature in features
        if feature not in RAW_RADIOMETRIC_FEATURES and not (feature == "offset" and offset_support is not None)
    ]
    if scaled and not neighborhoods:
        raise ValueError("Choose at least one neighborhood for scale-dependent features.")
    unknown = set(features) - FEATURES.keys()
    if unknown:
        raise ValueError(f"Unknown features: {', '.join(sorted(unknown))}.")
    if group is not None and any(feature_group(name) != group for name in features):
        raise ValueError(f"Choose features in the {group} group.")
    if offset_support is not None and "offset" not in features:
        raise ValueError("An offset support neighborhood requires the offset feature.")
    requests = [(feature, neighborhood, None) for neighborhood in neighborhoods for feature in scaled]
    requests.extend((feature, None, None) for feature in features if feature in RAW_RADIOMETRIC_FEATURES)
    if offset_support is not None:
        if offset_support.kind == "radius" and offset_support.unit is None:
            units = {scale.unit for scale in neighborhoods if scale.kind == "radius" and scale.unit}
            if len(units) > 1:
                raise ValueError("Declare the unit for the fixed offset radius.")
            offset_support = Neighborhood("radius", offset_support.value, next(iter(units), None))
        requests.append(("offset", offset_support, None))
    return compute_requests(table, requests, storage_dtype=storage_dtype, workers=workers,
                            progress=progress, cancelled=cancelled)


def describe_request(feature, neighborhood, offset_support, unit):
    """Resolve a feature request to its canonical name, definition and support."""
    if neighborhood is None:
        if feature not in RAW_RADIOMETRIC_FEATURES or offset_support is not None:
            raise ValueError(f"{feature} requires a neighborhood.")
        return feature, _details(feature, None, None), None
    neighborhood = _scene_neighborhood(neighborhood, unit)
    support = neighborhood
    name = f"{feature}__{neighborhood.suffix}"
    if offset_support is not None:
        if feature != "offset":
            raise ValueError("A separate support is only available for offset.")
        support = _scene_neighborhood(offset_support, unit or neighborhood.unit)
        if support != neighborhood:
            name += f"__support_{support.suffix}"
    return name, _details(feature, neighborhood, support), support


def _compute_block(tree, points, point_ids, missing, radii, largest_k, attributes, block):
    start, end = block
    result = {
        name: np.empty(end - start, dtype=definition["dtype"])
        for columns in missing.values() for name, definition in columns.items()
    }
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
            output_block = result[name]
            output_block[:] = calculated[feature]
            minimum = definition["parameters"]["minimum_neighbors"]
            if minimum > 1:
                output_block[counts < minimum] = np.nan
    return start, end, result


def _initialize_worker(directory, missing, radii, largest_k, channels):
    from threadpoolctl import threadpool_limits

    global _worker_inputs
    threadpool_limits(limits=1)
    directory = Path(directory)
    points = np.load(directory / "points.npy", mmap_mode="r")
    ids = np.load(directory / "ids.npy", mmap_mode="r")
    attributes = {name: np.load(directory / f"{name}.npy", mmap_mode="r") for name in channels}
    _worker_inputs = (cKDTree(points), points, ids, missing, radii, largest_k, attributes)


def _worker_block(block):
    return _compute_block(*_worker_inputs, block)


def _completed_blocks(inputs, blocks, workers, cancelled):
    if workers == 1:
        for block in blocks:
            if cancelled is not None and cancelled():
                raise InterruptedError("Feature computation cancelled.")
            yield _compute_block(*inputs, block)
        return
    _, points, ids, missing, radii, largest_k, attributes = inputs
    with TemporaryDirectory(prefix="computo-workers-") as directory:
        root = Path(directory)
        np.save(root / "points.npy", points)
        np.save(root / "ids.npy", ids)
        for name, values in attributes.items():
            np.save(root / f"{name}.npy", values)
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_worker, initargs=(directory, missing, radii, largest_k, tuple(attributes)),
        ) as pool:
            while batch := list(islice(blocks, workers * 2)):
                for result in pool.map(_worker_block, batch):
                    if cancelled is not None and cancelled():
                        raise InterruptedError("Feature computation cancelled.")
                    yield result


def _worker_count(workers, rows):
    if workers is not None and (type(workers) is not int or workers < 1):
        raise ValueError("Workers must be a positive integer.")
    main = sys.modules.get("__main__")
    main_path = getattr(main, "__file__", None)
    if not getattr(main, "__spec__", None) and (main_path is None or not Path(main_path).is_file()):
        return 1
    if workers is not None:
        return min(workers, 61) if os.name == "nt" else workers
    detectable = getattr(os, "process_cpu_count", None)
    if detectable is not None:
        cores = detectable()
    else:
        affinity = getattr(os, "sched_getaffinity", None)
        cores = len(affinity(0)) if affinity is not None else os.cpu_count()
    if rows < 4096:
        return 1
    return min(cores or 1, 61) if os.name == "nt" else (cores or 1)


def feature_storage_type(storage_dtype):
    if storage_dtype not in ("float32", "float64"):
        raise ValueError("Feature storage precision must be float32 or float64.")
    return pa.float32() if storage_dtype == "float32" else pa.float64()


def compute_requests(table, requests, *, storage_dtype="float32", workers=None, progress=None, cancelled=None):
    """Compute a selection of individual feature and scale pairs with one index."""
    storage_type = feature_storage_type(storage_dtype)
    parallelism = _worker_count(workers, table.num_rows)
    metadata = read_metadata(table)
    unit = metadata["coordinate_unit"]
    missing, raw = {}, {}
    output_order = []
    for feature, neighborhood, support in requests:
        name, definition, support = describe_request(feature, neighborhood, support, unit)
        cached = metadata["features"].get(name)
        if cached is not None:
            if not same_definition(cached, definition) or name not in table.column_names:
                raise ValueError(f"Stored feature definition differs for {name}. Compute from the imported scene.")
            if storage_dtype != "float64" or definition["dtype"] != "float64" or table[name].type == storage_type:
                continue
            table = table.drop([name])
        support_columns = raw if feature in RAW_RADIOMETRIC_FEATURES else missing.setdefault(support, {})
        if name not in support_columns:
            output_order.append((name, definition))
            support_columns[name] = definition
    if not output_order:
        return table
    if cancelled is not None and cancelled():
        raise InterruptedError("Feature computation cancelled.")

    attributes = load_attributes(table, {
        definition["feature"] for _, definition in output_order
        if definition["feature"] in LOCAL_FEATURES
    })
    outputs = {
        name: attributes[definition["feature"].removesuffix("_raw")] for name, definition in raw.items()
    }
    total = table.num_rows
    if missing:
        points = np.column_stack([table[axis].to_numpy() for axis in ("x", "y", "z")])
        point_ids = table["point_id"].to_numpy()
        if total:
            points -= points[0]
        tree = cKDTree(points)
        radii = [float(item.value) for item in missing if item.kind == "radius"]
        largest_k = max((item.value for item in missing if item.kind == "knn"), default=0)
        for columns in missing.values():
            for name, definition in columns.items():
                outputs[name] = np.empty(total, dtype=storage_dtype if definition["dtype"] == "float64" else definition["dtype"])
        blocks = _blocks(tree, points, max(radii, default=0), largest_k)
    else:
        blocks = ()
        if progress is not None:
            progress(total, total)
    if missing:
        inputs = (tree, points, point_ids, missing, radii, largest_k, attributes)
        parallelism = min(parallelism, max(1, (total + BLOCK_SIZE - 1) // BLOCK_SIZE))
        for start, end, result in _completed_blocks(inputs, blocks, parallelism, cancelled):
            for name, values in result.items():
                outputs[name][start:end] = values
            if progress is not None:
                progress(end, total)

    if cancelled is not None and cancelled():
        raise InterruptedError("Feature computation cancelled.")
    for name, definition in output_order:
        values = outputs[name]
        dtype = storage_type if definition["dtype"] == "float64" else pa.int64()
        table = store_feature_column(table, name, values, dtype)
        metadata["features"][name] = definition
    return write_metadata(table, metadata)
