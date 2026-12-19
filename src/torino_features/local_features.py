"""Additional local descriptors evaluated over the engine's existing neighborhoods."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LocalSpec:
    unit: str
    family: str
    convention: str
    minimum_neighbors: int = 1


LOCAL_FEATURES = {
    "z_range": LocalSpec("distance", "height", "max_minus_min"),
    "z_std": LocalSpec("distance", "height", "population_std"),
    "surface_density": LocalSpec("count_per_distance_squared", "density", "exclude_query_disk_area"),
    "volume_density": LocalSpec("count_per_distance_cubed", "density", "exclude_query_ball_volume"),
    "mean_curvature": LocalSpec("inverse_distance", "curvature", "oriented_pca_tangent_quadric", 6),
    "gaussian_curvature": LocalSpec("inverse_distance_squared", "curvature", "pca_tangent_quadric", 6),
}
COLOR_UNITS = {"red": "1", "green": "1", "blue": "1", "hue": "turn", "saturation": "1", "value": "1"}
for _channel, _unit in {**COLOR_UNITS, "intensity": "source_intensity"}.items():
    for _statistic in ("raw", "median", "iqr"):
        _convention = "circular_resultant_center" if _channel == "hue" and _statistic != "raw" else _statistic
        LOCAL_FEATURES[f"{_channel}_{_statistic}"] = LocalSpec(_unit, "attribute", _convention)


RAW_RADIOMETRIC_FEATURES = frozenset(name for name in LOCAL_FEATURES if name.endswith("_raw"))


def _attribute(table, aliases):
    field = next((name for name in aliases if name in table.column_names), None)
    if field is None:
        raise ValueError(f"Missing source attribute; expected one of {', '.join(aliases)}.")
    values = table[field].to_numpy().astype("float64", copy=False)
    return values, table[field].type.to_pandas_dtype()


def load_attributes(table, features):
    names = {name.rsplit("_", 1)[0] for name in features if LOCAL_FEATURES[name].family == "attribute"}
    values = {}
    if "intensity" in names:
        values["intensity"], _ = _attribute(table, ("attr__intensity", "attr__Intensity"))
    if names & COLOR_UNITS.keys():
        channels = []
        for channel in ("red", "green", "blue"):
            values_raw, raw_type = _attribute(table, (
                f"attr__{channel}", f"attr__color{channel.capitalize()}", f"attr__{channel[0]}",
                f"attr__{channel[0].upper()}", f"attr__{channel.capitalize()}",
            ))
            if np.issubdtype(raw_type, np.integer):
                limits = np.iinfo(raw_type)
                maximum = limits.max
                if limits.min < 0:
                    raise ValueError("RGB channels require unsigned integer data or floating values in [0,1].")
                values_raw = values_raw / maximum
            if np.any(np.isfinite(values_raw) & ((values_raw < 0) | (values_raw > 1))):
                raise ValueError("Floating RGB attributes must use the [0,1] range.")
            channels.append(values_raw)
        red, green, blue = channels
        minimum, maximum = np.minimum.reduce(channels), np.maximum.reduce(channels)
        spread = maximum - minimum
        high = np.argmax(channels, axis=0)
        numerator = np.choose(high, (green - blue, blue - red, red - green))
        hue = np.divide(numerator, spread, out=np.full_like(spread, np.nan), where=spread > 0)
        hue = np.mod((hue + 2 * high) / 6, 1)
        saturation = np.divide(spread, maximum, out=np.zeros_like(spread), where=maximum > 0)
        saturation[~np.isfinite(maximum)] = np.nan
        values.update(red=red, green=green, blue=blue, hue=hue, saturation=saturation, value=maximum)
    return values


def _attribute_summary(values, statistic, circular):
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan
    center = 0.0
    if circular:
        resultant = np.exp(2j * np.pi * values).mean()
        if abs(resultant) <= 64 * np.finfo(float).eps:
            return np.nan
        center = np.angle(resultant) / (2 * np.pi)
        values = (values - center + .5) % 1 - .5
    if statistic == "median":
        median = np.median(values) + center
        return median % 1 if circular else median
    q1, q3 = np.quantile(values, [.25, .75])
    return q3 - q1


def _curvatures(points, query, normal):
    if len(points) < 6 or not np.isfinite(normal).all():
        return np.nan, np.nan
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    tangent = np.cross(normal, axis)
    tangent /= np.linalg.norm(tangent)
    bitangent = np.cross(normal, tangent)
    centered = points - query
    u, v, w = centered @ tangent, centered @ bitangent, centered @ normal
    scale = np.max(np.hypot(u, v))
    if scale <= 0:
        return np.nan, np.nan
    u, v, w = u / scale, v / scale, w / scale
    design = np.column_stack((u * u, u * v, v * v, u, v, np.ones_like(u)))
    (a, b, c, p, q, _), _, rank, _ = np.linalg.lstsq(design, w, rcond=1e-10)
    if rank != 6:
        return np.nan, np.nan
    r, s, t = 2 * a / scale, b / scale, 2 * c / scale
    metric = 1 + p * p + q * q
    mean = ((1 + q * q) * r - 2 * p * q * s + (1 + p * p) * t) / (2 * metric**1.5)
    gaussian = (r * t - s * s) / metric**2
    return mean, gaussian


def evaluate_local(features, neighborhood, points, start, neighbors, normals, attributes):
    outputs = {}
    families = {LOCAL_FEATURES[name].family for name in features}
    if "curvature" in families:
        curvatures = np.asarray([
            _curvatures(points[indices], points[start + row], normals[row])
            for row, indices in enumerate(neighbors)
        ])
        outputs.update(mean_curvature=curvatures[:, 0], gaussian_curvature=curvatures[:, 1])
    if "density" in families:
        counts = np.asarray([len(indices) - 1 for indices in neighbors])
        if neighborhood.kind == "radius":
            radius = np.full(len(neighbors), float(neighborhood.value))
        else:
            radius = np.asarray([
                np.linalg.norm(points[indices[-1]] - points[start + row])
                for row, indices in enumerate(neighbors)
            ])
        for name, denominator in (
            ("surface_density", np.pi * radius**2), ("volume_density", 4 * np.pi * radius**3 / 3),
        ):
            if name in features:
                outputs[name] = np.divide(
                    counts, denominator, where=denominator > 0, out=np.full(len(radius), np.nan),
                )
    for name in features:
        family = LOCAL_FEATURES[name].family
        if family == "attribute":
            channel, statistic = name.rsplit("_", 1)
            values = attributes[channel]
            outputs[name] = np.asarray([
                _attribute_summary(values[indices], statistic, channel == "hue") for indices in neighbors
            ])
        elif family == "height":
            statistic = np.ptp if name == "z_range" else np.std
            outputs[name] = np.asarray([statistic(points[indices, 2]) for indices in neighbors])
    return outputs
