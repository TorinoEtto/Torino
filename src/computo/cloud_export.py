"""Export interoperable point clouds with a machine-readable metadata sidecar."""

from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from filelock import FileLock

from .conformity import matching_geometry
from .ply_codec import write_vertices
from .specification import COORDINATES, _label_classes
from .store import atomic_output, read_metadata


def _safe_name(name, taken):
    base = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    alias = base[:32]
    suffix = 1
    while alias.casefold() in taken:
        tail = f"_{suffix}"
        alias = base[:32 - len(tail)] + tail
        suffix += 1
    taken.add(alias.casefold())
    return alias


def _scalar_columns(table, metadata):
    excluded = set(COORDINATES)
    for name in table.column_names:
        if name in excluded:
            continue
        column = table[name]
        if name == "label" and pa.types.is_string(column.type):
            labels = metadata.get("dataset", {}).get("dataset_specification", {}).get("labels")
            vocabulary = sorted(_label_classes(labels))
            codes = {label: idx for idx, label in enumerate(vocabulary)}
            values = np.asarray([codes.get(value, -1) for value in column.to_pylist()], dtype=np.int32)
            yield name, values, None, {"category_codes": codes, "null_code": -1}
        elif pa.types.is_floating(column.type):
            yield name, column.to_numpy(), None, {"null": "NaN"}
        elif pa.types.is_integer(column.type) or pa.types.is_boolean(column.type):
            valid = column.is_valid().to_numpy().astype("uint8") if column.null_count else None
            zero = False if pa.types.is_boolean(column.type) else 0
            values = pc.fill_null(column, zero).to_numpy()
            if values.dtype.kind == "b":
                values = values.astype("uint8")
            yield name, values, valid, {}
        else:
            raise ValueError(f"{name!r} cannot be represented as a scalar. Use Parquet for this dataset.")


def _ply_array(values):
    if values.dtype.itemsize <= 4 or values.dtype.kind == "f":
        return values
    minimum, maximum = int(values.min()), int(values.max())
    if -(2**31) <= minimum and maximum < 2**31:
        return values.astype("int32")
    if 0 <= minimum and maximum < 2**32:
        return values.astype("uint32")
    if -(2**53) <= minimum and maximum <= 2**53:
        return values.astype("float64")
    raise ValueError("A PLY integer property exceeds the lossless range. Use LAS/LAZ or Parquet.")


def _export_ply(path, table, xyz, metadata):
    taken = set(COORDINATES)
    columns = dict(zip(COORDINATES, xyz.T))
    mapping = {}
    for name, values, valid, info in _scalar_columns(table, metadata):
        alias = _safe_name(name, taken)
        columns[alias] = _ply_array(values)
        mapping[name] = {"field": alias, **info}
        if valid is not None:
            mask = _safe_name(f"{alias}_valid", taken)
            columns[mask] = valid
            mapping[name]["validity_field"] = mask
    write_vertices(path, columns)
    return {"columns": mapping}


def _export_las(path, table, xyz, metadata):
    import laspy
    from pyproj import CRS

    header = laspy.LasHeader(point_format=7, version="1.4")
    minimum, maximum = xyz.min(axis=0), xyz.max(axis=0)
    header.offsets = minimum + (maximum - minimum) / 2
    requested = np.asarray(metadata.get("coordinate_scale", [1e-6] * 3))
    header.scales = np.maximum(requested, (maximum - minimum) / (2 * (2**31 - 2)))
    if metadata.get("crs_wkt"):
        header.add_crs(CRS.from_wkt(metadata["crs_wkt"]))
    cloud = laspy.LasData(header)
    cloud.x, cloud.y, cloud.z = xyz.T
    taken = {name.casefold() for name in header.point_format.dimension_names}
    mapping = {}
    extras, attributes = [], {}
    for name, values, valid, info in _scalar_columns(table, metadata):
        standard = name.removeprefix("attr__")
        if (
            standard in {"red", "green", "blue", "intensity"} and values.dtype.kind in "ui"
            and valid is None and np.all((values >= 0) & (values <= 65535))
        ):
            alias = standard
        else:
            alias = _safe_name(name, taken)
            extras.append(laspy.ExtraBytesParams(name=alias, type=values.dtype))
        attributes[alias] = values
        mapping[name] = {"field": alias, **info}
        if valid is not None:
            mask = _safe_name(f"{alias}_valid", taken)
            extras.append(laspy.ExtraBytesParams(name=mask, type=valid.dtype))
            attributes[mask] = valid
            mapping[name]["validity_field"] = mask
    if extras:
        cloud.add_extra_dims(extras)
    for name, values in attributes.items():
        cloud[name] = values
    cloud.write(path)
    return {"columns": mapping, "coordinate_scale": header.scales.tolist()}


def _export_e57(path, table, xyz, metadata):
    import pye57

    if metadata.get("coordinate_unit") != "m":
        raise ValueError("E57 export requires coordinates declared in metres.")
    data = dict(zip(("cartesianX", "cartesianY", "cartesianZ"), (axis.copy() for axis in xyz.T)))
    mapping = {}
    options = {
        "intensity": ("attr__intensity",),
        "colorRed": ("attr__colorRed", "attr__red"),
        "colorGreen": ("attr__colorGreen", "attr__green"),
        "colorBlue": ("attr__colorBlue", "attr__blue"),
    }
    for key, candidates in options.items():
        source = next((name for name in candidates if name in table.column_names), None)
        if source is None:
            continue
        values = table[source].to_numpy()
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            continue
        if key == "intensity":
            if np.max(np.abs(values)) > np.finfo("float32").max:
                continue
            data[key] = values.astype("float32")
        else:
            if values.dtype.kind not in "iu" or not np.all((values >= 0) & (values <= 255)):
                continue
            data[key] = values.astype("uint8")
        mapping[source] = {"field": key}
    colors = {"colorRed", "colorGreen", "colorBlue"}
    if not colors <= data.keys():
        for key in colors & data.keys():
            data.pop(key)
        mapping = {name: info for name, info in mapping.items() if info["field"] not in colors}
    with pye57.E57(str(path), mode="w") as cloud:
        cloud.write_scan_raw(data, name=metadata["source_name"])
    return {
        "columns": mapping,
        "omitted_columns": [name for name in table.column_names if name not in mapping and name not in COORDINATES],
        "layout": "one_scan_in_scene_coordinates",
    }


def export_cloud(table: pa.Table, output: str | Path, *, geometry: pa.Table | None = None) -> dict:
    """Write a dataset or feature store as a point cloud with a JSON sidecar.

    Parameters
    ----------
    table : pyarrow.Table
        Dataset or feature store to export.
    output : str or pathlib.Path
        LAS, LAZ, PLY or E57 destination.
    geometry : pyarrow.Table, optional
        Matching source coordinates when XYZ are absent from the model.

    Returns
    -------
    dict
        Export provenance, units, column mappings and omissions.
    """
    output = Path(output)
    writers = {".las": _export_las, ".laz": _export_las, ".ply": _export_ply, ".e57": _export_e57}
    suffix = output.suffix.lower()
    if suffix not in writers:
        raise ValueError("Choose .las, .laz, .ply or .e57 for point-cloud export.")
    xyz = matching_geometry(table, geometry)
    if xyz is None or not len(xyz):
        raise ValueError("Point-cloud export requires coordinates or the matching source scene.")
    metadata = read_metadata(table)
    if original := metadata.pop("export_manifest", None):
        metadata["previous_export_sha256"] = original["sha256"]
    sidecar = output.with_name(output.name + ".json")
    with FileLock(f"{output.resolve()}.lock", timeout=10), atomic_output(sidecar) as staged_sidecar:
        with atomic_output(output) as staged_cloud:
            details = writers[suffix](staged_cloud, table, xyz, metadata)
            with staged_cloud.open("rb") as stream:
                sha256 = file_digest(stream, "sha256").hexdigest()
            manifest = {
                "computo_export_version": 1,
                "file": output.name, "sha256": sha256, "format": suffix[1:],
                "scene": metadata, **details,
            }
            staged_sidecar.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    return manifest
