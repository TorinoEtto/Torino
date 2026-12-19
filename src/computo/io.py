"""Read point clouds while preserving identifiers and source attributes."""

from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import warnings

import numpy as np
import pyarrow as pa

from .ply_codec import read_vertices
from .store import write_metadata

LABEL_HINTS = (
    "classification", "class", "label", "labels", "scalar_classification",
    "category", "semantic", "gt", "ground_truth",
)
CARTESIAN = ("cartesianX", "cartesianY", "cartesianZ")
SPHERICAL = ("sphericalRange", "sphericalAzimuth", "sphericalElevation")


def _attribute(values):
    if values.dtype.kind == "O":
        dtype = pa.list_(pa.from_numpy_dtype(values[0].dtype.newbyteorder("="))) if len(values) else None
        return pa.array([value.tolist() for value in values], type=dtype)
    native = values.astype(values.dtype.newbyteorder("="), copy=False)
    if native.ndim == 2:
        return pa.FixedSizeListArray.from_arrays(pa.array(native.ravel()), native.shape[1])
    return pa.array(native)


def _points(xyz, point_ids, attributes, scan_id=None):
    if not np.isfinite(xyz).all():
        raise ValueError("The scene contains non-finite coordinates.")
    columns = {"point_id": np.asarray(point_ids, dtype=np.int64)}
    columns.update(zip(("x", "y", "z"), xyz.T))
    if scan_id is not None:
        columns["scan_id"] = np.full(len(xyz), scan_id, dtype=np.int32)
    columns.update({f"attr__{name}": _attribute(values) for name, values in attributes.items()})
    return pa.table(columns)


def _read_las(path):
    import laspy

    cloud = laspy.read(path)
    xyz = np.column_stack((cloud.x, cloud.y, cloud.z))
    attributes = {
        name: np.asarray(cloud[name])
        for name in cloud.point_format.dimension_names
        if name not in ("X", "Y", "Z")
    }
    crs = cloud.header.parse_crs()
    return _points(xyz, np.arange(len(xyz)), attributes), {
        "reader": "laspy",
        "crs_wkt": crs.to_wkt() if crs is not None else None,
        "coordinate_scale": cloud.header.scales.tolist(),
    }


def _read_ply(path):
    vertices = read_vertices(path)
    names = list(vertices)
    axis_names = []
    for axis in ("x", "y", "z"):
        matches = [name for name in names if name.casefold() == axis]
        name = axis if axis in matches else matches[0] if len(matches) == 1 else None
        if name is None or vertices[name].dtype.kind not in "iuf":
            raise ValueError(f"PLY requires an unambiguous scalar {axis} vertex property.")
        axis_names.append(name)
    xyz = np.column_stack([vertices[name] for name in axis_names]).astype(np.float64)
    attributes = {name: vertices[name] for name in names if name not in axis_names}
    return _points(xyz, np.arange(len(xyz)), attributes), {"reader": "computo", "reader_format": "ply-1.0"}


def _e57_coordinates(data):
    if all(name in data for name in CARTESIAN):
        return np.column_stack([data[name] for name in CARTESIAN]), "cartesianInvalidState"
    if all(name in data for name in SPHERICAL):
        radius, azimuth, elevation = (data[name] for name in SPHERICAL)
        projected_radius = radius * np.cos(elevation)
        return np.column_stack((
            projected_radius * np.cos(azimuth),
            projected_radius * np.sin(azimuth),
            radius * np.sin(elevation),
        )), "sphericalInvalidState"
    raise ValueError("The E57 scan has no complete Cartesian or spherical coordinates.")


def _read_e57(path):
    import pye57

    scans, tables = [], []
    offset = 0
    with pye57.E57(str(path)) as cloud:
        for index in range(cloud.scan_count):
            header = cloud.get_header(index)
            data = cloud.read_scan_raw(index, ignore_unsupported_fields=True)
            xyz, state_name = _e57_coordinates(data)
            valid = np.isfinite(xyz).all(axis=1)
            if state_name in data:
                valid &= data[state_name] == 0
            rotation = header.rotation if header.has_pose() else np.array([1., 0., 0., 0.])
            translation = header.translation if header.has_pose() else np.zeros(3)
            xyz = cloud.to_global(xyz[valid], rotation, translation)
            attributes = {
                name: values[valid] for name, values in data.items()
                if name not in (*CARTESIAN, *SPHERICAL, "cartesianInvalidState", "sphericalInvalidState")
            }
            tables.append(_points(xyz, np.flatnonzero(valid) + offset, attributes, index))
            offset += header.point_count
            scans.append({
                "scan_id": index,
                "rotation_wxyz": rotation.tolist(),
                "translation": translation.tolist(),
                "source_points": header.point_count,
                "kept_points": len(xyz),
                "unsupported_fields": sorted(set(header.point_fields) - data.keys()),
            })
    if not tables:
        raise ValueError("The E57 file contains no scans.")
    return pa.concat_tables(tables, promote_options="default"), {
        "reader": "pye57", "coordinate_unit": "m", "scans": scans,
    }


def _digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _export_manifest(source, fingerprint):
    sidecar = source.with_name(source.name + ".json")
    if not sidecar.is_file():
        return None
    try:
        manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict):
        return None
    schema_version = manifest.get("computo_export_version", manifest.get("torino_export_version"))
    if schema_version is None:
        return None
    if schema_version != 1 or manifest.get("sha256") != fingerprint:
        raise ValueError(f"Unsupported or mismatched CompuTO Features export sidecar: {sidecar.name}.")
    return manifest


class FormatMismatchWarning(UserWarning):
    """The input filename extension differs from the detected format."""


def _detect_format(source):
    with source.open("rb") as stream:
        signature = stream.read(8)
    if signature.startswith(b"LASF"):
        import laspy

        try:
            with laspy.open(source) as reader:
                return "laz" if reader.header.are_points_compressed else "las"
        except (laspy.errors.LaspyException, ValueError, OSError) as error:
            raise ValueError(f"{source.name}: could not read LAS/LAZ header: {error}") from error
    if signature.startswith((b"ply\n", b"ply\r\n")):
        return "ply"
    if signature == b"ASTM-E57":
        return "e57"
    raise ValueError(f"{source.name}: unrecognized point cloud signature. Expected LAS, LAZ, PLY or E57.")


def import_cloud(
    source: str | Path, *, coordinate_unit: str | None = None, coordinate_frame: str | None = None,
) -> pa.Table:
    """Import a LAS, LAZ, PLY or E57 point cloud by its file signature.

    Parameters
    ----------
    source : str or pathlib.Path
        Point cloud path.
    coordinate_unit : str, optional
        Declare the coordinate unit without rescaling input coordinates.
    coordinate_frame : str, optional
        Identifier for a known common local reference frame.

    Returns
    -------
    pyarrow.Table
        Float64 coordinates, point identifiers, attributes and source metadata.

    Warns
    -----
    FormatMismatchWarning
        The detected input format differs from the filename extension.
    """
    source = Path(source)
    readers = {"las": _read_las, "laz": _read_las, "ply": _read_ply, "e57": _read_e57}
    fingerprint = _digest(source)
    detected = _detect_format(source)
    suffix = source.suffix.lower()
    mismatch = None
    if suffix != f".{detected}":
        extension = suffix or "(none)"
        mismatch = f"{source.name}: extension {extension} does not match detected {detected.upper()} format."
        warnings.warn(mismatch, FormatMismatchWarning, stacklevel=2)
    manifest = _export_manifest(source, fingerprint)
    try:
        table, details = readers[detected](source)
    except Exception as error:
        raise ValueError(f"{source.name}: could not read {detected.upper()} point cloud: {error}") from error
    if mismatch:
        details["import_warnings"] = [mismatch]
    if manifest is not None:
        manifest_unit = manifest["scene"].get("coordinate_unit")
        if manifest_unit is not None:
            details.setdefault("coordinate_unit", manifest_unit)
        details["export_manifest"] = manifest
    if coordinate_unit is not None:
        if not coordinate_unit.strip():
            raise ValueError("A declared coordinate unit cannot be empty.")
        if details.get("coordinate_unit") not in (None, coordinate_unit):
            raise ValueError("The declared coordinate unit differs from the source format.")
        details["coordinate_unit"] = coordinate_unit
    if coordinate_frame is not None:
        coordinate_frame = coordinate_frame.strip()
        if not coordinate_frame:
            raise ValueError("A declared coordinate frame cannot be empty.")
        details["coordinate_frame"] = coordinate_frame
    if not table.num_rows:
        raise ValueError("The scene contains no valid points.")
    if _digest(source) != fingerprint:
        raise ValueError("The source changed during import. Retry with a stable file.")
    attributes = [name for name in table.column_names if name.startswith("attr__")]
    candidates = [
        name for hint in LABEL_HINTS for name in attributes
        if name.removeprefix("attr__").casefold() == hint
        and not (pa.types.is_list(table.schema.field(name).type)
                 or pa.types.is_fixed_size_list(table.schema.field(name).type))
    ]
    metadata = {
        "schema_version": 1,
        "scene_id": f"{source.stem}:{fingerprint}",
        "source_name": source.name,
        "source_sha256": fingerprint,
        "format": detected,
        "coordinate_unit": None,
        "label_candidates": candidates,
        "features": {},
        **details,
    }
    metadata["reader_version"] = version("computo-features" if metadata["reader"] == "computo" else metadata["reader"])
    return write_metadata(table, metadata)
