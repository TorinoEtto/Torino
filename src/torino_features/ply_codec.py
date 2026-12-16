"""PLY 1.0 vertex I/O using the format's scalar and list type declarations."""

from dataclasses import dataclass
import os

import numpy as np

PLY_TYPES = {
    "char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2",
    "int": "i4", "uint": "u4", "float": "f4", "double": "f8",
    "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
    "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8",
}
NATIVE_TYPES = dict(zip(tuple(PLY_TYPES.values())[:8], tuple(PLY_TYPES)[:8]))
FORMATS = {"ascii": "", "binary_little_endian": "<", "binary_big_endian": ">"}


@dataclass(frozen=True)
class Property:
    name: str
    dtype: np.dtype
    length_dtype: np.dtype | None = None


@dataclass
class Element:
    name: str
    size: int
    properties: list


def _header(source):
    if source.readline().strip() != b"ply":
        raise ValueError("Invalid PLY signature.")
    format_line = source.readline().split()
    if len(format_line) != 3 or format_line[0] != b"format" or format_line[2] != b"1.0":
        raise ValueError("PLY requires a format declaration with version 1.0.")
    encoding = format_line[1].decode("ascii")
    if encoding not in FORMATS:
        raise ValueError(f"Unknown PLY encoding {encoding!r}.")
    endian = FORMATS[encoding]
    elements = []
    for line in source:
        tokens = line.decode("utf-8").split()
        if not tokens or tokens[0] in ("comment", "obj_info"):
            continue
        command, *args = tokens
        if command == "end_header":
            return endian, elements
        if command == "element" and len(args) == 2:
            name, size = args[0], int(args[1])
            if size < 0 or any(item.name == name for item in elements):
                raise ValueError("PLY element counts must be nonnegative and names unique.")
            elements.append(Element(name, size, []))
        elif command == "property" and elements:
            if len(args) == 2:
                dtype, name = args
                length_dtype = None
            elif len(args) == 4 and args[0] == "list":
                _, length_type, dtype, name = args
                length_dtype = np.dtype(endian + PLY_TYPES[length_type])
                if length_dtype.kind not in "iu":
                    raise ValueError("A PLY list length must be an integer.")
            else:
                raise ValueError("Invalid PLY property declaration.")
            if any(prop.name == name for prop in elements[-1].properties):
                raise ValueError(f"Duplicate PLY property {name!r}.")
            elements[-1].properties.append(Property(name, np.dtype(endian + PLY_TYPES[dtype]), length_dtype))
        else:
            raise ValueError(f"Invalid PLY header directive {command!r}.")
    raise ValueError("PLY header is missing end_header.")


def _read_exact(source, size, end):
    if size < 0 or size > end - source.tell():
        raise ValueError("Truncated or invalid PLY element data.")
    data = source.read(size)
    if len(data) != size:
        raise ValueError("Truncated PLY element data.")
    return data


def _variable_binary(source, element, keep, end):
    columns = {p.name: np.empty(element.size, dtype=object if p.length_dtype else p.dtype)
               for p in element.properties} if keep else {}
    for row in range(element.size):
        for prop in element.properties:
            if prop.length_dtype is None:
                count = 1
            else:
                field = _read_exact(source, prop.length_dtype.itemsize, end)
                count = int(np.frombuffer(field, dtype=prop.length_dtype)[0])
            data = _read_exact(source, count * prop.dtype.itemsize, end)
            if keep:
                values = np.frombuffer(data, dtype=prop.dtype)
                columns[prop.name][row] = values[0] if prop.length_dtype is None else values
    return columns


def _ascii(source, element, keep):
    if element.size == 0:
        return {p.name: np.empty(0, dtype=object if p.length_dtype else p.dtype)
                for p in element.properties} if keep else {}
    if keep and all(prop.length_dtype is None for prop in element.properties):
        dtype = np.dtype([(prop.name, prop.dtype) for prop in element.properties])
        rows = np.loadtxt(source, dtype=dtype, max_rows=element.size, ndmin=1)
        if len(rows) != element.size:
            raise ValueError("Truncated PLY vertex element.")
        return {prop.name: rows[prop.name] for prop in element.properties}
    columns = {p.name: np.empty(element.size, dtype=object if p.length_dtype else p.dtype)
               for p in element.properties} if keep else {}
    for row in range(element.size):
        line = source.readline()
        while line and not line.strip():
            line = source.readline()
        if not line:
            raise ValueError("Truncated PLY element.")
        if not keep:
            continue
        tokens = line.split()
        offset = 0
        for prop in element.properties:
            if offset >= len(tokens):
                raise ValueError("Truncated PLY row.")
            if prop.length_dtype is None:
                columns[prop.name][row] = tokens[offset]
                offset += 1
            else:
                count = int(tokens[offset])
                offset += 1
                if count < 0 or count > np.iinfo(prop.length_dtype).max or offset + count > len(tokens):
                    raise ValueError("Invalid PLY list length.")
                columns[prop.name][row] = np.asarray(tokens[offset:offset + count], dtype=prop.dtype)
                offset += count
        if offset != len(tokens):
            raise ValueError("Unexpected value at the end of a PLY row.")
    return columns


def read_vertices(path):
    """Read vertex columns, retaining scalar types and variable-length lists."""
    with path.open("rb") as source:
        endian, elements = _header(source)
        end = os.fstat(source.fileno()).st_size
        for element in elements:
            keep = element.name == "vertex"
            if element.size and not element.properties:
                raise ValueError(f"PLY element {element.name!r} has no properties.")
            if not endian:
                columns = _ascii(source, element, keep)
            else:
                has_lists = any(prop.length_dtype is not None for prop in element.properties)
                record_size = sum((prop.length_dtype or prop.dtype).itemsize for prop in element.properties)
                minimum_size = element.size * record_size
                if minimum_size > end - source.tell():
                    raise ValueError("Truncated PLY element data.")
                if has_lists:
                    columns = _variable_binary(source, element, keep, end)
                elif keep:
                    dtype = np.dtype([(prop.name, prop.dtype) for prop in element.properties])
                    rows = np.fromfile(source, dtype=dtype, count=element.size) if element.properties else []
                    if len(rows) != element.size:
                        raise ValueError("Truncated PLY vertex element.")
                    columns = {prop.name: rows[prop.name] for prop in element.properties}
                else:
                    source.seek(minimum_size, os.SEEK_CUR)
                    columns = {}
            if keep:
                return columns
    raise ValueError("PLY has no vertex element.")


def write_vertices(path, columns):
    """Write supported scalar channels as a binary little-endian PLY."""
    schema = [(name, values.dtype.newbyteorder("<")) for name, values in columns.items()]
    records = np.empty(len(next(iter(columns.values()))), dtype=schema)
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(records)}"]
    for name, dtype in schema:
        header.append(f"property {NATIVE_TYPES[dtype.str[1:]]} {name}")
        records[name] = columns[name]
    header.extend(("end_header", ""))
    with path.open("wb") as target:
        target.write("\n".join(header).encode("ascii"))
        records.tofile(target)
