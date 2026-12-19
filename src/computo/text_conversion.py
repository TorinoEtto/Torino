"""Convert explicitly described delimited point records to PLY."""

from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import TemporaryFile

import numpy as np

from .ply_codec import NATIVE_TYPES, PLY_TYPES
from .store import atomic_output


def _scalar(token, dtype):
    if dtype.kind in "iu":
        try:
            value = int(token)
        except ValueError:
            exact = Decimal(token)
            if not exact.is_finite() or exact != exact.to_integral_value():
                raise ValueError(f"{token!r} is not an integer.")
            value = int(exact)
        bounds = np.iinfo(dtype)
        if not bounds.min <= value <= bounds.max:
            raise ValueError(f"{token!r} is outside the range of {dtype.name}.")
        return value
    value = float(token)
    if not np.isfinite(value) or abs(value) > np.finfo(dtype).max:
        raise ValueError(f"{token!r} is outside the finite range of {dtype.name}.")
    return value


def convert_text(
    source: str | Path, output: str | Path, columns: Iterable[tuple[str, str]], *,
    delimiter: str | None = None,
) -> int:
    """Convert explicitly described records to binary little-endian PLY.

    Parameters
    ----------
    source, output : str or pathlib.Path
        Headerless input and PLY destination.
    columns : iterable of (str, str)
        Ordered property names and PLY scalar types, including x, y and z.
    delimiter : str, optional
        One delimiter character. The default splits on runs of whitespace.

    Returns
    -------
    int
        Number of points written.
    """
    source, output = Path(source), Path(output)
    if output.suffix.lower() != ".ply" or source.resolve() == output.resolve():
        raise ValueError("Choose a distinct output file with the .ply extension.")
    if delimiter is not None and (len(delimiter) != 1 or delimiter in "\r\n"):
        raise ValueError("A delimiter must be one character or whitespace.")
    schema = []
    for name, kind in columns:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) or kind not in PLY_TYPES:
            raise ValueError(f"Invalid PLY column declaration {name}:{kind}.")
        schema.append((name, np.dtype("<" + PLY_TYPES[kind])))
    names = [name for name, _ in schema]
    if len(set(names)) != len(names) or not {"x", "y", "z"} <= set(names):
        raise ValueError("Declare unique columns including x, y and z.")
    dtype = np.dtype(schema)
    batch = []
    count = 0
    with TemporaryFile(dir=output.parent) as body, source.open(encoding="utf-8-sig") as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            fields = line.strip().split(delimiter)
            try:
                if len(fields) != len(schema):
                    raise ValueError(f"Expected {len(schema)} values, found {len(fields)}.")
                batch.append(tuple(_scalar(token, prop) for token, (_, prop) in zip(fields, schema)))
            except (ArithmeticError, ValueError) as error:
                raise ValueError(f"{source.name}, line {index}: {error}") from error
            count += 1
            if len(batch) == 8192:
                np.asarray(batch, dtype=dtype).tofile(body)
                batch.clear()
        if not count:
            raise ValueError("The text input contains no points.")
        np.asarray(batch, dtype=dtype).tofile(body)
        body.seek(0)
        header = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
        header.extend(f"property {NATIVE_TYPES[prop.str[1:]]} {name}" for name, prop in schema)
        header.extend(("end_header", ""))
        with atomic_output(output) as temporary, temporary.open("wb") as target:
            target.write("\n".join(header).encode("ascii"))
            copyfileobj(body, target)
    return count
