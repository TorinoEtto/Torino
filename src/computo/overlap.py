"""Portable coordinate match evidence for applied datasets."""

from hashlib import blake2b

import numpy as np

from .store import (
    COORDINATE_FINGERPRINT_KEY, LEGACY_FINGERPRINT_KEY, LEGACY_POINT_ORDER_KEY, POINT_ORDER_KEY, read_metadata,
)

STEP_M = .0001
HASH_BYTES = 16
UNITS_TO_METRES = {
    "m": 1., "metre": 1., "meter": 1., "metres": 1., "meters": 1.,
    "mm": .001, "cm": .01, "km": 1000., "ft": .3048, "foot": .3048,
    "us survey foot": 1200 / 3937,
}


def _point_order(table):
    ids = table["point_id"].to_numpy().astype("<i8", copy=False)
    return blake2b(ids.tobytes(), digest_size=HASH_BYTES).digest()


def fingerprint(xyz, unit):
    """Fingerprint rounded XYZ on a common metre grid; unknown units are treated as metres."""
    factor = UNITS_TO_METRES.get((unit or "").casefold(), 1.)
    scaled = np.rint(xyz * factor / STEP_M)
    if not np.isfinite(scaled).all() or np.any(np.abs(scaled) >= 2.**63):
        raise ValueError("Coordinates cannot be represented on the 0.1 mm overlap grid.")
    rows = scaled.astype("<i8").view("V24").ravel()
    return b"".join(blake2b(row.tobytes(), digest_size=HASH_BYTES).digest() for row in rows)


def attach_fingerprint(table, xyz, unit):
    fields = dict(table.schema.metadata or {})
    fields[COORDINATE_FINGERPRINT_KEY] = fingerprint(xyz, unit)
    fields[POINT_ORDER_KEY] = _point_order(table)
    return table.replace_schema_metadata(fields)


def read_fingerprint(table, xyz=None):
    fields = table.schema.metadata or {}
    stored = fields.get(COORDINATE_FINGERPRINT_KEY, fields.get(LEGACY_FINGERPRINT_KEY))
    if stored is not None and len(stored) == table.num_rows * HASH_BYTES and (
        fields.get(POINT_ORDER_KEY, fields.get(LEGACY_POINT_ORDER_KEY)) == _point_order(table)
    ):
        return np.frombuffer(stored, dtype="V16")
    if xyz is not None:
        return np.frombuffer(fingerprint(xyz, read_metadata(table).get("coordinate_unit")), dtype="V16")
    return None


def matching_rows(left, right):
    """Return left row indices with a match and the first matching right row."""
    keys, first = np.unique(right, return_index=True)
    offsets = np.searchsorted(keys, left)
    rows = np.flatnonzero(offsets < len(keys))
    rows = rows[keys[offsets[rows]] == left[rows]]
    return rows, first[offsets[rows]]
