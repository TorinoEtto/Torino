import struct

import pytest

from torino_features import import_cloud


@pytest.mark.parametrize("encoding", ["ascii", "binary_little_endian", "binary_big_endian"])
def test_ply_preserves_scalar_types_and_variable_length_vertex_properties(tmp_path, encoding):
    path = tmp_path / "vertex-lists.ply"
    header = (
        f"ply\r\nformat {encoding} 1.0\r\ncomment list property test\r\n"
        "element face 1\r\nproperty list uchar int vertex_indices\r\n"
        "element vertex 2\r\nproperty double X\r\nproperty double Y\r\n"
        "property double Z\r\nproperty list uchar short readings\r\nproperty uint class\r\n"
        "end_header\r\n"
    )
    if encoding == "ascii":
        data = b"2 0 1\r\n1.25 2.5 0 2 -1 6 4000000000\r\n2.25 3.5 4 0 2\r\n"
    else:
        endian = "<" if encoding.endswith("little_endian") else ">"
        data = (
            struct.pack(endian + "Bii", 2, 0, 1)
            + struct.pack(endian + "dddBhhI", 1.25, 2.5, 0, 2, -1, 6, 4_000_000_000)
            + struct.pack(endian + "dddBI", 2.25, 3.5, 4, 0, 2)
        )
    path.write_bytes(header.encode() + data)
    scene = import_cloud(path)
    assert scene["x"].to_pylist() == [1.25, 2.25]
    assert scene["attr__class"].to_pylist() == [4_000_000_000, 2]
    assert str(scene["attr__class"].type) == "uint32"
    assert scene["attr__readings"].to_pylist() == [[-1, 6], []]
    assert str(scene["attr__readings"].type) == "list<item: int16>"


def test_ply_rejects_truncated_binary_payload(tmp_path):
    path = tmp_path / "truncated.ply"
    path.write_bytes(
        b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\n"
        b"property float y\nproperty float z\nend_header\n" + struct.pack("<ff", 1, 2)
    )
    with pytest.raises(ValueError, match="Truncated PLY"):
        import_cloud(path)
