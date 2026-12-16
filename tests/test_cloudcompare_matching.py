import numpy as np
import pytest

from scripts.validate_cloudcompare import match_points


def test_match_verifies_cloud_grid_and_reports_coincident_point_ids():
    cloud = np.array([[0., 0., 0.], [1., 0., 0.], [1., 0., 0.]])
    indices, duplicates = match_points(cloud, [[1.000049, 0., 0.], [0., 0., 0.]], [.0001] * 3)
    assert indices.tolist() == [1, 0]
    assert duplicates == {0: [1, 2]}


def test_match_rejects_ambiguous_distinct_locations():
    cloud = np.array([[0., 0., 0.], [.0001, 0., 0.]])
    with pytest.raises(ValueError, match="1 ambiguous locations"):
        match_points(cloud, [[.00005, 0., 0.]], [.0001] * 3)
