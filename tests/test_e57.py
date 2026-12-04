import pathlib

import numpy as np
import pytest

import e57


def test_raw_xml():
    raw_xml = e57.raw_xml(r"testdata/bunnyFloat.e57")
    assert "<?xml version" in raw_xml


def test_read_points():
    pointcloud = e57.read_points(r"testdata/bunnyFloat.e57")
    points = pointcloud.points
    assert isinstance(points, np.ndarray)
    assert len(points) == 30_571


def test_read_spherical():
    pointcloud = e57.read_points(r"testdata/pipeSpherical.e57")
    points = pointcloud.points
    assert isinstance(points, np.ndarray)
    assert len(points) == 1_220


def test_read_color():
    pointcloud = e57.read_points(r"testdata/pipeSpherical.e57")
    color = pointcloud.color
    assert isinstance(color, np.ndarray)
    assert len(color) == 1_220


def test_read_intensity():
    pointcloud = e57.read_points(r"testdata/pipeSpherical.e57")
    intensity = pointcloud.intensity
    assert isinstance(intensity, np.ndarray)
    assert len(intensity) == 1_220
    assert np.all(intensity >= 0.3935)
    assert np.all(intensity <= 0.5555)


@pytest.mark.parametrize(
    "path", ["testdata/bunnyFloat.e57", "testdata/pipeSpherical.e57"]
)
def test_dtypes_and_shapes_match_stub(path):
    pointcloud = e57.read_points(path)
    assert pointcloud.points.dtype == np.float64
    assert pointcloud.color.dtype == np.float32
    assert pointcloud.intensity.dtype == np.float32
    assert pointcloud.points.shape[1] == 3
    assert pointcloud.color.shape[1] == 3
    assert pointcloud.intensity.shape[1] == 1


def test_e57_not_constructible():
    with pytest.raises(TypeError):
        e57.E57()


def test_no_rgb_intensity():
    pointcloud = e57.read_points(r"testdata/bunnyFloat.e57")
    intensity = pointcloud.intensity
    assert isinstance(intensity, np.ndarray)
    assert len(intensity) == 0


def test_read_color_values():
    pointcloud = e57.read_points(r"testdata/pipeSpherical.e57")
    color = pointcloud.color

    first_point_color = color[0]
    assert first_point_color[0] == pytest.approx(0.27450982)
    assert first_point_color[1] == pytest.approx(0.30980393)
    assert first_point_color[2] == pytest.approx(0.19607843)

    mid_point_color = color[len(color) // 2]
    assert mid_point_color[0] == pytest.approx(0.18823529)
    assert mid_point_color[1] == pytest.approx(0.21568628)
    assert mid_point_color[2] == pytest.approx(0.15294118)

    last_point_color = color[-1]
    assert last_point_color[0] == pytest.approx(0.11764706)
    assert last_point_color[1] == pytest.approx(0.14117658)
    assert last_point_color[2] == pytest.approx(0.08627451)


def test_box_dimensions():
    pointcloud: np.ndarray = e57.read_points(r"testdata/bunnyFloat.e57")
    points = pointcloud.points
    max_coords = points.max(0, None, False, -np.inf)
    min_coords = points.min(0, None, False, np.inf)
    X, Y, Z = max_coords - min_coords
    assert X == pytest.approx(0.155698)
    assert Y == pytest.approx(0.14731)
    assert Z == pytest.approx(0.120672)


def test_global_box_center():
    pointcloud: np.ndarray = e57.read_points(r"testdata/bunnyFloat.e57")
    max_coords = pointcloud.points.max(0, None, False, -np.inf)
    min_coords = pointcloud.points.min(0, None, False, np.inf)
    X, Y, Z = (max_coords + min_coords) / 2
    assert X == pytest.approx(-0.016840)
    assert Y == pytest.approx(0.113666)
    assert Z == pytest.approx(-0.001537)


def test_file_not_found():
    raised = False
    try:
        e57.read_points(r"testdata/filenotfound.e57")
    except RuntimeError as e:
        raised = True
        assert "Failed to read E57" in str(e)
        assert "Unable to open file" in str(e)
    assert raised


def test_empty_file():
    raised = False
    try:
        e57.read_points(r"testdata/empty.e57")
    except RuntimeError as e:
        raised = True
        assert "Failed to read E57" in str(e)
        assert "Failed to read E57 file header" in str(e)
    assert raised


def test_invalid_file():
    raised = False
    try:
        e57.read_points(r"testdata/invalid.e57")
    except RuntimeError as e:
        raised = True
        assert "Failed to read E57" in str(e)
        assert "Failed to read E57 file header" in str(e)
    assert raised


def test_just_xml():
    raised = False
    try:
        e57.read_points(r"testdata/justxml.e57")
    except RuntimeError as e:
        raised = True
        assert "Invalid E57 content" in str(e)
        assert "Found unsupported signature in header" in str(e)
    assert raised


def test_raw_xml_file_not_found():
    raised = False
    try:
        e57.raw_xml(r"testdata/filenotfound.e57")
    except FileNotFoundError:
        raised = True
    assert raised


def test_raw_xml_empty():
    raised = False
    try:
        e57.raw_xml(r"testdata/empty.e57")
    except RuntimeError as e:
        raised = True
        assert "Failed to read E57" in str(e)
        assert "Cannot read page size bytes" in str(e)
    assert raised


def test_raw_xml_invalid():
    raised = False
    try:
        e57.raw_xml(r"testdata/invalid.e57")
    except RuntimeError as e:
        raised = True
        assert "Failed to read E57" in str(e)
        assert "Cannot read page size bytes" in str(e)
    assert raised


def test_raw_xml_just_xml():
    raised = False
    try:
        e57.raw_xml(r"testdata/justxml.e57")
    except RuntimeError as e:
        raised = True
        assert "Failed to read E57" in str(e)
        assert "Failed creating paged CRC reader" in str(e)
    assert raised


def _expected_invalid_points():
    """Valid rows of testdata/invalidPoints.e57 (see testdata/generate_invalid_points.py)."""
    rows = []
    for n, offset, posed in ((30, 0.0, False), (60, 100.0, True)):
        for i in range(n):
            if i % 3 == 0:  # marked invalid
                continue
            x, y, z = i + offset, 2.0 * i, -float(i)
            if posed:  # 90 degrees about z, then translate by (10, 0, 0)
                x, y = -y + 10.0, x
            rows.append(((x, y, z), (i % 256, (3 * i) % 256, 200), i / n))
    return rows


def test_invalid_points_keep_color_and_intensity():
    pointcloud = e57.read_points(r"testdata/invalidPoints.e57")
    expected = _expected_invalid_points()
    assert pointcloud.points.shape == (len(expected), 3)
    assert pointcloud.color.shape == (len(expected), 3)
    assert pointcloud.intensity.shape == (len(expected), 1)


def test_invalid_points_rows_aligned():
    pointcloud = e57.read_points(r"testdata/invalidPoints.e57")
    expected = _expected_invalid_points()
    xyz = np.array([e[0] for e in expected])
    rgb = np.array([e[1] for e in expected]) / 255.0
    intensity = np.array([e[2] for e in expected])
    np.testing.assert_allclose(pointcloud.points, xyz, atol=1e-9)
    np.testing.assert_allclose(pointcloud.color, rgb, atol=1e-6)
    np.testing.assert_allclose(pointcloud.intensity[:, 0], intensity, atol=1e-6)


def test_corrupt_point_data(tmp_path):
    """Valid header and XML but garbage point data raises RuntimeError, not a panic."""
    good = pathlib.Path("testdata/bunnyFloat.e57").read_bytes()
    xml_offset = int.from_bytes(good[24:32], "little")  # header: XML physical offset
    bad = bytearray(good)
    bad[2000 : xml_offset - 2000] = b"\xff" * (xml_offset - 4000)
    path = tmp_path / "corrupt.e57"
    path.write_bytes(bad)
    with pytest.raises(RuntimeError, match="Failed to read data packet"):
        e57.read_points(str(path))
