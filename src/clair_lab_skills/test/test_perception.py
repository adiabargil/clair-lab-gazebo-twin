"""Unit tests of the Helper perception (no ROS, no simulator): stored chain = D . true chain, cube top-face centre,
tag centre. Known answers from synthetic frames."""

import math

import numpy as np
import pytest

from clair_lab_skills import perception as pc


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[1:3, 1:3] = [[c, -s], [s, c]]
    return m


def _camera_looking_down(x, y, z):
    """Optical frame at (x, y, z) looking straight down (optical z = -world z)."""
    m = _rot_x(math.pi)
    m[:3, 3] = (x, y, z)
    return m


@pytest.mark.parametrize("dev", [(0.0, 0.0, 0.0), (0.03, -0.02, 0.05), (-0.05, 0.04, -0.1)])
def test_stored_chain_is_d_times_true_point(dev):
    rng = np.random.default_rng(0)
    t_hb_c = _camera_looking_down(-0.6, -0.7, 0.6) @ _rot_x(0.2)
    t_w_hb = np.eye(4)                      # world = helper_base in the twin
    d = pc.planar_matrix(*dev)
    for _ in range(20):
        p_cam = np.append(rng.uniform(-0.3, 0.3, 3) + [0, 0, 0.6], 1.0)
        true = t_w_hb @ t_hb_c @ p_cam
        stored = d @ t_hb_c @ p_cam
        expected = d @ np.linalg.inv(t_w_hb) @ true
        assert np.max(np.abs(stored - expected)) < 1e-9
        # planar D leaves z unchanged
        assert abs(stored[2] - true[2]) < 1e-12


def _synthetic_frame(cubes, dev=(0.0, 0.0, 0.0), edge=0.04, cam_xyz=(-0.7, -0.8, 0.6)):
    """Render a top-down orthographic-depth frame of axis-aligned cubes on a table at z = 0 (pinhole camera)."""
    w, h = 640, 480
    k = pc.Intrinsics(500.0, 500.0, (w - 1) / 2, (h - 1) / 2)
    t_hb_c = _camera_looking_down(*cam_xyz)
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    cz = cam_xyz[2]
    # ray through each pixel: optical (u - cx)/fx, (v - cy)/fy, 1 -> world: x' = x, y' = -y, z' = -z
    dx = (us - k.cx) / k.fx
    dy = -(vs - k.cy) / k.fy
    depth = np.full((h, w), cz, dtype=np.float32)        # table at z = 0: depth = camera height
    rgb = np.full((h, w, 3), (187, 165, 142), dtype=np.uint8)
    for (x, y) in cubes:
        zt = cz - edge                                   # depth of the top face
        wx, wy = cam_xyz[0] + dx * zt, cam_xyz[1] + dy * zt
        top = (np.abs(wx - x) <= edge / 2) & (np.abs(wy - y) <= edge / 2)
        depth[top] = zt
        rgb[top] = (227, 187, 118)
    return pc.Frame(rgb, depth, k, t_hb_c, np.eye(4), pc.planar_matrix(*dev))


def test_detect_cubes_true_and_stored_centres():
    cubes = [(-0.75, -0.85), (-0.62, -0.72)]
    dev = (0.03, -0.01, 0.04)
    f = _synthetic_frame(cubes, dev)
    meas = pc.detect_cubes(f, 0.0, 0.04, min_top_px=10, top_band=0.002)
    assert len(meas) == 2
    d = pc.planar_matrix(*dev)
    for m, (x, y) in zip(meas, sorted(cubes)):
        assert math.hypot(m.true_xy[0] - x, m.true_xy[1] - y) < 1.5e-3      # pixel quantisation
        exp = d @ np.array([m.true_xy[0], m.true_xy[1], 0.04, 1.0])
        assert math.hypot(m.stored_xy[0] - exp[0], m.stored_xy[1] - exp[1]) < 1e-9
    # ordered by x then y (stored chain)
    assert [m.stored_xy[0] for m in meas] == sorted(m.stored_xy[0] for m in meas)


def test_diag_intersection_of_a_square():
    # rotated square: the diagonals meet at the mean of the corners
    cs = np.array([[10.0, 10.0], [30.0, 12.0], [28.0, 32.0], [8.0, 30.0]])
    u, v = pc.diag_intersection(cs)
    assert abs(u - 19.0) < 1e-9 and abs(v - 21.0) < 1e-9
    # perspective-distorted quadrilateral: diagonals (0,0)-(4,4) and (6,0)-(0,3) meet at (2, 2)
    u, v = pc.diag_intersection(np.array([[0.0, 0.0], [6.0, 0.0], [4.0, 4.0], [0.0, 3.0]]))
    assert abs(u - 2.0) < 1e-9 and abs(v - 2.0) < 1e-9


def test_detect_tags_missing_tag_is_not_found():
    f = _synthetic_frame([])
    out = pc.detect_tags(f, [0, 1], "DICT_APRILTAG_36h11")
    assert [t.found for t in out] == [False, False]
    assert all(math.isnan(t.stored_xy[0]) for t in out)


def test_detect_cubes_keeps_cubes_apart_when_their_blobs_touch():
    """Two cubes whose colour blobs touch in the image (a strip of side-face colour between them) are two cubes."""
    cubes = [(-0.75, -0.80), (-0.68, -0.80)]
    f = _synthetic_frame(cubes)
    # side-face colour joining the two blobs, at table depth (z = 0 after back-projection: not a top face)
    v = int(round(f.k.cy))
    f.rgb[v - 2:v + 3, :] = np.where(pc.cube_mask(f.rgb)[v - 2:v + 3, :, None], f.rgb[v - 2:v + 3, :], (227, 187, 118))
    assert pc.detect_cubes(f, 0.0, 0.04, min_top_px=10, top_band=0.002).__len__() == 2
    for m, (x, y) in zip(pc.detect_cubes(f, 0.0, 0.04, min_top_px=10, top_band=0.002), sorted(cubes)):
        assert math.hypot(m.true_xy[0] - x, m.true_xy[1] - y) < 1.5e-3


def test_depth_noise_follows_the_d400_model():
    """sd of the added depth noise = subpixel / (f * baseline) * z^2 (known answer: 0.08 / (1000 * 0.05) * 0.5^2)."""
    f = _synthetic_frame([])
    f.depth[:] = 0.5
    noise = pc.SensorNoise.d400(0.08, 1000.0, 0.05, 0.0)
    g = pc.add_sensor_noise(f, noise, np.random.default_rng(1))
    sd = float(np.std(g.depth.astype(float) - 0.5))
    assert abs(sd - 0.08 / 50.0 * 0.25) / (0.08 / 50.0 * 0.25) < 0.02
    assert np.array_equal(g.rgb, f.rgb)                  # rgb_std 0: colour untouched
    h = pc.add_sensor_noise(f, noise, np.random.default_rng(1))
    assert np.array_equal(g.depth, h.depth)              # same seed, same noise


def test_depth_offset_lab_limits():
    """Straight down or level: half the edge; horizontal and vertical angles of 45 deg: max_factor x half."""
    assert pc.depth_offset_lab(np.array([0, 0, 1.0]), np.zeros(3), 0.02, 1.1) == pytest.approx(0.02)
    cam = np.array([-1.0, -1.0, math.sqrt(2)])
    assert pc.depth_offset_lab(cam, np.zeros(3), 0.02, 1.1) == pytest.approx(0.022)


def test_detect_cubes_bbox_noise_free_straight_down():
    """Camera straight down over the workspace centre (offset = half edge): the box centre is the image of the top-face
    centre, its depth is raised to the cube centre's, so the estimate lies on that ray at the centre depth:
    cam + (p - cam) * (h - edge / 2) / (h - edge), the lab method's off-axis bias; two cubes, no jitter."""
    cubes = [(-0.72, -0.82), (-0.62, -0.76)]
    f = _synthetic_frame(cubes, dev=(0.02, -0.01, 0.03))
    ms = pc.detect_cubes_bbox(f, 0.0, 0.04, 10, 0.002, 30, (-0.7, -0.8), 0.0, 3, 3, 6, 1.1, None)
    assert len(ms) == 2
    for m, (x, y) in zip(ms, sorted(cubes)):
        r = (0.6 - 0.02) / (0.6 - 0.04)
        ex, ey = -0.7 + (x + 0.7) * r, -0.8 + (y + 0.8) * r
        assert m.true_xy[0] == pytest.approx(ex, abs=6e-4) and m.true_xy[1] == pytest.approx(ey, abs=6e-4)   # half a pixel
        st = pc.planar_matrix(0.02, -0.01, 0.03) @ np.array([m.true_xy[0], m.true_xy[1], 0.02, 1.0])
        assert m.stored_xy[0] == pytest.approx(st[0], abs=1e-6) and m.stored_xy[1] == pytest.approx(st[1], abs=1e-6)
