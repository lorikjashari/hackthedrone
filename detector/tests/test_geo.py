import numpy as np
from aegis.geo import CameraModel, GeoOrigin, triangulate, ray_pair, bearing_elevation


def test_project_roundtrip():
    for roll in (0.0, 7.0):
        cam = CameraModel(np.array([10.0, -5.0, 12.0]), 33.0, 8.0, 62.0, 1280, 720, roll_deg=roll)
        p = np.array([120.0, 400.0, 90.0])
        u, v, z = cam.project(p)
        d = cam.pixel_to_ray(u, v)
        want = (p - cam.position) / np.linalg.norm(p - cam.position)
        assert np.allclose(d, want, atol=1e-9)


def test_center_ray_matches_heading():
    cam = CameraModel(np.zeros(3), 90.0, 0.0, 60.0, 1000, 500)
    b, e = bearing_elevation(cam.pixel_to_ray(500, 250))
    assert abs(b - 90.0) < 1e-6 and abs(e) < 1e-6


def test_triangulation_exact():
    p = np.array([40.0, 600.0, 80.0])
    os_ = [np.array([-150.0, 0, 12]), np.array([150.0, 0, 12]), np.array([0, -120.0, 18])]
    ds = [(p - o) / np.linalg.norm(p - o) for o in os_]
    q, rms = triangulate(os_, ds)
    assert np.allclose(q, p, atol=1e-6) and rms < 1e-6
    mid, gap, t1, t2 = ray_pair(os_[0], ds[0], os_[1], ds[1])
    assert np.allclose(mid, p, atol=1e-6) and gap < 1e-6


def test_lla_roundtrip():
    o = GeoOrigin(50.0, 4.0, 60.0)
    enu = np.array([350.0, -820.0, 45.0])
    assert np.allclose(o.to_enu(*o.to_lla(enu)), enu, atol=1e-6)
