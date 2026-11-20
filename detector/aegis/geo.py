"""Geometry: camera pixels <-> world rays, range estimation, triangulation.

World frame is a local ENU (east, north, up) tangent plane in metres, centred on
the facility. This is accurate to well under a metre over the few-km radius a
camera-based perimeter system can see.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EARTH_M_PER_DEG_LAT = 111_320.0


@dataclass
class GeoOrigin:
    lat: float
    lon: float
    alt: float = 0.0

    def to_enu(self, lat: float, lon: float, alt: float) -> np.ndarray:
        e = (lon - self.lon) * EARTH_M_PER_DEG_LAT * math.cos(math.radians(self.lat))
        n = (lat - self.lat) * EARTH_M_PER_DEG_LAT
        return np.array([e, n, alt - self.alt], dtype=float)

    def to_lla(self, enu: np.ndarray) -> tuple[float, float, float]:
        lat = self.lat + enu[1] / EARTH_M_PER_DEG_LAT
        lon = self.lon + enu[0] / (EARTH_M_PER_DEG_LAT * math.cos(math.radians(self.lat)))
        return lat, lon, self.alt + enu[2]


@dataclass
class CameraModel:
    """Pinhole camera with a known pose.

    heading_deg: azimuth of the optical axis, clockwise from true north.
    pitch_deg:   elevation of the optical axis above the horizon.
    roll_deg:    rotation about the optical axis (positive = clockwise as seen by camera).
    hfov_deg:    horizontal field of view.
    """
    position: np.ndarray  # ENU metres
    heading_deg: float
    pitch_deg: float
    hfov_deg: float
    width: int
    height: int
    roll_deg: float = 0.0

    @property
    def focal_px(self) -> float:
        return (self.width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (forward, right, up) unit vectors in ENU."""
        h = math.radians(self.heading_deg)
        p = math.radians(self.pitch_deg)
        fwd = np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)])
        right = np.array([math.cos(h), -math.sin(h), 0.0])
        up = np.cross(right, fwd)
        if self.roll_deg:
            r = math.radians(self.roll_deg)
            right, up = (math.cos(r) * right - math.sin(r) * up,
                         math.sin(r) * right + math.cos(r) * up)
        return fwd, right, up

    def pixel_to_ray(self, u: float, v: float) -> np.ndarray:
        f = self.focal_px
        x = (u - self.width / 2.0) / f
        y = -(v - self.height / 2.0) / f
        fwd, right, up = self.basis()
        d = fwd + x * right + y * up
        return d / np.linalg.norm(d)

    def project(self, point_enu: np.ndarray) -> tuple[float, float, float] | None:
        """Project a world point to (u, v, depth). None if behind the camera."""
        fwd, right, up = self.basis()
        rel = np.asarray(point_enu, dtype=float) - self.position
        z = float(rel @ fwd)
        if z <= 0.1:
            return None
        f = self.focal_px
        u = self.width / 2.0 + f * float(rel @ right) / z
        v = self.height / 2.0 - f * float(rel @ up) / z
        return u, v, z


def bearing_elevation(d: np.ndarray) -> tuple[float, float]:
    """Compass bearing (deg, 0=N, clockwise) and elevation (deg) of a direction."""
    bearing = (math.degrees(math.atan2(d[0], d[1])) + 360.0) % 360.0
    elev = math.degrees(math.asin(max(-1.0, min(1.0, d[2]))))
    return bearing, elev


def range_from_size(size_px: float, focal_px: float, true_size_m: float) -> float:
    """Pinhole range estimate from apparent size. Very uncertain: drones vary 0.2-1.5 m."""
    return focal_px * true_size_m / max(size_px, 0.5)


def triangulate(origins: list[np.ndarray], dirs: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Least-squares point closest to N rays. Returns (point, rms distance from rays)."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d in zip(origins, dirs):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    p = np.linalg.solve(A, b)
    res = [np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (p - o)) for o, d in zip(origins, dirs)]
    return p, float(np.sqrt(np.mean(np.square(res))))


def ray_pair(o1, d1, o2, d2) -> tuple[np.ndarray, float, float, float] | None:
    """Closest approach of two rays: (midpoint, gap_m, t1, t2). None if near-parallel."""
    w0 = o1 - o2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    d, e = d1 @ w0, d2 @ w0
    denom = a * c - b * b
    if denom < 1e-6:  # rays within ~0.06 deg of parallel: no usable baseline
        return None
    t1 = (b * e - c * d) / denom
    t2 = (a * e - b * d) / denom
    p1, p2 = o1 + t1 * d1, o2 + t2 * d2
    return (p1 + p2) / 2.0, float(np.linalg.norm(p1 - p2)), float(t1), float(t2)
