"""Physically-grounded synthetic scenario with ground truth.

Not a replacement for real footage: it exists so every stage (detection range,
drone/bird separation, triangulation accuracy, false alarms) can be *measured*
against known truth, and so the full system can be demoed without flying.

Objects live in a 3-D ENU world and are projected through the same CameraModel
the pipeline uses, rendered with sub-pixel supersampling, atmospheric haze,
drifting clouds, sensor noise, camera shake and JPEG compression.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geo import CameraModel, GeoOrigin

SS = 8  # supersampling factor for sub-pixel targets


def _ease(x: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, x)))


@dataclass
class SimObject:
    oid: str
    cls: str                       # "drone" | "bird"
    size_m: float
    keyframes: list | None = None  # drones: [(t, (e, n, u)), ...]
    bird: dict | None = None       # birds: path params
    shade: float = 35.0            # grey level of the silhouette

    def position(self, t: float) -> np.ndarray | None:
        if self.cls == "drone":
            kf = self.keyframes
            if t < kf[0][0] or t > kf[-1][0]:
                return None
            for (t0, p0), (t1, p1) in zip(kf, kf[1:]):
                if t0 <= t <= t1:
                    a = _ease((t - t0) / max(1e-6, t1 - t0))
                    p = np.array(p0) + a * (np.array(p1) - np.array(p0))
                    # hover wobble: real multirotors drift ~0.2-0.5 m
                    p += 0.3 * np.array([math.sin(1.3 * t + sum(map(ord, self.oid)) % 7),
                                         math.cos(1.1 * t), 0.4 * math.sin(0.9 * t)])
                    return p
            return None
        b = self.bird
        if t < b["t0"] or t > b["t1"]:
            return None
        tt = t - b["t0"]
        p = np.array(b["p0"], float) + np.array(b["v"], float) * tt
        p[0] += b["amp"] * math.sin(b["w"] * tt + b["ph"])
        p[1] += b["amp"] * 0.7 * math.cos(0.8 * b["w"] * tt)
        p[2] += b["amp_z"] * math.sin(0.5 * b["w"] * tt + 1.0)
        return p

    def flap(self, t: float) -> float:
        """Wing elevation in [-1, 1]; birds alternate flapping and gliding."""
        if self.cls != "bird":
            return 0.0
        b = self.bird
        gliding = math.sin(0.35 * t + b["ph"]) < -0.4
        if gliding:
            return 0.15
        return math.sin(2 * math.pi * b["flap_hz"] * t)


@dataclass
class SimCamera:
    cam_id: str
    model: CameraModel
    shake_px: float = 0.0
    seed: int = 0
    _sky: np.ndarray | None = field(default=None, repr=False)
    _clouds: np.ndarray | None = field(default=None, repr=False)
    _noise: list = field(default_factory=list, repr=False)
    _horizon_v: float = 0.0
    _clutter: list = field(default_factory=list, repr=False)


class Scenario:
    def __init__(self, origin: GeoOrigin, cameras: list[SimCamera], objects: list[SimObject],
                 duration: float, fps: float = 30.0, jpeg_quality: int = 85, seed: int = 7):
        self.origin = origin
        self.cameras = cameras
        self.objects = objects
        self.duration = duration
        self.fps = fps
        self.jpeg_quality = jpeg_quality
        self.rng = np.random.default_rng(seed)
        for c in cameras:
            self._prepare(c)

    # -- background ------------------------------------------------------------
    def _prepare(self, c: SimCamera) -> None:
        m = c.model
        H, W = m.height, m.width
        rng = np.random.default_rng(c.seed + 11)
        rows = np.arange(H, dtype=np.float32)
        elev = np.degrees(np.arctan((H / 2 - rows) / m.focal_px)) + m.pitch_deg
        c._horizon_v = H / 2 + m.focal_px * math.tan(math.radians(m.pitch_deg))
        # sky: brighter, paler near the horizon
        sky = 215 - 55 * np.clip(elev / 40.0, 0, 1)
        sky = np.repeat(sky[:, None], W, 1).astype(np.float32)
        # ground band with texture + tree line
        g = rows[:, None] >= c._horizon_v
        ground_tex = 70 + 18 * cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 3)
        sky = np.where(g, ground_tex, sky)
        tree_h = 6 + 10 * cv2.GaussianBlur(rng.random(W).astype(np.float32).reshape(1, -1), (0, 0), 6)[0]
        for x in range(W):
            top = int(c._horizon_v - tree_h[x] * 2)
            if 0 <= top < H:
                sky[max(0, top): int(min(H, c._horizon_v + 1)), x] = 60
        c._sky = sky
        # soft cumulus texture, wider than the frame so it can drift
        n = rng.standard_normal((H, W * 2)).astype(np.float32)
        cl = sum(cv2.GaussianBlur(n, (0, 0), s) * (s / 10) for s in (6, 18, 50))
        cl = (cl - cl.mean()) / (cl.std() + 1e-6)
        cl = np.clip((cl - 0.3) * 14, 0, 28)
        cl[rows >= c._horizon_v - 30] = 0
        c._clouds = cl
        c._noise = [rng.normal(0, 2.0, (H, W)).astype(np.float32) for _ in range(12)]
        # vegetation clutter: tiny dark blobs jittering at the tree tops
        # swaying branch tips, attached to the top of the tree line
        xs = rng.integers(40, W - 40, 8)
        c._clutter = [(int(x), int(c._horizon_v - tree_h[x] * 2 - 1)) for x in xs]

    # -- rendering -------------------------------------------------------------
    def _draw(self, frame: np.ndarray, obj: SimObject, t: float, u: float, v: float,
              size_px: float, sky_val: float, rng_m: float) -> None:
        r = size_px / 2.0
        half = int(math.ceil(r * 1.4)) + 3
        H, W = frame.shape
        x0, y0 = int(math.floor(u)) - half, int(math.floor(v)) - half
        x1, y1 = x0 + 2 * half + 1, y0 + 2 * half + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            return
        P = (2 * half + 1) * SS
        canvas = np.zeros((P, P), np.uint8)
        cx, cy = (u - x0) * SS, (v - y0) * SS
        R = r * SS
        if obj.cls == "drone":
            cv2.circle(canvas, (int(cx), int(cy)), max(1, int(R * 0.28)), 255, -1)
            arm = R * 0.75
            for ang in (45, 135, 225, 315):
                ex = cx + arm * math.cos(math.radians(ang))
                ey = cy + arm * math.sin(math.radians(ang)) * 0.55
                cv2.line(canvas, (int(cx), int(cy)), (int(ex), int(ey)), 255, max(1, int(R * 0.12)))
                cv2.circle(canvas, (int(ex), int(ey)), max(1, int(R * 0.22)), 170, -1)
        else:
            fl = obj.flap(t)
            cv2.ellipse(canvas, (int(cx), int(cy)), (max(1, int(R * 0.45)), max(1, int(R * 0.14))),
                        0, 0, 360, 255, -1)
            tip_y = cy - fl * R * 0.55
            th = max(1, int(R * 0.32))  # wing chord ~ 15% of span
            cv2.line(canvas, (int(cx), int(cy)), (int(cx - R), int(tip_y)), 255, th)
            cv2.line(canvas, (int(cx), int(cy)), (int(cx + R), int(tip_y)), 255, th)
        alpha = cv2.resize(canvas, (2 * half + 1, 2 * half + 1), interpolation=cv2.INTER_AREA)
        alpha = alpha.astype(np.float32) / 255.0
        haze = math.exp(-rng_m / 2500.0)
        target = sky_val + (obj.shade - sky_val) * haze
        roi = frame[y0:y1, x0:x1]
        roi += alpha * (target - roi)

    def render(self, ci: int, t: float) -> tuple[np.ndarray, list[dict]]:
        c = self.cameras[ci]
        m = c.model
        H, W = m.height, m.width
        shift = (t * 3.0) % W  # cloud drift, px/s
        M = np.float32([[1, 0, -shift], [0, 1, 0]])
        clouds = cv2.warpAffine(c._clouds, M, (W, H), flags=cv2.INTER_LINEAR)
        frame = c._sky + clouds

        gt = []
        for obj in self.objects:
            p = obj.position(t)
            if p is None:
                continue
            pr = m.project(p)
            if pr is None:
                continue
            u, v, depth = pr
            size = m.focal_px * obj.size_m / depth
            vis = 2 <= u < W - 2 and 2 <= v < c._horizon_v - 2
            gt.append({"id": obj.oid, "cls": obj.cls, "u": u, "v": v, "size_px": size,
                       "range_m": float(np.linalg.norm(p - m.position)), "visible": bool(vis),
                       "enu": p.tolist()})
            if vis:
                self._draw(frame, obj, t, u, v, max(size, 0.6), float(c._sky[int(v), int(u)]),
                           float(np.linalg.norm(p - m.position)))

        # vegetation clutter
        fr = int(t * self.fps)
        crng = np.random.default_rng(fr * 31 + c.seed)
        for (x, y) in c._clutter:
            dx, dy = crng.integers(-3, 4, 2)
            cv2.circle(frame, (x + int(dx), y + int(dy)), int(crng.integers(1, 3)), 75, -1)

        frame += c._noise[fr % len(c._noise)]
        img = np.clip(frame, 0, 255).astype(np.uint8)

        if c.shake_px:
            sx = c.shake_px * (math.sin(2 * math.pi * 1.7 * t) + 0.5 * math.sin(2 * math.pi * 3.1 * t + 1))
            sy = c.shake_px * 0.6 * math.sin(2 * math.pi * 2.3 * t + 2)
            img = cv2.warpAffine(img, np.float32([[1, 0, sx], [0, 1, sy]]), (W, H),
                                 borderMode=cv2.BORDER_REFLECT)
            for g in gt:
                g["u"] += sx
                g["v"] += sy
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        bgr[..., 0] = np.clip(bgr[..., 0].astype(np.int16) + 12, 0, 255)  # bluish sky tint
        if self.jpeg_quality:
            ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return bgr, gt


# -- default scenario -----------------------------------------------------------
def default_scenario(width: int = 1280, height: int = 720, duration: float = 60.0,
                     fps: float = 30.0, seed: int = 7) -> Scenario:
    origin = GeoOrigin(lat=50.8466, lon=4.3528, alt=60.0)  # placeholder site; set your own
    def cam(cid, e, n, up, heading, pitch, hfov, shake=0.0, s=0):
        return SimCamera(cid, CameraModel(np.array([e, n, up], float), heading, pitch, hfov,
                                          width, height), shake_px=shake, seed=s)
    cameras = [
        # two narrow-FOV perimeter cameras converging on the approach sector, plus a
        # wider pole-mounted phone that sways in the wind
        cam("cam-west", -150, 0, 12, 16, 5, 30, 0.0, 1),
        cam("cam-east", 150, 0, 12, -16, 5, 30, 0.0, 2),
        cam("cam-south", 0, -120, 18, 0, 5, 45, 0.8, 3),
    ]
    rng = np.random.default_rng(seed)
    D = lambda oid, kf, size=0.35: SimObject(oid, "drone", size, keyframes=kf)
    drones = [
        # direct attack run from the north, hovering over the perimeter, then pushing in
        D("D1", [(0, (60, 900, 80)), (22, (20, 420, 55)), (32, (20, 420, 55)), (50, (0, 220, 35)),
                 (60, (0, 200, 35))]),
        # recon: zig-zag across the sector
        D("D2", [(2, (-200, 650, 100)), (12, (-60, 520, 100)), (20, (-160, 420, 90)),
                 (30, (60, 380, 90)), (40, (-40, 320, 70)), (58, (150, 330, 70))]),
        # high and far: tests detection range
        D("D3", [(0, (150, 1100, 160)), (30, (-150, 1000, 150)), (60, (-250, 950, 150))], 0.5),
        # loitering hover
        D("D4", [(5, (150, 360, 40)), (15, (110, 330, 40)), (45, (110, 330, 40)),
                 (58, (80, 300, 30))]),
        # fast crosser (~30 m/s)
        D("D5", [(8, (-300, 480, 60)), (28, (300, 520, 60))]),
        # small drone, low
        D("D6", [(15, (-60, 280, 25)), (35, (-100, 320, 30)), (55, (-20, 260, 25))], 0.25),
    ]
    birds = []
    for i in range(6):
        p0 = (float(rng.uniform(-250, 250)), float(rng.uniform(250, 750)), float(rng.uniform(20, 120)))
        v = (float(rng.uniform(-9, 9)), float(rng.uniform(-6, 6)), 0.0)
        birds.append(SimObject(f"B{i + 1}", "bird", float(rng.uniform(0.35, 0.9)), shade=50, bird={
            "t0": float(rng.uniform(0, 20)), "t1": duration, "p0": p0, "v": v,
            "amp": float(rng.uniform(15, 60)), "amp_z": float(rng.uniform(3, 15)),
            "w": float(rng.uniform(0.15, 0.4)), "ph": float(rng.uniform(0, 6.28)),
            "flap_hz": float(rng.uniform(3.5, 8.0)),
        }))
    return Scenario(origin, cameras, drones + birds, duration, fps, seed=seed)
