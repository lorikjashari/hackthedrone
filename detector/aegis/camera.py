"""Per-camera pipeline: frames in -> classified image tracks + world rays out."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .classify import TrackClassifier, Verdict
from .geo import CameraModel, bearing_elevation, range_from_size
from .motion import Detection, MotionDetector
from .skymask import sky_mask
from .tracker import Measurement, MultiTracker, Track

LABEL_COLORS = {  # BGR
    "drone": (40, 40, 255),
    "bird": (60, 200, 60),
    "clutter": (130, 130, 130),
    "unknown": (0, 200, 255),
}


@dataclass
class Observation:
    cam_id: str
    local_id: int
    t: float
    u: float
    v: float
    size_px: float
    origin: np.ndarray
    ray: np.ndarray
    bearing: float
    elevation: float
    mono_range: float
    label: str
    p_drone: float
    p_clutter: float
    reasons: list
    coasting: bool


class CameraPipeline:
    def __init__(self, cam_id: str, model: CameraModel, cfg: dict | None = None,
                 appearance=None, mask: np.ndarray | None = None):
        cfg = cfg or {}
        self.cam_id = cam_id
        self.model = model
        self.detector = MotionDetector(
            min_area=cfg.get("min_area", 2),
            k_mad=cfg.get("k_mad", 6.0),
            min_thresh=cfg.get("min_thresh", 10.0),
            compensate=cfg.get("compensate", True),
            mask=mask,
        )
        self.tracker = MultiTracker(
            dim=2, pos_var=4.0, vel_var=150.0 ** 2, accel_std=cfg.get("accel_px", 400.0),
            confirm_hits=cfg.get("confirm_hits", 6), max_coast_s=cfg.get("max_coast_s", 1.5),
            tentative_coast_s=0.2,
        )
        self.classifier = TrackClassifier()
        self.appearance = appearance
        self.drone_size_m = cfg.get("drone_size_m", 0.35)
        self.bird_size_m = cfg.get("bird_size_m", 0.45)
        self.redetect_thresh = cfg.get("redetect_thresh", 0.72)
        self.max_redetects = cfg.get("max_redetects", 30)  # ~1 s at 30 fps
        self.auto_sky = mask is None and cfg.get("sky_mask", "auto") == "auto"
        self.sky_every = cfg.get("sky_every", 15)
        self.frame_idx = 0
        self.fps = 0.0
        self._last_t: float | None = None
        self._prev_t: float | None = None

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _meas(d: Detection) -> Measurement:
        s = max(0.7, 0.25 * d.size)
        return Measurement(z=np.array([d.u, d.v]), R=np.eye(2) * s * s, data=d)

    def _grab_template(self, gray: np.ndarray, d: Detection) -> np.ndarray | None:
        r = int(max(3, d.size * 0.9 + 2))
        x0, y0 = int(round(d.u)) - r, int(round(d.v)) - r
        x1, y1 = x0 + 2 * r + 1, y0 + 2 * r + 1
        H, W = gray.shape
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            return None
        t = gray[y0:y1, x0:x1].copy()
        return t if float(t.std()) > 3.0 else None

    def _redetect(self, gray: np.ndarray):
        def fn(tr: Track) -> Measurement | None:
            tmpl = tr.meta.get("tmpl")
            if tmpl is None:
                return None
            pu, pv = tr.kf.pos
            th, tw = tmpl.shape
            speed = float(np.linalg.norm(tr.kf.vel))
            rad = int(max(6, tw, min(60, speed * 0.15)))
            H, W = gray.shape
            x0, y0 = int(pu) - tw // 2 - rad, int(pv) - th // 2 - rad
            x1, y1 = x0 + tw + 2 * rad, y0 + th + 2 * rad
            if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                return None
            win = gray[y0:y1, x0:x1]
            res = cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx < self.redetect_thresh:
                return None
            # a coasting track may live on re-detections only briefly; a hovering drone is
            # re-confirmed by the spot channel, a lost one must die rather than drift
            if tr.meta.get("redetects", 0) >= self.max_redetects:
                return None
            u = x0 + loc[0] + tw / 2.0 - 0.5
            v = y0 + loc[1] + th / 2.0 - 0.5
            mask = self.detector.mask
            if mask is not None and mask[int(v), int(u)] == 0:
                return None
            last: Detection = tr.meta["last_det"]
            # the object must really be there: centre clearly off everything in a ring around it
            cx0, cy0 = x0 + loc[0], y0 + loc[1]
            core = gray[cy0:cy0 + th, cx0:cx0 + tw].astype(np.int16)
            ring = np.concatenate([gray[max(0, cy0 - 3):cy0, cx0 - 3:cx0 + tw + 3].ravel(),
                                   gray[cy0 + th:cy0 + th + 3, cx0 - 3:cx0 + tw + 3].ravel(),
                                   gray[cy0:cy0 + th, max(0, cx0 - 3):cx0].ravel(),
                                   gray[cy0:cy0 + th, cx0 + tw:cx0 + tw + 3].ravel()]).astype(np.int16)
            if ring.size == 0:
                return None
            if last.polarity <= 0:
                contrast = int(ring.min()) - int(core.min())
            else:
                contrast = int(core.max()) - int(ring.max())
            if contrast < 0.6 * self.detector.spot_thresh:
                return None
            tr.meta["redetects"] = tr.meta.get("redetects", 0) + 1
            d = Detection(u=u, v=v, w=last.w, h=last.h, area=last.area, contrast=last.contrast,
                          polarity=last.polarity, source="redetect", score=float(mx))
            m = self._meas(d)
            m.R = m.R * 2.0
            return m
        return fn

    # -- main ----------------------------------------------------------------
    def process(self, frame: np.ndarray, t: float) -> list[Observation]:
        if self._last_t is not None and t > self._last_t:
            inst = 1.0 / (t - self._last_t)
            self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
        self._last_t = t
        self.frame_idx += 1

        if self.auto_sky and (self.frame_idx - 1) % self.sky_every == 0:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            self.detector.mask = sky_mask(g)
        protect = []
        for tr in self.tracker.tracks.values():
            if tr.confirmed:
                dt = 0.0 if self._prev_t is None else t - self._prev_t
                pu, pv = tr.kf.pos + tr.kf.vel * dt
                protect.append((float(pu), float(pv)))
        self._prev_t = t
        dets = self.detector.detect(frame, protect)
        gray = self.detector.last_gray
        meas = [self._meas(d) for d in dets]
        tracks, _ = self.tracker.step(t, meas, redetect=self._redetect(gray))

        if self.appearance is not None:
            self.appearance.update(self, frame, tracks)

        obs: list[Observation] = []
        for tr in tracks:
            if tr.last_update != t:
                continue  # coasting this frame: don't report a stale position
            d: Detection = tr.history[-1][2]
            if d.source != "redetect":
                tr.meta["redetects"] = 0
            if d.source == "motion":
                tr.meta["last_det"] = d
                tmpl = self._grab_template(gray, d)
                if tmpl is not None:
                    tr.meta["tmpl"] = tmpl
            elif "last_det" not in tr.meta:
                tr.meta["last_det"] = d
            if not tr.confirmed:
                continue
            verdict = self._classify(tr)
            if verdict.label == "clutter":
                continue
            u, v = tr.kf.pos
            ray = self.model.pixel_to_ray(u, v)
            brg, elev = bearing_elevation(ray)
            size = float(np.median([h[2].size for h in tr.history[-15:]]))
            true_size = self.bird_size_m if verdict.label == "bird" else self.drone_size_m
            rng = range_from_size(size, self.model.focal_px, true_size)
            obs.append(Observation(
                cam_id=self.cam_id, local_id=tr.id, t=t, u=float(u), v=float(v), size_px=size,
                origin=self.model.position.copy(), ray=ray, bearing=brg, elevation=elev,
                mono_range=rng, label=verdict.label, p_drone=verdict.p_drone,
                p_clutter=verdict.p_clutter, reasons=verdict.reasons,
                coasting=d.source != "motion",
            ))
        return obs

    def _classify(self, tr: Track) -> Verdict:
        # re-evaluate ~5x per second; evidence windows close every 2 s
        prev: Verdict | None = tr.meta.get("verdict")
        if prev is not None and self.frame_idx - tr.meta.get("verdict_frame", 0) < 6:
            return prev
        v = self.classifier(tr.meta, tr.history, tr.meta.get("appearance"))
        tr.meta["verdict"] = v
        tr.meta["verdict_frame"] = self.frame_idx
        return v

    def annotate(self, frame: np.ndarray, obs: list[Observation]) -> np.ndarray:
        out = frame.copy()
        for o in obs:
            c = LABEL_COLORS.get(o.label, (255, 255, 255))
            r = int(max(8, o.size_px * 1.5))
            x, y = int(o.u), int(o.v)
            cv2.rectangle(out, (x - r, y - r), (x + r, y + r), c, 1 if o.coasting else 2)
            txt = f"#{o.local_id} {o.label} {o.p_drone:.2f}"
            cv2.putText(out, txt, (x - r, y - r - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1,
                        cv2.LINE_AA)
            tr = self.tracker.tracks.get(o.local_id)
            if tr is not None and len(tr.history) > 2:
                pts = np.array([h[1] for h in tr.history[-60:]], np.int32)
                cv2.polylines(out, [pts], False, c, 1, cv2.LINE_AA)
        hud = (f"{self.cam_id}  {self.fps:4.1f} fps  thr {self.detector.stats['thresh']:.0f}  "
               f"cand {self.detector.stats['candidates']}  tracks {len(obs)}")
        cv2.putText(out, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
        return out
