"""Motion-first small-target detection.

Why motion first: at 200-500 m a drone is 3-15 px wide. A standard CNN detector
resizes the frame to 640 px and the target disappears. Moving targets against
the sky, however, light up clearly in a frame difference, at any size.

Pipeline per frame:
  1. Estimate global camera motion (LK optical flow + RANSAC affine) so handheld
     phones or pole sway don't make the whole scene "move".
  2. Three-frame difference on the aligned frames: min(|I_t - I_t-1|, |I_t - I_t-2|),
     which removes the trailing "ghost" a two-frame diff leaves behind.
  3. Robust adaptive threshold (median + k*MAD) so it self-tunes to sensor noise
     and sky brightness.
  4. Connected components -> candidate blobs; size refined on the current frame
     against the local sky so range-from-size estimates are meaningful.
  5. A slowly learned clutter map suppresses spots that fire constantly
     (leaves, flags, water glint) while letting real transits through.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Detection:
    u: float              # centre x, px
    v: float              # centre y, px
    w: float              # width, px
    h: float              # height, px
    area: float           # object pixels
    contrast: float       # mean |object - sky|, grey levels
    polarity: int         # -1 darker than background, +1 brighter
    source: str = "motion"
    score: float = 1.0
    # sub-pixel photometry: integrated contrast and intensity-weighted second moments.
    # On a 3 px target, pixel counts barely change when a bird flaps; these do.
    flux: float = 0.0
    sxx: float = 0.0
    syy: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def size(self) -> float:
        return max(self.w, self.h)


class MotionDetector:
    def __init__(
        self,
        min_area: int = 2,
        max_area_frac: float = 0.01,
        k_mad: float = 6.0,
        min_thresh: float = 10.0,
        compensate: bool = True,
        clutter_rate: float = 0.02,
        clutter_limit: float = 0.35,
        max_detections: int = 200,
        mask: np.ndarray | None = None,
        spot_thresh: float = 7.0,
        spot_ring: int = 15,
        spot_hole: int = 7,
    ):
        self.min_area = min_area
        self.max_area_frac = max_area_frac
        self.k_mad = k_mad
        self.min_thresh = min_thresh
        self.compensate = compensate
        self.clutter_rate = clutter_rate
        self.clutter_limit = clutter_limit
        self.max_detections = max_detections
        self.mask = mask  # uint8, 255 = watch, 0 = ignore (ground, own structures)
        self.spot_thresh = spot_thresh
        ring = np.ones((spot_ring, spot_ring), np.uint8)
        a = (spot_ring - spot_hole) // 2
        ring[a:a + spot_hole, a:a + spot_hole] = 0
        self.ring = ring
        self.prev: deque[np.ndarray] = deque(maxlen=2)
        self.prev_to_curr: deque[np.ndarray] = deque(maxlen=2)  # 3x3 transforms
        self.clutter: np.ndarray | None = None
        self.last_gray: np.ndarray | None = None
        self.last_motion: np.ndarray | None = None
        self.stats = {"thresh": 0.0, "candidates": 0, "suppressed": 0, "cam_motion_px": 0.0}

    # -- camera motion ---------------------------------------------------
    def _estimate_motion(self, prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
        M = np.eye(3)
        if not self.compensate:
            return M
        small = 0.5
        p = cv2.resize(prev, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
        c = cv2.resize(curr, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
        pts = cv2.goodFeaturesToTrack(p, maxCorners=400, qualityLevel=0.01, minDistance=8)
        if pts is None or len(pts) < 12:
            return M  # featureless sky: assume static
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(p, c, pts, None, winSize=(21, 21), maxLevel=3)
        good = st.reshape(-1) == 1
        if good.sum() < 12:
            return M
        A, inl = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC,
                                             ransacReprojThreshold=1.0)
        if A is None or inl is None or inl.sum() < 10:
            return M
        A[:, 2] /= small
        M[:2, :] = A
        return M

    # -- main --------------------------------------------------------------
    def detect(self, frame: np.ndarray, protect: list[tuple[float, float]] | None = None
               ) -> list[Detection]:
        """protect: predicted positions of confirmed tracks; exempt from clutter suppression
        so a drone that hovers in one place is not learned away as background."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        H, W = gray.shape
        self.last_gray = gray

        if self.prev:
            self.prev_to_curr.append(self._estimate_motion(self.prev[-1], gray))
        if len(self.prev) < 2:
            self.prev.append(gray)
            if self.clutter is None:
                self.clutter = np.zeros((H, W), np.float32)
            return []

        M1 = self.prev_to_curr[-1]                 # t-1 -> t
        M2 = M1 @ self.prev_to_curr[-2]            # t-2 -> t
        self.stats["cam_motion_px"] = float(np.hypot(M1[0, 2], M1[1, 2]))
        w1 = cv2.warpAffine(self.prev[-1], M1[:2], (W, H), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        w2 = cv2.warpAffine(self.prev[-2], M2[:2], (W, H), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        d1 = cv2.absdiff(gray, w1)
        d2 = cv2.absdiff(gray, w2)
        motion = cv2.min(d1, d2)

        # invalidate borders exposed by the warp
        valid = np.full((H, W), 255, np.uint8)
        valid = cv2.warpAffine(valid, M2[:2], (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
        valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
        if self.mask is not None:
            valid = cv2.bitwise_and(valid, self.mask)
        motion = cv2.bitwise_and(motion, motion, mask=valid)
        self.last_motion = motion

        # robust threshold from a subsample
        sample = motion[::4, ::4].astype(np.float32)
        med = float(np.median(sample))
        mad = float(np.median(np.abs(sample - med))) * 1.4826
        thr = max(self.min_thresh, med + self.k_mad * mad)
        self.stats["thresh"] = thr
        binm = (motion > thr).astype(np.uint8)
        binm = cv2.dilate(binm, np.ones((3, 3), np.uint8))

        n, labels, stats, cents = cv2.connectedComponentsWithStats(binm, connectivity=8)
        max_area = self.max_area_frac * H * W

        # carry the clutter map along with the camera
        if self.clutter is None or self.clutter.shape != (H, W):
            self.clutter = np.zeros((H, W), np.float32)
        else:
            self.clutter = cv2.warpAffine(self.clutter, M1[:2], (W, H), flags=cv2.INTER_LINEAR)
        self.clutter *= (1.0 - self.clutter_rate)

        protect_mask = np.zeros((H, W), bool)
        for (pu, pv) in protect or []:
            iu, iv = int(pu), int(pv)
            protect_mask[max(0, iv - 6): iv + 7, max(0, iu - 6): iu + 7] = True

        dets: list[Detection] = []
        hits = np.zeros((H, W), np.uint8)
        suppressed = 0
        order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
        for i in order[: self.max_detections * 2]:
            x, y, w, h, a = stats[i]
            if a < self.min_area or a > max_area:
                continue
            cx, cy = cents[i]
            hits[y:y + h, x:x + w] = 1
            if self.clutter[int(cy), int(cx)] > self.clutter_limit and not protect_mask[int(cy), int(cx)]:
                suppressed += 1
                continue
            det = self._refine(gray, motion, x, y, w, h, cx, cy)
            if det is not None:
                dets.append(det)
            if len(dets) >= self.max_detections:
                break

        # spot channel: compact targets darker (or brighter) than everything around them.
        # Finds hovering / slow targets the motion channel cannot see.
        for d in self._spots(gray, valid):
            if any(abs(d.u - e.u) < 4 + e.size and abs(d.v - e.v) < 4 + e.size for e in dets):
                continue
            iu, iv = int(d.u), int(d.v)
            hits[max(0, iv - 1): iv + 2, max(0, iu - 1): iu + 2] = 1
            if self.clutter[iv, iu] > self.clutter_limit and not protect_mask[iv, iu]:
                suppressed += 1
                continue
            dets.append(d)
            if len(dets) >= self.max_detections:
                break
        self.clutter += self.clutter_rate * hits
        self.stats["candidates"] = len(dets)
        self.stats["suppressed"] = suppressed

        self.prev.append(gray)
        return dets

    def _spots(self, gray: np.ndarray, valid: np.ndarray) -> list[Detection]:
        g = gray.astype(np.int16)
        ring_min = cv2.erode(gray, self.ring).astype(np.int16)
        ring_max = cv2.dilate(gray, self.ring).astype(np.int16)
        dark = ring_min - g          # >0 only if darker than every ring pixel
        bright = g - ring_max
        score = np.maximum(dark, bright)
        score[valid == 0] = 0
        binm = (score > self.spot_thresh).astype(np.uint8)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(binm, connectivity=8)
        if n > 400:  # pathological frame (glare, lens flare): don't flood the tracker
            return []
        support = (score > self.spot_thresh * 0.5).astype(np.uint8) * 255
        out = []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if a > 60:
                continue
            ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
            sc = score[y + ys, x + xs].astype(np.float32)
            pol = -1 if dark[y + ys[0], x + xs[0]] > 0 else 1
            # object extent: pixels clearly off the local background around the peak
            det = self._refine(gray, support, x, y, w, h, *cents[i])
            if det is None:
                continue
            det.source = "spot"
            det.polarity = pol
            det.score = float(sc.max())
            out.append(det)
        return out

    def _refine(self, gray, motion, x, y, w, h, cx, cy) -> Detection | None:
        """Measure the object itself on the current frame against the local sky."""
        H, W = gray.shape
        pad = max(4, int(max(w, h)))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        patch = gray[y0:y1, x0:x1].astype(np.float32)
        if patch.size == 0:
            return None
        bg = float(np.median(patch))
        dev = patch - bg
        noise = max(2.0, float(np.median(np.abs(dev))) * 1.4826)
        obj = np.abs(dev) > max(3.5 * noise, 6.0)
        # keep only the part of the object that overlaps the motion blob
        mpatch = motion[y0:y1, x0:x1] > 0
        obj &= cv2.dilate(mpatch.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        ys, xs = np.nonzero(obj)
        if len(xs) == 0:
            # very faint: fall back to the motion blob itself
            return Detection(u=float(cx), v=float(cy), w=float(w), h=float(h), area=float(w * h),
                             contrast=float(motion[y:y + h, x:x + w].mean()), polarity=0)
        vals = dev[ys, xs]
        polarity = -1 if vals.mean() < 0 else 1
        # photometric support: the object plus a 1-px halo, weights = signal above noise
        sup = cv2.dilate(obj.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        wmap = np.clip(dev * polarity - noise, 0, None) * sup
        tot = float(wmap.sum())
        if tot <= 0:
            return None
        gy, gx = np.mgrid[0:wmap.shape[0], 0:wmap.shape[1]]
        mu_x = float((gx * wmap).sum() / tot)
        mu_y = float((gy * wmap).sum() / tot)
        sxx = float((((gx - mu_x) ** 2) * wmap).sum() / tot)
        syy = float((((gy - mu_y) ** 2) * wmap).sum() / tot)
        bw = float(xs.max() - xs.min() + 1)
        bh = float(ys.max() - ys.min() + 1)
        return Detection(u=x0 + mu_x, v=y0 + mu_y, w=bw, h=bh, area=float(len(xs)),
                         contrast=float(np.abs(vals).mean()), polarity=polarity,
                         flux=tot, sxx=sxx, syy=syy)
