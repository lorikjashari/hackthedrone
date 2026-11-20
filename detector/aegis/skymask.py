"""Automatic sky segmentation.

Airborne targets are searched for against the sky. Tree lines, rooftops, masts
and the ground are the dominant false-alarm sources (leaves, flags, reflections,
camera-shake edges), so they are excluded automatically. Small dark things
*inside* the sky (targets, birds, dark cloud wisps) are kept as sky: only
non-sky regions connected to the bottom of the image are removed.

Limitation (stated honestly): a drone flying below the horizon, against trees
or buildings, is not searched for by this channel. That needs a ground-clutter
model or a higher camera; see README.
"""
from __future__ import annotations

import cv2
import numpy as np


def sky_mask(gray: np.ndarray, margin: int = 10, scale: float = 0.25) -> np.ndarray:
    H, W = gray.shape
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    # Otsu split into bright (sky) / dark (terrain) classes
    _, bright = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # also call smooth regions sky (handles overcast grey skies darker than Otsu split)
    lap = np.abs(cv2.Laplacian(small.astype(np.float32), cv2.CV_32F, ksize=3))
    smooth = (cv2.blur(lap, (5, 5)) < 6).astype(np.uint8) * 255
    top_ref = float(np.median(small[: max(2, small.shape[0] // 10)]))
    similar = (np.abs(small.astype(np.float32) - top_ref) < 45).astype(np.uint8) * 255
    sky = cv2.bitwise_or(bright, cv2.bitwise_and(smooth, similar))

    # keep sky components that touch the top edge
    n, lab = cv2.connectedComponents((sky > 0).astype(np.uint8), connectivity=4)
    top_labels = set(np.unique(lab[0, :])) - {0}
    keep = np.isin(lab, list(top_labels)) & (sky > 0)

    # non-sky blobs not touching the bottom edge are holes (targets, birds, dark cloud): fill
    nonsky = (~keep).astype(np.uint8)
    n2, lab2, stats, _ = cv2.connectedComponentsWithStats(nonsky, connectivity=8)
    hb = small.shape[0] - 1
    for i in range(1, n2):
        x, y, w, h, a = stats[i]
        if y + h - 1 < hb:  # does not reach the bottom edge
            keep[lab2 == i] = True

    m = (keep.astype(np.uint8) * 255)
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    if margin > 0:
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2 * margin + 1)))
    return m
