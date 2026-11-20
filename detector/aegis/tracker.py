"""Multi-target tracking: constant-velocity Kalman filters + Hungarian assignment.

Dimension-agnostic: used with 2-D pixel measurements per camera and with 3-D
ENU measurements for the fused world picture.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

# 99% chi-square gates
CHI2_GATE = {2: 9.21, 3: 11.34}


class KalmanCV:
    def __init__(self, z: np.ndarray, pos_var: float, vel_var: float, accel_std: float):
        self.dim = len(z)
        n = self.dim
        self.x = np.concatenate([z, np.zeros(n)])
        self.P = np.diag([pos_var] * n + [vel_var] * n)
        self.accel_std = accel_std

    def predict(self, dt: float) -> None:
        n = self.dim
        F = np.eye(2 * n)
        F[:n, n:] = np.eye(n) * dt
        q = self.accel_std ** 2
        dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4
        Q = np.zeros((2 * n, 2 * n))
        Q[:n, :n] = np.eye(n) * dt4 / 4 * q
        Q[:n, n:] = Q[n:, :n] = np.eye(n) * dt3 / 2 * q
        Q[n:, n:] = np.eye(n) * dt2 * q
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def innovation(self, z: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = self.dim
        y = z - self.x[:n]
        S = self.P[:n, :n] + R
        return y, S

    def mahalanobis2(self, z: np.ndarray, R: np.ndarray) -> float:
        y, S = self.innovation(z, R)
        return float(y @ np.linalg.solve(S, y))

    def update(self, z: np.ndarray, R: np.ndarray) -> None:
        n = self.dim
        y, S = self.innovation(z, R)
        H = np.zeros((n, 2 * n))
        H[:, :n] = np.eye(n)
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(2 * n) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form: stays symmetric PSD

    @property
    def pos(self) -> np.ndarray:
        return self.x[: self.dim]

    @property
    def vel(self) -> np.ndarray:
        return self.x[self.dim:]


@dataclass
class Measurement:
    z: np.ndarray
    R: np.ndarray
    data: Any = None           # payload carried into track history
    hint: int | None = None    # preferred track id (identity carried from elsewhere)


@dataclass
class Track:
    id: int
    kf: KalmanCV
    born: float
    last_update: float
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    history: list = field(default_factory=list)  # (t, pos, data)
    meta: dict = field(default_factory=dict)

    @property
    def age(self) -> float:
        return self.last_update - self.born


class MultiTracker:
    def __init__(
        self,
        dim: int,
        pos_var: float,
        vel_var: float,
        accel_std: float,
        confirm_hits: int = 5,
        max_coast_s: float = 1.0,
        tentative_coast_s: float = 0.25,
        gate: float | None = None,
        history_len: int = 600,
    ):
        self.dim = dim
        self.pos_var, self.vel_var, self.accel_std = pos_var, vel_var, accel_std
        self.confirm_hits = confirm_hits
        self.max_coast_s = max_coast_s
        self.tentative_coast_s = tentative_coast_s
        self.gate = gate if gate is not None else CHI2_GATE.get(dim, 11.34)
        self.history_len = history_len
        self.tracks: dict[int, Track] = {}
        self._ids = itertools.count(1)
        self._t: float | None = None

    def step(
        self,
        t: float,
        meas: list[Measurement],
        redetect: Callable[[Track], Measurement | None] | None = None,
    ) -> tuple[list[Track], list[Track]]:
        """Advance to time t and ingest measurements. Returns (live tracks, dropped tracks)."""
        dt = 0.0 if self._t is None else max(1e-3, t - self._t)
        self._t = t
        for tr in self.tracks.values():
            tr.kf.predict(dt)

        ids = list(self.tracks.keys())
        used_m: set[int] = set()
        used_t: set[int] = set()

        # 1. identity hints (e.g. a camera track already bound to a world track)
        for mi, m in enumerate(meas):
            if m.hint is not None and m.hint in self.tracks and m.hint not in used_t:
                if self.tracks[m.hint].kf.mahalanobis2(m.z, m.R) < self.gate * 4:
                    self._apply(self.tracks[m.hint], m, t)
                    used_m.add(mi)
                    used_t.add(m.hint)

        # 2. global nearest neighbour on the rest
        free_t = [i for i in ids if i not in used_t]
        free_m = [i for i in range(len(meas)) if i not in used_m]
        if free_t and free_m:
            BIG = 1e6
            cost = np.full((len(free_t), len(free_m)), BIG)
            for a, tid in enumerate(free_t):
                kf = self.tracks[tid].kf
                for b, mi in enumerate(free_m):
                    d2 = kf.mahalanobis2(meas[mi].z, meas[mi].R)
                    if d2 < self.gate:
                        # prefer confirmed tracks when two compete for one blob
                        cost[a, b] = d2 - (0.5 if self.tracks[tid].confirmed else 0.0)
            rows, cols = linear_sum_assignment(cost)
            for a, b in zip(rows, cols):
                if cost[a, b] < BIG:
                    self._apply(self.tracks[free_t[a]], meas[free_m[b]], t)
                    used_t.add(free_t[a])
                    used_m.add(free_m[b])

        # 3. coasting confirmed tracks may try to re-acquire (e.g. a hovering drone
        #    that vanished from the motion mask)
        for tid in ids:
            tr = self.tracks[tid]
            if tid in used_t:
                continue
            m = redetect(tr) if (redetect and tr.confirmed) else None
            if m is not None:
                self._apply(tr, m, t)
                used_t.add(tid)
            else:
                tr.misses += 1

        # 4. births
        for mi in range(len(meas)):
            if mi in used_m:
                continue
            m = meas[mi]
            tid = next(self._ids)
            kf = KalmanCV(m.z, self.pos_var, self.vel_var, self.accel_std)
            tr = Track(id=tid, kf=kf, born=t, last_update=t)
            tr.history.append((t, m.z.copy(), m.data))
            self.tracks[tid] = tr

        # 5. deaths
        dropped = []
        for tid in list(self.tracks):
            tr = self.tracks[tid]
            limit = self.max_coast_s if tr.confirmed else self.tentative_coast_s
            if t - tr.last_update > limit:
                dropped.append(self.tracks.pop(tid))
        return list(self.tracks.values()), dropped

    def _apply(self, tr: Track, m: Measurement, t: float) -> None:
        tr.kf.update(m.z, m.R)
        tr.hits += 1
        tr.misses = 0
        tr.last_update = t
        if tr.hits >= self.confirm_hits:
            tr.confirmed = True
        tr.history.append((t, tr.kf.pos.copy(), m.data))
        if len(tr.history) > self.history_len:
            del tr.history[: len(tr.history) - self.history_len]
