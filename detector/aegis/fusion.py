"""Multi-camera fusion into a single world picture with persistent global IDs.

Every confirmed camera track is a *ray* from that camera. Rays from two or more
cameras that (nearly) intersect are the same object: we triangulate a real 3-D
position (lat, lon, altitude). A target seen by only one camera falls back to a
range-from-size estimate, carried with an honest, elongated uncertainty along
the ray so the 3-D tracker weighs it correctly against triangulated fixes.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .camera import Observation
from .geo import GeoOrigin, ray_pair, triangulate
from .tracker import Measurement, MultiTracker, Track

ANGULAR_SIGMA = 0.004  # rad: ~pixel quantisation + pose calibration error


def _ray_cov(d: np.ndarray, along: float, cross: float) -> np.ndarray:
    D = np.outer(d, d)
    return along ** 2 * D + cross ** 2 * (np.eye(3) - D)


@dataclass
class FusionConfig:
    inner_radius_m: float = 300.0
    outer_radius_m: float = 1000.0
    max_obs_age_s: float = 0.3
    pair_confirm_steps: int = 3
    rebind_after_s: float = 1.0
    predict_s: float = 10.0
    trail_len: int = 400


class WorldFusion:
    def __init__(self, origin: GeoOrigin, cfg: FusionConfig | None = None):
        self.origin = origin
        self.cfg = cfg or FusionConfig()
        self.tracker = MultiTracker(dim=3, pos_var=25.0, vel_var=15.0 ** 2, accel_std=6.0,
                                    confirm_hits=4, max_coast_s=3.0, tentative_coast_s=0.8,
                                    history_len=self.cfg.trail_len)
        self.binding: dict[tuple[str, int], int] = {}
        self.pair_age: dict[tuple, int] = {}   # consecutive steps a ray pair has intersected
        self.max_simultaneous_drones = 0

    # -- association ----------------------------------------------------------
    def _clusters(self, obs: list[Observation]) -> list[list[int]]:
        pairs = []
        seen_pairs: dict[tuple, int] = {}
        for i in range(len(obs)):
            for j in range(i + 1, len(obs)):
                a, b = obs[i], obs[j]
                if a.cam_id == b.cam_id:
                    continue
                rp = ray_pair(a.origin, a.ray, b.origin, b.ray)
                if rp is None:
                    continue
                _, gap, t1, t2 = rp
                if t1 < 5 or t2 < 5:
                    continue
                rng = 0.5 * (t1 + t2)
                tol = 3.0 + 3 * ANGULAR_SIGMA * rng
                if gap > tol:
                    continue
                # loose sanity check against size-based range (sizes vary ~4x)
                if not (0.2 < t1 / a.mono_range < 5 and 0.2 < t2 / b.mono_range < 5):
                    continue
                # never fuse a confident bird with a confident drone: that intersection is a ghost
                if (a.p_drone > 0.8 and b.p_drone < 0.2) or (a.p_drone < 0.2 and b.p_drone > 0.8):
                    continue
                cost = gap / tol
                ka, kb = (a.cam_id, a.local_id), (b.cam_id, b.local_id)
                pk = (ka, kb) if ka < kb else (kb, ka)
                age = self.pair_age.get(pk, 0) + 1
                seen_pairs[pk] = age
                ga, gb = self.binding.get(ka), self.binding.get(kb)
                if ga is not None and ga == gb:
                    cost -= 1.0  # these two were already fused: keep them together
                elif age < self.cfg.pair_confirm_steps:
                    # ghost suppression: two unrelated rays cross only momentarily, a real
                    # object keeps intersecting. Require persistence before fusing.
                    continue
                pairs.append((cost, i, j))
        self.pair_age = seen_pairs
        pairs.sort()

        owner: dict[int, int] = {}
        clusters: list[list[int]] = []
        for _, i, j in pairs:
            ci, cj = owner.get(i), owner.get(j)
            if ci is None and cj is None:
                owner[i] = owner[j] = len(clusters)
                clusters.append([i, j])
            elif (ci is None) != (cj is None):
                c = ci if ci is not None else cj
                new = j if ci is not None else i
                cams = {obs[k].cam_id for k in clusters[c]}
                if obs[new].cam_id in cams:
                    continue
                pts = clusters[c] + [new]
                p, rms = triangulate([obs[k].origin for k in pts], [obs[k].ray for k in pts])
                if rms < 3.0 + 3 * ANGULAR_SIGMA * float(np.linalg.norm(p - obs[new].origin)):
                    clusters[c].append(new)
                    owner[new] = c
        for i in range(len(obs)):
            if i not in owner:
                clusters.append([i])
        return clusters

    def _measurement(self, obs: list[Observation], idx: list[int]) -> Measurement:
        members = [obs[k] for k in idx]
        keys = [(o.cam_id, o.local_id) for o in members]
        if len(members) >= 2:
            p, rms = triangulate([o.origin for o in members], [o.ray for o in members])
            ranges = [float(np.linalg.norm(p - o.origin)) for o in members]
            rng = max(ranges)
            # depth error grows ~range^2 / baseline; approximate with the widest pair
            base = max(float(np.linalg.norm(a.origin - b.origin))
                       for a in members for b in members if a is not b)
            cross = max(1.0, ANGULAR_SIGMA * rng)
            along = max(cross, ANGULAR_SIGMA * rng * rng / max(base, 1.0), 2 * rms)
            d = (p - members[0].origin) / max(rng, 1e-6)
            R = _ray_cov(d, along, cross)
            method = "triangulated"
            unc = along
        else:
            o = members[0]
            p = o.origin + o.ray * o.mono_range
            along = 0.5 * o.mono_range
            cross = max(1.0, ANGULAR_SIGMA * o.mono_range)
            R = _ray_cov(o.ray, along, cross)
            method = "monocular"
            unc = along
        hints = [self.binding[k] for k in keys if k in self.binding]
        hint = max(set(hints), key=hints.count) if hints else None
        # label evidence: average, weighting confident cameras more
        wts = np.array([abs(o.p_drone - 0.5) + 0.05 for o in members])
        pd = float(np.average([o.p_drone for o in members], weights=wts))
        best = max(members, key=lambda o: abs(o.p_drone - 0.5))
        data = {
            "keys": keys, "method": method, "unc": float(unc), "p_drone": pd,
            "label": best.label if len(members) == 1 else None, "reasons": best.reasons,
            "cams": sorted({o.cam_id for o in members}), "coasting": all(o.coasting for o in members),
        }
        return Measurement(z=p, R=R, data=data, hint=hint)

    # -- main -----------------------------------------------------------------
    def step(self, t: float, obs: list[Observation]) -> tuple[list[dict], list[Track]]:
        obs = [o for o in obs if t - o.t <= self.cfg.max_obs_age_s]
        meas = [self._measurement(obs, c) for c in self._clusters(obs)]
        tracks, dropped = self.tracker.step(t, meas)
        for tr in tracks:
            if tr.last_update == t:
                data = tr.history[-1][2]
                for k in data["keys"]:
                    # sticky identity: a camera track bound to a live world track is not
                    # stolen by a single (possibly ghost) association
                    old = self.binding.get(k)
                    if old is None or old == tr.id or old not in self.tracker.tracks or \
                            t - self.tracker.tracks[old].last_update > self.cfg.rebind_after_s:
                        self.binding[k] = tr.id
                # camera tracks already accumulate evidence over time; the world label follows
                # their *current* belief (light smoothing), so an identity hand-over between a
                # drone and a crossing bird can't leave a stale "drone" label on the bird.
                pd = tr.meta.get("p_drone", data["p_drone"])
                tr.meta["p_drone"] = pd + 0.35 * (data["p_drone"] - pd)
                tr.meta["last"] = data
                if tr.meta["p_drone"] >= 0.7:
                    tr.meta["ever_drone"] = True
        alive = {tr.id for tr in tracks}
        self.binding = {k: v for k, v in self.binding.items() if v in alive}
        out = [self.describe(tr, t) for tr in tracks if tr.confirmed]
        n_drones = sum(1 for d in out if d["label"] == "drone")
        self.max_simultaneous_drones = max(self.max_simultaneous_drones, n_drones)
        return out, dropped

    def describe(self, tr: Track, t: float) -> dict:
        pos, vel = tr.kf.pos, tr.kf.vel
        lat, lon, alt = self.origin.to_lla(pos)
        horiz = float(np.hypot(pos[0], pos[1]))
        bearing = (math.degrees(math.atan2(pos[0], pos[1])) + 360) % 360
        gspeed = float(np.hypot(vel[0], vel[1]))
        heading = (math.degrees(math.atan2(vel[0], vel[1])) + 360) % 360
        p = tr.meta.get("p_drone", 0.5)
        last = tr.meta.get("last", {})
        if p >= 0.7:
            label = "drone"
        elif p <= 0.3:
            label = "bird"
        else:
            label = "unknown"

        closing = -float(pos[:2] @ vel[:2]) / max(horiz, 1e-6)
        eta = None
        if closing > 0.5 and horiz > self.cfg.inner_radius_m:
            eta = (horiz - self.cfg.inner_radius_m) / closing
        threat = "none"
        if label == "drone":
            if horiz <= self.cfg.inner_radius_m:
                threat = "critical"
            elif eta is not None and eta < 60:
                threat = "high"
            elif horiz <= self.cfg.outer_radius_m:
                threat = "elevated"
            else:
                threat = "monitor"
        elif label == "unknown":
            threat = "monitor"

        pred = []
        for k in range(1, int(self.cfg.predict_s) + 1):
            pp = pos + vel * k
            pp[2] = max(pp[2], -self.origin.alt)  # don't predict underground (rough)
            la, lo, _ = self.origin.to_lla(pp)
            pred.append([la, lo])
        trail = []
        for (_, pz, _) in tr.history[::2]:
            la, lo, al = self.origin.to_lla(pz)
            trail.append([la, lo, round(al - self.origin.alt, 1)])

        return {
            "id": tr.id, "label": label, "p_drone": round(p, 3), "threat": threat,
            "lat": lat, "lon": lon, "alt_m": round(float(pos[2]), 1),
            "distance_m": round(horiz, 1), "bearing_deg": round(bearing, 1),
            "speed_mps": round(gspeed, 1), "climb_mps": round(float(vel[2]), 1),
            "heading_deg": round(heading, 1), "closing_mps": round(closing, 1),
            "eta_s": None if eta is None else round(eta, 1),
            "method": last.get("method"), "uncertainty_m": round(last.get("unc", 0.0), 1),
            "cameras": last.get("cams", []), "reasons": last.get("reasons", []),
            "coasting": tr.last_update != t or last.get("coasting", False),
            "first_seen": tr.born, "last_seen": tr.last_update,
            "ever_drone": bool(tr.meta.get("ever_drone")),
            "trail": trail, "predicted": pred,
        }


def group_by_cam(obs: list[Observation]) -> dict[str, list[Observation]]:
    g: dict[str, list[Observation]] = defaultdict(list)
    for o in obs:
        g[o.cam_id].append(o)
    return g
