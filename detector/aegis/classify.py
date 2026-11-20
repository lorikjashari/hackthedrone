"""Track-level drone vs bird vs clutter classification.

A single 3-pixel frame can't tell a drone from a bird; its *behaviour* over a
few seconds can. Evidence is collected in short, non-overlapping windows and
accumulated as log-odds (a sequential probability ratio test), so certainty
grows the longer we watch, and a drone that hovered 20 s ago is still a drone.

Cues, all measurable on targets only a few pixels wide:
  * wingbeat   - flapping modulates a bird's silhouette (integrated flux, the
                 vertical/horizontal second-moment ratio) and makes its body
                 heave up and down, at 2-15 Hz. Multirotors are rigid; rotor
                 blur is sub-pixel at these ranges.
  * hover      - multirotors hold position; almost no birds can.
  * kinematics - drones fly straight legs with sharp corners; birds wander,
                 soar in arcs and change speed continuously.
  * jitter     - leaves/flags/insects produce in-place random motion with no
                 coherent trajectory -> clutter.
  * fixedness  - a "hover" with zero drift for many seconds is a structure.

Every verdict carries plain-language reasons so an operator knows *why*.
Thresholds are calibrated on the simulator (aegis.sim) and must be re-checked
on real footage (e.g. the Drone-vs-Bird dataset) before operational use.
An optional appearance model (YOLO) adds its own log-odds term.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

WINDOW_S = 2.0
LO_CLIP = 8.0
LO_DECAY = 0.97  # mild forgetting so a wrong early call can be overturned


@dataclass
class Verdict:
    label: str                 # "drone" | "bird" | "clutter" | "unknown"
    p_drone: float
    p_clutter: float
    reasons: list[str] = field(default_factory=list)
    features: dict = field(default_factory=dict)


def _logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def spectral_peak(ts: np.ndarray, sig: np.ndarray, fmin=3.0, fmax=15.0) -> tuple[float, float | None]:
    """Strongest periodic component in [fmin, fmax] Hz over one window.
    Returns (freq_hz, snr) where snr = peak power / median in-band power. A coherent
    wingbeat gives snr >> 10; pure noise gives ~3-6. snr is None when the frame rate or
    sample count can't resolve wingbeats at all: that is *missing* evidence, not evidence."""
    if len(ts) < 20:
        return 0.0, None
    dt = float(np.median(np.diff(ts)))
    if dt <= 0 or dt > 0.07:   # need >= ~15 fps to see wingbeats
        return 0.0, None
    grid = np.arange(ts[0], ts[-1], dt)
    if len(grid) < 20:
        return 0.0, None
    x = np.interp(grid, ts, sig)
    tt = grid - grid.mean()
    x = x - np.polyval(np.polyfit(tt, x, 2), tt)   # remove trajectory curvature
    S = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=256)) ** 2
    fr = np.fft.rfftfreq(256, dt)
    band = (fr >= fmin) & (fr <= min(fmax, 0.45 / dt))
    if band.sum() < 4:
        return 0.0, None
    i = int(np.argmax(np.where(band, S, 0)))
    return float(fr[i]), float(S[i] / (np.median(S[band]) + 1e-12))


def window_features(ts, uv, size, flux, sxx, syy, measured) -> dict:
    """Features for one evidence window. `measured` marks real detections
    (re-detected / coasted samples are excluded from shape signals)."""
    n = len(ts)
    f: dict = {"n": n, "duration": float(ts[-1] - ts[0])}
    body = max(1.5, float(np.median(size)))
    f["size_px"] = body
    # smooth path (5-sample moving average) to separate true motion from centroid noise
    k = 5 if n >= 9 else 1
    if k > 1:
        ker = np.ones(k) / k
        sm = np.stack([np.convolve(uv[:, i], ker, mode="valid") for i in range(2)], 1)
        sts = ts[k // 2: n - k // 2]
        raw = uv[k // 2: n - k // 2]
    else:
        sm, sts, raw = uv, ts, uv
    sdt = np.diff(sts)
    sdt[sdt <= 0] = 1e-3
    sstep = np.linalg.norm(np.diff(sm, axis=0), axis=1)
    spd = sstep / sdt / body
    f["speed_bl"] = float(np.median(spd))
    f["speed_cv"] = float(np.std(spd) / (np.mean(spd) + 0.5))
    f["hover_frac"] = float(np.mean(spd < 0.6))
    path = float(sstep.sum())
    net = float(np.linalg.norm(sm[-1] - sm[0]))
    f["straightness"] = net / path if path > 0.3 * body else 1.0
    f["net_bl"] = net / body
    f["drift_px"] = float(np.max(np.linalg.norm(sm - np.median(sm, axis=0), axis=1)))
    vel = np.diff(sm, axis=0)
    moving = np.linalg.norm(vel, axis=1) > 0.15 * body
    if moving.sum() > 4:
        ang = np.unwrap(np.arctan2(vel[moving, 1], vel[moving, 0]))
        f["turn_rough"] = float(np.std(np.diff(ang)))
    else:
        f["turn_rough"] = 0.0
    resid = raw - sm
    f["jitter"] = float(np.median(np.linalg.norm(resid, axis=1)) / body)
    f["raw_speed_bl"] = float(np.median(np.linalg.norm(np.diff(uv, axis=0), axis=1)
                                        / np.maximum(np.diff(ts), 1e-3) / body))

    # wingbeat -> body heave: flapping makes the intensity centroid bob vertically at the
    # wingbeat frequency. Measured validation (sim, 2-4 px targets): heave SNR separates
    # birds from drones with AUC 0.84, while silhouette-area and shape-moment signals
    # were at chance (AUC ~0.5) -- too few pixels. The centroid integrates every pixel.
    m = measured
    if m.sum() >= 20:
        f["flap_hz"], f["heave_snr"] = spectral_peak(ts[m], uv[m, 1] / body)
    else:
        f["flap_hz"], f["heave_snr"] = 0.0, None
    return f


# Per-window evidence model: logistic regression on physically meaningful cues,
# fitted on simulator windows (leave-one-object-out window AUC 0.84). Standardised
# weights; the prior (class balance of the fit set) is removed so each window adds
# a pure log-likelihood ratio. Re-fit on real footage before operational use.
_FEATS = ("wingbeat_excess", "hover_frac", "straightness", "turn_rough", "speed_cv")
_MU = np.array([0.967, 0.031, 0.938, 0.113, 0.255])
_SD = np.array([1.056, 0.102, 0.136, 0.165, 0.219])
_W = np.array([-2.23, 0.77, 0.16, -1.47, 0.52])
_BIAS, _PRIOR = -1.95, math.log(93 / 201)
_NOISE_SNR = 8.0  # heave SNR below this is indistinguishable from centroid noise


def window_log_odds(f: dict) -> tuple[float, list[str]]:
    # wingbeat is asymmetric evidence by construction: only periodic energy above the
    # noise floor counts (proof of a bird); its absence proves little (birds glide)
    if f["heave_snr"] is None:
        wb = float(_MU[0])  # can't observe wingbeats (low fps / short window): neutral
    else:
        wb = max(0.0, math.log(max(f["heave_snr"], 1e-3)) - math.log(_NOISE_SNR))
    x = np.array([wb, f["hover_frac"], f["straightness"],
                  f["turn_rough"], f["speed_cv"]])
    z = np.clip((x - _MU) / _SD, -4, 4)
    c = _W * z
    lo = float(np.clip(c.sum() + _BIAS - _PRIOR, -3.0, 3.0))
    why = []
    if c[0] < -1.0:
        why.append(f"wingbeat ~{f['flap_hz']:.0f} Hz (body heave)")
    elif f["heave_snr"] is not None and wb == 0.0 and f["n"] >= 40:
        why.append("no wingbeat detected")
    if c[1] > 1.0:
        why.append("hovering in place")
    if c[3] < -1.0:
        why.append("wandering / soaring path")
    elif c[3] > 0.6 and f["speed_bl"] > 0.8:
        why.append("smooth controlled flight")
    if c[4] > 0.8:
        why.append("stop-and-go manoeuvring")
    return lo, why


class TrackClassifier:
    """Accumulates per-window evidence on a track (state lives in track.meta)."""

    def __call__(self, meta: dict, hist: list, appearance: dict | None = None) -> Verdict:
        """hist: list of (t, pos, Detection) for the track, oldest first."""
        st = meta.setdefault("cls", {"lo": 0.0, "pc": 0.0, "t_end": None, "cues": Counter(),
                                     "windows": 0, "last": {}})
        t_first, t_last = hist[0][0], hist[-1][0]
        if st["t_end"] is None:
            st["t_end"] = t_first
        # close every full window that has elapsed since the last one
        while t_last - st["t_end"] >= WINDOW_S:
            w0, w1 = st["t_end"], st["t_end"] + WINDOW_S
            st["t_end"] = w1
            seg = [h for h in hist if w0 <= h[0] < w1]
            if len(seg) < 8:  # degrade gracefully down to ~4 fps (kinematics only)
                continue
            f = self._features(seg)
            lo, why = window_log_odds(f)
            st["lo"] = max(-LO_CLIP, min(LO_CLIP, st["lo"] * LO_DECAY + lo))
            for w in why:
                st["cues"][w.split(" (")[0].split(" ~")[0]] += 1
                st["last"][w.split(" (")[0].split(" ~")[0]] = w
            st["windows"] += 1
            # clutter evidence: in-place jitter, or a "hover" that never drifts at all
            pc = 0.0
            if f["jitter"] > 0.35 and f["net_bl"] < 3 and f["raw_speed_bl"] > 3:
                pc = min(1.0, (f["jitter"] - 0.25) / 0.4)
            st["pc"] = 0.6 * st["pc"] + 0.4 * pc
            st["feat"] = f

        # long-horizon fixed-object check
        span = [h for h in hist if h[0] >= t_last - 6.0]
        fixed = False
        if t_last - t_first > 6.0 and len(span) > 30:
            uv = np.array([[h[2].u, h[2].v] for h in span])
            drift = float(np.max(np.linalg.norm(uv - np.median(uv, axis=0), axis=1)))
            fixed = drift < 0.8

        if appearance:
            pd, pb = appearance.get("drone", 0.0), appearance.get("bird", 0.0)
            app_lo = max(-3.0, min(3.0, math.log((pd + 0.05) / (pb + 0.05)))) if pd + pb > 0.2 else 0.0
        else:
            app_lo = 0.0

        if st["windows"] == 0:
            return Verdict("unknown", 0.5, 0.0, ["observing..."], {})
        p = _logistic(st["lo"] + app_lo)
        pc = 1.0 if fixed else st["pc"]
        reasons = [st["last"][c] + (f" ({n}/{st['windows']} windows)" if st["windows"] > 1 else "")
                   for c, n in st["cues"].most_common(3)]
        if app_lo:
            reasons.append(f"appearance model: drone {appearance.get('drone', 0):.2f} / "
                           f"bird {appearance.get('bird', 0):.2f}")
        if fixed:
            reasons = ["fixed object: no drift in 6 s (structure, not a drone)"]
        elif pc > 0.6:
            reasons = ["in-place jitter with no trajectory (vegetation / noise)"]
        if pc > 0.6:
            label = "clutter"
        elif p >= 0.75:
            label = "drone"
        elif p <= 0.25:
            label = "bird"
        else:
            label = "unknown"
        if not reasons:
            reasons = ["no decisive cue yet"]
        return Verdict(label, float(p), float(pc), reasons, st.get("feat", {}))

    @staticmethod
    def _features(seg: list) -> dict:
        ts = np.array([h[0] for h in seg])
        dets = [h[2] for h in seg]
        uv = np.array([[d.u, d.v] for d in dets])
        return window_features(
            ts, uv,
            np.array([d.size for d in dets]), np.array([d.flux for d in dets]),
            np.array([d.sxx for d in dets]), np.array([d.syy for d in dets]),
            np.array([d.source != "redetect" for d in dets]),
        )
