"""Score the full pipeline against simulator ground truth.

    python -m aegis.eval --duration 60

Reports what a defence evaluator actually asks:
  * detection rate per object and vs range (how far out do we see a drone?)
  * time to first detection
  * drone/bird classification accuracy
  * 3-D position error (triangulated vs monocular)
  * false alarms (world tracks declared "drone" that aren't drones)
  * ID stability and max simultaneous drones tracked
  * throughput (ms per frame per camera)
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict

import numpy as np

from .camera import CameraPipeline
from .fusion import FusionConfig, WorldFusion
from .sim import default_scenario


def run(duration: float, fusion_every: int = 3, verbose: bool = True, seed: int = 7) -> dict:
    sc = default_scenario(duration=duration, seed=seed)
    pipes = [CameraPipeline(c.cam_id, c.model) for c in sc.cameras]
    fusion = WorldFusion(sc.origin, FusionConfig())
    obj_cls = {o.oid: o.cls for o in sc.objects}
    cam_pos = {c.cam_id: c.model.position for c in sc.cameras}

    vis_frames = defaultdict(int)            # (cam, oid) -> visible frames (after warm-up)
    det_frames = defaultdict(int)
    first_vis: dict = {}
    first_det: dict = {}
    range_bins = defaultdict(lambda: [0, 0])  # drone range bin -> [visible, detected]
    false_obs = 0
    false_ids = set()
    obs_total = 0
    label_votes = defaultdict(Counter)       # (cam, local_id) -> Counter of GT oid
    local_label = {}                         # (cam, local_id) -> last predicted label
    world_err = defaultdict(list)            # method -> errors
    world_match = defaultdict(set)           # oid -> world ids
    world_label = defaultdict(Counter)       # world id -> Counter(GT oid)
    world_pred = {}                          # world id -> last label
    max_sim = 0
    proc_ms = []

    n_frames = int(duration * sc.fps)
    all_obs = []
    for fi in range(n_frames):
        t = fi / sc.fps
        frame_obs = []
        gts = []
        for ci, pipe in enumerate(pipes):
            frame, gt = sc.render(ci, t)
            t0 = time.perf_counter()
            obs = pipe.process(frame, t)
            proc_ms.append((time.perf_counter() - t0) * 1000)
            frame_obs += obs
            gts.append(gt)
            cam = pipe.cam_id
            vis = [g for g in gt if g["visible"]]
            used = set()
            for g in vis:
                key = (cam, g["id"])
                first_vis.setdefault(key, t)
                warm = t - first_vis[key] >= 1.0
                best, bd = None, 1e9
                for k, o in enumerate(obs):
                    d = np.hypot(o.u - g["u"], o.v - g["v"])
                    if d < max(8.0, 3.0 * g["size_px"]) and d < bd and k not in used:
                        best, bd = k, d
                if best is not None:
                    used.add(best)
                    o = obs[best]
                    label_votes[(cam, o.local_id)][g["id"]] += 1
                    local_label[(cam, o.local_id)] = o.label
                    first_det.setdefault(key, t)
                if warm:
                    vis_frames[key] += 1
                    det_frames[key] += best is not None
                    if g["cls"] == "drone":
                        b = int(g["range_m"] // 100) * 100
                        range_bins[b][0] += 1
                        range_bins[b][1] += best is not None
            for k, o in enumerate(obs):
                obs_total += 1
                if k not in used:
                    false_obs += 1
                    false_ids.add((cam, o.local_id))
                    local_label.setdefault((cam, o.local_id), o.label)

        if fi % fusion_every == 0:
            world, _ = fusion.step(t, frame_obs)
            truth = {}
            for gt in gts:
                for g in gt:
                    truth[g["id"]] = np.array(g["enu"])
            matched_drones = set()
            for w in world:
                p = np.array(sc.origin.to_enu(w["lat"], w["lon"], sc.origin.alt + w["alt_m"]))
                if not truth:
                    continue
                oid, tp = min(truth.items(), key=lambda kv: np.linalg.norm(kv[1] - p))
                err = float(np.linalg.norm(tp - p))
                rng = float(np.linalg.norm(tp))
                ok = err < max(40.0, 0.25 * rng)
                if not ok and w["method"] == "monocular" and w["cameras"]:
                    # a single camera measures bearing well and range poorly: match by angle
                    cpos = cam_pos[w["cameras"][0]]
                    d = p - cpos
                    def ang(q):
                        e = q - cpos
                        return float(np.degrees(np.arccos(np.clip(d @ e / (np.linalg.norm(d) * np.linalg.norm(e) + 1e-9), -1, 1))))
                    oid, tp = min(truth.items(), key=lambda kv: ang(kv[1]))
                    ok = ang(tp) < 1.0
                    err = float(np.linalg.norm(tp - p))
                if ok:
                    world_label[w["id"]][oid] += 1
                    world_match[oid].add(w["id"])
                    if w["method"]:
                        world_err[w["method"]].append(err)
                    if obj_cls[oid] == "drone" and w["label"] == "drone":
                        matched_drones.add(oid)
                else:
                    world_label[w["id"]]["<none>"] += 1
                world_pred[w["id"]] = w["label"]
            max_sim = max(max_sim, len(matched_drones))
        if verbose and fi % int(sc.fps * 5) == 0:
            print(f"t={t:5.1f}s  obs={len(frame_obs):3d}  world={len(fusion.tracker.tracks):3d}  "
                  f"{np.mean(proc_ms[-90:]):.1f} ms/frame/cam", flush=True)

    # -- summarise --------------------------------------------------------------
    per_obj = {}
    for oid, cls in obj_cls.items():
        v = sum(vis_frames[(c.cam_id, oid)] for c in sc.cameras)
        d = sum(det_frames[(c.cam_id, oid)] for c in sc.cameras)
        lat = [first_det[(c.cam_id, oid)] - first_vis[(c.cam_id, oid)]
               for c in sc.cameras if (c.cam_id, oid) in first_det]
        per_obj[oid] = {"cls": cls, "det_rate": round(d / v, 3) if v else None,
                        "time_to_detect_s": round(min(lat), 2) if lat else None}

    # classification at camera-track level (majority GT identity, final label)
    conf = Counter()
    for key, votes in label_votes.items():
        oid, _ = votes.most_common(1)[0]
        conf[(obj_cls[oid], local_label.get(key, "unknown"))] += 1
    false_labels = Counter(local_label[k] for k in false_ids if k not in label_votes)

    # world-level false alarms: tracks declared drone with no drone behind them
    fa = 0
    for wid, lbl in world_pred.items():
        if lbl != "drone":
            continue
        oid, _ = world_label[wid].most_common(1)[0]
        if oid == "<none>" or obj_cls.get(oid) != "drone":
            fa += 1
    # identity: how many world tracks were *mostly* this drone (1 = perfect)
    drone_ids = Counter()
    fa_detail = []
    for wid, votes in world_label.items():
        oid, n = votes.most_common(1)[0]
        if oid != "<none>" and obj_cls.get(oid) == "drone" and n >= 10:
            drone_ids[oid] += 1
        if world_pred.get(wid) == "drone" and (oid == "<none>" or obj_cls.get(oid) != "drone"):
            fa_detail.append({"id": wid, "truth": oid, "steps": sum(votes.values())})
    drone_ids = {oid: drone_ids.get(oid, 0) for oid, c in obj_cls.items() if c == "drone"}

    res = {
        "duration_s": duration,
        "cameras": len(sc.cameras),
        "ms_per_frame_per_cam": round(float(np.mean(proc_ms)), 1),
        "per_object": per_obj,
        "drone_detection_by_range_m": {k: round(v[1] / v[0], 3) for k, v in sorted(range_bins.items()) if v[0]},
        "camera_track_classification": {f"{a}->{b}": n for (a, b), n in sorted(conf.items())},
        "false_camera_tracks": len(false_ids - set(label_votes)),
        "false_camera_track_labels": dict(false_labels),
        "false_obs_frac": round(false_obs / max(1, obs_total), 3),
        "world_position_error_m": {m: {"median": round(float(np.median(e)), 1),
                                       "p90": round(float(np.percentile(e, 90)), 1), "n": len(e)}
                                   for m, e in world_err.items()},
        "world_false_drone_alarms": fa,
        "world_false_alarm_detail": fa_detail,
        "world_ids_per_drone": drone_ids,
        "max_simultaneous_drones_tracked": max_sim,
        "drones_in_scenario": sum(1 for c in obj_cls.values() if c == "drone"),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = run(a.duration, seed=a.seed)
    print(json.dumps(res, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
