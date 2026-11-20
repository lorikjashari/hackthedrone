"""AEGIS live service.

    python -m aegis.server --sim                       # full demo, simulated cameras
    python -m aegis.server --config config/site.json   # real cameras / video files / RTSP

Endpoints
  GET  /api/config              facility, zones and camera poses (for map + FOV cones)
  WS   /ws                      live picture at 10 Hz: tracks, cameras, stats, alerts
  GET  /video/{cam_id}          annotated MJPEG feed
  GET  /api/tracks              recorded tracks (history, newest first)
  GET  /api/tracks/{id}         full recorded flight path of one track
  GET  /api/export.geojson      every recorded track as GeoJSON (for GIS / reporting)
  WS   /ws/camera/{cam_id}      a phone or edge device pushes JPEG frames + its pose
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .camera import CameraPipeline, Observation
from .fusion import FusionConfig, WorldFusion
from .geo import CameraModel, GeoOrigin
from .sim import default_scenario

FUSION_HZ = 10.0


# --------------------------------------------------------------------------- sources
class Source:
    def read(self) -> np.ndarray | None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


class VideoSource(Source):
    """Webcam index, file path or RTSP/HTTP URL. Files are paced to real time and loop."""

    def __init__(self, spec, loop: bool = True):
        self.spec = int(spec) if isinstance(spec, str) and spec.isdigit() else spec
        self.loop = loop
        self.cap = cv2.VideoCapture(self.spec)
        self.is_file = isinstance(self.spec, str) and Path(self.spec).exists()
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.period = 1.0 / fps if self.is_file and fps and fps > 1 else 0.0
        self._next = time.monotonic()

    def read(self):
        if self.period:
            delay = self._next - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._next = max(self._next + self.period, time.monotonic() - self.period)
        ok, frame = self.cap.read()
        if not ok and self.is_file and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        self.cap.release()


class SimSource(Source):
    def __init__(self, scenario, index: int, clock):
        self.sc, self.i, self.clock = scenario, index, clock
        self.period = 1.0 / scenario.fps
        self._next = time.monotonic()

    def read(self):
        delay = self._next - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._next = max(self._next + self.period, time.monotonic() - self.period)
        t = self.clock() % self.sc.duration
        frame, _ = self.sc.render(self.i, t)
        return frame


class PushSource(Source):
    """Frames pushed by a remote device (phone browser) over a WebSocket."""

    def __init__(self):
        self.cond = threading.Condition()
        self.frame: np.ndarray | None = None
        self.closed = False

    def push(self, frame: np.ndarray):
        with self.cond:
            self.frame = frame
            self.cond.notify()

    def read(self):
        with self.cond:
            while self.frame is None and not self.closed:
                self.cond.wait(timeout=1.0)
                if self.frame is None:
                    return None
            f, self.frame = self.frame, None
            return f

    def close(self):
        with self.cond:
            self.closed = True
            self.cond.notify()


# --------------------------------------------------------------------------- cameras
@dataclass
class CameraSpec:
    cam_id: str
    lat: float
    lon: float
    alt: float
    heading_deg: float
    pitch_deg: float
    hfov_deg: float
    roll_deg: float = 0.0
    source: object = None
    params: dict = field(default_factory=dict)


class CameraWorker(threading.Thread):
    def __init__(self, spec: CameraSpec, origin: GeoOrigin, source: Source, clock):
        super().__init__(daemon=True, name=f"cam-{spec.cam_id}")
        self.spec, self.origin, self.source, self.clock = spec, origin, source, clock
        self.pipeline: CameraPipeline | None = None
        self.latest_obs: list[Observation] = []
        self.latest_t = 0.0
        self.jpeg: bytes | None = None
        self.jpeg_cond = threading.Condition()
        self.running = True
        self.status = "starting"
        self.ms = 0.0
        self.size = (0, 0)

    def _build(self, frame):
        h, w = frame.shape[:2]
        model = CameraModel(self.origin.to_enu(self.spec.lat, self.spec.lon, self.spec.alt),
                            self.spec.heading_deg, self.spec.pitch_deg, self.spec.hfov_deg, w, h,
                            roll_deg=self.spec.roll_deg)
        self.pipeline = CameraPipeline(self.spec.cam_id, model, self.spec.params)
        self.size = (w, h)

    def run(self):
        n = 0
        while self.running:
            frame = self.source.read()
            if frame is None:
                self.status = "no signal"
                time.sleep(0.05)
                continue
            t = self.clock()
            if self.pipeline is None or frame.shape[1::-1] != self.size:
                self._build(frame)
            t0 = time.perf_counter()
            obs = self.pipeline.process(frame, t)
            self.ms = 0.9 * self.ms + 0.1 * (time.perf_counter() - t0) * 1000 if self.ms else \
                (time.perf_counter() - t0) * 1000
            self.latest_obs, self.latest_t = obs, t
            self.status = "live"
            n += 1
            if n % 2 == 0:  # ~15 fps preview is plenty and saves CPU
                vis = self.pipeline.annotate(frame, obs)
                if vis.shape[1] > 960:
                    s = 960 / vis.shape[1]
                    vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                ok, enc = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    with self.jpeg_cond:
                        self.jpeg = enc.tobytes()
                        self.jpeg_cond.notify_all()

    def update_pose(self, **pose):
        for k, v in pose.items():
            if v is not None and hasattr(self.spec, k):
                setattr(self.spec, k, float(v))
        self.pipeline = None  # rebuilt with the new pose on the next frame

    def describe(self) -> dict:
        s = self.spec
        return {"id": s.cam_id, "lat": s.lat, "lon": s.lon, "alt": s.alt,
                "heading_deg": s.heading_deg, "pitch_deg": s.pitch_deg, "hfov_deg": s.hfov_deg,
                "status": self.status, "fps": round(self.pipeline.fps, 1) if self.pipeline else 0.0,
                "ms_per_frame": round(self.ms, 1), "tracks": len(self.latest_obs),
                "resolution": list(self.size)}


# --------------------------------------------------------------------------- store
class TrackStore:
    def __init__(self, path: str, session: str):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.session = session
        with self.lock:
            self.db.executescript("""
            CREATE TABLE IF NOT EXISTS tracks (session TEXT, id INTEGER, first_seen REAL,
              last_seen REAL, label TEXT, max_p REAL, ever_drone INTEGER, min_distance REAL,
              PRIMARY KEY (session, id));
            CREATE TABLE IF NOT EXISTS points (session TEXT, track_id INTEGER, t REAL, lat REAL,
              lon REAL, alt REAL, label TEXT, p REAL, method TEXT, unc REAL);
            CREATE INDEX IF NOT EXISTS ix_points ON points(session, track_id, t);
            """)
        self._last_point: dict[int, float] = {}

    def record(self, tracks: list[dict], wall: float):
        with self.lock:
            for tr in tracks:
                self.db.execute("""
                INSERT INTO tracks VALUES (?,?,?,?,?,?,?,?)
                ON CONFLICT(session, id) DO UPDATE SET last_seen=excluded.last_seen,
                  label=excluded.label, max_p=max(max_p, excluded.max_p),
                  ever_drone=max(ever_drone, excluded.ever_drone),
                  min_distance=min(min_distance, excluded.min_distance)""",
                    (self.session, tr["id"], wall, wall, tr["label"], tr["p_drone"],
                     int(tr["ever_drone"]), tr["distance_m"]))
                if wall - self._last_point.get(tr["id"], 0) >= 0.5:
                    self._last_point[tr["id"]] = wall
                    self.db.execute("INSERT INTO points VALUES (?,?,?,?,?,?,?,?,?,?)",
                                    (self.session, tr["id"], wall, tr["lat"], tr["lon"], tr["alt_m"],
                                     tr["label"], tr["p_drone"], tr["method"], tr["uncertainty_m"]))
            self.db.commit()

    def list(self, limit=200):
        with self.lock:
            cur = self.db.execute("""SELECT id, first_seen, last_seen, label, max_p, ever_drone,
                min_distance FROM tracks WHERE session=? ORDER BY last_seen DESC LIMIT ?""",
                                  (self.session, limit))
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]

    def points(self, tid: int):
        with self.lock:
            cur = self.db.execute("""SELECT t, lat, lon, alt, label, p, method, unc FROM points
                WHERE session=? AND track_id=? ORDER BY t""", (self.session, tid))
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]


# --------------------------------------------------------------------------- system
class System:
    def __init__(self, origin: GeoOrigin, facility: dict, fusion_cfg: FusionConfig, db_path: str):
        self.origin = origin
        self.facility = facility
        self.t0 = time.monotonic()
        self.clock = lambda: time.monotonic() - self.t0
        self.fusion = WorldFusion(origin, fusion_cfg)
        self.workers: dict[str, CameraWorker] = {}
        self.snapshot: dict = {"type": "tick", "tracks": [], "cameras": [], "stats": {}, "alerts": []}
        self.alerts: deque = deque(maxlen=60)
        self._alert_state: dict[int, set] = {}
        self.session = time.strftime("%Y%m%d-%H%M%S")
        self.store = TrackStore(db_path, self.session)
        self.lock = threading.Lock()
        self.on_reset = None

    def add_camera(self, spec: CameraSpec, source: Source):
        w = CameraWorker(spec, self.origin, source, self.clock)
        self.workers[spec.cam_id] = w
        w.start()
        return w

    def _alert(self, tr: dict, kind: str, text: str, level: str):
        seen = self._alert_state.setdefault(tr["id"], set())
        if kind in seen:
            return
        seen.add(kind)
        self.alerts.appendleft({"time": time.time(), "track_id": tr["id"], "kind": kind,
                                "level": level, "text": text})

    def _alerts_for(self, tr: dict):
        if tr["label"] == "drone":
            self._alert(tr, "drone", f"Drone #{tr['id']} confirmed at {tr['distance_m']:.0f} m, "
                        f"bearing {tr['bearing_deg']:.0f}°", "elevated")
        if tr["threat"] == "high":
            self._alert(tr, "inbound", f"Drone #{tr['id']} inbound, ETA to inner zone "
                        f"{tr['eta_s']:.0f} s", "high")
        if tr["threat"] == "critical":
            self._alert(tr, "breach", f"Drone #{tr['id']} INSIDE inner zone "
                        f"({tr['distance_m']:.0f} m)", "critical")

    def fusion_loop(self):
        period = 1.0 / FUSION_HZ
        while True:
            t_start = time.monotonic()
            t = self.clock()
            obs: list[Observation] = []
            for w in list(self.workers.values()):
                obs += w.latest_obs
            tracks, _ = self.fusion.step(t, obs)
            for tr in tracks:
                self._alerts_for(tr)
            wall = time.time()
            self.store.record(tracks, wall)
            counts = {k: sum(1 for x in tracks if x["label"] == k) for k in ("drone", "bird", "unknown")}
            snap = {
                "type": "tick", "time": wall, "t": round(t, 2),
                "tracks": tracks,
                "cameras": [w.describe() for w in self.workers.values()],
                "stats": {"drones": counts["drone"], "birds": counts["bird"],
                          "unknown": counts["unknown"],
                          "max_simultaneous_drones": self.fusion.max_simultaneous_drones,
                          "tracks_recorded": len(self._alert_state)},
                "alerts": list(self.alerts)[:20],
            }
            with self.lock:
                self.snapshot = snap
            time.sleep(max(0.0, period - (time.monotonic() - t_start)))

    def config(self) -> dict:
        return {"facility": self.facility,
                "cameras": [w.describe() for w in self.workers.values()],
                "session": self.session}


# --------------------------------------------------------------------------- app
def build_app(system: System) -> FastAPI:
    app = FastAPI(title="AEGIS drone detection")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/config")
    def config():
        return system.config()

    @app.get("/api/tracks")
    def tracks(limit: int = 200):
        return system.store.list(limit)

    @app.get("/api/tracks/{tid}")
    def track(tid: int):
        pts = system.store.points(tid)
        if not pts:
            raise HTTPException(404, "unknown track")
        return {"id": tid, "points": pts}

    @app.get("/api/export.geojson")
    def export():
        feats = []
        for tr in system.store.list(10_000):
            pts = system.store.points(tr["id"])
            if len(pts) < 2:
                continue
            feats.append({"type": "Feature",
                          "geometry": {"type": "LineString",
                                       "coordinates": [[p["lon"], p["lat"], p["alt"]] for p in pts]},
                          "properties": {**tr, "start": pts[0]["t"], "end": pts[-1]["t"]}})
        return JSONResponse({"type": "FeatureCollection", "features": feats},
                            headers={"Content-Disposition": "attachment; filename=aegis_tracks.geojson"})

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        try:
            while True:
                with system.lock:
                    snap = system.snapshot
                await sock.send_text(json.dumps(snap, default=float))
                await asyncio.sleep(1.0 / FUSION_HZ)
        except (WebSocketDisconnect, RuntimeError):
            return

    @app.get("/video/{cam_id}")
    def video(cam_id: str):
        w = system.workers.get(cam_id)
        if w is None:
            raise HTTPException(404, "unknown camera")

        def gen():
            last = None
            while True:
                with w.jpeg_cond:
                    w.jpeg_cond.wait_for(lambda: w.jpeg is not last, timeout=2.0)
                    buf = w.jpeg
                if buf is None or buf is last:
                    continue
                last = buf
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf + b"\r\n"

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws/camera/{cam_id}")
    async def push_camera(sock: WebSocket, cam_id: str):
        """Phone/edge sensor: first a JSON hello with its pose, then binary JPEG frames.
        Pose updates (e.g. compass heading) may be sent as JSON at any time."""
        await sock.accept()
        src = PushSource()
        try:
            hello = json.loads(await sock.receive_text())
            pose = {k: hello.get(k) for k in ("lat", "lon", "alt", "heading_deg", "pitch_deg",
                                               "hfov_deg", "roll_deg")}
            w = system.workers.get(cam_id)
            if w is None or not isinstance(w.source, PushSource):
                spec = CameraSpec(cam_id, pose["lat"] or system.origin.lat,
                                  pose["lon"] or system.origin.lon,
                                  pose["alt"] if pose["alt"] is not None else system.origin.alt + 1.5,
                                  pose["heading_deg"] or 0.0, pose["pitch_deg"] or 5.0,
                                  pose["hfov_deg"] or 65.0)
                w = system.add_camera(spec, src)
            else:
                src = w.source
                w.update_pose(**pose)
            await sock.send_text(json.dumps({"type": "hello_ack", "cam_id": cam_id}))
            while True:
                msg = await sock.receive()
                if msg.get("bytes"):
                    arr = np.frombuffer(msg["bytes"], np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        src.push(frame)
                elif msg.get("text"):
                    upd = json.loads(msg["text"])
                    if upd.get("type") == "pose":
                        w.update_pose(**{k: upd.get(k) for k in ("lat", "lon", "alt", "heading_deg",
                                                                  "pitch_deg", "hfov_deg", "roll_deg")})
                elif msg.get("type") == "websocket.disconnect":
                    break
        except WebSocketDisconnect:
            pass
        finally:
            w = system.workers.get(cam_id)
            if w is not None:
                w.status = "disconnected"

    return app


# --------------------------------------------------------------------------- setup
def system_from_sim(db: str) -> System:
    sc = default_scenario(duration=60.0)
    fac = {"name": "Simulated facility", "lat": sc.origin.lat, "lon": sc.origin.lon,
           "alt": sc.origin.alt, "inner_radius_m": 300.0, "outer_radius_m": 1000.0}
    system = System(sc.origin, fac, FusionConfig(), db)
    for i, c in enumerate(sc.cameras):
        lat, lon, alt = sc.origin.to_lla(c.model.position)
        spec = CameraSpec(c.cam_id, lat, lon, alt, c.model.heading_deg, c.model.pitch_deg,
                          c.model.hfov_deg)
        system.add_camera(spec, SimSource(sc, i, system.clock))
    return system


def system_from_config(path: str, db: str) -> System:
    cfg = json.loads(Path(path).read_text())
    f = cfg["facility"]
    origin = GeoOrigin(f["lat"], f["lon"], f.get("alt", 0.0))
    fc = FusionConfig(inner_radius_m=f.get("inner_radius_m", 300.0),
                      outer_radius_m=f.get("outer_radius_m", 1000.0))
    fac = {"name": f.get("name", "Facility"), "lat": f["lat"], "lon": f["lon"],
           "alt": f.get("alt", 0.0), "inner_radius_m": fc.inner_radius_m,
           "outer_radius_m": fc.outer_radius_m}
    system = System(origin, fac, fc, db)
    for c in cfg.get("cameras", []):
        spec = CameraSpec(c["id"], c["lat"], c["lon"], c.get("alt", f.get("alt", 0.0) + 3.0),
                          c["heading_deg"], c.get("pitch_deg", 5.0), c["hfov_deg"],
                          c.get("roll_deg", 0.0), c.get("source"), c.get("params", {}))
        if c.get("source") in (None, "push"):
            continue  # created when the device connects to /ws/camera/{id}
        system.add_camera(spec, VideoSource(c["source"], loop=c.get("loop", True)))
    return system


def main():
    ap = argparse.ArgumentParser(description="AEGIS drone detection service")
    ap.add_argument("--sim", action="store_true", help="run on the built-in 3-camera simulation")
    ap.add_argument("--config", help="site config JSON (facility + cameras)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--db", default="aegis_tracks.db")
    a = ap.parse_args()
    if not a.sim and not a.config:
        ap.error("pass --sim or --config path/to/site.json")
    system = system_from_sim(a.db) if a.sim else system_from_config(a.config, a.db)
    threading.Thread(target=system.fusion_loop, daemon=True, name="fusion").start()
    uvicorn.run(build_app(system), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
