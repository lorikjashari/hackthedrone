# AEGIS: camera-based drone detection & situational awareness

Low-cost cameras (IP cams, webcams, even phones) watch the airspace around a facility.
AEGIS detects and tracks every airborne object, separates drones from birds, puts each drone
on a live map with position, altitude, speed and ETA, and records every flight path.

```
cameras ─▶ per-camera pipeline ─────────────────────────────▶ fusion ─────────▶ live map
           motion + spot detection → tracker → classifier       triangulation     WebSocket, MJPEG,
           (sky mask, clutter map, hover re-acquisition)        3-D tracker       SQLite history, GeoJSON
```

## Run it

Requires Python 3.11+ and Node.js 18+.

```bash
cd detector
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'               # or: uv venv && uv pip install -e '.[dev]'
.venv/bin/python -m aegis.server --sim          # port 8000: 3 simulated cameras, 6 drones, 6 birds
```

In a second terminal, start the dashboard:

```bash
cd frontend
npm install
npm start
```

Open <http://localhost:3001/command>. The frontend reaches the service through the `/aegis`
dev proxy (see `frontend/src/setupProxy.js`), so the service must run on port 8000.

Real cameras, video files or RTSP streams: copy `config/site.example.json`, set each camera's
position, compass heading, tilt and lens field of view, then run:

```bash
.venv/bin/python -m aegis.server --config config/site.json
```

A phone can join as a camera by opening a WebSocket to `/ws/camera/{id}`, sending a JSON `hello`
with its pose (lat, lon, heading_deg, pitch_deg, hfov_deg) and then streaming JPEG frames.

Score the whole pipeline against ground truth:

```bash
.venv/bin/python -m aegis.eval --duration 60 --seed 11
```

## The hard problems, and how each is solved

| Problem | Why naive systems fail | What AEGIS does |
|---|---|---|
| **Targets are tiny** (2–5 px at 300–500 m) | A CNN resizes the frame to 640 px and the drone vanishes | Full-resolution **motion channel** (camera-motion-compensated three-frame difference) plus a **spot channel** (ring-contrast test: a pixel counts only if it differs from *every* pixel around it, which cloud edges and noise don't) |
| **Hovering drones** | Motion detectors lose anything that stops moving | The spot channel needs no motion; confirmed tracks are protected from clutter learning and can re-acquire by template for ≤1 s |
| **Clutter**: trees, flags, camera shake | Thousands of false blobs on the horizon | Automatic **sky segmentation**, a learned **clutter map**, and a gate on the re-detection step that stops dead tracks from wandering on as zombies |
| **Drone vs bird** | One frame of 3 px holds no shape information | Evidence collected over 2 s windows: **wingbeat seen as body heave** (spectral SNR of the centroid's vertical motion), hovering, path roughness, stop-and-go. Log-likelihood accumulates like an SPRT, and every decision **explains itself** |
| **Distance** | One camera can't measure range | **Multi-camera triangulation** (≈1 m median error); with one camera, range from apparent size, *displayed honestly as a bearing line with a range segment* |
| **Ghost targets** in multi-camera fusion | Unrelated rays cross and create phantom drones | A ray pair must intersect for 3 consecutive steps; camera tracks are bound to world tracks with sticky identity |
| **Proof** | Demos prove nothing | `aegis.eval` scores every stage against simulator ground truth |

## Measured results

Held-out simulation (seed 11, not used for fitting): 60 s, 3 cameras at 1280×720, 6 drones and 6 birds.

| Metric | Result |
|---|---|
| False camera tracks (clutter, noise, horizon) | **0** |
| Detection rate at 200 m / 300 m / 400 m (720p, 30° lens) | 98% / 82% / 33% |
| Triangulated 3-D position error | **median 1.0 m**, p90 67 m |
| Single-camera position error | median 69 m (range-from-size is inherently ±50%) |
| Camera-track classification | drones 10/13 correct (0 called bird), birds 8/12 correct |
| World IDs per drone over 60 s (1 = perfect) | 1, 1, 2, 3, 4 (one far drone never resolved) |
| Peak simultaneous confirmed drones | 4 of 6 |
| World-level false drone alarms | 7 (6 are gliding birds) |

Classifier weights were fitted on seed 7 (leave-one-object-out window AUC 0.84) and scored
on seed 11. **Every number above comes from simulation.** The pipeline must be re-validated on
real footage (for example the public Drone-vs-Bird and Anti-UAV datasets) before anyone trusts it.

## Optics decide range: pixels on target

Detection needs about 2 px on target and comfortable classification about 4 px (35 cm drone):

| Camera | Lens HFOV | px @ 300 m | Detect to | Classify to |
|---|---|---|---|---|
| 720p | 30° | 2.8 | ~420 m | ~210 m |
| 1080p | 30° | 4.2 | ~630 m | ~310 m |
| 4K | 30° | 8.4 | ~1250 m | ~630 m |
| 4K | 15° | 17.0 | ~2550 m | ~1280 m |

Narrow lenses see further but cover less sky, so a site needs more of them. That is the
cost/coverage trade the planner should make explicit.

## Known limitations

- Drones below the horizon, flying against trees or buildings, are not searched for (sky mask).
- Gliding birds are the hardest case. A wingbeat is near-proof of a bird, but its absence is not proof of a drone.
- Wingbeat analysis needs at least 15 fps. Below that the classifier falls back to motion cues only.
- Single-camera range assumes a typical drone size, so large or small drones are mis-ranged. Use two or more overlapping cameras.
- Cameras need a known position and heading. Phone compasses are only accurate to about 5–10°, which limits phone triangulation.
- Daylight only. There is no thermal channel.

## Layout

```
aegis/motion.py    motion + spot detection, sub-pixel photometry, clutter map
aegis/skymask.py   automatic sky segmentation
aegis/tracker.py   Kalman + Hungarian multi-target tracker (2-D and 3-D)
aegis/classify.py  windowed, explainable drone/bird/clutter evidence model
aegis/camera.py    per-camera pipeline and hover re-acquisition
aegis/geo.py       camera model, rays, range, triangulation, ENU <-> lat/lon
aegis/fusion.py    multi-camera fusion, ghost suppression, threat/ETA
aegis/sim.py       3-D scenario renderer with ground truth
aegis/eval.py      end-to-end scoring
aegis/server.py    live service (REST, WebSocket, MJPEG, SQLite, GeoJSON)
```
