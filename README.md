# Hack The Drone

## AEGIS: drone detection & situational awareness

Camera-based system that detects and tracks multiple airborne objects, tells drones from
birds, estimates their position and distance from the facility, and shows them on a live map
with recorded flight paths. Full details and measured results: [detector/README.md](detector/README.md).

**Requirements:** Python 3.11+, Node.js 18+.

**1. Start the detection service** (terminal 1). It runs on port 8000 with three simulated cameras:

```bash
cd detector
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python -m aegis.server --sim
```

(With [uv](https://docs.astral.sh/uv/): `uv venv && uv pip install -e .` instead of the two middle lines.)

**2. Start the dashboard** (terminal 2):

```bash
cd frontend
npm install
npm start
```

**3. Open the dashboard** at <http://localhost:3001/command>.

To use real cameras, video files or RTSP streams instead of the simulator, copy
`detector/config/site.example.json` to `detector/config/site.json`, fill in each camera's
position, heading and lens FOV, and run `.venv/bin/python -m aegis.server --config config/site.json`.

---

## Original project: phone-controlled drone simulator

A LAN-first drone control demo. The **PC renders the 3D scene** (Receiver mode) and a
**phone becomes the flight controller** (Controller mode). Pairing uses a QR code;
signaling and control relay run through a small Node/Express + WebSocket server, and
the live control link uses WebRTC.

## Requirements

- Node.js 18+ and npm (tested with Node 26)
- PC and phone on the **same Wi-Fi** (not guest Wi-Fi / AP-isolated network)
- A modern browser with WebRTC support
- Phone camera permission for QR scanning (camera access requires HTTPS)

## Quick start

One command installs missing dependencies and starts both servers.

Linux / macOS:

```bash
./dev-start.sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File .\dev-start.ps1
```

You can also double-click `start-all.bat` on Windows.

The launcher starts:

| Service | Address | Purpose |
| --- | --- | --- |
| Backend | `http://localhost:3000` | WebSocket signaling, QR API, logs |
| Frontend | `https://localhost:3001` | React app + proxy to backend |

Open the frontend on the PC at `https://localhost:3001`. The launcher also prints the
PC's LAN IP, for example:

```text
Frontend: https://192.168.1.186:3001
```

Use that LAN URL on the phone. Press `Ctrl+C` in the launcher terminal to stop both
servers. The development TLS certificate is self-signed, so accept the browser warning.

> Do not pair the phone using `localhost` — from the phone, `localhost` means the phone
> itself. The QR code must contain the PC's LAN IP.

## Pair the phone

1. On the PC, open `https://<PC-LAN-IP>:3001` and choose **Open Receiver**.
2. Note the room (default `A`) and scan the displayed QR code with the phone.
3. Alternatively, open `https://<PC-LAN-IP>:3001/controller?room=A` directly on the phone.
4. Allow camera access and accept the certificate warning.

The QR code encodes a signaling URL like `wss://<PC-LAN-IP>:3001/signaling`.

## Linux firewall (UFW)

If the phone cannot reach the PC, allow the local subnet through UFW. Replace
`192.168.1.0/24` with your own subnet if needed:

```bash
sudo ufw allow from 192.168.1.0/24 to any port 3001 proto tcp
sudo ufw allow from 192.168.1.0/24 to any port 3000 proto tcp
sudo ufw reload
```

Also make sure the router does not have **client/AP isolation** enabled.

## Run manually

In two separate terminals:

```bash
cd backend
npm ci
npm start
```

```bash
cd frontend
npm ci
npm run start:https
```

Useful frontend scripts:

- `npm start` — HTTP/HTTPS dev server on port 3001
- `npm run start:https` — LAN-friendly HTTPS dev server (used by the launcher)
- `npm run build` — production build into `frontend/build`

## Optional environment variables

Backend — create `backend/.env` if needed:

```env
PORT=3000
NODE_ENV=development
ALLOWED_ORIGINS=http://localhost:3001,http://localhost:3002
```

Frontend — create `frontend/.env` if deploying against a hosted backend:

```env
REACT_APP_WEBHOOK_URL=https://your-backend.example.com
# or
REACT_APP_BACKEND_URL=https://your-backend.example.com
```

For local development, leave these unset so the app uses the LAN proxy on port 3001.

## Project layout

```text
backend/    Express + WebSocket signaling, QR API, in-memory logs
frontend/   React app, Three.js receiver scene, phone controller UI
tools/      GLTF model validation helper
dev-start.sh / dev-start.ps1 / start-all.bat   one-command launchers
```

## Troubleshooting

- **Phone shows a certificate warning** — expected with the self-signed dev cert; choose
  "Advanced" → "Proceed".
- **`ERR_CONNECTION_REFUSED` / timeout on phone** — check UFW rules, same Wi-Fi, and
  that you used the LAN IP rather than `localhost`.
- **Camera does not open** — camera APIs require HTTPS; use `start:https`.
- **QR scans but devices do not connect** — confirm both devices are on the same
  network and the QR contains `wss://<PC-LAN-IP>:3001/signaling`.
