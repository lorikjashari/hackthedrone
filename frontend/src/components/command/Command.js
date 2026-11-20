import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import './Command.css';

// Backend base: same-origin proxy by default (see setupProxy.js), override for remote deployments.
const API = process.env.REACT_APP_AEGIS_URL || '/aegis';
const wsUrl = (path) => {
  if (API.startsWith('http')) return API.replace(/^http/, 'ws') + path;
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
  return `${proto}://${window.location.host}${API}${path}`;
};

const LABEL_COLOR = { drone: '#ef4444', unknown: '#f59e0b', bird: '#22c55e' };
const THREAT_ORDER = { critical: 0, high: 1, elevated: 2, monitor: 3, none: 4 };
const FOV_RANGE_M = 1500;

// metres -> lat/lon offset (local tangent plane; fine over a few km)
function offset(lat, lon, bearingDeg, dist) {
  const b = (bearingDeg * Math.PI) / 180;
  const dN = Math.cos(b) * dist;
  const dE = Math.sin(b) * dist;
  return [lat + dN / 111320, lon + dE / (111320 * Math.cos((lat * Math.PI) / 180))];
}
function bearingBetween(a, b) {
  const dN = (b[0] - a[0]) * 111320;
  const dE = (b[1] - a[1]) * 111320 * Math.cos((a[0] * Math.PI) / 180);
  return (Math.atan2(dE, dN) * 180) / Math.PI;
}

function arrowIcon(track, selected) {
  const color = LABEL_COLOR[track.label] || '#94a3b8';
  const size = track.label === 'drone' ? 30 : 22;
  const ring = selected ? `<circle cx="16" cy="16" r="14" fill="none" stroke="#fff" stroke-width="2" />` : '';
  const pulse = track.threat === 'critical' || track.threat === 'high' ? 'cmd-pulse' : '';
  const shape =
    track.label === 'bird'
      ? `<path d="M6 17 Q11 11 16 16 Q21 11 26 17" fill="none" stroke="${color}" stroke-width="3" stroke-linecap="round"/>`
      : `<g transform="rotate(${track.speed_mps > 1 ? track.heading_deg : 0} 16 16)">
           <path d="M16 3 L25 26 L16 21 L7 26 Z" fill="${color}" stroke="#0b1220" stroke-width="1.5"/>
         </g>`;
  return L.divIcon({
    className: `cmd-track-icon ${pulse}`,
    html: `<svg width="${size}" height="${size}" viewBox="0 0 32 32">${ring}${shape}</svg>`,
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2],
  });
}

function fmtEta(s) {
  if (s == null) return '—';
  if (s < 60) return `${Math.round(s)} s`;
  return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
}

export default function Command() {
  const mapEl = useRef(null);
  const map = useRef(null);
  const layers = useRef({ tracks: new Map(), history: null });
  const camerasRef = useRef({});
  const selectedRef = useRef(null);
  const [config, setConfig] = useState(null);
  const [snap, setSnap] = useState({ tracks: [], cameras: [], stats: {}, alerts: [] });
  const [connected, setConnected] = useState(false);
  const [selected, setSelected] = useState(null);
  const [history, setHistory] = useState([]);
  const [showBirds, setShowBirds] = useState(true);
  const [feedsOpen, setFeedsOpen] = useState(true);
  const [error, setError] = useState(null);

  // ---- map setup -------------------------------------------------------
  useEffect(() => {
    let cancelled = false;
    fetch(`${API}/api/config`)
      .then((r) => {
        if (!r.ok) throw new Error(`backend returned ${r.status}`);
        return r.json();
      })
      .then((cfg) => {
        if (cancelled) return;
        setConfig(cfg);
        const f = cfg.facility;
        const m = L.map(mapEl.current, { zoomControl: false, attributionControl: true }).setView(
          [f.lat, f.lon],
          15,
        );
        L.control.zoom({ position: 'bottomright' }).addTo(m);
        const sat = L.tileLayer(
          'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
          { maxZoom: 19, attribution: 'Imagery © Esri' },
        );
        const dark = L.tileLayer(
          'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',
          { maxZoom: 16, attribution: 'Tiles © Esri' },
        );
        dark.addTo(m);
        L.control.layers({ Tactical: dark, Satellite: sat }, null, { position: 'bottomright' }).addTo(m);

        L.circle([f.lat, f.lon], {
          radius: f.outer_radius_m,
          color: '#f59e0b',
          weight: 1.5,
          dashArray: '6 6',
          fillOpacity: 0.03,
        })
          .bindTooltip(`Outer zone ${f.outer_radius_m} m`)
          .addTo(m);
        L.circle([f.lat, f.lon], {
          radius: f.inner_radius_m,
          color: '#ef4444',
          weight: 2,
          fillOpacity: 0.06,
        })
          .bindTooltip(`Inner zone ${f.inner_radius_m} m`)
          .addTo(m);
        L.marker([f.lat, f.lon], {
          icon: L.divIcon({
            className: 'cmd-facility',
            html: '<div class="cmd-facility-dot"></div>',
            iconSize: [18, 18],
            iconAnchor: [9, 9],
          }),
        })
          .bindTooltip(f.name, { permanent: true, direction: 'right', className: 'cmd-label' })
          .addTo(m);
        map.current = m;
        drawCameras(cfg.cameras);
      })
      .catch((e) => setError(`Cannot reach the detection service (${e.message}). Start it with: python -m aegis.server --sim`));
    return () => {
      cancelled = true;
      if (map.current) map.current.remove();
      map.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const drawCameras = useCallback((cams) => {
    const m = map.current;
    if (!m) return;
    for (const c of cams) {
      const key = `${c.id}:${c.lat}:${c.lon}:${c.heading_deg}:${c.hfov_deg}`;
      const prev = camerasRef.current[c.id];
      if (prev && prev.key === key) continue;
      if (prev) prev.group.remove();
      const pts = [[c.lat, c.lon]];
      for (let a = -c.hfov_deg / 2; a <= c.hfov_deg / 2 + 0.01; a += c.hfov_deg / 12) {
        pts.push(offset(c.lat, c.lon, c.heading_deg + a, FOV_RANGE_M));
      }
      const group = L.layerGroup([
        L.polygon(pts, { color: '#38bdf8', weight: 1, fillOpacity: 0.07, interactive: false }),
        L.circleMarker([c.lat, c.lon], { radius: 6, color: '#0b1220', weight: 2, fillColor: '#38bdf8', fillOpacity: 1 })
          .bindTooltip(`${c.id} · ${c.hfov_deg}° FOV`, { direction: 'top' }),
      ]).addTo(m);
      camerasRef.current[c.id] = { key, group, cam: c };
    }
  }, []);

  // ---- live feed --------------------------------------------------------
  useEffect(() => {
    let ws;
    let retry;
    let lastRender = 0;
    let pending = null;
    const connect = () => {
      ws = new WebSocket(wsUrl('/ws'));
      ws.onopen = () => setConnected(true);
      ws.onclose = () => {
        setConnected(false);
        retry = setTimeout(connect, 1500);
      };
      ws.onerror = () => ws.close();
      ws.onmessage = (ev) => {
        const s = JSON.parse(ev.data);
        updateMap(s);
        pending = s;
        const now = performance.now();
        if (now - lastRender > 250) {
          lastRender = now;
          setSnap(pending);
        }
      };
    };
    connect();
    return () => {
      clearTimeout(retry);
      if (ws) {
        ws.onclose = null;
        ws.close();
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const showBirdsRef = useRef(showBirds);
  useEffect(() => {
    showBirdsRef.current = showBirds;
  }, [showBirds]);

  const updateMap = useCallback((s) => {
    const m = map.current;
    if (!m) return;
    drawCameras(s.cameras || []);
    const live = layers.current.tracks;
    const seen = new Set();
    for (const t of s.tracks) {
      if (t.label === 'bird' && !showBirdsRef.current) continue;
      seen.add(t.id);
      const color = LABEL_COLOR[t.label] || '#94a3b8';
      const pos = [t.lat, t.lon];
      let L_ = live.get(t.id);
      if (!L_) {
        const trail = L.polyline([], { color, weight: 2, opacity: 0.85 }).addTo(m);
        const pred = L.polyline([], { color, weight: 1.5, dashArray: '4 6', opacity: 0.8 }).addTo(m);
        const unc = L.polyline([], { color, weight: 6, opacity: 0.25, lineCap: 'round' }).addTo(m);
        const uncCircle = L.circle(pos, { radius: 5, color, weight: 1, fillOpacity: 0.12 }).addTo(m);
        const marker = L.marker(pos, { icon: arrowIcon(t, false), zIndexOffset: 1000 }).addTo(m);
        marker.on('click', () => setSelected(t.id));
        marker.bindTooltip('', { direction: 'right', offset: [12, 0], className: 'cmd-label' });
        L_ = { trail, pred, unc, uncCircle, marker, iconKey: '' };
        live.set(t.id, L_);
      }
      const sel = selectedRef.current === t.id;
      const iconKey = `${t.label}:${t.threat}:${Math.round(t.heading_deg / 10)}:${sel}`;
      if (iconKey !== L_.iconKey) {
        L_.marker.setIcon(arrowIcon(t, sel));
        L_.iconKey = iconKey;
      }
      L_.marker.setLatLng(pos);
      L_.marker.setTooltipContent(
        `#${t.id} ${t.label.toUpperCase()} ${(t.p_drone * 100).toFixed(0)}% · ${t.distance_m.toFixed(0)} m · ${t.alt_m.toFixed(0)} m alt`,
      );
      L_.trail.setStyle({ color });
      L_.trail.setLatLngs(t.trail.map((p) => [p[0], p[1]]));
      L_.pred.setStyle({ color });
      L_.pred.setLatLngs(t.speed_mps > 1 ? [pos, ...t.predicted] : []);
      // Honest uncertainty: a single camera measures bearing well and range poorly, so show
      // a range segment along its line of sight; triangulated fixes get a small circle.
      const cam = t.cameras && t.cameras.length === 1 && camerasRef.current[t.cameras[0]];
      if (t.method === 'monocular' && cam) {
        const c = cam.cam;
        const brg = bearingBetween([c.lat, c.lon], pos);
        L_.unc.setLatLngs([offset(t.lat, t.lon, brg, -t.uncertainty_m), offset(t.lat, t.lon, brg, t.uncertainty_m)]);
        L_.unc.setStyle({ color });
        L_.uncCircle.setRadius(0.1).setStyle({ opacity: 0, fillOpacity: 0 });
      } else {
        L_.unc.setLatLngs([]);
        L_.uncCircle.setLatLng(pos).setRadius(Math.max(3, t.uncertainty_m)).setStyle({ color, opacity: 0.6, fillOpacity: 0.12 });
      }
    }
    for (const [id, L_] of live) {
      if (!seen.has(id)) {
        Object.values(L_).forEach((x) => x && x.remove && x.remove());
        live.delete(id);
      }
    }
  }, [drawCameras]);

  // ---- selection + history -------------------------------------------------
  useEffect(() => {
    selectedRef.current = selected;
    const m = map.current;
    if (layers.current.history) {
      layers.current.history.remove();
      layers.current.history = null;
    }
    setHistory([]);
    if (selected == null || !m) return;
    let cancelled = false;
    const load = () =>
      fetch(`${API}/api/tracks/${selected}`)
        .then((r) => (r.ok ? r.json() : { points: [] }))
        .then((d) => {
          if (cancelled) return;
          setHistory(d.points || []);
          if (layers.current.history) layers.current.history.remove();
          layers.current.history = L.polyline(
            (d.points || []).map((p) => [p.lat, p.lon]),
            { color: '#e2e8f0', weight: 1.5, dashArray: '2 5', opacity: 0.9 },
          ).addTo(m);
        });
    load();
    const id = setInterval(load, 3000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [selected]);

  const tracks = useMemo(() => {
    const t = snap.tracks.filter((x) => showBirds || x.label !== 'bird');
    return t.sort(
      (a, b) => (THREAT_ORDER[a.threat] ?? 9) - (THREAT_ORDER[b.threat] ?? 9) || a.distance_m - b.distance_m,
    );
  }, [snap, showBirds]);
  const sel = snap.tracks.find((t) => t.id === selected);
  const topThreat = tracks.length ? tracks[0].threat : 'none';

  const focus = (t) => {
    setSelected(t.id);
    if (map.current) map.current.panTo([t.lat, t.lon], { animate: true });
  };

  return (
    <div className="cmd-root">
      <div className="cmd-map" ref={mapEl} />

      <header className={`cmd-top threat-${topThreat}`}>
        <div className="cmd-brand">
          <span className="cmd-logo">◈</span>
          <div>
            <strong>AEGIS</strong>
            <span>{config ? config.facility.name : 'Airspace awareness'}</span>
          </div>
        </div>
        <div className="cmd-kpis">
          <Kpi label="Drones" value={snap.stats.drones ?? 0} tone="red" />
          <Kpi label="Unverified" value={snap.stats.unknown ?? 0} tone="amber" />
          <Kpi label="Birds" value={snap.stats.birds ?? 0} tone="green" />
          <Kpi label="Peak simultaneous" value={snap.stats.max_simultaneous_drones ?? 0} />
          <Kpi label="Cameras" value={`${snap.cameras.filter((c) => c.status === 'live').length}/${snap.cameras.length}`} />
        </div>
        <div className="cmd-actions">
          <label className="cmd-toggle">
            <input type="checkbox" checked={showBirds} onChange={(e) => setShowBirds(e.target.checked)} />
            Show birds
          </label>
          <a className="cmd-btn" href={`${API}/api/export.geojson`}>
            Export tracks
          </a>
          <span className={`cmd-link ${connected ? 'ok' : 'down'}`}>{connected ? 'LIVE' : 'OFFLINE'}</span>
        </div>
      </header>

      {error && <div className="cmd-error">{error}</div>}

      <aside className="cmd-side">
        <section className="cmd-panel">
          <h3>Alerts</h3>
          <ul className="cmd-alerts">
            {snap.alerts.length === 0 && <li className="cmd-empty">No alerts</li>}
            {snap.alerts.slice(0, 6).map((a, i) => (
              <li key={`${a.time}-${i}`} className={`lvl-${a.level}`} onClick={() => setSelected(a.track_id)}>
                <span>{new Date(a.time * 1000).toLocaleTimeString()}</span>
                {a.text}
              </li>
            ))}
          </ul>
        </section>

        <section className="cmd-panel grow">
          <h3>
            Tracks <small>{tracks.length} active</small>
          </h3>
          <div className="cmd-table">
            <div className="cmd-row head">
              <span>ID</span>
              <span>Class</span>
              <span>Dist</span>
              <span>Alt</span>
              <span>Speed</span>
              <span>ETA</span>
            </div>
            {tracks.map((t) => (
              <div
                key={t.id}
                className={`cmd-row ${t.id === selected ? 'sel' : ''} threat-${t.threat}`}
                onClick={() => focus(t)}
              >
                <span>#{t.id}</span>
                <span className={`tag ${t.label}`}>
                  {t.label} {(t.p_drone * 100).toFixed(0)}%
                </span>
                <span>{t.distance_m.toFixed(0)} m</span>
                <span>{t.alt_m.toFixed(0)} m</span>
                <span>{t.speed_mps.toFixed(0)} m/s</span>
                <span>{t.label === 'bird' ? '' : fmtEta(t.eta_s)}</span>
              </div>
            ))}
          </div>
        </section>

        {sel && (
          <section className="cmd-panel detail">
            <h3>
              Track #{sel.id} <button onClick={() => setSelected(null)}>×</button>
            </h3>
            <div className={`cmd-verdict ${sel.label}`}>
              <strong>{sel.label.toUpperCase()}</strong>
              <div className="bar">
                <div style={{ width: `${sel.p_drone * 100}%` }} />
              </div>
              <span>P(drone) {(sel.p_drone * 100).toFixed(0)}%</span>
            </div>
            <div className="cmd-why">
              <span>Why</span>
              <ul>
                {(sel.reasons.length ? sel.reasons : ['gathering evidence']).map((r) => (
                  <li key={r}>{r}</li>
                ))}
              </ul>
            </div>
            <dl className="cmd-facts">
              <dt>Threat</dt>
              <dd className={`threat-txt-${sel.threat}`}>{sel.threat}</dd>
              <dt>Position</dt>
              <dd>
                {sel.lat.toFixed(5)}, {sel.lon.toFixed(5)}
              </dd>
              <dt>Range / bearing</dt>
              <dd>
                {sel.distance_m.toFixed(0)} m @ {sel.bearing_deg.toFixed(0)}°
              </dd>
              <dt>Altitude</dt>
              <dd>
                {sel.alt_m.toFixed(0)} m (climb {sel.climb_mps.toFixed(1)} m/s)
              </dd>
              <dt>Velocity</dt>
              <dd>
                {sel.speed_mps.toFixed(1)} m/s → {sel.heading_deg.toFixed(0)}°, closing {sel.closing_mps.toFixed(1)} m/s
              </dd>
              <dt>Fix</dt>
              <dd>
                {sel.method} ± {sel.uncertainty_m.toFixed(0)} m · {sel.cameras.join(', ')}
              </dd>
              <dt>Recorded</dt>
              <dd>{history.length} points · {history.length ? Math.round(history[history.length - 1].t - history[0].t) : 0} s</dd>
            </dl>
          </section>
        )}
      </aside>

      <footer className={`cmd-feeds ${feedsOpen ? '' : 'closed'}`}>
        <button className="cmd-feeds-toggle" onClick={() => setFeedsOpen(!feedsOpen)}>
          {feedsOpen ? 'Hide cameras ▾' : 'Show cameras ▴'}
        </button>
        {feedsOpen &&
          snap.cameras.map((c) => (
            <figure key={c.id}>
              <img src={`${API}/video/${c.id}`} alt={`${c.id} live`} />
              <figcaption>
                <b>{c.id}</b> {c.status} · {c.fps} fps · {c.tracks} tracks
              </figcaption>
            </figure>
          ))}
      </footer>
    </div>
  );
}

function Kpi({ label, value, tone }) {
  return (
    <div className={`cmd-kpi ${tone || ''}`}>
      <strong>{value}</strong>
      <span>{label}</span>
    </div>
  );
}
