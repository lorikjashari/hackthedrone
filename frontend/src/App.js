
import React from 'react';
import { BrowserRouter as Router, Routes, Route, Link } from 'react-router-dom';
import './App.css';
import Controller from './components/controller/Controller';
import Receiver from './components/receiver/Receiver';
import HeroDrone from './components/home/HeroDrone';
import Command from './components/command/Command';
import { Icons } from './utils/Icons';

const heroMetrics = [
  { label: 'Low-latency link', value: '< 50ms' },
  { label: 'LAN-first setup', value: 'QR + WebRTC' },
  { label: 'Device roles', value: 'Phone + PC' },
];

const featureCards = [
  {
    title: 'Controller mode',
    description: 'Turn your phone into a precision flight deck with responsive touch joysticks.',
    icon: Icons.getControllerIcon(28, 28, '#0F172A'),
  },
  {
    title: 'Receiver mode',
    description: 'Render the drone scene on your PC with live telemetry and smooth 3D motion.',
    icon: Icons.getCameraDroneIcon(28, 28, '#0F172A'),
  },
  {
    title: 'Network ready',
    description: 'Use the same Wi-Fi network to keep signaling simple and latency low.',
    icon: Icons.getSignalIcon(28, 28, '#0F172A'),
  },
];

const steps = [
  {
    number: '01',
    title: 'Choose a role',
    description: 'Open Controller on your phone or Receiver on the PC host.',
  },
  {
    number: '02',
    title: 'Pair with QR',
    description: 'Scan the receiver QR code to join the live session instantly.',
  },
  {
    number: '03',
    title: 'Fly the drone',
    description: 'Use the touch joysticks to control throttle, yaw, pitch, and roll.',
  },
];

function Home() {
  return (
    <main className="landing-page">
      <div className="page-noise" />
      <div className="grid-backdrop" />

      <header className="topbar">
        <div className="brand-lockup">
          <div className="brand-mark">{Icons.getDroneIcon(34, 34, '#1D4ED8')}</div>
          <div>
            <span className="brand-name">Drone Flight Simulator</span>
            <span className="brand-tagline">A polished LAN drone control experience</span>
          </div>
        </div>

        <div className="topbar-actions">
          <span className="topbar-pill">
            {Icons.getSignalIcon(14, 14, '#0F766E')}
            WebRTC ready
          </span>
          <a className="topbar-link" href="#how-it-works">
            How it works
          </a>
        </div>
      </header>

      <section className="hero-shell">
        <div className="hero-copy">
          <div className="eyebrow">
            <span className="eyebrow-dot" />
            Designed for fast setup, clean visuals, and touch-first control
          </div>

          <h1 className="hero-title">
            Turn two devices into a <span>flight control system</span>.
          </h1>

          <p className="hero-description">
            Scan a QR code, connect over WebRTC, and move a drone in a cinematic 3D scene.
            The experience is tuned for phones, laptops, and shared screens.
          </p>

          <div className="hero-actions">
            <Link to="/controller" className="primary-action" role="button" aria-label="Open Controller">
              Open Controller
            </Link>
            <Link to="/receiver" className="secondary-action" role="button" aria-label="Open Receiver">
              Open Receiver
            </Link>
            <Link to="/command" className="secondary-action" role="button" aria-label="Open Command">
              Open Command
            </Link>
          </div>

          <div className="hero-metrics">
            {heroMetrics.map((metric) => (
              <article key={metric.label} className="metric-card">
                <span className="metric-value">{metric.value}</span>
                <span className="metric-label">{metric.label}</span>
              </article>
            ))}
          </div>
        </div>

        <div className="hero-visual">
          <div className="visual-orbit visual-orbit-1" />
          <div className="visual-orbit visual-orbit-2" />
          <div className="visual-stage">
            <HeroDrone />
            <div className="scene-caption">
              <strong>Scan, connect, fly.</strong>
            </div>
          </div>
        </div>
      </section>

      <section className="feature-grid" aria-label="Features">
        {featureCards.map((card) => (
          <article key={card.title} className="feature-card">
            <div className="feature-icon">{card.icon}</div>
            <h2>{card.title}</h2>
            <p>{card.description}</p>
          </article>
        ))}
      </section>

      <section className="how-section" id="how-it-works">
        <div className="section-heading">
          <span className="section-kicker">How it works</span>
          <h2>Minimal setup, maximum control.</h2>
          <p>
            The landing page now sells the experience clearly: one device plays the controller,
            the other renders the drone scene.
          </p>
        </div>

        <div className="step-grid">
          {steps.map((step) => (
            <article key={step.number} className="step-card">
              <span className="step-number">{step.number}</span>
              <div>
                <h3>{step.title}</h3>
                <p>{step.description}</p>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="notice-bar">
        <div className="notice-icon">{Icons.getLocationIcon(18, 18, '#0F766E')}</div>
        <div>
          <strong>Pro tip:</strong> keep both devices on the same Wi-Fi network for the best
          controller responsiveness.
        </div>
      </section>
    </main>
  );
}

function App() {
  return (
    <Router>
      <div className="App">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/receiver" element={<Receiver />} />
          <Route path="/controller" element={<Controller />} />
          <Route path="/command" element={<Command />} />
        </Routes>
      </div>
    </Router>
  );
}

export default App;
