import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';

const makeRotor = (offsetX, offsetZ) => {
  const rotor = new THREE.Group();

  const arm = new THREE.Mesh(
    new THREE.BoxGeometry(0.86, 0.06, 0.06),
    new THREE.MeshStandardMaterial({ color: '#0f172a', roughness: 0.35, metalness: 0.35 })
  );
  arm.rotation.z = offsetZ === 0 ? Math.PI / 2 : 0;
  rotor.add(arm);

  const hub = new THREE.Mesh(
    new THREE.CylinderGeometry(0.08, 0.08, 0.08, 16),
    new THREE.MeshStandardMaterial({ color: '#1d4ed8', roughness: 0.2, metalness: 0.55 })
  );
  hub.position.set(offsetX * 0.45, 0, offsetZ * 0.45);
  rotor.add(hub);

  const propeller = new THREE.Mesh(
    new THREE.BoxGeometry(0.54, 0.02, 0.08),
    new THREE.MeshStandardMaterial({
      color: '#dbeafe',
      roughness: 0.16,
      metalness: 0.1,
      transparent: true,
      opacity: 0.85,
    })
  );
  propeller.position.set(offsetX * 0.45, 0.06, offsetZ * 0.45);
  rotor.add(propeller);

  rotor.position.set(offsetX * 0.78, 0.24, offsetZ * 0.78);
  return rotor;
};

const HeroDrone = () => {
  const mountRef = useRef(null);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) {
      return undefined;
    }

    const scene = new THREE.Scene();
    scene.fog = new THREE.Fog(0xf5f1ea, 6, 18);

    const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
    camera.position.set(0, 2.35, 7.6);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x000000, 0);
    mount.appendChild(renderer.domElement);

    const ambient = new THREE.AmbientLight(0xffffff, 1.8);
    const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
    keyLight.position.set(4, 6, 5);
    const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.85);
    fillLight.position.set(-4, 1, 3);
    scene.add(ambient, keyLight, fillLight);

    const drone = new THREE.Group();
    drone.position.y = 1.08;
    drone.scale.setScalar(0.86);

    const frame = new THREE.Mesh(
      new THREE.TorusGeometry(0.88, 0.07, 10, 36),
      new THREE.MeshStandardMaterial({ color: '#1d4ed8', roughness: 0.2, metalness: 0.5 })
    );
    frame.rotation.x = Math.PI / 2;
    drone.add(frame);

    const body = new THREE.Mesh(
      new THREE.CylinderGeometry(0.26, 0.36, 1.56, 8),
      new THREE.MeshStandardMaterial({ color: '#dbeafe', roughness: 0.32, metalness: 0.22 })
    );
    body.rotation.z = Math.PI / 2;
    drone.add(body);

    const cockpit = new THREE.Mesh(
      new THREE.SphereGeometry(0.36, 24, 16),
      new THREE.MeshStandardMaterial({ color: '#0f172a', roughness: 0.15, metalness: 0.58, transparent: true, opacity: 0.9 })
    );
    cockpit.scale.set(1, 0.78, 1.08);
    drone.add(cockpit);

    const tail = new THREE.Mesh(
      new THREE.BoxGeometry(0.48, 0.16, 0.16),
      new THREE.MeshStandardMaterial({ color: '#93c5fd', roughness: 0.42, metalness: 0.2 })
    );
    tail.position.set(-1.04, 0, 0);
    tail.rotation.z = Math.PI / 8;
    drone.add(tail);

    drone.add(makeRotor(1, 1));
    drone.add(makeRotor(1, -1));
    drone.add(makeRotor(-1, 1));
    drone.add(makeRotor(-1, -1));

    const glowRing = new THREE.Mesh(
      new THREE.TorusGeometry(1.28, 0.03, 8, 56),
      new THREE.MeshStandardMaterial({
        color: '#14b8a6',
        roughness: 0.2,
        metalness: 0.15,
        transparent: true,
        opacity: 0.38,
      })
    );
    glowRing.rotation.x = Math.PI / 2;
    glowRing.position.y = -0.62;
    drone.add(glowRing);

    scene.add(drone);

    const resize = () => {
      const width = mount.clientWidth || 1;
      const height = mount.clientHeight || 1;
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height, false);
    };

    resize();

    const clock = new THREE.Clock();
    let frameId = 0;

    const prefersReduced = typeof window !== 'undefined' && window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const animate = () => {
      const elapsed = clock.getElapsedTime();
      drone.rotation.y = elapsed * 0.62;
      drone.rotation.z = Math.sin(elapsed * 0.8) * 0.05;
      drone.position.y = 1.08 + Math.sin(elapsed * 1.4) * 0.04;

      drone.children.slice(4, 8).forEach((rotor, index) => {
        const propeller = rotor.children[2];
        if (propeller) {
          propeller.rotation.y = elapsed * 24 * (index % 2 === 0 ? 1 : -1);
        }
      });

      renderer.render(scene, camera);
      frameId = window.requestAnimationFrame(animate);
    };

    if (prefersReduced) {
      // render a single static frame for reduced-motion users
      renderer.render(scene, camera);
    } else {
      animate();
      window.addEventListener('resize', resize);
    }

    return () => {
      window.cancelAnimationFrame(frameId);
      window.removeEventListener('resize', resize);
      if (mount.contains(renderer.domElement)) {
        mount.removeChild(renderer.domElement);
      }
      scene.traverse((object) => {
        if (object.geometry) {
          object.geometry.dispose();
        }
        if (object.material) {
          if (Array.isArray(object.material)) {
            object.material.forEach((material) => material.dispose());
          } else {
            object.material.dispose();
          }
        }
      });
      renderer.dispose();
    };
  }, []);

  return (
    <div className="hero-drone-shell" aria-hidden="true">
      <div className="hero-drone-glow" />
      <div className="hero-drone-canvas" ref={mountRef} />
    </div>
  );
};

export default HeroDrone;