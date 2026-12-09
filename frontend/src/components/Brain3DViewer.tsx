'use client';

import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { BrainViewerSkeleton } from '@/components/PageSkeletons';

interface Brain3DViewerProps {
  channels: string[];
  channelPowers: number[];
  isPlaying?: boolean;
  onReady?: () => void;
}

const ELECTRODE_NAMES = [
  'C3', 'C4', 'F3', 'F4', 'F7', 'F8', 'Fp1', 'Fp2',
  'O1', 'O2', 'P3', 'P4', 'T7', 'T8', 'P7', 'P8',
];

// Anatomical 3D spherical scalp positions around normalized MNI cortex
const ELECTRODE_3D_COORDS: Record<
  string,
  { pos: [number, number, number]; color: string }
> = {
  Fp1: { pos: [-0.46, 0.34, 1.15], color: '#0d9488' },
  Fp2: { pos: [0.46, 0.34, 1.15], color: '#0d9488' },
  F7: { pos: [-0.95, 0.28, 0.68], color: '#d97706' },
  F3: { pos: [-0.56, 0.72, 0.66], color: '#0284c7' },
  F4: { pos: [0.56, 0.72, 0.66], color: '#0d9488' },
  F8: { pos: [0.95, 0.28, 0.68], color: '#d97706' },
  T7: { pos: [-1.12, 0.16, 0.02], color: '#d97706' },
  C3: { pos: [-0.62, 0.92, 0.02], color: '#2563eb' },
  C4: { pos: [0.62, 0.92, 0.02], color: '#2563eb' },
  T8: { pos: [1.12, 0.16, 0.02], color: '#d97706' },
  P7: { pos: [-0.95, 0.28, -0.68], color: '#d97706' },
  P3: { pos: [-0.56, 0.74, -0.68], color: '#9333ea' },
  P4: { pos: [0.56, 0.74, -0.68], color: '#9333ea' },
  P8: { pos: [0.95, 0.28, -0.68], color: '#d97706' },
  O1: { pos: [-0.46, 0.34, -1.15], color: '#e11d48' },
  O2: { pos: [0.46, 0.34, -1.15], color: '#e11d48' },
};

function heatColorRGB(t: number): [number, number, number] {
  const v = Math.max(0, Math.min(1, t));
  if (v < 0.33) {
    const k = v / 0.33;
    return [
      (147 + k * (59 - 147)) / 255,
      (197 + k * (130 - 197)) / 255,
      (253 + k * (246 - 253)) / 255,
    ];
  }
  if (v < 0.66) {
    const k = (v - 0.33) / 0.33;
    return [
      (59 + k * (249 - 59)) / 255,
      (130 + k * (168 - 130)) / 255,
      (246 + k * (212 - 246)) / 255,
    ];
  }
  const k = (v - 0.66) / 0.34;
  return [
    (249 + k * (236 - 249)) / 255,
    (168 + k * (72 - 168)) / 255,
    (212 + k * (153 - 212)) / 255,
  ];
}

function createLabelSprite(text: string): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.font = '700 30px Inter, Arial, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.strokeStyle = 'rgba(255,255,255,0.95)';
    ctx.lineWidth = 6;
    ctx.strokeText(text, 64, 32);
    ctx.fillStyle = '#0f172a';
    ctx.fillText(text, 64, 32);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  const mat = new THREE.SpriteMaterial({
    map: tex,
    transparent: true,
    depthTest: false,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(0.32, 0.16, 1);
  return sprite;
}

interface MeshWeightCache {
  mesh: THREE.Mesh;
  weights: Float32Array; // vertexCount * 16 normalized IDW weights
  vertexCount: number;
}

export default function Brain3DViewer({
  channels,
  channelPowers,
  isPlaying = false,
  onReady,
}: Brain3DViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const electrodeMeshesRef = useRef<Record<string, THREE.Mesh>>({});
  const weightCachesRef = useRef<MeshWeightCache[]>([]);
  const isPlayingRef = useRef<boolean>(isPlaying);
  const onReadyRef = useRef(onReady);
  const [loaded, setLoaded] = useState<boolean>(false);

  useEffect(() => {
    isPlayingRef.current = isPlaying;
  }, [isPlaying]);

  useEffect(() => {
    onReadyRef.current = onReady;
  }, [onReady]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = Math.max(200, container.clientWidth);
    const height = Math.max(200, container.clientHeight);

    const scene = new THREE.Scene();

    // Elevated dorsal-3D camera showing the top of the real MNI human brain + 16 electrodes
    const camera = new THREE.PerspectiveCamera(36, width / height, 0.1, 100);
    camera.position.set(0, 3.85, 0.9);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      const raf = window.requestAnimationFrame(() => {
        setLoaded(true);
        onReadyRef.current?.();
      });
      return () => window.cancelAnimationFrame(raf);
    }
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x000000, 0);
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.enablePan = false;
    controls.minDistance = 2.2;
    controls.maxDistance = 6.5;

    scene.add(new THREE.AmbientLight(0xffffff, 0.85));
    const keyLight = new THREE.DirectionalLight(0xfff7f4, 1.35);
    keyLight.position.set(4, 7, 4);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.85);
    rimLight.position.set(-4, -2, -4);
    scene.add(rimLight);

    const rootGroup = new THREE.Group();
    scene.add(rootGroup);

    // 16-channel 10-20 scalp electrode markers & labels
    const nodeGeo = new THREE.SphereGeometry(0.046, 16, 16);
    const electrodeMap: Record<string, THREE.Mesh> = {};
    ELECTRODE_NAMES.forEach((ch) => {
      const cfg = ELECTRODE_3D_COORDS[ch];
      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(cfg.color),
        emissive: new THREE.Color(cfg.color),
        emissiveIntensity: 0.25,
        roughness: 0.25,
      });
      const sphere = new THREE.Mesh(nodeGeo, mat);
      sphere.position.set(cfg.pos[0], cfg.pos[1], cfg.pos[2]);
      rootGroup.add(sphere);
      electrodeMap[ch] = sphere;

      const label = createLabelSprite(ch);
      label.position.set(
        cfg.pos[0] * 1.15,
        cfg.pos[1] * 1.12 + 0.08,
        cfg.pos[2] * 1.15
      );
      rootGroup.add(label);
    });
    electrodeMeshesRef.current = electrodeMap;

    // Load MNI / FreeSurfer real MRI cortical surface (/models/mni_cortex.obj)
    let disposed = false;
    const loader = new OBJLoader();
    loader.load(
      '/models/mni_cortex.obj',
      (obj) => {
        if (disposed) return;

        obj.rotation.x = -Math.PI / 2;
        obj.updateMatrixWorld(true);

        const box = new THREE.Box3().setFromObject(obj);
        const size = new THREE.Vector3();
        const center = new THREE.Vector3();
        box.getSize(size);
        box.getCenter(center);

        const maxDim = Math.max(size.x, size.y, size.z, 1e-4);
        const scale = 2.35 / maxDim;
        obj.scale.multiplyScalar(scale);
        obj.position.sub(center.multiplyScalar(scale));
        obj.updateMatrixWorld(true);

        const caches: MeshWeightCache[] = [];
        const nodeCoords = ELECTRODE_NAMES.map((ch) =>
          new THREE.Vector3(...ELECTRODE_3D_COORDS[ch].pos)
        );
        const v = new THREE.Vector3();

        obj.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            const m = child as THREE.Mesh;
            if (!m.geometry.attributes.normal) {
              m.geometry.computeVertexNormals();
            }
            const posAttr = m.geometry.attributes.position;
            const nVerts = posAttr.count;
            const weights = new Float32Array(nVerts * ELECTRODE_NAMES.length);
            const colors = new Float32Array(nVerts * 3);

            // Precompute normalized IDW weights once for instant live updates
            for (let i = 0; i < nVerts; i++) {
              v.fromBufferAttribute(posAttr, i).applyMatrix4(m.matrixWorld);
              let sum = 0;
              const baseIdx = i * ELECTRODE_NAMES.length;
              for (let k = 0; k < nodeCoords.length; k++) {
                const d2 = v.distanceToSquared(nodeCoords[k]) + 0.22;
                const w = 1 / (d2 * d2);
                weights[baseIdx + k] = w;
                sum += w;
              }
              if (sum > 0) {
                for (let k = 0; k < nodeCoords.length; k++) {
                  weights[baseIdx + k] /= sum;
                }
              }
              colors[i * 3] = 0.92;
              colors[i * 3 + 1] = 0.78;
              colors[i * 3 + 2] = 0.75;
            }

            m.geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
            m.material = new THREE.MeshStandardMaterial({
              vertexColors: true,
              roughness: 0.45,
              metalness: 0.05,
            });
            caches.push({ mesh: m, weights, vertexCount: nVerts });
          }
        });

        weightCachesRef.current = caches;
        rootGroup.add(obj);
        setLoaded(true);
        onReadyRef.current?.();
      },
      undefined,
      () => {
        if (disposed) return;
        setLoaded(true);
        onReadyRef.current?.();
      }
    );

    let animId = 0;
    let interacting = false;
    controls.addEventListener('start', () => {
      interacting = true;
    });
    controls.addEventListener('end', () => {
      interacting = false;
    });

    const animate = () => {
      animId = requestAnimationFrame(animate);
      if (!interacting && isPlayingRef.current) {
        rootGroup.rotation.y += 0.0006;
      }
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const ro = new ResizeObserver(() => {
      if (!container) return;
      const w = Math.max(200, container.clientWidth);
      const h = Math.max(200, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(container);

    return () => {
      disposed = true;
      cancelAnimationFrame(animId);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
      nodeGeo.dispose();
      weightCachesRef.current.forEach((c) => c.mesh.geometry.dispose());
    };
  }, []);

  // Fast <2ms update of cortical heat map & electrode nodes when channelPowers change
  useEffect(() => {
    const maxPow = Math.max(1e-6, ...channelPowers);
    const powerByName: Record<string, number> = {};
    channels.forEach((ch, idx) => {
      const norm = channelPowers[idx] ? Math.min(1, channelPowers[idx] / maxPow) : 0.2;
      powerByName[ch] = norm;
      const mesh = electrodeMeshesRef.current[ch];
      if (mesh) {
        const s = 0.85 + norm * 0.65;
        mesh.scale.set(s, s, s);
        const [r, g, b] = heatColorRGB(norm);
        const mat = mesh.material as THREE.MeshStandardMaterial;
        mat.color.setRGB(r, g, b);
        mat.emissive.setRGB(r, g, b);
        mat.emissiveIntensity = 0.25 + norm * 0.55;
      }
    });

    if (!loaded || weightCachesRef.current.length === 0) return;

    const powersVec = ELECTRODE_NAMES.map((name) => powerByName[name] ?? 0.25);
    const baseR = 0.92;
    const baseG = 0.78;
    const baseB = 0.75;
    const blend = 0.72;

    weightCachesRef.current.forEach(({ mesh, weights, vertexCount }) => {
      const colAttr = mesh.geometry.attributes.color as THREE.BufferAttribute;
      const arr = colAttr.array as Float32Array;
      for (let i = 0; i < vertexCount; i++) {
        const baseIdx = i * 16;
        let p = 0;
        for (let k = 0; k < 16; k++) {
          p += weights[baseIdx + k] * powersVec[k];
        }
        const [hr, hg, hb] = heatColorRGB(p);
        arr[i * 3] = baseR + (hr - baseR) * blend;
        arr[i * 3 + 1] = baseG + (hg - baseG) * blend;
        arr[i * 3 + 2] = baseB + (hb - baseB) * blend;
      }
      colAttr.needsUpdate = true;
    });
  }, [channels, channelPowers, loaded]);

  return (
    <div className="relative w-full h-full min-h-[180px]">
      <div
        ref={containerRef}
        className="w-full h-full cursor-grab active:cursor-grabbing"
      />
      {!loaded && (
        <div className="absolute inset-0 pointer-events-none">
          <BrainViewerSkeleton />
        </div>
      )}
      <div className="pointer-events-none absolute bottom-0.5 left-0.5 text-[10px] text-slate-500">
        Drag to rotate
      </div>
    </div>
  );
}
