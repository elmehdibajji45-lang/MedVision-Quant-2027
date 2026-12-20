"use client";

import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { Box, RotateCw, Layers } from "lucide-react";
import type { MeshResponse } from "@/lib/api";

interface Mesh3DViewportProps {
  mesh: MeshResponse | null;
  loading?: boolean;
  modality?: string;
  onExtractMesh?: () => void;
}

export default function Mesh3DViewport({ mesh, loading, modality, onExtractMesh }: Mesh3DViewportProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [wireframe, setWireframe] = useState(false);
  const [autoSpin, setAutoSpin] = useState(true);
  const wireframeRef = useRef(wireframe);
  const autoSpinRef = useRef(autoSpin);

  useEffect(() => {
    wireframeRef.current = wireframe;
  }, [wireframe]);

  useEffect(() => {
    autoSpinRef.current = autoSpin;
  }, [autoSpin]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !mesh) return;

    const width = el.clientWidth || 380;
    const height = el.clientHeight || 280;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x060a12);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 2000);
    camera.position.set(0, 0, 120);

    let renderer: THREE.WebGLRenderer | null = null;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    } catch {
      // Fallback 2D projected wireframe canvas if headless/VM browser lacks WebGL
      const cv = document.createElement("canvas");
      cv.width = width;
      cv.height = height;
      cv.className = "h-full w-full";
      el.innerHTML = "";
      el.appendChild(cv);
      const ctx = cv.getContext("2d");
      if (ctx) {
        ctx.fillStyle = "#060A12";
        ctx.fillRect(0, 0, width, height);
        ctx.strokeStyle = modality === "CT" ? "#cbd5e1" : "#ef4444";
        ctx.lineWidth = 0.7;
        const verts = mesh.preview.vertices;
        const faces = mesh.preview.faces;
        let maxR = 1;
        for (let i = 0; i < verts.length; i += 3) {
          maxR = Math.max(maxR, Math.hypot(verts[i], verts[i + 1], verts[i + 2]));
        }
        const scale = (Math.min(width, height) * 0.38) / maxR;
        ctx.beginPath();
        for (let f = 0; f < faces.length; f += 9) {
          const i0 = faces[f] * 3;
          const i1 = faces[f + 1] * 3;
          const i2 = faces[f + 2] * 3;
          if (i2 + 2 >= verts.length) continue;
          const x0 = width / 2 + verts[i0] * scale;
          const y0 = height / 2 - verts[i0 + 1] * scale;
          const x1 = width / 2 + verts[i1] * scale;
          const y1 = height / 2 - verts[i1 + 1] * scale;
          const x2 = width / 2 + verts[i2] * scale;
          const y2 = height / 2 - verts[i2 + 1] * scale;
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.lineTo(x2, y2);
        }
        ctx.stroke();
      }
      return;
    }

    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    el.innerHTML = "";
    el.appendChild(renderer.domElement);

    // Lighting
    const ambient = new THREE.AmbientLight(0x94a3b8, 0.75);
    scene.add(ambient);
    const keyLight = new THREE.DirectionalLight(0x06b6d4, 1.35);
    keyLight.position.set(70, 90, 100);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0xef4444, 0.9);
    rimLight.position.set(-80, -60, -50);
    scene.add(rimLight);

    // Build BufferGeometry from Marching Cubes preview
    const geom = new THREE.BufferGeometry();
    const posArr = new Float32Array(mesh.preview.vertices);
    geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
    if (mesh.preview.normals?.length === posArr.length) {
      geom.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(mesh.preview.normals), 3));
    } else {
      geom.computeVertexNormals();
    }
    geom.setIndex(mesh.preview.faces);
    geom.computeBoundingSphere();

    const radius = geom.boundingSphere?.radius || 40;
    camera.position.set(0, 0, radius * 2.7);

    const isCTBone = modality === "CT";
    const mat = new THREE.MeshStandardMaterial({
      color: isCTBone ? 0xe2e8f0 : 0xef4444,
      emissive: isCTBone ? 0x0f172a : 0x450a0a,
      roughness: isCTBone ? 0.38 : 0.28,
      metalness: 0.18,
      wireframe: wireframeRef.current,
      side: THREE.DoubleSide,
    });

    const surface = new THREE.Mesh(geom, mat);
    scene.add(surface);

    // Subtle reference grid helper
    const grid = new THREE.GridHelper(radius * 2.4, 12, 0x1e293b, 0x0f172a);
    grid.position.y = -radius * 1.15;
    scene.add(grid);

    // Orbit interaction
    let dragging = false;
    let prevX = 0;
    let prevY = 0;
    const onDown = (e: PointerEvent) => {
      dragging = true;
      prevX = e.clientX;
      prevY = e.clientY;
    };
    const onMove = (e: PointerEvent) => {
      if (!dragging) return;
      const dx = e.clientX - prevX;
      const dy = e.clientY - prevY;
      surface.rotation.y += dx * 0.01;
      surface.rotation.x += dy * 0.01;
      prevX = e.clientX;
      prevY = e.clientY;
    };
    const onUp = () => {
      dragging = false;
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      camera.position.z = Math.max(radius * 1.2, Math.min(radius * 5.0, camera.position.z + e.deltaY * 0.12));
    };

    const dom = renderer.domElement;
    dom.addEventListener("pointerdown", onDown);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    dom.addEventListener("wheel", onWheel, { passive: false });

    let frameId = 0;
    const activeRenderer = renderer;
    const animate = () => {
      frameId = requestAnimationFrame(animate);
      mat.wireframe = wireframeRef.current;
      if (!dragging && autoSpinRef.current) {
        surface.rotation.y += 0.0055;
      }
      activeRenderer.render(scene, camera);
    };
    animate();

    const ro = new ResizeObserver(() => {
      if (!el) return;
      const w = el.clientWidth || 380;
      const h = el.clientHeight || 280;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      activeRenderer.setSize(w, h);
    });
    ro.observe(el);

    return () => {
      cancelAnimationFrame(frameId);
      ro.disconnect();
      dom.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      dom.removeEventListener("wheel", onWheel);
      geom.dispose();
      mat.dispose();
      activeRenderer.dispose();
    };
  }, [mesh, modality]);

  return (
    <div className="relative flex h-full min-h-[260px] flex-col overflow-hidden rounded-lg border border-borderSubtle bg-obsidian">
      <div className="flex items-center justify-between border-b border-borderSubtle bg-panel px-3 py-1.5 text-xs">
        <div className="flex items-center gap-2 font-medium text-cyan-300">
          <Box className="h-3.5 w-3.5" />
          <span>3D SURFACE MESH (MARCHING CUBES)</span>
        </div>
        <div className="flex items-center gap-1.5">
          {mesh && (
            <span className="font-mono text-[10px] text-slate-400 tabular-nums">
              {mesh.face_count.toLocaleString()} tris
            </span>
          )}
          <button
            type="button"
            onClick={() => setWireframe((w) => !w)}
            className={`rounded px-1.5 py-0.5 text-[10px] font-medium transition ${
              wireframe ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40" : "bg-slate-800 text-slate-300"
            }`}
            title="Toggle Wireframe"
          >
            <Layers className="inline h-3 w-3 mr-0.5" />
            Wire
          </button>
          <button
            type="button"
            onClick={() => setAutoSpin((s) => !s)}
            className={`rounded px-1.5 py-0.5 text-[10px] font-medium transition ${
              autoSpin ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40" : "bg-slate-800 text-slate-300"
            }`}
            title="Toggle Auto-Rotate"
          >
            <RotateCw className="inline h-3 w-3 mr-0.5" />
            Spin
          </button>
        </div>
      </div>

      <div className="relative flex-1">
        <div ref={containerRef} className="h-full w-full cursor-grab active:cursor-grabbing" />
        {!mesh && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-obsidian/90 p-4 text-center">
            {loading ? (
              <span className="text-xs text-cyan-400 animate-pulse">Extracting Taubin-smoothed 3D surface mesh...</span>
            ) : (
              <>
                <span className="text-xs text-slate-400">
                  {modality === "CR" || modality === "DX"
                    ? "2D Projection Modality — switch to 3D MRI or CT for volumetric mesh"
                    : "Run AI Segmentation or click Extract 3D Mesh"}
                </span>
                {onExtractMesh && modality !== "CR" && modality !== "DX" && (
                  <button
                    type="button"
                    onClick={onExtractMesh}
                    className="rounded-md border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-300 hover:bg-cyan-500/20"
                  >
                    Build 3D Surface Mesh
                  </button>
                )}
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
