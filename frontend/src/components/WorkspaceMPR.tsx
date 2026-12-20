"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Crosshair, Cpu, Eye, Play, Sliders, Sparkles } from "lucide-react";
import Mesh3DViewport from "@/components/Mesh3DViewport";
import { api, type MeshResponse, type RadiomicsData, type SegmentResponse, type SliceResponse, type VolumeInfo } from "@/lib/api";

interface WorkspaceMPRProps {
  studyUid: string;
  windowPreset: string;
  onChangeWindowPreset: (preset: string) => void;
  segTriggerCounter: number;
}

const PRESET_LIST = [
  { id: "auto", label: "Auto" },
  { id: "brain", label: "Brain (40/80)" },
  { id: "bone", label: "Bone (400/1800)" },
  { id: "lung", label: "Lung (-600/1500)" },
  { id: "soft_tissue", label: "Soft (50/350)" },
];

export default function WorkspaceMPR({
  studyUid,
  windowPreset,
  onChangeWindowPreset,
  segTriggerCounter,
}: WorkspaceMPRProps) {
  const [volInfo, setVolInfo] = useState<VolumeInfo | null>(null);
  const [indices, setIndices] = useState({ axial: 64, coronal: 80, sagittal: 80 });
  const [slices, setSlices] = useState<Record<string, SliceResponse | null>>({
    axial: null,
    coronal: null,
    sagittal: null,
  });
  const [customWL, setCustomWL] = useState<{ enabled: boolean; wl: number; ww: number }>({
    enabled: false,
    wl: 40,
    ww: 350,
  });

  const [layers, setLayers] = useState({
    tumor_core: { on: true, opacity: 0.85 },
    conformal_rings: { on: true, opacity: 0.75 },
    microscopic_margin: { on: true, opacity: 0.75 },
    pde_forecast: { on: false, opacity: 0.7 },
    gradcam: { on: true, opacity: 0.8 },
  });

  const [segMode, setSegMode] = useState("auto");
  const [segmenting, setSegmenting] = useState(false);
  const [segResult, setSegResult] = useState<SegmentResponse | null>(null);
  const [radiomics, setRadiomics] = useState<RadiomicsData | null>(null);
  const [mesh, setMesh] = useState<MeshResponse | null>(null);
  const [meshLoading, setMeshLoading] = useState(false);
  const [promptMode, setPromptMode] = useState<"off" | "click" | "box">("off");
  const [boxStart, setBoxStart] = useState<{ y: number; x: number } | null>(null);
  const [hoverCoord, setHoverCoord] = useState<string>("Z:-- Y:-- X:--");

  const loadMesh = useCallback(async (uid: string, is2d: boolean) => {
    if (is2d) {
      setMesh(null);
      return;
    }
    setMeshLoading(true);
    try {
      const m = await api.getMesh(uid);
      setMesh(m);
    } catch {
      setMesh(null);
    } finally {
      setMeshLoading(false);
    }
  }, []);

  const refreshSlices = useCallback(
    async (uid: string, idxMap: { axial: number; coronal: number; sagittal: number }, is2d: boolean) => {
      const opts = customWL.enabled
        ? { wl: customWL.wl, ww: customWL.ww }
        : { preset: windowPreset };

      if (is2d) {
        const ax = await api.getSlice(uid, "axial", 0, opts);
        setSlices({ axial: ax, coronal: null, sagittal: null });
        return;
      }
      const [ax, cor, sag] = await Promise.all([
        api.getSlice(uid, "axial", idxMap.axial, opts),
        api.getSlice(uid, "coronal", idxMap.coronal, opts),
        api.getSlice(uid, "sagittal", idxMap.sagittal, opts),
      ]);
      setSlices({ axial: ax, coronal: cor, sagittal: sag });
    },
    [customWL, windowPreset]
  );

  // Initial load + study change
  useEffect(() => {
    let active = true;
    setVolInfo(null);
    setSlices({ axial: null, coronal: null, sagittal: null });
    setSegResult(null);
    setRadiomics(null);
    setMesh(null);
    (async () => {
      try {
        const info = await api.getVolumeInfo(studyUid);
        if (!active) return;
        setVolInfo(info);
        const defIdx = info.default_indices;
        setIndices(defIdx);
        setRadiomics(info.radiomics);
        setSegMode("auto");

        // Auto-run segmentation on first load so radiomics & contours show immediately
        setSegmenting(true);
        const seg = await api.segmentStudy(studyUid, "auto");
        if (!active) return;
        setSegResult(seg);
        setRadiomics(seg.radiomics);
        const bestZ = seg.radiomics?.recist_slice_z ?? defIdx.axial;
        const updatedIdx = { ...defIdx, axial: info.is_2d ? 0 : bestZ };
        setIndices(updatedIdx);
        setSegmenting(false);

        await refreshSlices(studyUid, updatedIdx, info.is_2d);
        if (!active) return;
        if (!info.is_2d) {
          await loadMesh(studyUid, false);
        }
      } catch (err) {
        console.error("WorkspaceMPR load error:", err);
        if (active) setSegmenting(false);
      }
    })();
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [studyUid]);

  // Refresh slices when window/level or indices change (strictly only when volInfo matches studyUid)
  useEffect(() => {
    if (!volInfo || volInfo.study_uid !== studyUid) return;
    refreshSlices(studyUid, indices, volInfo.is_2d).catch(() => {});
  }, [studyUid, indices, windowPreset, customWL, volInfo, refreshSlices]);

  const handleRunSegmentation = useCallback(async () => {
    if (!volInfo) return;
    setSegmenting(true);
    try {
      const seg = await api.segmentStudy(studyUid, segMode);
      setSegResult(seg);
      setRadiomics(seg.radiomics);
      await refreshSlices(studyUid, indices, volInfo.is_2d);
      if (!volInfo.is_2d) {
        await loadMesh(studyUid, false);
      }
    } finally {
      setSegmenting(false);
    }
  }, [studyUid, segMode, volInfo, indices, refreshSlices, loadMesh]);

  // Trigger from Voice OR command
  useEffect(() => {
    if (segTriggerCounter > 0) {
      handleRunSegmentation();
    }
  }, [segTriggerCounter, handleRunSegmentation]);

  const handleSliceClick = async (axis: "axial" | "coronal" | "sagittal", e: React.MouseEvent<HTMLDivElement>) => {
    const sl = slices[axis];
    if (!sl) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const normX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const normY = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const [H, W] = sl.shape_2d;
    const py = Math.round(normY * (H - 1));
    const px = Math.round(normX * (W - 1));

    if (axis === "axial" && promptMode === "click") {
      setSegmenting(true);
      try {
        const res = await api.promptSegment(studyUid, indices.axial, [py, px]);
        setRadiomics(res.radiomics);
        await refreshSlices(studyUid, indices, Boolean(volInfo?.is_2d));
      } finally {
        setSegmenting(false);
      }
      return;
    }

    if (axis === "axial" && promptMode === "box") {
      if (!boxStart) {
        setBoxStart({ y: py, x: px });
      } else {
        const y1 = Math.min(boxStart.y, py);
        const y2 = Math.max(boxStart.y, py);
        const x1 = Math.min(boxStart.x, px);
        const x2 = Math.max(boxStart.x, px);
        setBoxStart(null);
        setSegmenting(true);
        try {
          const res = await api.promptSegment(studyUid, indices.axial, undefined, [y1, x1, y2, x2]);
          setRadiomics(res.radiomics);
          await refreshSlices(studyUid, indices, Boolean(volInfo?.is_2d));
        } finally {
          setSegmenting(false);
        }
      }
    }
  };

  const renderViewport = (axis: "axial" | "coronal" | "sagittal", title: string, accent: string) => {
    const sl = slices[axis];
    const maxIdx = sl?.max_index ?? 0;
    const curIdx = indices[axis];

    return (
      <div className="flex flex-col overflow-hidden rounded-lg border border-borderSubtle bg-obsidian">
        <div className="flex items-center justify-between border-b border-borderSubtle bg-panel px-3 py-1.5 text-xs">
          <div className="flex items-center gap-2">
            <span className={`h-2 w-2 rounded-full ${accent}`} />
            <span className="font-semibold tracking-wide text-slate-200">{title}</span>
          </div>
          <div className="flex items-center gap-2 font-mono text-[11px] text-slate-400 tabular-nums">
            <span>
              {curIdx} / {maxIdx}
            </span>
          </div>
        </div>

        <div
          className={`relative flex flex-1 min-h-[220px] items-center justify-center bg-black select-none ${
            axis === "axial" && promptMode !== "off" ? "cursor-crosshair" : "cursor-ns-resize"
          }`}
          onWheel={(e) => {
            if (!sl || maxIdx <= 0) return;
            e.preventDefault();
            const delta = e.deltaY > 0 ? 1 : -1;
            setIndices((prev) => ({
              ...prev,
              [axis]: Math.max(0, Math.min(maxIdx, prev[axis] + delta)),
            }));
          }}
          onMouseMove={(e) => {
            if (!sl) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const nx = Math.round(((e.clientX - rect.left) / rect.width) * (sl.shape_2d[1] - 1));
            const ny = Math.round(((e.clientY - rect.top) / rect.height) * (sl.shape_2d[0] - 1));
            setHoverCoord(`${axis.toUpperCase()} ${curIdx} | Y:${ny} X:${nx}`);
          }}
          onClick={(e) => handleSliceClick(axis, e)}
        >
          {sl ? (
            <div className="relative h-full w-full flex items-center justify-center p-1">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={sl.image_b64} alt={title} className="max-h-[260px] max-w-full object-contain rounded" />
              {Object.entries(sl.overlays).map(([key, b64]) => {
                const cfg = layers[key as keyof typeof layers];
                if (!cfg || !cfg.on) return null;
                return (
                  /* eslint-disable-next-line @next/next/no-img-element */
                  <img
                    key={key}
                    src={b64}
                    alt={key}
                    style={{ opacity: cfg.opacity }}
                    className="pointer-events-none absolute max-h-[260px] max-w-full object-contain"
                  />
                );
              })}
            </div>
          ) : (
            <span className="text-xs text-slate-600">
              {volInfo?.is_2d && axis !== "axial" ? "2D Projection Modality" : "Loading slice..."}
            </span>
          )}

          {axis === "axial" && boxStart && (
            <div className="absolute left-2 top-2 rounded bg-amber-500/20 px-2 py-0.5 text-[10px] text-amber-300 border border-amber-500/40">
              Box corner 1 set ({boxStart.y}, {boxStart.x}) — click opposite corner
            </div>
          )}
        </div>

        {maxIdx > 0 && (
          <div className="border-t border-borderSubtle bg-panel px-3 py-1">
            <input
              type="range"
              min={0}
              max={maxIdx}
              value={curIdx}
              onChange={(e) => setIndices((prev) => ({ ...prev, [axis]: Number(e.target.value) }))}
              className="h-1 w-full accent-cyan-400 cursor-pointer"
            />
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
      {/* 2x2 Synchronized MPR + 3D Viewport */}
      <div className="xl:col-span-8 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-borderSubtle bg-panel px-3 py-2 text-xs">
          <div className="flex items-center gap-2 font-mono text-[11px] text-cyan-300 tabular-nums">
            <Crosshair className="h-3.5 w-3.5" />
            <span>{hoverCoord}</span>
            {volInfo && (
              <span className="text-slate-500">
                | Shape: {volInfo.shape.join("×")} | Spacing: {volInfo.spacing.map((s) => s.toFixed(1)).join("×")} mm
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-[11px] text-slate-400">ONNX Interactive Prompt:</span>
            {(["off", "click", "box"] as const).map((pm) => (
              <button
                key={pm}
                type="button"
                onClick={() => {
                  setPromptMode(pm);
                  setBoxStart(null);
                }}
                className={`rounded px-2 py-0.5 text-[11px] font-medium capitalize transition ${
                  promptMode === pm
                    ? "bg-cyan-500 text-slate-950 font-semibold"
                    : "border border-borderSubtle bg-obsidian text-slate-300 hover:text-cyan-300"
                }`}
              >
                {pm === "off" ? "Scroll" : pm === "click" ? "Click Seg" : "Box Seg"}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {renderViewport("axial", "AXIAL VIEWPORT", "bg-cyan-400")}
          {renderViewport("sagittal", "SAGITTAL VIEWPORT", "bg-emerald-400")}
          {renderViewport("coronal", "CORONAL VIEWPORT", "bg-violet-400")}
          <Mesh3DViewport
            mesh={mesh}
            loading={meshLoading}
            modality={volInfo?.modality}
            onExtractMesh={() => loadMesh(studyUid, Boolean(volInfo?.is_2d))}
          />
        </div>
      </div>

      {/* Right Diagnostic Inspector */}
      <aside className="xl:col-span-4 flex flex-col gap-3">
        {/* AI Inference Control */}
        <div className="rounded-lg border border-borderSubtle bg-panel p-3.5">
          <div className="mb-2.5 flex items-center justify-between">
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-cyan-300">
              <Cpu className="h-3.5 w-3.5" />
              <span>Multi-Modal AI Inference</span>
            </div>
            {segResult?.latency_ms && (
              <span className="font-mono text-[11px] text-emerald-300 tabular-nums">
                {segResult.latency_ms} ms
              </span>
            )}
          </div>

          <div className="flex gap-2">
            <select
              value={segMode}
              onChange={(e) => setSegMode(e.target.value)}
              className="flex-1 rounded-md border border-borderSubtle bg-obsidian px-2.5 py-1.5 text-xs text-slate-200 outline-none focus:border-cyan-500"
            >
              <option value="auto">Auto Modality Engine</option>
              <option value="adaptive">Adaptive Dual-Pass (INT8 → FP32)</option>
              <option value="fp32">Full FP32 (CUDA Sliding Window)</option>
              <option value="int8">Pure INT8 (CPU ONNX Scout)</option>
              <option value="ct_bone">CT Cranial/Cortical Bone</option>
              <option value="ct_organ">CT Intracranial Soft Tissue</option>
              <option value="xray">Chest X-Ray + CTR + Grad-CAM++</option>
            </select>
            <button
              type="button"
              onClick={handleRunSegmentation}
              disabled={segmenting}
              className="flex items-center gap-1.5 rounded-md bg-cyan-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
            >
              <Play className="h-3 w-3" />
              <span>{segmenting ? "Running..." : "Segment"}</span>
            </button>
          </div>
          {segResult && (
            <div className="mt-2 flex items-center justify-between text-[11px] text-slate-400 font-mono">
              <span>Engine: {segResult.engine}</span>
              <span>Peak VRAM: {segResult.peak_vram_mb.toFixed(1)} MB</span>
            </div>
          )}
        </div>

        {/* Window/Level Presets */}
        <div className="rounded-lg border border-borderSubtle bg-panel p-3.5">
          <div className="mb-2 flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-slate-300">
            <Sliders className="h-3.5 w-3.5 text-cyan-400" />
            <span>Window / Level Presets</span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {PRESET_LIST.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => {
                  setCustomWL((prev) => ({ ...prev, enabled: false }));
                  onChangeWindowPreset(p.id);
                }}
                className={`rounded px-2 py-1 text-[11px] font-medium transition ${
                  !customWL.enabled && windowPreset === p.id
                    ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/50"
                    : "bg-obsidian text-slate-400 border border-borderSubtle hover:text-slate-200"
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
          <div className="mt-2.5 grid grid-cols-2 gap-2 text-[11px]">
            <label className="flex flex-col gap-1 text-slate-400">
              <span>WL: <b className="font-mono text-slate-200">{customWL.wl}</b></span>
              <input
                type="range"
                min={-800}
                max={1200}
                value={customWL.wl}
                onChange={(e) => setCustomWL({ enabled: true, wl: Number(e.target.value), ww: customWL.ww })}
                className="h-1 accent-cyan-400"
              />
            </label>
            <label className="flex flex-col gap-1 text-slate-400">
              <span>WW: <b className="font-mono text-slate-200">{customWL.ww}</b></span>
              <input
                type="range"
                min={40}
                max={2400}
                value={customWL.ww}
                onChange={(e) => setCustomWL({ enabled: true, wl: customWL.wl, ww: Number(e.target.value) })}
                className="h-1 accent-cyan-400"
              />
            </label>
          </div>
        </div>

        {/* Layer Overlays */}
        <div className="rounded-lg border border-borderSubtle bg-panel p-3.5">
          <div className="mb-2 flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-slate-300">
            <Eye className="h-3.5 w-3.5 text-emerald-400" />
            <span>Overlay Layers</span>
          </div>
          <div className="space-y-2 text-xs">
            {(
              [
                ["tumor_core", "AI Tumor / ROI Core", "accent-red-500"],
                ["conformal_rings", "Conformal Uncertainty Rings", "accent-amber-400"],
                ["microscopic_margin", "Microscopic Infiltration Margin", "accent-amber-500"],
                ["pde_forecast", "Digital Twin PDE Forecast", "accent-violet-500"],
                ["gradcam", "CXR Grad-CAM++ Saliency", "accent-cyan-400"],
              ] as const
            ).map(([k, lbl, cls]) => (
              <div key={k} className="flex items-center justify-between gap-2">
                <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={layers[k].on}
                    onChange={(e) =>
                      setLayers((prev) => ({ ...prev, [k]: { ...prev[k], on: e.target.checked } }))
                    }
                    className="rounded border-slate-600 bg-obsidian text-cyan-500"
                  />
                  <span>{lbl}</span>
                </label>
                <input
                  type="range"
                  min={0.1}
                  max={1}
                  step={0.05}
                  value={layers[k].opacity}
                  onChange={(e) =>
                    setLayers((prev) => ({ ...prev, [k]: { ...prev[k], opacity: Number(e.target.value) } }))
                  }
                  className={`h-1 w-20 ${cls}`}
                />
              </div>
            ))}
          </div>
        </div>

        {/* Live Radiomics Card */}
        <div className="rounded-lg border border-borderSubtle bg-panel p-3.5">
          <div className="mb-2.5 flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-emerald-300">
            <Sparkles className="h-3.5 w-3.5" />
            <span>Live Quantitative Radiomics</span>
          </div>

          {radiomics && !radiomics.empty ? (
            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="rounded border border-borderSubtle bg-obsidian p-2">
                <div className="text-[10px] text-slate-400">Volume</div>
                <div className="font-mono text-sm font-bold text-cyan-300 tabular-nums">
                  {radiomics.volume_cm3} cm³
                </div>
              </div>
              <div className="rounded border border-borderSubtle bg-obsidian p-2">
                <div className="text-[10px] text-slate-400">RECIST 1.1 Max Ø</div>
                <div className="font-mono text-sm font-bold text-amber-300 tabular-nums">
                  {radiomics.recist_max_diameter_mm} mm
                </div>
              </div>
              <div className="rounded border border-borderSubtle bg-obsidian p-2">
                <div className="text-[10px] text-slate-400">Surface Area</div>
                <div className="font-mono text-sm font-bold text-slate-200 tabular-nums">
                  {radiomics.surface_area_cm2} cm²
                </div>
              </div>
              <div className="rounded border border-borderSubtle bg-obsidian p-2">
                <div className="text-[10px] text-slate-400">Sphericity</div>
                <div className="font-mono text-sm font-bold text-emerald-300 tabular-nums">
                  {radiomics.sphericity}
                </div>
              </div>
              <div className="rounded border border-borderSubtle bg-obsidian p-2">
                <div className="text-[10px] text-slate-400">Mean Intensity / HU</div>
                <div className="font-mono text-xs font-semibold text-slate-200 tabular-nums">
                  {radiomics.intensity.mean} (±{radiomics.intensity.std})
                </div>
              </div>
              <div className="rounded border border-borderSubtle bg-obsidian p-2">
                <div className="text-[10px] text-slate-400">GLCM Contrast</div>
                <div className="font-mono text-xs font-semibold text-slate-200 tabular-nums">
                  {radiomics.texture.glcm_contrast}
                </div>
              </div>

              {segResult?.cardiothoracic_ratio && (
                <div className="col-span-2 rounded border border-cyan-500/30 bg-cyan-500/10 p-2 flex justify-between">
                  <span className="text-[11px] text-cyan-200">Cardiothoracic Ratio (CTR)</span>
                  <span className="font-mono text-xs font-bold text-cyan-300 tabular-nums">
                    {segResult.cardiothoracic_ratio} {segResult.cardiothoracic_ratio > 0.5 ? "(Borderline)" : "(Normal)"}
                  </span>
                </div>
              )}
            </div>
          ) : (
            <div className="text-xs text-slate-500">Click Segment to extract physical radiomics metrics.</div>
          )}
        </div>
      </aside>
    </div>
  );
}
