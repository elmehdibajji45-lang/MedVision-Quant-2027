"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Eye, Layers, ShieldAlert, SlidersHorizontal } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, type XAIResponse } from "@/lib/api";

interface WorkspaceCounterfactualXAIProps {
  studyUid: string;
}

export default function WorkspaceCounterfactualXAI({ studyUid }: WorkspaceCounterfactualXAIProps) {
  const [xai, setXai] = useState<XAIResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [swipePct, setSwipePct] = useState(50);
  const [showDelta, setShowDelta] = useState(false);
  const [showConformal, setShowConformal] = useState(true);

  const loadXAI = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.runCounterfactualXAI(studyUid);
      setXai(res);
    } finally {
      setLoading(false);
    }
  }, [studyUid]);

  useEffect(() => {
    loadXAI().catch(() => {});
  }, [loadXAI]);

  const zones = xai?.zone_volumes_cm3 || xai?.zone_areas_px || {};
  const unitLbl = xai?.zone_volumes_cm3 ? "cm³" : "px";

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
      {/* Left: Interactive Before/After Swipe-Slider Canvas */}
      <div className="xl:col-span-7 flex flex-col gap-3">
        <div className="rounded-lg border border-borderSubtle bg-panel p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-xs font-bold uppercase tracking-wider text-cyan-300">
                Counterfactual &ldquo;Healthy Twin&rdquo; Swipe-Slider XAI
              </h2>
              <p className="text-[11px] text-slate-400">
                Drag slider left/right: Original Scan (Left) vs AI Healthy Twin Reconstruction (Right)
              </p>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setShowDelta((d) => !d)}
                className={`rounded border px-2.5 py-1 text-xs font-medium transition ${
                  showDelta
                    ? "border-amber-400 bg-amber-500/20 text-amber-200"
                    : "border-borderSubtle bg-obsidian text-slate-300"
                }`}
              >
                <Layers className="inline h-3.5 w-3.5 mr-1" />
                Causal Delta Map
              </button>
              <button
                type="button"
                onClick={() => setShowConformal((c) => !c)}
                className={`rounded border px-2.5 py-1 text-xs font-medium transition ${
                  showConformal
                    ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                    : "border-borderSubtle bg-obsidian text-slate-300"
                }`}
              >
                <Eye className="inline h-3.5 w-3.5 mr-1" />
                Conformal Rings
              </button>
              <button
                type="button"
                onClick={loadXAI}
                disabled={loading}
                className="rounded bg-cyan-500 px-3 py-1 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
              >
                {loading ? "Computing..." : "Recompute"}
              </button>
            </div>
          </div>

          <div className="relative mx-auto flex aspect-square max-h-[430px] w-full max-w-[430px] items-center justify-center overflow-hidden rounded-lg border border-borderSubtle bg-black select-none">
            {xai ? (
              <>
                {/* Base Layer: Healthy Twin Counterfactual (Right side revealed) */}
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={xai.healthy_twin_b64}
                  alt="Healthy Twin Counterfactual"
                  className="h-full w-full object-contain"
                />

                {/* Clipped Layer: Original Scan (Left side up to swipePct) */}
                <div
                  className="pointer-events-none absolute inset-0 overflow-hidden"
                  style={{ clipPath: `inset(0 ${100 - swipePct}% 0 0)` }}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={xai.original_b64} alt="Original Scan" className="h-full w-full object-contain" />
                </div>

                {/* Optional Causal Delta Overlay */}
                {showDelta && (
                  /* eslint-disable-next-line @next/next/no-img-element */
                  <img
                    src={xai.causal_delta_b64}
                    alt="Causal Delta Map"
                    className="pointer-events-none absolute inset-0 h-full w-full object-contain opacity-85"
                  />
                )}

                {/* Optional Conformal 3-Zone Uncertainty Rings */}
                {showConformal && (
                  /* eslint-disable-next-line @next/next/no-img-element */
                  <img
                    src={xai.conformal_rings_b64}
                    alt="Conformal Rings"
                    className="pointer-events-none absolute inset-0 h-full w-full object-contain opacity-80"
                  />
                )}

                {/* Swipe Divider Line */}
                <div
                  className="pointer-events-none absolute inset-y-0 w-0.5 bg-cyan-400 shadow-[0_0_10px_#06B6D4]"
                  style={{ left: `${swipePct}%` }}
                >
                  <div className="absolute top-1/2 -left-3 -translate-y-1/2 rounded-full border border-cyan-300 bg-panel p-1 text-cyan-300">
                    <SlidersHorizontal className="h-3.5 w-3.5" />
                  </div>
                </div>

                <div className="pointer-events-none absolute left-2.5 top-2.5 rounded bg-black/75 px-2 py-0.5 font-mono text-[10px] text-red-300 border border-red-500/40">
                  ORIGINAL (P={xai.original_probability.toFixed(2)})
                </div>
                <div className="pointer-events-none absolute right-2.5 top-2.5 rounded bg-black/75 px-2 py-0.5 font-mono text-[10px] text-emerald-300 border border-emerald-500/40">
                  HEALTHY TWIN (P={xai.healthy_twin_probability.toFixed(2)})
                </div>
              </>
            ) : (
              <span className="text-xs text-slate-500">
                {loading ? "Synthesizing Healthy Twin + MC-TTA Conformal Bands on GTX 1650..." : "Ready"}
              </span>
            )}
          </div>

          <div className="mt-3">
            <input
              type="range"
              min={0}
              max={100}
              value={swipePct}
              onChange={(e) => setSwipePct(Number(e.target.value))}
              className="h-1.5 w-full accent-cyan-400 cursor-pointer"
            />
            <div className="mt-1 flex justify-between text-[10px] font-mono text-slate-400">
              <span>← 100% Original</span>
              <span>Swipe Position: {swipePct}%</span>
              <span>100% Healthy Twin →</span>
            </div>
          </div>
        </div>
      </div>

      {/* Right: Causal Proof & Conformal Uncertainty Breakdown */}
      <div className="xl:col-span-5 flex flex-col gap-3">
        <div className="rounded-lg border border-borderSubtle bg-panel p-4">
          <div className="mb-3 flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-emerald-300">
            <ShieldAlert className="h-4 w-4" />
            <span>Causal Attribution Proof &amp; Conformal Calibration</span>
          </div>

          <div className="grid grid-cols-3 gap-2.5">
            <div className="rounded-lg border border-borderSubtle bg-obsidian p-3">
              <div className="text-[10px] text-slate-400">Original P(Lesion)</div>
              <div className="mt-1 font-mono text-xl font-bold text-red-400 tabular-nums">
                {xai ? `${(xai.original_probability * 100).toFixed(1)}%` : "--"}
              </div>
            </div>
            <div className="rounded-lg border border-borderSubtle bg-obsidian p-3">
              <div className="text-[10px] text-slate-400">Healthy Twin P</div>
              <div className="mt-1 font-mono text-xl font-bold text-emerald-400 tabular-nums">
                {xai ? `${(xai.healthy_twin_probability * 100).toFixed(1)}%` : "--"}
              </div>
            </div>
            <div className="rounded-lg border border-cyan-500/40 bg-cyan-500/10 p-3">
              <div className="text-[10px] text-cyan-200">Causal Drop ΔP</div>
              <div className="mt-1 font-mono text-xl font-bold text-cyan-300 tabular-nums">
                {xai ? `−${(xai.causal_drop_delta_p * 100).toFixed(1)}%` : "--"}
              </div>
            </div>
          </div>

          <div className="mt-3 rounded-lg border border-borderSubtle bg-obsidian p-3 text-xs">
            <div className="mb-2 flex items-center justify-between">
              <span className="font-semibold text-slate-200">Conformal Prediction 3-Zone Rings</span>
              <span className="rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
                Coverage ≥ {xai ? `${(xai.conformal_coverage_guarantee * 100).toFixed(0)}% (α=${xai.conformal_alpha})` : "95%"}
              </span>
            </div>
            <div className="space-y-1.5 font-mono text-[11px]">
              <div className="flex justify-between">
                <span className="text-red-400">● High-Confidence Core (≥95%)</span>
                <span className="tabular-nums text-slate-200">{zones.high_confidence_core_95 ?? "--"} {unitLbl}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-amber-400">● Uncertain Infiltration Margin</span>
                <span className="tabular-nums text-slate-200">{zones.uncertain_infiltration_margin ?? "--"} {unitLbl}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-cyan-400">● Conformal Outer Safety Bound</span>
                <span className="tabular-nums text-slate-200">{zones.conformal_outer_safety_bound ?? "--"} {unitLbl}</span>
              </div>
            </div>
          </div>
        </div>

        {/* ROI Intensity Shift Distribution */}
        <div className="flex-1 rounded-lg border border-borderSubtle bg-panel p-4">
          <div className="mb-2 text-xs font-semibold text-slate-200">
            ROI Intensity Distribution: Original Lesion vs Healthy Twin
          </div>
          <div className="h-[240px] w-full">
            {xai && (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={xai.intensity_shift_histogram}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="bin" stroke="#94A3B8" fontSize={9} />
                  <YAxis stroke="#94A3B8" fontSize={10} />
                  <Tooltip contentStyle={{ backgroundColor: "#0D1422", borderColor: "#1E293B", fontSize: 11 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="original_count" name="Original Lesion ROI" fill="#EF4444" radius={[2, 2, 0, 0]} />
                  <Bar dataKey="healthy_twin_count" name="Healthy Twin ROI" fill="#10B981" radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
