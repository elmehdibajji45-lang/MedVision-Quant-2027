"use client";

import React, { useCallback, useEffect, useState } from "react";
import { ArrowRightLeft, Flame, Play } from "lucide-react";
import { api, type LongitudinalResponse } from "@/lib/api";

export default function WorkspaceLongitudinal4D() {
  const [data, setData] = useState<LongitudinalResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [showHeatmap, setShowHeatmap] = useState(true);

  const runCompare = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.compareLongitudinal(
        "1.2.826.0.1.3680043.2027.1001",
        "1.2.826.0.1.3680043.2027.1002"
      );
      setData(res);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    runCompare().catch(() => {});
  }, [runCompare]);

  const badgeColors: Record<string, string> = {
    PD: "border-red-500/50 bg-red-500/15 text-red-300",
    SD: "border-amber-500/50 bg-amber-500/15 text-amber-300",
    PR: "border-emerald-500/50 bg-emerald-500/15 text-emerald-300",
    CR: "border-emerald-400/60 bg-emerald-500/20 text-emerald-200",
  };

  return (
    <div className="flex flex-col gap-4">
      {/* Header + RECIST 1.1 Badge */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-borderSubtle bg-panel p-4">
        <div>
          <div className="flex items-center gap-2">
            <ArrowRightLeft className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-bold text-white">4D Longitudinal Comparator (T0 Baseline vs T1 Follow-Up)</h2>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            SimpleITK 3D Rigid + Affine Mattes Mutual Information Registration (NCC:{" "}
            <span className="font-mono text-cyan-300">
              {data ? `${data.registration_ncc_before} → ${data.registration_ncc_after}` : "--"}
            </span>
            )
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          {data && (
            <div className={`rounded-lg border px-3.5 py-1.5 text-xs font-bold ${badgeColors[data.recist_class] || badgeColors.SD}`}>
              RECIST 1.1: {data.recist_class} — {data.recist_label}
            </div>
          )}

          <button
            type="button"
            onClick={() => setShowHeatmap((h) => !h)}
            className={`flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium ${
              showHeatmap
                ? "border-red-400 bg-red-500/15 text-red-200"
                : "border-borderSubtle bg-obsidian text-slate-300"
            }`}
          >
            <Flame className="h-3.5 w-3.5" />
            <span>Change Heatmap</span>
          </button>

          <button
            type="button"
            onClick={runCompare}
            disabled={loading}
            className="flex items-center gap-1.5 rounded-md bg-cyan-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            <span>{loading ? "Registering 4D..." : "Re-Register T0/T1"}</span>
          </button>
        </div>
      </div>

      {/* Metrics KPIs */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <div className="rounded-lg border border-borderSubtle bg-panel p-3">
          <div className="text-[10px] uppercase text-slate-400">Baseline (T0)</div>
          <div className="mt-1 font-mono text-lg font-bold text-cyan-300 tabular-nums">
            {data?.baseline_volume_cm3 ?? "--"} cm³
          </div>
          <div className="font-mono text-[10px] text-slate-500">RECIST: {data?.baseline_recist_mm ?? "--"} mm</div>
        </div>

        <div className="rounded-lg border border-borderSubtle bg-panel p-3">
          <div className="text-[10px] uppercase text-slate-400">Follow-Up (T1, +90d)</div>
          <div className="mt-1 font-mono text-lg font-bold text-red-400 tabular-nums">
            {data?.followup_volume_cm3 ?? "--"} cm³
          </div>
          <div className="font-mono text-[10px] text-slate-500">RECIST: {data?.followup_recist_mm ?? "--"} mm</div>
        </div>

        <div className="rounded-lg border border-borderSubtle bg-panel p-3">
          <div className="text-[10px] uppercase text-slate-400">Δ Volume (%)</div>
          <div className={`mt-1 font-mono text-lg font-bold tabular-nums ${(data?.delta_volume_pct ?? 0) > 0 ? "text-red-400" : "text-emerald-400"}`}>
            {data ? `${data.delta_volume_pct > 0 ? "+" : ""}${data.delta_volume_pct}%` : "--"}
          </div>
          <div className="font-mono text-[10px] text-slate-500">
            {data ? `${data.delta_volume_cm3 > 0 ? "+" : ""}${data.delta_volume_cm3} cm³` : ""}
          </div>
        </div>

        <div className="rounded-lg border border-borderSubtle bg-panel p-3">
          <div className="text-[10px] uppercase text-slate-400">Δ Max Diameter</div>
          <div className="mt-1 font-mono text-lg font-bold text-amber-300 tabular-nums">
            {data ? `${data.delta_recist_mm > 0 ? "+" : ""}${data.delta_recist_mm} mm` : "--"}
          </div>
          <div className="font-mono text-[10px] text-slate-500">
            {data ? `${data.delta_recist_pct > 0 ? "+" : ""}${data.delta_recist_pct}%` : ""}
          </div>
        </div>

        <div className="rounded-lg border border-borderSubtle bg-panel p-3">
          <div className="text-[10px] uppercase text-slate-400">Doubling Time (VDT)</div>
          <div className="mt-1 font-mono text-lg font-bold text-violet-300 tabular-nums">
            {data?.volumetric_doubling_time_days ? `${data.volumetric_doubling_time_days} d` : "N/A"}
          </div>
          <div className="font-mono text-[10px] text-slate-500">
            Growth vox: {data?.growth_voxels.toLocaleString() ?? "--"}
          </div>
        </div>
      </div>

      {/* Synchronized T0 vs Registered T1 Slice Viewers */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="rounded-lg border border-borderSubtle bg-panel p-3">
          <div className="mb-2 flex items-center justify-between text-xs">
            <span className="font-semibold text-cyan-300">Baseline Scan (T0 — Slice Z={data?.slice_z ?? "--"})</span>
            <span className="font-mono text-[10px] text-slate-400">Cyan = Baseline Contour</span>
          </div>
          <div className="relative flex min-h-[300px] items-center justify-center rounded bg-black p-2">
            {data ? (
              <>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={data.t0_slice_b64} alt="Baseline T0" className="max-h-[320px] object-contain" />
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={data.t0_contour_b64} alt="T0 Contour" className="pointer-events-none absolute max-h-[320px] object-contain" />
              </>
            ) : (
              <span className="text-xs text-slate-500">Running 4D registration...</span>
            )}
          </div>
        </div>

        <div className="rounded-lg border border-borderSubtle bg-panel p-3">
          <div className="mb-2 flex items-center justify-between text-xs">
            <span className="font-semibold text-red-300">Aligned Follow-Up (T1 → T0 Space)</span>
            <span className="font-mono text-[10px] text-slate-400">
              {showHeatmap ? "Red = Growth | Blue = Regression | Green = Stable" : "Red = Follow-Up Contour"}
            </span>
          </div>
          <div className="relative flex min-h-[300px] items-center justify-center rounded bg-black p-2">
            {data ? (
              <>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={data.t1_registered_slice_b64} alt="Follow-up T1 Registered" className="max-h-[320px] object-contain" />
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={showHeatmap ? data.change_heatmap_b64 : data.t1_contour_b64}
                  alt="Change Overlay"
                  className="pointer-events-none absolute max-h-[320px] object-contain"
                />
              </>
            ) : (
              <span className="text-xs text-slate-500">Running 4D registration...</span>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
