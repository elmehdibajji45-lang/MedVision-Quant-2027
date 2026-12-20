"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Pause, Play, Sparkles, Timer, TrendingDown } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, type DigitalTwinResponse } from "@/lib/api";

interface WorkspaceDigitalTwinProps {
  studyUid: string;
  initialHorizon?: number;
  initialTherapy?: string;
  initialDose?: number;
  autoRunToken?: number;
}

const THERAPY_MODES = [
  { id: "natural_history", label: "Natural History (Untreated)" },
  { id: "resection", label: "Surgical Resection" },
  { id: "radiotherapy", label: "Radiotherapy (LQ Model)" },
  { id: "combined", label: "Combined Resection + RT" },
];

export default function WorkspaceDigitalTwin({
  studyUid,
  initialHorizon = 6,
  initialTherapy = "combined",
  initialDose = 60,
  autoRunToken = 0,
}: WorkspaceDigitalTwinProps) {
  const [therapyMode, setTherapyMode] = useState(initialTherapy);
  const [marginMm, setMarginMm] = useState(5);
  const [doseGy, setDoseGy] = useState(initialDose);
  const [month, setMonth] = useState(initialHorizon);
  const [playing, setPlaying] = useState(false);
  const [loading, setLoading] = useState(false);
  const [sim, setSim] = useState<DigitalTwinResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const effectiveUid = studyUid.includes(".3001") || studyUid.includes(".2001")
    ? "1.2.826.0.1.3680043.2027.1001"
    : studyUid;

  const runSimulation = useCallback(
    async (modeOverride?: string, doseOverride?: number) => {
      setLoading(true);
      setError(null);
      try {
        const res = await api.simulateDigitalTwin({
          study_uid: effectiveUid,
          therapy_mode: modeOverride ?? therapyMode,
          resection_margin_mm: marginMm,
          total_dose_gy: doseOverride ?? doseGy,
        });
        setSim(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "PDE Simulation failed");
      } finally {
        setLoading(false);
      }
    },
    [effectiveUid, therapyMode, marginMm, doseGy]
  );

  useEffect(() => {
    runSimulation();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [effectiveUid]);

  useEffect(() => {
    if (autoRunToken > 0) {
      setTherapyMode(initialTherapy);
      setDoseGy(initialDose);
      setMonth(initialHorizon);
      runSimulation(initialTherapy, initialDose);
    }
  }, [autoRunToken, initialTherapy, initialDose, initialHorizon, runSimulation]);

  useEffect(() => {
    if (!playing) return;
    const months = [0, 3, 6, 9, 12];
    const iv = setInterval(() => {
      setMonth((m) => {
        const idx = months.indexOf(m);
        return months[(idx + 1) % months.length];
      });
    }, 900);
    return () => clearInterval(iv);
  }, [playing]);

  const activeOverlay = sim?.horizon_overlays[String(month)];
  const activeMilestone = sim?.milestones.find((m) => m.month === month);

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
      {/* Left: Multi-Horizon Infiltration Viewer + Horizon Scrubber */}
      <div className="xl:col-span-5 flex flex-col gap-3">
        <div className="rounded-lg border border-borderSubtle bg-panel p-3.5">
          <div className="mb-2 flex items-center justify-between">
            <div>
              <div className="text-xs font-bold uppercase tracking-wider text-violet-300">
                4D Patient Digital Twin Forecast
              </div>
              <div className="font-mono text-[10px] text-slate-400">
                {sim?.pde_equation ?? "∂c/∂t = ∇·(D(x)∇c) + ρ·c·(1 - c) - T(x,t)·c"}
              </div>
            </div>
            <button
              type="button"
              onClick={() => setPlaying((p) => !p)}
              className="flex items-center gap-1 rounded border border-violet-500/40 bg-violet-500/15 px-2.5 py-1 text-xs font-medium text-violet-200 hover:bg-violet-500/25"
            >
              {playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
              <span>{playing ? "Pause" : "Time-Lapse"}</span>
            </button>
          </div>

          <div className="relative flex min-h-[300px] items-center justify-center rounded-lg border border-borderSubtle bg-black p-2">
            {sim ? (
              <>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={sim.base_slice_b64} alt="Digital Twin Base" className="max-h-[310px] object-contain" />
                {activeOverlay && (
                  <>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={activeOverlay.infiltration_b64}
                      alt="Microscopic Infiltration"
                      className="pointer-events-none absolute max-h-[310px] object-contain"
                    />
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={activeOverlay.visible_b64}
                      alt="Visible Core"
                      className="pointer-events-none absolute max-h-[310px] object-contain"
                    />
                  </>
                )}
              </>
            ) : (
              <span className="text-xs text-slate-500">{loading ? "Solving 3D Fisher-Kolmogorov PDE..." : "No simulation yet"}</span>
            )}
            <div className="absolute left-2.5 top-2.5 rounded bg-panel/90 px-2 py-1 font-mono text-[11px] text-violet-300 border border-violet-500/40">
              Horizon: T+{month}m
            </div>
          </div>

          {/* Horizon Slider */}
          <div className="mt-3">
            <div className="mb-1 flex justify-between font-mono text-[11px] text-slate-400">
              <span>T+0m</span>
              <span>T+3m</span>
              <span className="text-violet-300 font-bold">T+{month}m</span>
              <span>T+9m</span>
              <span>T+12m</span>
            </div>
            <input
              type="range"
              min={0}
              max={12}
              step={3}
              value={month}
              onChange={(e) => setMonth(Number(e.target.value))}
              className="h-1.5 w-full accent-violet-400 cursor-pointer"
            />
          </div>

          <div className="mt-2.5 grid grid-cols-3 gap-2 text-xs">
            <div className="rounded border border-borderSubtle bg-obsidian p-2">
              <div className="text-[10px] text-slate-400">Visible Core (T+{month}m)</div>
              <div className="font-mono text-sm font-bold text-red-400 tabular-nums">
                {activeMilestone?.simulated_volume_cm3 ?? "--"} cm³
              </div>
            </div>
            <div className="rounded border border-borderSubtle bg-obsidian p-2">
              <div className="text-[10px] text-slate-400">Microscopic Halo</div>
              <div className="font-mono text-sm font-bold text-violet-300 tabular-nums">
                +{activeMilestone?.microscopic_infiltration_halo_cm3 ?? "--"} cm³
              </div>
            </div>
            <div className="rounded border border-borderSubtle bg-obsidian p-2">
              <div className="text-[10px] text-slate-400">Untreated Ref</div>
              <div className="font-mono text-sm font-bold text-slate-300 tabular-nums">
                {activeMilestone?.untreated_volume_cm3 ?? "--"} cm³
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Right: What-If Therapy Control Deck + Growth Curve Analytics */}
      <div className="xl:col-span-7 flex flex-col gap-3">
        <div className="rounded-lg border border-borderSubtle bg-panel p-4">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-cyan-300">
              <Sparkles className="h-3.5 w-3.5" />
              <span>What-If Therapy Control Deck (3D Heterogeneous WM/GM/CSF PDE)</span>
            </div>
            {sim && (
              <span className="font-mono text-[11px] text-emerald-300 tabular-nums">
                CPU Solved in {sim.runtime_seconds}s
              </span>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {THERAPY_MODES.map((tm) => (
              <button
                key={tm.id}
                type="button"
                onClick={() => setTherapyMode(tm.id)}
                className={`rounded-md border px-2.5 py-2 text-xs font-medium transition ${
                  therapyMode === tm.id
                    ? "border-violet-400 bg-violet-500/20 text-violet-200"
                    : "border-borderSubtle bg-obsidian text-slate-300 hover:border-slate-600"
                }`}
              >
                {tm.label}
              </button>
            ))}
          </div>

          <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="rounded-md border border-borderSubtle bg-obsidian p-2.5 text-xs">
              <div className="mb-1 flex justify-between text-slate-300">
                <span>Surgical Resection Margin</span>
                <span className="font-mono font-bold text-cyan-300 tabular-nums">{marginMm} mm</span>
              </div>
              <input
                type="range"
                min={0}
                max={15}
                step={1}
                value={marginMm}
                onChange={(e) => setMarginMm(Number(e.target.value))}
                disabled={therapyMode !== "resection" && therapyMode !== "combined"}
                className="h-1.5 w-full accent-cyan-400 disabled:opacity-35"
              />
            </label>

            <label className="rounded-md border border-borderSubtle bg-obsidian p-2.5 text-xs">
              <div className="mb-1 flex justify-between text-slate-300">
                <span>Radiotherapy Dose (LQ Model)</span>
                <span className="font-mono font-bold text-violet-300 tabular-nums">{doseGy} Gy</span>
              </div>
              <input
                type="range"
                min={0}
                max={70}
                step={5}
                value={doseGy}
                onChange={(e) => setDoseGy(Number(e.target.value))}
                disabled={therapyMode !== "radiotherapy" && therapyMode !== "combined"}
                className="h-1.5 w-full accent-violet-400 disabled:opacity-35"
              />
            </label>
          </div>

          <div className="mt-3 flex items-center justify-between">
            {error ? <span className="text-xs text-red-400">{error}</span> : <span className="text-[11px] text-slate-400">Zero-flux Neumann boundary enforced at Skull &amp; CSF Ventricles</span>}
            <button
              type="button"
              onClick={() => runSimulation()}
              disabled={loading}
              className="rounded-md bg-violet-500 px-4 py-1.5 text-xs font-semibold text-white hover:bg-violet-400 disabled:opacity-50"
            >
              {loading ? "Simulating PDE..." : "Run PDE Simulation"}
            </button>
          </div>
        </div>

        {/* KPI Strip */}
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-lg border border-borderSubtle bg-panel p-3">
            <div className="text-[10px] uppercase text-slate-400">Projected 12m Vol</div>
            <div className="mt-1 font-mono text-lg font-bold text-violet-300 tabular-nums">
              {sim?.projected_12m_volume_cm3 ?? "--"} cm³
            </div>
          </div>
          <div className="rounded-lg border border-borderSubtle bg-panel p-3">
            <div className="flex items-center gap-1 text-[10px] uppercase text-slate-400">
              <TrendingDown className="h-3 w-3 text-emerald-400" />
              <span>Reduction vs Untreated</span>
            </div>
            <div className="mt-1 font-mono text-lg font-bold text-emerald-400 tabular-nums">
              {sim ? `${sim.volume_reduction_vs_untreated_pct}%` : "--"}
            </div>
          </div>
          <div className="rounded-lg border border-borderSubtle bg-panel p-3">
            <div className="flex items-center gap-1 text-[10px] uppercase text-slate-400">
              <Timer className="h-3 w-3 text-cyan-400" />
              <span>Time to Progression</span>
            </div>
            <div className="mt-1 font-mono text-base font-bold text-cyan-300 tabular-nums">
              {sim ? (sim.time_to_progression_days ? `${sim.time_to_progression_days} d` : "> 360 d") : "--"}
            </div>
          </div>
          <div className="rounded-lg border border-borderSubtle bg-panel p-3">
            <div className="text-[10px] uppercase text-slate-400">Recurrence Risk</div>
            <div className="mt-1 font-mono text-lg font-bold text-amber-300 tabular-nums">
              {sim ? `${sim.recurrence_risk_pct}%` : "--"}
            </div>
          </div>
        </div>

        {/* Recharts Growth Trajectory */}
        <div className="flex-1 rounded-lg border border-borderSubtle bg-panel p-4">
          <div className="mb-2 text-xs font-semibold text-slate-200">
            Tumor Growth Trajectory (Volume cm³ across 0–12 Months)
          </div>
          <div className="h-[240px] w-full">
            {sim && (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={sim.milestones}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="month" stroke="#94A3B8" tickFormatter={(v) => `T+${v}m`} fontSize={11} />
                  <YAxis stroke="#94A3B8" unit=" cm³" fontSize={11} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0D1422", borderColor: "#1E293B", fontSize: 12 }}
                  />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line
                    type="monotone"
                    dataKey="untreated_volume_cm3"
                    name="Natural History (Untreated)"
                    stroke="#EF4444"
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="simulated_volume_cm3"
                    name="Simulated Therapy"
                    stroke="#8B5CF6"
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="total_at_risk_cm3"
                    name="Core + Microscopic Halo"
                    stroke="#06B6D4"
                    strokeDasharray="4 4"
                    strokeWidth={1.8}
                  />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
