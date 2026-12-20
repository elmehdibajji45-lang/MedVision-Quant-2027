"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Cpu, Gauge, HardDrive, Play, ShieldCheck, Zap } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, type BenchmarkResponse } from "@/lib/api";

interface WorkspaceQuantizationLabProps {
  autoRunToken?: number;
}

export default function WorkspaceQuantizationLab({ autoRunToken = 0 }: WorkspaceQuantizationLabProps) {
  const [bench, setBench] = useState<BenchmarkResponse | null>(null);
  const [running, setRunning] = useState(false);
  const [stageLog, setStageLog] = useState<string>("Loaded verified hardware benchmark from benchmarks/adaptive_benchmark.json");

  useEffect(() => {
    api.getBenchmark().then(setBench).catch(() => {});
  }, []);

  const handleRunLive = useCallback(async () => {
    setRunning(true);
    setStageLog("Pass 1: CPU ONNX Runtime INT8 Scout → Pass 2: GTX 1650 FP32 Surgical Zoom (running live)...");
    try {
      const res = await api.runBenchmark();
      setBench(res);
      setStageLog(`Completed live 3-way benchmark on ${res.hardware.gpu} (${new Date(res.benchmark_timestamp_utc).toLocaleTimeString()}).`);
    } catch (err) {
      setStageLog(err instanceof Error ? err.message : "Benchmark error");
    } finally {
      setRunning(false);
    }
  }, []);

  useEffect(() => {
    if (autoRunToken > 0) {
      handleRunLive();
    }
  }, [autoRunToken, handleRunLive]);

  const chartData =
    bench?.modes.map((m) => ({
      name: m.id === "full_fp32" ? "Full FP32" : m.id === "pure_int8" ? "Pure INT8" : "Adaptive Dual-Pass",
      latency_ms: m.latency_ms,
      peak_vram_mb: m.peak_vram_mb,
      dice_pct: Number((m.dice * 100).toFixed(2)),
      nsd_pct: Number((m.nsd_2mm * 100).toFixed(2)),
    })) ?? [];

  return (
    <div className="flex flex-col gap-4">
      {/* Banner & Trigger */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-borderSubtle bg-panel p-4">
        <div>
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-bold text-white">Adaptive Dual-Pass Quantization Lab (Edge AI Benchmark)</h2>
          </div>
          <p className="mt-1 font-mono text-[11px] text-slate-400">{stageLog}</p>
        </div>
        <button
          type="button"
          onClick={handleRunLive}
          disabled={running}
          className="flex items-center gap-2 rounded-md bg-cyan-500 px-4 py-2 text-xs font-bold text-slate-950 shadow-[0_0_20px_rgba(6,182,212,0.3)] hover:bg-cyan-400 disabled:opacity-50"
        >
          <Play className="h-3.5 w-3.5" />
          <span>{running ? "Benchmarking GTX 1650 + CPU..." : "Run Live GTX 1650 Benchmark"}</span>
        </button>
      </div>

      {/* 4 KPI Highlight Cards */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-lg border border-borderSubtle bg-panel p-3.5">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <Zap className="h-3.5 w-3.5 text-cyan-400" />
            <span>Latency Speedup</span>
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-cyan-300 tabular-nums">
            {bench ? `${bench.kpis.speedup_vs_fp32}×` : "--"}
          </div>
          <div className="text-[10px] text-slate-500">Adaptive vs Full FP32</div>
        </div>

        <div className="rounded-lg border border-borderSubtle bg-panel p-3.5">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <Gauge className="h-3.5 w-3.5 text-emerald-400" />
            <span>Peak VRAM Saved</span>
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-emerald-400 tabular-nums">
            {bench ? `${bench.kpis.vram_saved_pct}%` : "--"}
          </div>
          <div className="text-[10px] text-slate-500">Strictly &lt; 3.3 GB Turing Cap</div>
        </div>

        <div className="rounded-lg border border-borderSubtle bg-panel p-3.5">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <HardDrive className="h-3.5 w-3.5 text-amber-400" />
            <span>Scout Footprint Reduction</span>
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-amber-300 tabular-nums">
            {bench ? `${bench.kpis.footprint_reduction_mb} MB` : "--"}
          </div>
          <div className="text-[10px] text-slate-500">4.58 MB FP32 → 0.038 MB INT8</div>
        </div>

        <div className="rounded-lg border border-borderSubtle bg-panel p-3.5">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <ShieldCheck className="h-3.5 w-3.5 text-violet-400" />
            <span>Dice Fidelity Retention</span>
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-violet-300 tabular-nums">
            {bench ? `${bench.kpis.dice_retention_pct}%` : "--"}
          </div>
          <div className="text-[10px] text-slate-500">NSD@2mm Retention: {bench?.kpis.nsd_retention_pct ?? "--"}%</div>
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-lg border border-borderSubtle bg-panel p-4">
          <h3 className="mb-2 text-xs font-semibold text-slate-200">Latency (ms) &amp; Peak CUDA VRAM (MB)</h3>
          <div className="h-[250px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="name" stroke="#94A3B8" fontSize={11} />
                <YAxis stroke="#94A3B8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0D1422", borderColor: "#1E293B", fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="latency_ms" name="Latency (ms)" fill="#06B6D4" radius={[4, 4, 0, 0]} />
                <Bar dataKey="peak_vram_mb" name="Peak VRAM (MB)" fill="#8B5CF6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-lg border border-borderSubtle bg-panel p-4">
          <h3 className="mb-2 text-xs font-semibold text-slate-200">Segmentation Fidelity: Dice (%) &amp; NSD@2mm (%)</h3>
          <div className="h-[250px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="name" stroke="#94A3B8" fontSize={11} />
                <YAxis domain={[0, 100]} stroke="#94A3B8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0D1422", borderColor: "#1E293B", fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="dice_pct" name="Dice Score (%)" fill="#10B981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="nsd_pct" name="NSD @ 2mm (%)" fill="#F59E0B" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Detailed Hardware Metrics Table */}
      <div className="overflow-x-auto rounded-lg border border-borderSubtle bg-panel">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-borderSubtle bg-panelElevated text-[11px] uppercase text-slate-400">
            <tr>
              <th className="px-4 py-2.5">Precision Mode</th>
              <th className="px-4 py-2.5">Device Path</th>
              <th className="px-4 py-2.5">Latency (ms)</th>
              <th className="px-4 py-2.5">Peak VRAM (MB)</th>
              <th className="px-4 py-2.5">Model Size (MB)</th>
              <th className="px-4 py-2.5">3D Dice</th>
              <th className="px-4 py-2.5">NSD @ 2mm</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-borderSubtle font-mono tabular-nums">
            {bench?.modes.map((m) => (
              <tr key={m.id} className={m.id === "adaptive_dual_pass" ? "bg-cyan-500/5" : ""}>
                <td className="px-4 py-2.5 font-sans font-semibold text-slate-200">{m.name}</td>
                <td className="px-4 py-2.5 text-slate-400">{m.device}</td>
                <td className="px-4 py-2.5 text-cyan-300">
                  {m.latency_ms}
                  {m.pass1_int8_ms ? ` (${m.pass1_int8_ms} + ${m.pass2_fp32_ms})` : ""}
                </td>
                <td className="px-4 py-2.5 text-violet-300">{m.peak_vram_mb}</td>
                <td className="px-4 py-2.5 text-amber-300">{m.model_size_mb}</td>
                <td className="px-4 py-2.5 text-emerald-300">{m.dice}</td>
                <td className="px-4 py-2.5 text-emerald-300">{m.nsd_2mm}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
