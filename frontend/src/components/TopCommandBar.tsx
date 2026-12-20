"use client";

import React, { useEffect, useState } from "react";
import {
  Activity,
  Bot,
  Cpu,
  Download,
  FileText,
  Lock,
  Mic,
  MicOff,
  Upload,
} from "lucide-react";
import type { StudyRecord, TelemetryData } from "@/lib/api";

interface TopCommandBarProps {
  studies: StudyRecord[];
  activeStudyUid: string;
  onSelectStudy: (uid: string) => void;
  onOpenUpload: () => void;
  telemetry: TelemetryData | null;
  onVoiceTranscript: (transcript: string) => void;
  voiceToast: string | null;
  onExportSTL: () => void;
  onExportPDF: () => void;
  exportingSTL: boolean;
  exportingPDF: boolean;
  copilotOpen: boolean;
  onToggleCopilot: () => void;
}

export default function TopCommandBar({
  studies,
  activeStudyUid,
  onSelectStudy,
  onOpenUpload,
  telemetry,
  onVoiceTranscript,
  voiceToast,
  onExportSTL,
  onExportPDF,
  exportingSTL,
  exportingPDF,
  copilotOpen,
  onToggleCopilot,
}: TopCommandBarProps) {
  const [listening, setListening] = useState(false);
  const [voiceInputOpen, setVoiceInputOpen] = useState(false);
  const [manualCmd, setManualCmd] = useState("");
  const [waveBars, setWaveBars] = useState<number[]>([35, 60, 45, 80, 50]);

  useEffect(() => {
    if (!listening) return;
    const iv = setInterval(() => {
      setWaveBars([
        25 + Math.random() * 75,
        25 + Math.random() * 75,
        25 + Math.random() * 75,
        25 + Math.random() * 75,
        25 + Math.random() * 75,
      ]);
    }, 120);
    return () => clearInterval(iv);
  }, [listening]);

  const handleMicToggle = () => {
    const win = window as unknown as {
      SpeechRecognition?: new () => {
        lang: string;
        interimResults: boolean;
        maxAlternatives: number;
        onresult: ((e: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
        onerror: (() => void) | null;
        onend: (() => void) | null;
        start: () => void;
      };
      webkitSpeechRecognition?: new () => {
        lang: string;
        interimResults: boolean;
        maxAlternatives: number;
        onresult: ((e: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
        onerror: (() => void) | null;
        onend: (() => void) | null;
        start: () => void;
      };
    };
    const SpeechRec = win.SpeechRecognition || win.webkitSpeechRecognition;

    if (!SpeechRec) {
      setVoiceInputOpen((v) => !v);
      return;
    }

    if (listening) {
      setListening(false);
      return;
    }

    try {
      const rec = new SpeechRec();
      rec.lang = "en-US";
      rec.interimResults = false;
      rec.maxAlternatives = 1;
      setListening(true);
      rec.onresult = (event) => {
        const txt = event.results?.[0]?.[0]?.transcript || "";
        setListening(false);
        if (txt.trim()) {
          onVoiceTranscript(txt.trim());
        }
      };
      rec.onerror = () => {
        setListening(false);
        setVoiceInputOpen(true);
      };
      rec.onend = () => setListening(false);
      rec.start();
    } catch {
      setListening(false);
      setVoiceInputOpen(true);
    }
  };

  const vramAlloc = telemetry?.vram_pytorch_allocated_mb ?? 0;
  const vramCap = telemetry?.vram_cap_mb ?? 3300;
  const vramTotal = telemetry?.vram_total_mb ?? 4096;
  const vramDriver = telemetry?.vram_driver_used_mb ?? vramAlloc;
  const vramNearCap = vramAlloc > 2900 || vramDriver > 3650;
  const vramPct = Math.min(100, Math.round((vramDriver / Math.max(vramTotal, 1)) * 100));

  return (
    <header className="relative z-30 flex flex-wrap items-center justify-between gap-3 border-b border-borderSubtle bg-panel px-4 py-2.5">
      {/* Left: Brand & Study Selector */}
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/15 shadow-[0_0_16px_rgba(6,182,212,0.22)]">
            <Activity className="h-4 w-4 text-cyan-400" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-sm font-bold tracking-tight text-white">MedVision-Quant 2027</span>
              <span className="rounded border border-cyan-500/40 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-cyan-300">
                GENESIS LOCAL
              </span>
            </div>
            <p className="text-[10px] text-slate-400">Multi-Modal Predictive Digital Twin & Edge AI</p>
          </div>
        </div>

        <div className="h-6 w-px bg-borderSubtle hidden xl:block" />

        <div className="flex items-center gap-2">
          <select
            aria-label="Active Clinical Study"
            value={activeStudyUid}
            onChange={(e) => onSelectStudy(e.target.value)}
            className="max-w-[260px] rounded-md border border-borderSubtle bg-obsidian px-2.5 py-1.5 text-xs text-slate-200 outline-none focus:border-cyan-500"
          >
            {studies.map((s) => (
              <option key={s.study_uid} value={s.study_uid}>
                [{s.modality}] {s.study_description}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={onOpenUpload}
            className="flex items-center gap-1.5 rounded-md border border-borderSubtle bg-panelElevated px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-300"
          >
            <Upload className="h-3.5 w-3.5 text-cyan-400" />
            <span>Upload DICOM / NIfTI</span>
          </button>
        </div>
      </div>

      {/* Center: Live Hardware Telemetry Strip */}
      <div className="flex flex-wrap items-center gap-3 rounded-lg border border-borderSubtle bg-obsidian/80 px-3 py-1.5 text-xs">
        <div className="flex items-center gap-2">
          <Cpu className={`h-3.5 w-3.5 ${vramNearCap ? "text-amber-400" : "text-cyan-400"}`} />
          <div>
            <div className="flex items-center gap-1.5">
              <span className="text-[10px] uppercase tracking-wider text-slate-400">GTX 1650 VRAM</span>
              <span
                className={`font-mono text-[11px] font-semibold tabular-nums ${
                  vramNearCap ? "text-amber-400" : "text-cyan-300"
                }`}
              >
                {(vramDriver / 1024).toFixed(2)} / {(vramTotal / 1024).toFixed(1)} GB
              </span>
              <span className="font-mono text-[10px] text-slate-500 tabular-nums">
                (PyTorch {vramAlloc.toFixed(0)}/{vramCap.toFixed(0)} MB)
              </span>
            </div>
            <div className="mt-0.5 h-1 w-40 overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full transition-all ${vramNearCap ? "bg-amber-400" : "bg-cyan-400"}`}
                style={{ width: `${vramPct}%` }}
              />
            </div>
          </div>
        </div>

        <div className="h-5 w-px bg-borderSubtle" />

        <div className="flex flex-col">
          <span className="text-[10px] uppercase tracking-wider text-slate-400">System RAM</span>
          <span className="font-mono text-[11px] font-semibold text-slate-200 tabular-nums">
            {telemetry ? `${telemetry.ram_used_gb.toFixed(1)} / ${telemetry.ram_total_gb.toFixed(0)} GB` : "-- / 32 GB"}
          </span>
        </div>

        <div className="h-5 w-px bg-borderSubtle" />

        <div className="flex flex-col">
          <span className="text-[10px] uppercase tracking-wider text-slate-400">Active CUDA</span>
          <span className="font-mono text-[11px] text-violet-300">
            {telemetry?.active_cuda_model ?? "Idle (Offloaded)"}
          </span>
        </div>

        <div className="flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-0.5 text-[10px] font-semibold text-emerald-300">
          <Lock className="h-3 w-3" />
          <span>100% OFFLINE</span>
        </div>
      </div>

      {/* Right: Sterile Voice, STL, PDF & Copilot */}
      <div className="flex items-center gap-2">
        <div className="relative flex items-center gap-1">
          <button
            type="button"
            onClick={handleMicToggle}
            className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium transition ${
              listening
                ? "border-cyan-400 bg-cyan-500/20 text-cyan-200 shadow-[0_0_15px_rgba(6,182,212,0.35)]"
                : "border-cyan-500/40 bg-cyan-500/10 text-cyan-300 hover:bg-cyan-500/20"
            }`}
            title="Sterile Operating Room Voice Control"
          >
            {listening ? <Mic className="h-3.5 w-3.5 animate-pulse" /> : <MicOff className="h-3.5 w-3.5" />}
            <span>Voice OR</span>
            {listening && (
              <span className="ml-1 flex items-end gap-0.5 h-3">
                {waveBars.map((h, i) => (
                  <span key={i} className="w-0.5 bg-cyan-300 rounded-full" style={{ height: `${h}%` }} />
                ))}
              </span>
            )}
          </button>
          <button
            type="button"
            onClick={() => setVoiceInputOpen((v) => !v)}
            className="rounded-md border border-borderSubtle bg-panelElevated px-2 py-1.5 text-[11px] text-slate-300 hover:text-cyan-300"
            title="Type or trigger sterile voice command"
          >
            Cmd
          </button>

          {voiceInputOpen && (
            <div className="absolute right-0 top-10 z-50 w-72 rounded-lg border border-cyan-500/40 bg-panel p-3 shadow-2xl">
              <div className="mb-1.5 text-[11px] font-semibold text-cyan-300">Sterile OR Command Console</div>
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  if (manualCmd.trim()) {
                    onVoiceTranscript(manualCmd.trim());
                    setManualCmd("");
                    setVoiceInputOpen(false);
                  }
                }}
                className="flex gap-1.5"
              >
                <input
                  value={manualCmd}
                  onChange={(e) => setManualCmd(e.target.value)}
                  placeholder='e.g. "Apply radiotherapy 60 gray"'
                  className="flex-1 rounded border border-borderSubtle bg-obsidian px-2 py-1 text-xs text-slate-200 outline-none focus:border-cyan-500"
                />
                <button
                  type="submit"
                  className="rounded bg-cyan-500 px-2.5 py-1 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
                >
                  Run
                </button>
              </form>
              <div className="mt-2 flex flex-wrap gap-1">
                {[
                  "Segment tumor",
                  "Simulate 6 months",
                  "Apply radiotherapy 60 gray",
                  "Show healthy twin",
                  "Switch to bone window",
                  "Run quantization benchmark",
                  "Export 3D STL",
                  "Generate clinical PDF",
                ].map((c) => (
                  <button
                    key={c}
                    type="button"
                    onClick={() => {
                      onVoiceTranscript(c);
                      setVoiceInputOpen(false);
                    }}
                    className="rounded border border-borderSubtle bg-obsidian px-1.5 py-0.5 text-[10px] text-slate-300 hover:border-cyan-500/50 hover:text-cyan-300"
                  >
                    {c}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onExportSTL}
          disabled={exportingSTL}
          className="flex items-center gap-1.5 rounded-md border border-borderSubtle bg-panelElevated px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-500/50 hover:text-cyan-300 disabled:opacity-50"
        >
          <Download className="h-3.5 w-3.5 text-cyan-400" />
          <span>{exportingSTL ? "Exporting..." : "Export .STL"}</span>
        </button>

        <button
          type="button"
          onClick={onExportPDF}
          disabled={exportingPDF}
          className="flex items-center gap-1.5 rounded-md border border-borderSubtle bg-panelElevated px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:border-emerald-500/50 hover:text-emerald-300 disabled:opacity-50"
        >
          <FileText className="h-3.5 w-3.5 text-emerald-400" />
          <span>{exportingPDF ? "Building PDF..." : "Clinical PDF"}</span>
        </button>

        <button
          type="button"
          onClick={onToggleCopilot}
          className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-semibold transition ${
            copilotOpen
              ? "border-violet-400 bg-violet-500/20 text-violet-200"
              : "border-violet-500/40 bg-violet-500/10 text-violet-300 hover:bg-violet-500/20"
          }`}
        >
          <Bot className="h-3.5 w-3.5" />
          <span>AI Copilot</span>
        </button>
      </div>

      {voiceToast && (
        <div className="fixed right-5 top-16 z-50 rounded-lg border border-cyan-500/50 bg-panel px-3.5 py-2 text-xs text-cyan-200 shadow-2xl">
          <span className="font-semibold text-cyan-400">VOICE OR:</span> {voiceToast}
        </div>
      )}
    </header>
  );
}
