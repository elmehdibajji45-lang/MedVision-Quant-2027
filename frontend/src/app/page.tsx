"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  ArrowRightLeft,
  Brain,
  Cpu,
  LayoutGrid,
  ShieldCheck,
} from "lucide-react";
import CopilotDrawer from "@/components/CopilotDrawer";
import TopCommandBar from "@/components/TopCommandBar";
import UploadModal from "@/components/UploadModal";
import WorkspaceCounterfactualXAI from "@/components/WorkspaceCounterfactualXAI";
import WorkspaceDigitalTwin from "@/components/WorkspaceDigitalTwin";
import WorkspaceLongitudinal4D from "@/components/WorkspaceLongitudinal4D";
import WorkspaceMPR from "@/components/WorkspaceMPR";
import WorkspaceQuantizationLab from "@/components/WorkspaceQuantizationLab";
import { API_BASE, api, type StudyRecord, type TelemetryData } from "@/lib/api";

type WorkspaceId = "mpr" | "digital_twin" | "xai" | "quant" | "longitudinal";

const NAV_ITEMS: { id: WorkspaceId; label: string; short: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: "mpr", label: "MPR & 3D Viewer", short: "MPR 3D", icon: LayoutGrid },
  { id: "digital_twin", label: "4D Digital Twin", short: "Twin PDE", icon: Brain },
  { id: "xai", label: "Healthy Twin XAI", short: "XAI Twin", icon: ShieldCheck },
  { id: "quant", label: "Quantization Lab", short: "Edge AI", icon: Cpu },
  { id: "longitudinal", label: "4D Longitudinal", short: "T0 vs T1", icon: ArrowRightLeft },
];

export default function WorkstationPage() {
  const [workspace, setWorkspace] = useState<WorkspaceId>("mpr");
  const [studies, setStudies] = useState<StudyRecord[]>([]);
  const [activeStudyUid, setActiveStudyUid] = useState<string>("1.2.826.0.1.3680043.2027.1001");
  const [telemetry, setTelemetry] = useState<TelemetryData | null>(null);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [copilotOpen, setCopilotOpen] = useState(false);

  const [windowPreset, setWindowPreset] = useState<string>("auto");
  const [segTriggerCounter, setSegTriggerCounter] = useState(0);
  const [twinConfig, setTwinConfig] = useState({
    horizon: 6,
    therapy: "combined",
    dose: 60,
    token: 0,
  });
  const [benchRunToken, setBenchRunToken] = useState(0);
  const [voiceToast, setVoiceToast] = useState<string | null>(null);
  const [exportingSTL, setExportingSTL] = useState(false);
  const [exportingPDF, setExportingPDF] = useState(false);

  const showToast = useCallback((msg: string) => {
    setVoiceToast(msg);
    setTimeout(() => setVoiceToast(null), 4000);
  }, []);

  useEffect(() => {
    api.listStudies().then((list) => {
      setStudies(list);
      if (list.length > 0) {
        const preferred = list.find((s) => s.study_uid === "1.2.826.0.1.3680043.2027.1001") || list[0];
        setActiveStudyUid(preferred.study_uid);
      }
    }).catch(() => {});
  }, []);

  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const t = await api.telemetry();
        if (active) setTelemetry(t);
      } catch {
        // Backend warming up
      }
    };
    poll();
    const iv = setInterval(poll, 2200);
    return () => {
      active = false;
      clearInterval(iv);
    };
  }, []);

  const handleExportSTL = useCallback(async () => {
    setExportingSTL(true);
    try {
      const m = await api.getMesh(activeStudyUid);
      window.open(`${API_BASE}${m.stl_url}`, "_blank");
      showToast("3D Marching Cubes .STL exported.");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "STL export requires a 3D MRI/CT study.");
    } finally {
      setExportingSTL(false);
    }
  }, [activeStudyUid, showToast]);

  const handleExportPDF = useCallback(async () => {
    setExportingPDF(true);
    try {
      const pdf = await api.exportClinicalPdf(activeStudyUid);
      window.open(`${API_BASE}${pdf.download_url}`, "_blank");
      showToast("Verified Clinical PDF Report downloaded.");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "PDF generation failed.");
    } finally {
      setExportingPDF(false);
    }
  }, [activeStudyUid, showToast]);

  const handleVoiceTranscript = useCallback(
    async (transcript: string) => {
      try {
        const res = await api.voiceCommand(transcript);
        showToast(res.confirmation);
        if (!res.matched) return;

        switch (res.action) {
          case "segment_tumor":
            setWorkspace("mpr");
            setSegTriggerCounter((c) => c + 1);
            break;
          case "simulate_digital_twin":
            setWorkspace("digital_twin");
            setTwinConfig((prev) => ({
              ...prev,
              horizon: Number(res.params.horizon_months ?? 6),
              therapy: "natural_history",
              token: prev.token + 1,
            }));
            break;
          case "apply_radiotherapy":
            setWorkspace("digital_twin");
            setTwinConfig((prev) => ({
              ...prev,
              therapy: "radiotherapy",
              dose: Number(res.params.total_dose_gy ?? 60),
              token: prev.token + 1,
            }));
            break;
          case "apply_resection":
            setWorkspace("digital_twin");
            setTwinConfig((prev) => ({
              ...prev,
              therapy: "resection",
              token: prev.token + 1,
            }));
            break;
          case "show_healthy_twin":
            setWorkspace("xai");
            break;
          case "set_window":
            setWorkspace("mpr");
            setWindowPreset(String(res.params.preset ?? "bone"));
            break;
          case "run_benchmark":
            setWorkspace("quant");
            setBenchRunToken((t) => t + 1);
            break;
          case "export_stl":
            await handleExportSTL();
            break;
          case "export_pdf":
            await handleExportPDF();
            break;
          case "compare_4d":
            setWorkspace("longitudinal");
            break;
        }
      } catch (err) {
        showToast(err instanceof Error ? err.message : "Voice dispatch failed.");
      }
    },
    [handleExportPDF, handleExportSTL, showToast]
  );

  return (
    <div className="flex min-h-screen flex-col bg-obsidian text-slate-100">
      <TopCommandBar
        studies={studies}
        activeStudyUid={activeStudyUid}
        onSelectStudy={(uid) => {
          setActiveStudyUid(uid);
          setWindowPreset("auto");
        }}
        onOpenUpload={() => setUploadOpen(true)}
        telemetry={telemetry}
        onVoiceTranscript={handleVoiceTranscript}
        voiceToast={voiceToast}
        onExportSTL={handleExportSTL}
        onExportPDF={handleExportPDF}
        exportingSTL={exportingSTL}
        exportingPDF={exportingPDF}
        copilotOpen={copilotOpen}
        onToggleCopilot={() => setCopilotOpen((o) => !o)}
      />

      <div className="flex flex-1">
        {/* Left Navigation Rail (5 Clinical Workspaces) */}
        <nav className="flex w-20 shrink-0 flex-col items-center gap-2 border-r border-borderSubtle bg-panel py-4 md:w-48 md:items-stretch md:px-3">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = workspace === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setWorkspace(item.id)}
                className={`flex items-center gap-2.5 rounded-lg border px-2.5 py-2.5 text-left text-xs font-medium transition ${
                  active
                    ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-200 shadow-[0_0_16px_rgba(6,182,212,0.16)]"
                    : "border-transparent text-slate-400 hover:border-borderSubtle hover:bg-panelElevated hover:text-slate-200"
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? "text-cyan-400" : "text-slate-400"}`} />
                <span className="hidden md:inline">{item.label}</span>
                <span className="md:hidden text-[10px]">{item.short}</span>
              </button>
            );
          })}

          <div className="mt-auto hidden md:block rounded-lg border border-borderSubtle bg-obsidian p-2.5 text-[10px] text-slate-400">
            <div className="flex items-center gap-1.5 font-semibold text-emerald-400">
              <Activity className="h-3 w-3" />
              <span>Local PACS Active</span>
            </div>
            <p className="mt-1 leading-snug">
              SQLite + DICOMweb QIDO/WADO/STOW. Zero Docker &amp; zero cloud required.
            </p>
          </div>
        </nav>

        {/* Active Workspace Canvas */}
        <main className="flex-1 overflow-y-auto p-4 lg:p-5">
          {workspace === "mpr" && (
            <WorkspaceMPR
              studyUid={activeStudyUid}
              windowPreset={windowPreset}
              onChangeWindowPreset={setWindowPreset}
              segTriggerCounter={segTriggerCounter}
            />
          )}
          {workspace === "digital_twin" && (
            <WorkspaceDigitalTwin
              studyUid={activeStudyUid}
              initialHorizon={twinConfig.horizon}
              initialTherapy={twinConfig.therapy}
              initialDose={twinConfig.dose}
              autoRunToken={twinConfig.token}
            />
          )}
          {workspace === "xai" && <WorkspaceCounterfactualXAI studyUid={activeStudyUid} />}
          {workspace === "quant" && <WorkspaceQuantizationLab autoRunToken={benchRunToken} />}
          {workspace === "longitudinal" && <WorkspaceLongitudinal4D />}
        </main>
      </div>

      <UploadModal
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUploaded={(rec) => {
          setStudies((prev) => [rec, ...prev.filter((s) => s.study_uid !== rec.study_uid)]);
          setActiveStudyUid(rec.study_uid);
          setWorkspace("mpr");
          showToast(`Ingested & HIPAA-anonymized: ${rec.study_description}`);
        }}
      />

      <CopilotDrawer open={copilotOpen} onClose={() => setCopilotOpen(false)} studyUid={activeStudyUid} />
    </div>
  );
}
