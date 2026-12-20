"use client";

import React, { useState } from "react";
import { ShieldCheck, Upload, X } from "lucide-react";
import { api, type StudyRecord } from "@/lib/api";

interface UploadModalProps {
  open: boolean;
  onClose: () => void;
  onUploaded: (study: StudyRecord) => void;
}

export default function UploadModal({ open, onClose, onUploaded }: UploadModalProps) {
  const [file, setFile] = useState<File | null>(null);
  const [description, setDescription] = useState("");
  const [bodyPart, setBodyPart] = useState("");
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const rec = await api.uploadStudy(file, description, bodyPart);
      onUploaded(rec);
      setFile(null);
      setDescription("");
      setBodyPart("");
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="w-full max-w-md rounded-xl border border-borderSubtle bg-panel p-5 shadow-2xl">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-bold text-white">Ingest Local Study (STOW-RS PACS)</h2>
          <button type="button" onClick={onClose} className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white">
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mb-3 flex items-start gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-2.5 text-[11px] text-emerald-300">
          <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0" />
          <span>
            Automatic HIPAA/RGPD Anonymizer enabled: PatientName, PatientID, BirthDate, Institution &amp; Private Tags are scrubbed locally prior to SQLite PACS storage.
          </span>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3">
          <label className="flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed border-cyan-500/40 bg-obsidian p-6 text-center hover:border-cyan-400">
            <Upload className="mb-2 h-6 w-6 text-cyan-400" />
            <span className="text-xs font-medium text-slate-200">
              {file ? file.name : "Select .dcm, .nii, .nii.gz, .png or .jpg"}
            </span>
            <span className="mt-1 text-[10px] text-slate-500">100% Local Processing — Zero Cloud Upload</span>
            <input
              type="file"
              accept=".dcm,.dicom,.nii,.nii.gz,.gz,.png,.jpg,.jpeg"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="hidden"
            />
          </label>

          <input
            type="text"
            placeholder="Study description (optional)"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            className="w-full rounded-md border border-borderSubtle bg-obsidian px-3 py-1.5 text-xs text-slate-200 outline-none focus:border-cyan-500"
          />

          <input
            type="text"
            placeholder="Body part (e.g. BRAIN, HEAD, CHEST)"
            value={bodyPart}
            onChange={(e) => setBodyPart(e.target.value)}
            className="w-full rounded-md border border-borderSubtle bg-obsidian px-3 py-1.5 text-xs text-slate-200 outline-none focus:border-cyan-500"
          />

          {error && <div className="rounded bg-red-500/15 p-2 text-xs text-red-300">{error}</div>}

          <div className="flex justify-end gap-2 pt-1">
            <button
              type="button"
              onClick={onClose}
              className="rounded-md border border-borderSubtle px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={!file || uploading}
              className="rounded-md bg-cyan-500 px-4 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
            >
              {uploading ? "Ingesting & Anonymizing..." : "Ingest into Local PACS"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
