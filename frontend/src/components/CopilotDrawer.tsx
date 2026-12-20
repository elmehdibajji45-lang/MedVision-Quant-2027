"use client";

import React, { useState } from "react";
import { AlertTriangle, Bot, CheckCircle2, Send, Wrench, X } from "lucide-react";
import { api, type CopilotResponse } from "@/lib/api";

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  meta?: CopilotResponse;
}

interface CopilotDrawerProps {
  open: boolean;
  onClose: () => void;
  studyUid: string;
}

const QUICK_PROMPTS = [
  "Generate RANO/RECIST Summary",
  "Compare Surgery vs 60Gy Radiotherapy",
  "Audit Quantization Safety",
];

export default function CopilotDrawer({ open, onClose, studyUid }: CopilotDrawerProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      role: "assistant",
      content:
        "MedVision-Quant 2027 Offline Clinical Copilot ready. Every numeric claim is verified against live radiomics, Digital Twin PDE, and GTX 1650 benchmark outputs.",
    },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);

  if (!open) return null;

  const sendPrompt = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed || loading) return;
    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setInput("");
    setLoading(true);
    try {
      const resp = await api.copilotChat(trimmed, studyUid);
      setMessages((prev) => [...prev, { role: "assistant", content: resp.reply, meta: resp }]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: err instanceof Error ? err.message : "Copilot request failed.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <aside className="fixed inset-y-0 right-0 z-40 flex w-full max-w-md flex-col border-l border-borderSubtle bg-panel shadow-2xl">
      <div className="flex items-center justify-between border-b border-borderSubtle px-4 py-3">
        <div className="flex items-center gap-2">
          <Bot className="h-4 w-4 text-violet-400" />
          <div>
            <div className="text-xs font-bold text-white">Zero-Hallucination Clinical Copilot</div>
            <div className="text-[10px] text-emerald-400">100% Local Ollama / Deterministic Engine</div>
          </div>
        </div>
        <button type="button" onClick={onClose} className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white">
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Quick Clinical Prompts */}
      <div className="flex flex-wrap gap-1.5 border-b border-borderSubtle bg-obsidian/70 px-3 py-2">
        {QUICK_PROMPTS.map((p) => (
          <button
            key={p}
            type="button"
            onClick={() => sendPrompt(p)}
            disabled={loading}
            className="rounded-full border border-violet-500/40 bg-violet-500/10 px-2.5 py-1 text-[10px] font-medium text-violet-200 hover:bg-violet-500/20 disabled:opacity-50"
          >
            {p}
          </button>
        ))}
      </div>

      {/* Messages */}
      <div className="flex-1 space-y-3 overflow-y-auto p-4 text-xs">
        {messages.map((m, idx) => (
          <div key={idx} className={`flex flex-col gap-1.5 ${m.role === "user" ? "items-end" : "items-start"}`}>
            <div
              className={`max-w-[92%] rounded-lg p-3 whitespace-pre-wrap leading-relaxed ${
                m.role === "user"
                  ? "bg-cyan-500/20 border border-cyan-500/40 text-cyan-100"
                  : "bg-obsidian border border-borderSubtle text-slate-200"
              }`}
            >
              {m.content}
            </div>

            {m.meta && (
              <div className="w-full space-y-1.5">
                {m.meta.tool_trace.length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    {m.meta.tool_trace.map((t, ti) => (
                      <span
                        key={ti}
                        className="inline-flex items-center gap-1 rounded border border-slate-700 bg-panelElevated px-1.5 py-0.5 font-mono text-[10px] text-cyan-300"
                      >
                        <Wrench className="h-2.5 w-2.5" />
                        {t}
                      </span>
                    ))}
                  </div>
                )}

                {m.meta.verified_facts.length > 0 && (
                  <div className="flex flex-wrap gap-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 p-1.5">
                    {m.meta.verified_facts.map((vf, vi) => (
                      <span
                        key={vi}
                        className="inline-flex items-center gap-1 font-mono text-[10px] text-emerald-300"
                      >
                        <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                        {vf.claim}: {vf.value}
                      </span>
                    ))}
                  </div>
                )}

                {m.meta.corrections.length > 0 && (
                  <div className="rounded-md border border-amber-500/40 bg-amber-500/10 p-1.5 text-[10px] text-amber-200">
                    <AlertTriangle className="inline h-3 w-3 mr-1 text-amber-400" />
                    Auto-corrected {m.meta.corrections.length} discrepancy(ies) against engine truth.
                  </div>
                )}
              </div>
            )}
          </div>
        ))}
        {loading && <div className="text-[11px] text-violet-300 animate-pulse">Calling local engines &amp; verifying numerical claims...</div>}
      </div>

      {/* Input */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          sendPrompt(input);
        }}
        className="flex gap-2 border-t border-borderSubtle p-3"
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about tumor metrics, PDE therapy, or INT8 safety..."
          className="flex-1 rounded-md border border-borderSubtle bg-obsidian px-3 py-1.5 text-xs text-slate-200 outline-none focus:border-violet-400"
        />
        <button
          type="submit"
          disabled={loading || !input.trim()}
          className="rounded-md bg-violet-500 px-3 py-1.5 text-xs font-semibold text-white hover:bg-violet-400 disabled:opacity-50"
        >
          <Send className="h-3.5 w-3.5" />
        </button>
      </form>
    </aside>
  );
}
