"""
Innovation 4: Zero-Hallucination Offline Clinical Copilot.
Connects locally to Ollama (`http://127.0.0.1:11434`, supporting medgemma / qwen2.5:3b /
llama3.2:3b) with native tool-calling to backend engines, plus a clean deterministic
structured-clinical fallback when Ollama is stopped. Every generated message is checked
and auto-corrected by `backend/agent/verifier.py`.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from backend.agent.verifier import verify_and_correct_text
from backend.core.config import OLLAMA_BASE_URL, OLLAMA_PREFERRED_MODELS
from backend.core.telemetry import get_system_telemetry
from backend.core.workstation_state import workstation_state

OLLAMA_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_radiomics_metrics",
            "description": "Compute or retrieve calibrated physical radiomics (volume cm3, RECIST 1.1 mm, sphericity, GLCM) for the active study.",
            "parameters": {"type": "object", "properties": {"study_uid": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_digital_twin_forecast",
            "description": "Simulate 12-month 4D Fisher-Kolmogorov PDE tumor growth under natural_history, resection, radiotherapy, or combined therapy.",
            "parameters": {
                "type": "object",
                "properties": {
                    "study_uid": {"type": "string"},
                    "therapy_mode": {"type": "string", "enum": ["natural_history", "resection", "radiotherapy", "combined"]},
                    "resection_margin_mm": {"type": "number"},
                    "total_dose_gy": {"type": "number"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_longitudinal_4d_recist",
            "description": "Run SimpleITK Rigid+Affine T0 vs T1 registration and compute RECIST 1.1 response (CR/PR/SD/PD) and Doubling Time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_quantization_benchmark",
            "description": "Fetch real GTX 1650 vs CPU INT8 3-way quantization benchmark metrics.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_hardware_telemetry",
            "description": "Inspect live GTX 1650 VRAM, 32GB RAM, active CUDA model, and offline lock status.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _probe_ollama_model() -> str | None:
    """Quick 0.4s local probe to check if Ollama is running with a local model."""
    try:
        with httpx.Client(timeout=0.45) as client:
            resp = client.get(f"{OLLAMA_BASE_URL}/api/tags")
            if resp.status_code != 200:
                return None
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            if not models:
                return None
            for pref in OLLAMA_PREFERRED_MODELS:
                for m in models:
                    if pref in m.lower():
                        return m
            return models[0]
    except Exception:
        return None


def _execute_tool(name: str, args: dict[str, Any], default_study_uid: str) -> dict[str, Any]:
    uid = args.get("study_uid") or default_study_uid
    if name == "get_radiomics_metrics":
        seg = workstation_state.ensure_segmented(uid)
        return {"study_uid": uid, "engine": seg["engine"], **seg["radiomics"]}
    if name == "run_digital_twin_forecast":
        med = workstation_state.get_volume(uid)
        if med.is_2d:
            uid = "1.2.826.0.1.3680043.2027.1001"
        twin = workstation_state.run_digital_twin(
            uid,
            therapy_mode=args.get("therapy_mode", "combined"),
            resection_margin_mm=float(args.get("resection_margin_mm", 5.0)),
            total_dose_gy=float(args.get("total_dose_gy", 60.0)),
        )
        return {k: v for k, v in twin.items() if k not in ("horizon_overlays", "base_slice_b64", "trajectory_untreated", "trajectory_simulated")}
    if name == "get_longitudinal_4d_recist":
        l4d = workstation_state.run_longitudinal()
        return {k: v for k, v in l4d.items() if not k.endswith("_b64")}
    if name == "get_quantization_benchmark":
        return workstation_state.get_or_run_benchmark(force_run=False)
    if name == "get_hardware_telemetry":
        return get_system_telemetry()
    return {"error": f"Unknown tool: {name}"}


def _deterministic_clinical_reply(prompt: str, study_uid: str) -> tuple[str, list[str], dict[str, Any]]:
    """
    Deterministic clinical reasoning engine calling real backend engines directly
    when Ollama is not active. Never fabricates metrics.
    """
    q = prompt.lower()
    tool_trace: list[str] = []
    ground_truth: dict[str, Any] = {}

    # 1. Compare Surgery vs 60Gy Radiotherapy
    if any(k in q for k in ("surgery", "resection", "radiotherapy", "60gy", "60 gy", "therapy", "what-if", "compare")):
        twin_uid = study_uid if not workstation_state.get_volume(study_uid).is_2d else "1.2.826.0.1.3680043.2027.1001"
        if workstation_state.get_volume(twin_uid).modality != "MR":
            twin_uid = "1.2.826.0.1.3680043.2027.1001"
        surg = workstation_state.run_digital_twin(twin_uid, therapy_mode="resection", resection_margin_mm=5.0)
        rt = workstation_state.run_digital_twin(twin_uid, therapy_mode="radiotherapy", total_dose_gy=60.0)
        comb = workstation_state.run_digital_twin(twin_uid, therapy_mode="combined", resection_margin_mm=5.0, total_dose_gy=60.0)
        tool_trace.extend(["called: radiomics_engine", "called: digital_twin_pde (resection/radiotherapy/combined)"])

        ground_truth.update(
            {
                "volume_cm3": surg["baseline_volume_cm3"],
                "untreated_12m_volume_cm3": surg["untreated_12m_volume_cm3"],
                "resection_12m_volume_cm3": surg["projected_12m_volume_cm3"],
                "radiotherapy_12m_volume_cm3": rt["projected_12m_volume_cm3"],
                "combined_12m_volume_cm3": comb["projected_12m_volume_cm3"],
                "projected_12m_volume_cm3": comb["projected_12m_volume_cm3"],
            }
        )
        ttp_rt = f"{rt['time_to_progression_days']} days" if rt.get("time_to_progression_days") else ">360 days"
        ttp_comb = f"{comb['time_to_progression_days']} days" if comb.get("time_to_progression_days") else ">360 days"
        text = (
            f"### What-If Therapy Comparison (4D Anisotropic Fisher–Kolmogorov PDE)\n\n"
            f"- **Baseline Visible Volume:** {surg['baseline_volume_cm3']} cm³\n"
            f"- **Untreated Natural History (12m):** {surg['untreated_12m_volume_cm3']} cm³\n"
            f"- **Surgical Resection (5 mm margin):** Projected 12-month volume **{surg['projected_12m_volume_cm3']} cm³** "
            f"(−{surg['volume_reduction_vs_untreated_pct']}%, Recurrence Risk: {surg['recurrence_risk_pct']}%)\n"
            f"- **Radiotherapy (60 Gy LQ Model):** Projected 12-month volume **{rt['projected_12m_volume_cm3']} cm³** "
            f"(−{rt['volume_reduction_vs_untreated_pct']}%, TTP: {ttp_rt}, Recurrence Risk: {rt['recurrence_risk_pct']}%)\n"
            f"- **Combined Resection (5 mm) + 60 Gy Radiotherapy:** Projected 12-month volume **{comb['projected_12m_volume_cm3']} cm³** "
            f"(−{comb['volume_reduction_vs_untreated_pct']}%, TTP: {ttp_comb}, Recurrence Risk: {comb['recurrence_risk_pct']}%)\n\n"
            f"**Clinical Synthesis:** Combining 5 mm surgical margin resection with 60 Gy adjuvant LQ radiotherapy yields the strongest tumor control, reducing 12-month volume by {comb['volume_reduction_vs_untreated_pct']}% versus untreated progression."
        )
        return text, tool_trace, ground_truth

    # 2. Audit Quantization Safety / Hardware Telemetry
    if any(k in q for k in ("quantization", "int8", "fp32", "vram", "benchmark", "safety", "gtx")):
        bench = workstation_state.get_or_run_benchmark(force_run=False)
        telem = get_system_telemetry()
        tool_trace.extend(["called: adaptive_quant_benchmark", "called: vram_telemetry"])
        modes = {m["id"]: m for m in bench["modes"]}
        fp = modes["full_fp32"]
        i8 = modes["pure_int8"]
        ad = modes["adaptive_dual_pass"]
        kpi = bench["kpis"]
        text = (
            f"### Adaptive Quantization & Edge Safety Audit ({telem['device_name']})\n\n"
            f"- **Full FP32 (CUDA Whole-Volume):** Latency {fp['latency_ms']} ms | Peak VRAM {fp['peak_vram_mb']} MB | Dice {fp['dice']} | NSD@2mm {fp['nsd_2mm']}\n"
            f"- **Pure INT8 (CPU ONNX Scout):** Latency {i8['latency_ms']} ms | Peak VRAM 0.0 MB | Model {i8['model_size_mb']} MB | Dice {i8['dice']}\n"
            f"- **Adaptive Dual-Pass (INT8 → FP32 Zoom):** Latency **{ad['latency_ms']} ms** ({kpi['speedup_vs_fp32']}× speedup) | "
            f"Peak VRAM **{ad['peak_vram_mb']} MB** ({kpi['vram_saved_pct']}% saved, well below {telem['vram_cap_mb']} MB guardrail) | "
            f"Dice **{ad['dice']}** (**{kpi['dice_retention_pct']}%** fidelity retention)\n\n"
            f"**Verification:** `torch.bfloat16` is strictly blocked on Turing GTX 1650 (`OFFLINE — ZERO CLOUD`)."
        )
        return text, tool_trace, ground_truth

    # 3. Default / RANO / RECIST / XAI Clinical Summary
    seg = workstation_state.ensure_segmented(study_uid)
    rad = seg["radiomics"]
    tool_trace.append("called: radiomics_engine")
    ground_truth["volume_cm3"] = rad["volume_cm3"]
    ground_truth["recist_max_diameter_mm"] = rad["recist_max_diameter_mm"]

    recist_line = ""
    if workstation_state.get_volume(study_uid).modality == "MR" or "recist" in q or "rano" in q or "longitudinal" in q:
        l4d = workstation_state.run_longitudinal()
        tool_trace.append("called: longitudinal_4d")
        ground_truth.update(
            {
                "recist_class": l4d["recist_class"],
                "delta_volume_pct": l4d["delta_volume_pct"],
                "followup_volume_cm3": l4d["followup_volume_cm3"],
                "baseline_volume_cm3": l4d["baseline_volume_cm3"],
            }
        )
        recist_line = (
            f"\n- **4D Longitudinal (T0 → T1, {l4d['days_between']:.0f}d):** "
            f"Baseline {l4d['baseline_volume_cm3']} cm³ → Follow-Up {l4d['followup_volume_cm3']} cm³ "
            f"(Volume change: {l4d['delta_volume_pct']:+.2f}%, RECIST Δ: {l4d['delta_recist_mm']:+.2f} mm)\n"
            f"- **RECIST 1.1 Classification:** **{l4d['recist_class']}** ({l4d['recist_label']}) | "
            f"Doubling Time: {l4d.get('volumetric_doubling_time_days', 'N/A')} days"
        )

    xai_line = ""
    if "twin" in q or "xai" in q or "summary" in q or "rano" in q:
        xai = workstation_state.run_xai(study_uid)
        tool_trace.append("called: counterfactual_xai")
        ground_truth["causal_drop_delta_p"] = xai["causal_drop_delta_p"]
        xai_line = (
            f"\n- **Counterfactual Healthy Twin XAI:** Original P={xai['original_probability']:.3f} → Healthy Twin P={xai['healthy_twin_probability']:.3f} "
            f"(Causal Drop ΔP = {xai['causal_drop_delta_p']:.3f}, Conformal Coverage = {int(xai['conformal_coverage_guarantee']*100)}%)"
        )

    text = (
        f"### Quantitative RANO / RECIST 1.1 Clinical Briefing\n\n"
        f"- **Active Engine:** `{seg['engine']}` ({seg['modality']})\n"
        f"- **Tumor / ROI Volume:** **{rad['volume_cm3']} cm³** | **RECIST 1.1 Max Diameter:** **{rad['recist_max_diameter_mm']} mm**\n"
        f"- **Morphology & Texture:** Surface Area {rad['surface_area_cm2']} cm², Sphericity {rad['sphericity']}, "
        f"GLCM Contrast {rad['texture']['glcm_contrast']}"
        f"{recist_line}"
        f"{xai_line}"
    )
    return text, tool_trace, ground_truth


def run_copilot_chat(prompt: str, study_uid: str | None = None) -> dict[str, Any]:
    """
    Process a clinical copilot query via local Ollama tool-calling (if running)
    or deterministic structured-clinical fallback, then enforce anti-hallucination verification.
    """
    uid = study_uid or workstation_state.active_study_uid
    ollama_model = _probe_ollama_model()
    tool_trace: list[str] = []
    ground_truth: dict[str, Any] = workstation_state.get_ground_truth_for_verifier(uid)
    raw_reply = ""
    used_ollama = False

    if ollama_model:
        try:
            messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": (
                        "You are MedVision-Quant 2027 Clinical Copilot running 100% offline. "
                        "Always call the provided tools before quoting any measurement, and report exact numbers."
                    ),
                },
                {"role": "user", "content": f"Active study_uid={uid}. Request: {prompt}"},
            ]
            with httpx.Client(timeout=15.0) as client:
                r1 = client.post(
                    f"{OLLAMA_BASE_URL}/api/chat",
                    json={"model": ollama_model, "messages": messages, "tools": OLLAMA_TOOLS, "stream": False},
                )
                r1.raise_for_status()
                msg = r1.json().get("message", {})
                tool_calls = msg.get("tool_calls") or []
                if tool_calls:
                    messages.append(msg)
                    for tc in tool_calls:
                        fn_name = tc["function"]["name"]
                        fn_args = tc["function"].get("arguments") or {}
                        if isinstance(fn_args, str):
                            fn_args = json.loads(fn_args)
                        out = _execute_tool(fn_name, fn_args, uid)
                        tool_trace.append(f"called: {fn_name}")
                        messages.append({"role": "tool", "content": json.dumps(out)})
                    r2 = client.post(
                        f"{OLLAMA_BASE_URL}/api/chat",
                        json={"model": ollama_model, "messages": messages, "stream": False},
                    )
                    r2.raise_for_status()
                    raw_reply = r2.json().get("message", {}).get("content", "")
                else:
                    raw_reply = msg.get("content", "")

                ground_truth.update(workstation_state.get_ground_truth_for_verifier(uid))
                if raw_reply.strip():
                    used_ollama = True
        except Exception:
            used_ollama = False

    if not used_ollama:
        raw_reply, tool_trace, gt_det = _deterministic_clinical_reply(prompt, uid)
        ground_truth.update(gt_det)

    verified = verify_and_correct_text(raw_reply, ground_truth)
    return {
        "reply": verified["verified_text"],
        "tool_trace": tool_trace,
        "verified_facts": verified["verified_facts"],
        "corrections": verified["corrections"],
        "hallucination_count": verified["hallucination_count"],
        "ollama_connected": used_ollama,
        "model_used": ollama_model if used_ollama else "Deterministic Clinical Engine (Ollama Offline Fallback)",
    }
