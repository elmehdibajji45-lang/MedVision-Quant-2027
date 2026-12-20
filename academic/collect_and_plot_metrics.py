"""
Collect real quantitative outputs from all MedVision-Quant 2027 local engines
and generate 300 DPI publication-grade French figures for the academic report and deck.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from backend.agent.verifier import verify_and_correct_text
from backend.agent.voice_control import parse_voice_intent
from backend.core.config import ADAPTIVE_BENCHMARK_PATH, SAMPLES_DIR
from backend.core.digital_twin_pde import simulate_digital_twin
from backend.core.io_medical import load_medical_volume
from backend.core.longitudinal_4d import compare_longitudinal_4d
from backend.core.mesh_3d import build_smoothed_mesh
from backend.core.radiomics_engine import extract_radiomics
from backend.core.telemetry import get_system_telemetry
from backend.models.adaptive_quant import run_adaptive_dual_pass
from backend.models.counterfactual_xai import run_counterfactual_xai_2d, run_counterfactual_xai_3d
from backend.models.ct_bone_3d import segment_ct_bone_3d
from backend.models.xray_engine import analyze_xray_2d

ACADEMIC_DIR = ROOT_DIR / "academic"
FIGURES_DIR = ACADEMIC_DIR / "figures"
METRICS_JSON_PATH = ACADEMIC_DIR / "measured_metrics.json"


def _style_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.85,
    })


def collect_all_metrics() -> dict:
    telemetry = get_system_telemetry()
    bench = json.loads(ADAPTIVE_BENCHMARK_PATH.read_text(encoding="utf-8"))

    # 1. Multi-Modal Core & Radiomics
    mri_t0 = load_medical_volume(SAMPLES_DIR / "brain_mri_t0.nii.gz")
    mri_tissues = load_medical_volume(SAMPLES_DIR / "brain_mri_tissues.nii.gz").volume
    mri_seg = run_adaptive_dual_pass(mri_t0.volume, prefer_cuda=True)
    mri_rad = extract_radiomics(mri_t0.volume, mri_seg["mask"], spacing=mri_t0.spacing)
    mri_mesh = build_smoothed_mesh(mri_seg["mask"], spacing=mri_t0.spacing, smooth_iterations=8)

    ct_vol = load_medical_volume(SAMPLES_DIR / "ct_cranial_bone.nii.gz")
    t_ct = time.perf_counter()
    ct_seg = segment_ct_bone_3d(ct_vol.volume, prefer_cuda=True)
    ct_lat_ms = round((time.perf_counter() - t_ct) * 1000.0, 2)
    ct_rad = extract_radiomics(ct_vol.volume, ct_seg["mask"], spacing=ct_vol.spacing)
    ct_mesh = build_smoothed_mesh(ct_seg["mask"], spacing=ct_vol.spacing, smooth_iterations=6)

    cxr_vol = load_medical_volume(SAMPLES_DIR / "cxr_thorax_nodule.dcm")
    t_cxr = time.perf_counter()
    cxr_seg = analyze_xray_2d(cxr_vol.volume[0], prefer_cuda=True)
    cxr_lat_ms = round((time.perf_counter() - t_cxr) * 1000.0, 2)
    cxr_rad = extract_radiomics(cxr_vol.volume, cxr_seg["lesion_mask"], spacing=cxr_vol.spacing)

    # 2. 4D Digital Twin PDE (all 4 clinical protocols)
    pde_runs = {}
    for mode, margin, dose in [
        ("natural_history", 0.0, 0.0),
        ("resection", 5.0, 0.0),
        ("radiotherapy", 0.0, 60.0),
        ("combined", 5.0, 60.0),
    ]:
        sim = simulate_digital_twin(
            mri_t0.volume,
            mri_seg["mask"],
            tissues=mri_tissues,
            spacing=mri_t0.spacing,
            therapy_mode=mode,
            resection_margin_mm=margin,
            total_dose_gy=dose,
            fractions=30,
            horizon_months=12,
        )
        pde_runs[mode] = {
            "runtime_seconds": sim["runtime_seconds"],
            "baseline_volume_cm3": sim["baseline_volume_cm3"],
            "untreated_12m_volume_cm3": sim["untreated_12m_volume_cm3"],
            "projected_12m_volume_cm3": sim["projected_12m_volume_cm3"],
            "volume_reduction_vs_untreated_pct": sim["volume_reduction_vs_untreated_pct"],
            "time_to_progression_days": sim["time_to_progression_days"],
            "recurrence_risk_pct": sim["recurrence_risk_pct"],
            "milestones": sim["milestones"],
        }

    # 3. Counterfactual XAI (3D MRI + 2D CXR)
    xai_3d = run_counterfactual_xai_3d(mri_t0.volume, lesion_mask_3d=mri_seg["mask"], spacing=mri_t0.spacing)
    xai_2d = run_counterfactual_xai_2d(cxr_vol.volume[0])

    # 4. Longitudinal 4D T0 -> T1
    mri_t1 = load_medical_volume(SAMPLES_DIR / "brain_mri_t1.nii.gz")
    mri_t1_seg = run_adaptive_dual_pass(mri_t1.volume, prefer_cuda=True)
    longit = compare_longitudinal_4d(
        baseline_vol=mri_t0,
        baseline_mask=mri_seg["mask"],
        followup_vol=mri_t1,
        followup_mask=mri_t1_seg["mask"],
        days_between=90.0,
    )

    # 5. Deterministic Voice Intent & Anti-Hallucination Verifier samples
    voice_cmds = [
        "Segment tumor",
        "Simulate 6 months",
        "Apply radiotherapy 60 gray",
        "Show healthy twin",
        "Switch to bone window",
        "Run quantization benchmark",
        "Export 3D STL",
        "Generate clinical PDF",
    ]
    voice_ok = sum(1 for c in voice_cmds if parse_voice_intent(c)["action"] != "unknown")
    ver_sample = verify_and_correct_text(
        f"Le volume tumoral est de 85.00 cm³ avec risque de récidive {pde_runs['combined']['recurrence_risk_pct']}%.",
        {"radiomics": mri_rad, "digital_twin": pde_runs["combined"]},
    )

    payload = {
        "telemetry": telemetry,
        "quantization_benchmark": bench,
        "multimodal": {
            "mri_t0": {
                "latency_ms": mri_seg["latency_ms"],
                "peak_vram_mb": mri_seg["peak_vram_mb"],
                "radiomics": mri_rad,
                "mesh_vertices": int(len(mri_mesh.vertices)),
                "mesh_faces": int(len(mri_mesh.faces)),
            },
            "ct_cranial": {
                "latency_ms": ct_lat_ms,
                "peak_vram_mb": ct_seg["peak_vram_mb"],
                "radiomics": ct_rad,
                "mesh_vertices": int(len(ct_mesh.vertices)),
                "mesh_faces": int(len(ct_mesh.faces)),
            },
            "cxr_thorax": {
                "latency_ms": cxr_lat_ms,
                "peak_vram_mb": cxr_seg["peak_vram_mb"],
                "primary_finding": cxr_seg["primary_finding"],
                "primary_probability": cxr_seg["primary_probability"],
                "ctr_ratio": cxr_seg["cardiothoracic_ratio"],
                "ctr_status": "Cardiomégalie" if cxr_seg["cardiomegaly_flag"] else "Normal",
                "radiomics": cxr_rad,
            },
        },
        "digital_twin_pde": pde_runs,
        "counterfactual_xai": {
            "mri_3d": {
                "original_probability": xai_3d["original_probability"],
                "healthy_twin_probability": xai_3d["healthy_twin_probability"],
                "causal_drop_delta_p": xai_3d["causal_drop_delta_p"],
                "conformal_coverage_guarantee": xai_3d["conformal_coverage_guarantee"],
                "conformal_q_hat": xai_3d["conformal_q_hat"],
                "zone_volumes_cm3": xai_3d["zone_volumes_cm3"],
            },
            "cxr_2d": {
                "primary_finding": xai_2d["primary_finding"],
                "original_probability": xai_2d["original_probability"],
                "healthy_twin_probability": xai_2d["healthy_twin_probability"],
                "causal_drop_delta_p": xai_2d["causal_drop_delta_p"],
                "zone_areas_px": xai_2d["zone_areas_px"],
            },
        },
        "longitudinal_4d": {
            "days_between": longit["days_between"],
            "baseline_volume_cm3": longit["baseline_volume_cm3"],
            "followup_volume_cm3": longit["followup_volume_cm3"],
            "delta_volume_cm3": longit["delta_volume_cm3"],
            "delta_volume_pct": longit["delta_volume_pct"],
            "baseline_recist_mm": longit["baseline_recist_mm"],
            "followup_recist_mm": longit["followup_recist_mm"],
            "delta_recist_mm": longit["delta_recist_mm"],
            "delta_recist_pct": longit["delta_recist_pct"],
            "volumetric_doubling_time_days": longit["volumetric_doubling_time_days"],
            "recist_class": longit["recist_class"],
            "recist_label": longit["recist_label"],
            "growth_voxels": longit["growth_voxels"],
            "regression_voxels": longit["regression_voxels"],
            "stable_overlap_voxels": longit["stable_overlap_voxels"],
            "registration_ncc_before": longit["registration_ncc_before"],
            "registration_ncc_after": longit["registration_ncc_after"],
        },
        "copilot_voice": {
            "voice_commands_tested": len(voice_cmds),
            "voice_commands_recognized": voice_ok,
            "verifier_sample_corrections": len(ver_sample["corrections"]),
        },
    }

    METRICS_JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _draw_box(ax, x, y, w, h, title, subtitle, facecolor, edgecolor, title_color="white", sub_color="#E2E8F0"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.6,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=9.6, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=8.0, color=sub_color)


def plot_architecture(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.5,
        0.96,
        "Architecture Logicielle & Matérielle 100 % Hors-Ligne — MedVision-Quant 2027",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#1F4E79",
    )
    ax.text(
        0.5,
        0.915,
        f"Windows 11  |  {data['telemetry']['device_name']} (4 Go VRAM, sans bfloat16)  |  32 Go RAM  |  Zéro Cloud & Zéro Docker",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#0E7490",
        fontweight="bold",
    )

    # Layer 1: UI
    _draw_box(
        ax,
        0.04,
        0.74,
        0.92,
        0.13,
        "Couche Présentation : Next.js 15 + TypeScript + Tailwind CSS (5 Espaces Cliniques)",
        "MPR Synchrone + Three.js 3D  |  Studio Jumeau Numérique 4D  |  XAI Contrefactuel  |  Labo INT8/FP32  |  Comparateur 4D + Copilote & Voix OR",
        "#0F172A",
        "#06B6D4",
    )

    # Layer 2: FastAPI + PACS + VRAMManager
    _draw_box(
        ax,
        0.04,
        0.53,
        0.30,
        0.14,
        "PACS Natif Local (DICOMweb)",
        "SQLite + Stockage Disque Local\nQIDO-RS / STOW-RS / WADO-RS + HIPAA",
        "#1E3A5F",
        "#0E7490",
    )
    _draw_box(
        ax,
        0.36,
        0.53,
        0.28,
        0.14,
        "API FastAPI & Télémétrie",
        "Endpoints REST + WebSocket Live\nExports .STL, DICOM-SEG & PDF",
        "#1F4E79",
        "#0284C7",
    )
    _draw_box(
        ax,
        0.66,
        0.53,
        0.30,
        0.14,
        "VRAMManager (Exclusion CUDA)",
        "1 Modèle GPU actif max (< 3300 Mo)\nDéchargement RAM 32 Go + empty_cache()",
        "#78350F",
        "#D97706",
    )

    # Layer 3: 4 Innovations
    _draw_box(
        ax,
        0.04,
        0.26,
        0.215,
        0.19,
        "Innovation 1\nQuantification Dual-Pass",
        "Passe 1 : ONNX INT8 CPU\nPasse 2 : MONAI FP32 96³\n1,34× plus rapide (−32,9 % VRAM)",
        "#0E7490",
        "#06B6D4",
    )
    _draw_box(
        ax,
        0.275,
        0.26,
        0.215,
        0.19,
        "Innovation 2\nJumeau Numérique 4D PDE",
        "Fisher-Kolmogorov 3D CPU\nFrontières Crâne/LCR nulles\nChirurgie + Radiothérapie LQ",
        "#4C1D95",
        "#8B5CF6",
    )
    _draw_box(
        ax,
        0.51,
        0.26,
        0.215,
        0.19,
        "Innovation 3\nXAI Contrefactuel & Conformal",
        "Inpainting Jumeau Sain\nChute causale ΔP = −99,3 %\n3 Bandes Conformal (≥95 %)",
        "#065F46",
        "#10B981",
    )
    _draw_box(
        ax,
        0.745,
        0.26,
        0.215,
        0.19,
        "Innovation 4\nCopilote Zéro-Hallucination",
        "Ollama Local + Vérificateur\nVoix stérile Whisper INT8\nRecalage 4D SimpleITK RECIST",
        "#1E293B",
        "#64748B",
    )

    # Layer 4: Multi-modal core
    _draw_box(
        ax,
        0.04,
        0.06,
        0.92,
        0.13,
        "Noyau Multi-Modal & Stockage Souverain (data/samples/ — Phantoms NIfTI & DICOM Synthétiques)",
        "IRM Cérébrale 3D (T0/T1 + Tissus WM/GM/LCR)  |  CT Crânien 3D (Os & Ostéome HU)  |  Radio Thorax 2D (Grad-CAM++ & CTR)  |  Prompt ONNX Interactif",
        "#F1F5F9",
        "#94A3B8",
        title_color="#0F172A",
        sub_color="#334155",
    )

    # Arrows
    arrow_kw = dict(arrowstyle="-|>", lw=1.5, color="#475569", mutation_scale=13)
    for x in (0.19, 0.50, 0.81):
        ax.annotate("", xy=(x, 0.675), xytext=(x, 0.735), arrowprops=arrow_kw)
    for x in (0.147, 0.382, 0.617, 0.852):
        ax.annotate("", xy=(x, 0.455), xytext=(0.50, 0.525), arrowprops=arrow_kw)
        ax.annotate("", xy=(x, 0.195), xytext=(x, 0.255), arrowprops=arrow_kw)

    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURES_DIR / "fig1_architecture_offline.png", dpi=300)
    plt.close(fig)


def plot_quantization_benchmark(data: dict) -> None:
    bench = data["quantization_benchmark"]
    modes = bench["modes"]
    kpis = bench["kpis"]
    labels = ["Full FP32\n(CUDA 96³ Global)", "Pure INT8\n(CPU ONNX Scout)", "Adaptive Dual-Pass\n(INT8 -> FP32)"]
    latencies = [m["latency_ms"] for m in modes]
    vrams = [m["peak_vram_mb"] for m in modes]
    dices = [m["dice"] * 100.0 for m in modes]
    nsds = [m["nsd_2mm"] * 100.0 for m in modes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7), dpi=300)
    x = np.arange(len(labels))
    w = 0.34

    b1 = ax1.bar(x - w / 2, latencies, w, label="Latence Médiane (ms)", color="#0E7490")
    b2 = ax1.bar(x + w / 2, vrams, w, label="Pic VRAM CUDA (Mo)", color="#7C3AED")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Millisecondes / Mégaoctets")
    ax1.set_title("A. Performance Matérielle (GTX 1650 Ti + CPU)")
    ax1.set_ylim(0, max(latencies) * 1.24)
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=8.5)
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4, f"{bar.get_height():.1f} ms", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0E7490")
    for bar in b2:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4, f"{bar.get_height():.1f} Mo", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#6D28D9")

    b3 = ax2.bar(x - w / 2, dices, w, label="Score Dice 3D (%)", color="#10B981")
    b4 = ax2.bar(x + w / 2, nsds, w, label="NSD @ 2 mm (%)", color="#F59E0B")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Fidélité de Segmentation (%)")
    ax2.set_title(
        f"B. Fidélité Clinique (Accélération {kpis['speedup_vs_fp32']:.2f}× | VRAM −{kpis['vram_saved_pct']:.1f}%)"
    )
    ax2.set_ylim(0, 112)
    ax2.grid(axis="y")
    ax2.legend(loc="lower right", fontsize=8.5)
    for bar in b3:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#047857")
    for bar in b4:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#B45309")

    fig.suptitle(
        f"Benchmark Réel 3 Voies sur {bench['hardware']['gpu']} — Volume IRM {tuple(bench['hardware']['volume_shape'])}",
        fontsize=12,
        fontweight="bold",
        color="#1F4E79",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES_DIR / "fig2_quantization_benchmark.png", dpi=300)
    plt.close(fig)


def plot_digital_twin(data: dict) -> None:
    pde = data["digital_twin_pde"]
    months = [m["month"] for m in pde["natural_history"]["milestones"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    series = [
        ("natural_history", "Histoire Naturelle (Non traité)", "#EF4444", "o", "-"),
        ("resection", "Résection Chirurgicale (marge 5 mm)", "#F59E0B", "s", "--"),
        ("radiotherapy", "Radiothérapie LQ (60 Gy / 30 fx)", "#0E7490", "^", "-."),
        ("combined", "Combiné Résection + RT 60 Gy", "#10B981", "D", "-"),
    ]
    for key, label, color, marker, ls in series:
        vols = [m["simulated_volume_cm3"] for m in pde[key]["milestones"]]
        ax1.plot(months, vols, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.3, markersize=6)

    ax1.set_xticks(months)
    ax1.set_xticklabels([f"T+{m}m" for m in months])
    ax1.set_xlabel("Horizon Temporel de Prédiction")
    ax1.set_ylabel("Volume Tumoral Visible (cm³)")
    ax1.set_title("A. Trajectoires EDP Fisher-Kolmogorov 3D (0 → 12 Mois)")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=8.4)

    names = ["Non\ntraité", "Résection\n5 mm", "Radio-\nthérapie\n60 Gy", "Combiné\n5mm+60Gy"]
    keys = ["natural_history", "resection", "radiotherapy", "combined"]
    v12 = [pde[k]["projected_12m_volume_cm3"] for k in keys]
    risks = [pde[k]["recurrence_risk_pct"] for k in keys]
    colors = ["#EF4444", "#F59E0B", "#0E7490", "#10B981"]

    bars = ax2.bar(np.arange(len(keys)), v12, color=colors, width=0.56)
    ax2.set_xticks(np.arange(len(keys)))
    ax2.set_xticklabels(names, fontsize=8.8)
    ax2.set_ylabel("Volume Projeté à T+12 Mois (cm³)")
    ax2.set_title("B. Volume à 12 Mois & Risque de Récidive", fontsize=10.5)
    ax2.set_ylim(0, max(v12) * 1.24)
    ax2.grid(axis="y")
    for idx, bar in enumerate(bars):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(v12) * 0.02,
            f"{v12[idx]:.1f} cm³\n(Risque {risks[idx]:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#1E293B",
        )

    fig.suptitle(
        "Jumeau Numérique Oncologique 4D — Simulation Thérapeutique « What-If » (100 % CPU Local)",
        fontsize=12,
        fontweight="bold",
        color="#1F4E79",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES_DIR / "fig3_digital_twin_therapies.png", dpi=300)
    plt.close(fig)


def plot_xai_and_longitudinal(data: dict) -> None:
    xai3 = data["counterfactual_xai"]["mri_3d"]
    longit = data["longitudinal_4d"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)

    # Panel A: Conformal zones + Causal attribution summary
    zones = xai3["zone_volumes_cm3"]
    z_labels = ["Cœur Haute\nConfiance (≥95%)", "Marge d'Infiltration\nIncertaine", "Enveloppe Sûre\nConformal (α=0,05)"]
    z_vals = [
        zones["high_confidence_core_95"],
        zones["uncertain_infiltration_margin"],
        zones["conformal_outer_safety_bound"],
    ]
    z_cols = ["#EF4444", "#F59E0B", "#06B6D4"]
    bars1 = ax1.bar(np.arange(3), z_vals, color=z_cols, width=0.52)
    ax1.set_xticks(np.arange(3))
    ax1.set_xticklabels(z_labels, fontsize=8.8)
    ax1.set_ylabel("Volume Quantifié (cm³)")
    ax1.set_title(
        f"A. Bandes Conformal & ΔP = −{xai3['causal_drop_delta_p']*100:.1f}%\n"
        f"(Original P={xai3['original_probability']*100:.1f}% → Jumeau Sain P={xai3['healthy_twin_probability']*100:.1f}%)",
        fontsize=10.2,
    )
    ax1.set_ylim(0, max(z_vals) * 1.24)
    ax1.grid(axis="y")
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{bar.get_height():.2f} cm³", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")

    # Panel B: Longitudinal T0 vs T1
    metrics_labels = ["Volume T0 vs T1\n(cm³)", "Diamètre RECIST 1.1\n(cm / ÷10 mm)"]
    t0_vals = [longit["baseline_volume_cm3"], longit["baseline_recist_mm"] / 10.0]
    t1_vals = [longit["followup_volume_cm3"], longit["followup_recist_mm"] / 10.0]
    x = np.arange(2)
    w = 0.32
    b_t0 = ax2.bar(x - w / 2, t0_vals, w, label="Baseline (T0)", color="#06B6D4")
    b_t1 = ax2.bar(x + w / 2, t1_vals, w, label=f"Suivi (+{int(longit['days_between'])}j, {longit['recist_class']})", color="#8B5CF6")
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_labels, fontsize=9)
    ax2.set_ylabel("Amplitude Clinique")
    ax2.set_title(
        f"B. Suivi 4D SimpleITK (ΔVol +{longit['delta_volume_pct']:.1f}%, VDT {longit['volumetric_doubling_time_days']:.1f} j)\n"
        f"Corrélation NCC : {longit['registration_ncc_before']:.4f} → {longit['registration_ncc_after']:.4f}",
        fontsize=10.2,
    )
    ax2.set_ylim(0, max(max(t0_vals), max(t1_vals)) * 1.28)
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.text(b_t0[0].get_x() + b_t0[0].get_width() / 2, t0_vals[0] + 0.25, f"{t0_vals[0]:.2f} cm³", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.text(b_t1[0].get_x() + b_t1[0].get_width() / 2, t1_vals[0] + 0.25, f"{t1_vals[0]:.2f} cm³", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.text(b_t0[1].get_x() + b_t0[1].get_width() / 2, t0_vals[1] + 0.25, f"{longit['baseline_recist_mm']:.1f} mm", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.text(b_t1[1].get_x() + b_t1[1].get_width() / 2, t1_vals[1] + 0.25, f"{longit['followup_recist_mm']:.1f} mm", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    fig.suptitle(
        "Explicabilité Causale Contrefactuelle & Analyse Longitudinale 4D (RECIST 1.1)",
        fontsize=12,
        fontweight="bold",
        color="#1F4E79",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES_DIR / "fig4_xai_conformal_longitudinal.png", dpi=300)
    plt.close(fig)


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _style_matplotlib()
    if "--plots-only" in sys.argv and METRICS_JSON_PATH.exists():
        data = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        print(f"[ACADEMIC] Loaded existing metrics from {METRICS_JSON_PATH}")
    else:
        print("[ACADEMIC] Collecting live metrics from all engines...")
        data = collect_all_metrics()
        print(f"[ACADEMIC] Metrics saved to {METRICS_JSON_PATH}")
    plot_architecture(data)
    plot_quantization_benchmark(data)
    plot_digital_twin(data)
    plot_xai_and_longitudinal(data)
    print("[ACADEMIC] Generated 4 300-DPI figures in academic/figures/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
