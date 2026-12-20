r"""
CLI Evaluation & Performance Benchmark for any new DICOM (.dcm / series folder) or NIfTI (.nii / .nii.gz).

Usage:
  .\.venv\Scripts\python.exe scripts\test_dicom.py "C:\path\to\study.dcm"
  .\.venv\Scripts\python.exe scripts\test_dicom.py "C:\path\to\study.dcm" --point 1100 860
  .\.venv\Scripts\python.exe scripts\test_dicom.py "C:\path\to\study.dcm" --box 990 760 1220 960
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.core.config import EXPORTS_DIR, VRAM_HARD_LIMIT_MB, ensure_directories
from backend.core.io_medical import apply_window, load_medical_volume
from backend.core.radiomics_engine import extract_radiomics
from backend.core.telemetry import get_system_telemetry
from backend.models.adaptive_quant import compute_dice_and_nsd, run_adaptive_dual_pass
from backend.models.counterfactual_xai import run_counterfactual_xai_2d, run_counterfactual_xai_3d
from backend.models.universal_seg import run_universal_segmentation, segment_prompt_volume


def evaluate_file(
    input_path: Path,
    point_yx: tuple[int, int] | None = None,
    box_yxyx: tuple[int, int, int, int] | None = None,
    slice_z: int | None = None,
    gt_path: Path | None = None,
    ingest_pacs: bool = False,
) -> dict[str, Any]:
    ensure_directories()
    if not input_path.exists():
        raise FileNotFoundError(f"File not found: {input_path}")

    # 1. Load & Anonymize
    t0_io = time.perf_counter()
    med = load_medical_volume(input_path, anonymize=True)
    io_ms = round((time.perf_counter() - t0_io) * 1000.0, 2)
    Z, Y, X = med.shape

    # 2. Cold + Warm Auto-Engine Run
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)
    t0_cold = time.perf_counter()
    if med.modality == "MR" and not med.is_2d:
        res_cold = {"engine": "adaptive_dual_pass", **run_adaptive_dual_pass(med.volume, prefer_cuda=True)}
    else:
        res_cold = run_universal_segmentation(med, prefer_cuda=True)
    cold_ms = round((time.perf_counter() - t0_cold) * 1000.0, 2)

    t0_warm = time.perf_counter()
    if med.modality == "MR" and not med.is_2d:
        res_warm = {"engine": "adaptive_dual_pass", **run_adaptive_dual_pass(med.volume, prefer_cuda=True)}
    else:
        res_warm = run_universal_segmentation(med, prefer_cuda=True)
    warm_ms = round((time.perf_counter() - t0_warm) * 1000.0, 2)

    tel = get_system_telemetry()
    auto_mask = (res_warm["mask"] > 0).astype(np.uint8)
    rad_auto = extract_radiomics(med.volume, auto_mask, spacing=med.spacing)

    # 3. Counterfactual XAI (when applicable)
    xai_summary: dict[str, Any] | None = None
    if med.modality in {"CR", "DX"} or med.is_2d:
        t0_xai = time.perf_counter()
        x2 = run_counterfactual_xai_2d(med.volume[0])
        xai_summary = {
            "mode": "2D Counterfactual XAI",
            "runtime_ms": round((time.perf_counter() - t0_xai) * 1000.0, 2),
            "primary_finding": x2["primary_finding"],
            "original_probability": x2["original_probability"],
            "healthy_twin_probability": x2["healthy_twin_probability"],
            "causal_drop_delta_p": x2["causal_drop_delta_p"],
            "zone_areas_px": x2["zone_areas_px"],
            "healthy_twin_slice": x2["healthy_twin_slice"],
            "causal_delta_slice": x2["causal_delta_slice"],
        }
    elif med.modality == "MR" and not med.is_2d and int(np.sum(auto_mask)) > 10:
        t0_xai = time.perf_counter()
        x3 = run_counterfactual_xai_3d(med.volume, lesion_mask_3d=auto_mask, spacing=med.spacing)
        xai_summary = {
            "mode": "3D Counterfactual XAI",
            "runtime_ms": round((time.perf_counter() - t0_xai) * 1000.0, 2),
            "original_probability": x3["original_probability"],
            "healthy_twin_probability": x3["healthy_twin_probability"],
            "causal_drop_delta_p": x3["causal_drop_delta_p"],
            "zone_volumes_cm3": x3["zone_volumes_cm3"],
            "healthy_twin_slice": x3["healthy_twin_slice"],
            "causal_delta_slice": x3["causal_delta_slice"],
        }

    # 4. Optional Interactive ONNX Prompt Segmentation (0 MB GPU VRAM)
    prompt_summary: dict[str, Any] | None = None
    prompt_mask_2d: np.ndarray | None = None
    if slice_z is not None:
        z_view = int(np.clip(slice_z, 0, Z - 1))
    elif Z > 1 and int(np.sum(auto_mask)) > 0:
        z_view = int(np.argmax(np.sum(auto_mask, axis=(1, 2))))
    else:
        z_view = Z // 2

    gt_metrics: dict[str, float] | None = None
    if gt_path is not None and gt_path.exists():
        gt_mask = load_medical_volume(gt_path, anonymize=False).volume > 0.5
        if gt_mask.shape == auto_mask.shape:
            dice_v, nsd_v = compute_dice_and_nsd(auto_mask, gt_mask, spacing=med.spacing)
            gt_metrics = {"dice": dice_v, "nsd_2mm": nsd_v}
    if point_yx is not None or box_yxyx is not None:
        t0_p = time.perf_counter()
        p_res = segment_prompt_volume(
            med.volume,
            slice_z=z_view,
            point_yx=point_yx,
            box_yxyx=box_yxyx,
            propagate_slices=0 if med.is_2d else 3,
        )
        p_ms = round((time.perf_counter() - t0_p) * 1000.0, 2)
        p_rad = extract_radiomics(med.volume, p_res["mask_3d"], spacing=med.spacing)
        prompt_mask_2d = p_res["slice_mask_2d"]
        prompt_summary = {
            "onnx_provider": p_res["onnx_provider"],
            "latency_ms": p_ms,
            "peak_vram_mb": 0.0,
            "area_px": p_res["area_px"],
            "radiomics": p_rad,
        }

    # Optional PACS ingestion
    pacs_uid = None
    if ingest_pacs:
        from backend.core.local_pacs import local_pacs
        rec = local_pacs.ingest_file(input_path, is_sample=False)
        pacs_uid = rec["study_uid"]

    # 5. Save diagnostic visual summary PNG
    stem = input_path.stem.replace(".nii", "")
    fig_path = EXPORTS_DIR / f"test_dicom_{stem}_result.png"
    json_path = EXPORTS_DIR / f"test_dicom_{stem}_metrics.json"

    base_2d = apply_window(med.volume[z_view], preset="auto", modality=med.modality)
    ncols = 3 if (xai_summary is not None or prompt_mask_2d is not None) else 2
    fig, axes = plt.subplots(1, ncols, figsize=(4.8 * ncols, 4.8), dpi=180)
    fig.patch.set_facecolor("#0B1220")

    axes[0].imshow(base_2d, cmap="gray")
    axes[0].set_title(
        f"Entrée DICOM ({med.modality}, {Y}×{X})\nMONOCHROME1 inv: {med.metadata.get('monochrome1_inverted', False)}",
        color="white",
        fontsize=9.5,
    )
    axes[0].axis("off")

    axes[1].imshow(base_2d, cmap="gray")
    if "gradcam_heatmap" in res_warm:
        axes[1].imshow(res_warm["gradcam_heatmap"], cmap="inferno", alpha=0.45)
        axes[1].set_title(
            f"{res_warm['engine']} — {res_warm.get('primary_finding', '')}\nWarm: {warm_ms} ms | VRAM: {res_warm.get('peak_vram_mb', 0):.1f} MB",
            color="#38BDF8",
            fontsize=9.2,
        )
    else:
        ov = auto_mask[z_view]
        axes[1].contour(ov, levels=[0.5], colors=["#06B6D4"], linewidths=1.5)
        axes[1].set_title(
            f"{res_warm['engine']} Overlay\nWarm: {warm_ms} ms | Vol: {rad_auto['volume_cm3']} cm³",
            color="#38BDF8",
            fontsize=9.2,
        )
    axes[1].axis("off")

    if ncols == 3:
        if prompt_mask_2d is not None:
            axes[2].imshow(base_2d, cmap="gray")
            axes[2].contour(prompt_mask_2d, levels=[0.5], colors=["#10B981"], linewidths=1.8)
            axes[2].imshow(np.ma.masked_where(prompt_mask_2d == 0, prompt_mask_2d), cmap="winter", alpha=0.32)
            axes[2].set_title(
                f"ONNX Prompt Seg ({prompt_summary['latency_ms']} ms, 0 MB VRAM)\nAire: {prompt_summary['area_px']} px | RECIST: {prompt_summary['radiomics']['recist_max_diameter_mm']} mm",
                color="#34D399",
                fontsize=9.2,
            )
        elif xai_summary is not None:
            axes[2].imshow(xai_summary["causal_delta_slice"], cmap="magma")
            axes[2].set_title(
                f"XAI Delta |Original − Healthy Twin|\nΔP = −{xai_summary['causal_drop_delta_p']*100:.1f}%",
                color="#FBBF24",
                fontsize=9.2,
            )
        axes[2].axis("off")

    fig.tight_layout(pad=1.2)
    fig.savefig(fig_path, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)

    report: dict[str, Any] = {
        "input_file": str(input_path),
        "modality": med.modality,
        "shape_zyx": list(med.shape),
        "spacing_mm": list(med.spacing),
        "monochrome1_inverted": bool(med.metadata.get("monochrome1_inverted", False)),
        "anonymized_patient_id": med.patient_id,
        "scrubbed_phi_fields": med.metadata.get("anonymization", {}).get("scrubbed_fields", []),
        "io_load_ms": io_ms,
        "engine_used": res_warm["engine"],
        "device_used": res_warm.get("device_used", res_warm.get("device", "unknown")),
        "cold_latency_ms": cold_ms,
        "warm_latency_ms": warm_ms,
        "peak_vram_mb": float(res_warm.get("peak_vram_mb", 0.0)),
        "vram_limit_mb": VRAM_HARD_LIMIT_MB,
        "vram_guardrail_ok": float(res_warm.get("peak_vram_mb", 0.0)) < VRAM_HARD_LIMIT_MB,
        "system_telemetry_snapshot": {
            "gpu": tel["device_name"],
            "vram_driver_used_mb": tel["vram_driver_used_mb"],
            "vram_pytorch_peak_mb": tel["vram_pytorch_peak_mb"],
            "ram_used_gb": tel["ram_used_gb"],
            "active_cuda_model": tel["active_cuda_model"],
        },
        "radiomics_auto": rad_auto,
        "gt_metrics": gt_metrics,
        "pet_hotspot_zyx": res_warm.get("hotspot_zyx"),
        "pet_peak_suv": res_warm.get("peak_suv"),
        "xray_findings": res_warm.get("findings"),
        "xray_ctr": res_warm.get("cardiothoracic_ratio"),
        "prompt_onnx": prompt_summary,
        "xai": (
            {k: v for k, v in xai_summary.items() if k not in ("healthy_twin_slice", "causal_delta_slice")}
            if xai_summary
            else None
        ),
        "pacs_study_uid": pacs_uid,
        "visual_preview_png": str(fig_path),
    }
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark & inspect a DICOM/NIfTI file locally.")
    parser.add_argument("path", help="Path to .dcm, DICOM directory, or .nii/.nii.gz file")
    parser.add_argument("--point", nargs=2, type=int, metavar=("Y", "X"), help="Optional interactive click prompt (y x)")
    parser.add_argument("--box", nargs=4, type=int, metavar=("Y1", "X1", "Y2", "X2"), help="Optional bounding box (y1 x1 y2 x2)")
    parser.add_argument("--slice-z", type=int, default=None, help="Slice index for 3D volumes")
    parser.add_argument("--gt", type=str, default=None, help="Optional ground-truth mask path for Dice/NSD evaluation")
    parser.add_argument("--ingest", action="store_true", help="Also ingest anonymized study into local SQLite PACS")
    args = parser.parse_args()

    res = evaluate_file(
        Path(args.path),
        point_yx=tuple(args.point) if args.point else None,
        box_yxyx=tuple(args.box) if args.box else None,
        slice_z=args.slice_z,
        gt_path=Path(args.gt) if args.gt else None,
        ingest_pacs=args.ingest,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
