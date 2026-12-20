"""Phase 2 Verification Tests — Multi-Modal AI, Adaptive INT8->FP32 Benchmark, and Counterfactual XAI."""

from __future__ import annotations

import json

import numpy as np
import pytest

from backend.core.config import ADAPTIVE_BENCHMARK_PATH, SAMPLES_DIR, VRAM_HARD_LIMIT_MB
from backend.core.io_medical import load_medical_volume
from backend.core.vram_manager import vram_manager
from backend.models.adaptive_quant import (
    compute_dice_and_nsd,
    run_3way_benchmark,
    run_adaptive_dual_pass,
    run_pure_int8_scout,
)
from backend.models.counterfactual_xai import run_counterfactual_xai_2d, run_counterfactual_xai_3d
from backend.models.ct_bone_3d import segment_ct_bone_3d
from backend.models.mri_tumor_3d import segment_mri_tumor_3d
from backend.models.universal_seg import run_universal_segmentation, segment_prompt_2d
from backend.models.xray_engine import analyze_xray_2d


def test_mri_ct_xray_and_universal_prompt_onnx():
    mri = load_medical_volume(SAMPLES_DIR / "brain_mri_t0.nii.gz")
    mri_gt = load_medical_volume(SAMPLES_DIR / "brain_mri_t0_mask.nii.gz").volume > 0.5
    mri_res = segment_mri_tumor_3d(mri.volume, prefer_cuda=True)
    dice, nsd = compute_dice_and_nsd(mri_res["mask"], mri_gt, spacing=mri.spacing)
    assert dice >= 0.70, f"Expected MRI Dice >= 0.70, got {dice}"
    assert nsd >= 0.70
    assert mri_res["peak_vram_mb"] < VRAM_HARD_LIMIT_MB

    ct = load_medical_volume(SAMPLES_DIR / "ct_cranial_bone.nii.gz")
    ct_bone = segment_ct_bone_3d(ct.volume, target="bone", prefer_cuda=True)
    assert int(np.sum(ct_bone["mask"])) > 5000
    assert ct_bone["peak_vram_mb"] < VRAM_HARD_LIMIT_MB
    ct_organ = segment_ct_bone_3d(ct.volume, target="organ", prefer_cuda=False)
    assert int(np.sum(ct_organ["mask"])) > 5000

    cxr = load_medical_volume(SAMPLES_DIR / "cxr_thorax_nodule.dcm")
    cxr_res = analyze_xray_2d(cxr.volume[0], prefer_cuda=True)
    assert cxr_res["gradcam_heatmap"].shape == (512, 512)
    assert 0.35 <= cxr_res["cardiothoracic_ratio"] <= 0.72
    assert cxr_res["primary_probability"] > 0.3
    assert cxr_res["peak_vram_mb"] < VRAM_HARD_LIMIT_MB

    # Interactive click & box ONNX prompt segmentation on MRI tumor center
    prompt_click = segment_prompt_2d(mri.volume[65], point_yx=(69, 97))
    assert prompt_click["onnx_provider"] == "CPUExecutionProvider"
    assert prompt_click["area_px"] > 20

    prompt_box = segment_prompt_2d(mri.volume[65], box_yxyx=(55, 82, 83, 112))
    assert prompt_box["area_px"] > 20

    # Universal router + strict mutual exclusion check
    uni_cxr = run_universal_segmentation(cxr)
    assert uni_cxr["engine"] == "xray_engine"
    status = vram_manager.get_status()
    assert status["cuda_resident_count"] <= 1
    assert status["last_peak_vram_mb"] < VRAM_HARD_LIMIT_MB


def test_adaptive_dual_pass_and_real_3way_benchmark():
    mri = load_medical_volume(SAMPLES_DIR / "brain_mri_t0.nii.gz")
    mri_gt = load_medical_volume(SAMPLES_DIR / "brain_mri_t0_mask.nii.gz").volume > 0.5

    int8_res = run_pure_int8_scout(mri.volume)
    assert int8_res["peak_vram_mb"] == 0.0
    assert int(np.sum(int8_res["mask"])) > 100

    dual_res = run_adaptive_dual_pass(mri.volume, prefer_cuda=True)
    dual_dice, dual_nsd = compute_dice_and_nsd(dual_res["mask"], mri_gt, spacing=mri.spacing)
    assert dual_dice >= 0.70
    assert dual_res["peak_vram_mb"] < VRAM_HARD_LIMIT_MB

    bench = run_3way_benchmark(save_json=True)
    assert ADAPTIVE_BENCHMARK_PATH.exists()
    loaded = json.loads(ADAPTIVE_BENCHMARK_PATH.read_text(encoding="utf-8"))
    assert len(loaded["modes"]) == 3
    for mode in loaded["modes"]:
        assert mode["latency_ms"] > 0.0
        assert mode["peak_vram_mb"] < VRAM_HARD_LIMIT_MB
        assert mode["dice"] >= 0.50
    assert loaded["kpis"]["speedup_vs_fp32"] > 1.0
    assert loaded["kpis"]["dice_retention_pct"] >= 85.0
    assert loaded["kpis"]["footprint_reduction_mb"] > 0.0


def test_counterfactual_healthy_twin_xai_3d_and_2d():
    mri = load_medical_volume(SAMPLES_DIR / "brain_mri_t0.nii.gz")
    mri_gt = load_medical_volume(SAMPLES_DIR / "brain_mri_t0_mask.nii.gz").volume > 0.5

    xai_3d = run_counterfactual_xai_3d(mri.volume, lesion_mask_3d=mri_gt, spacing=mri.spacing, slice_z=65)
    assert xai_3d["original_probability"] > 0.55
    assert xai_3d["healthy_twin_probability"] < xai_3d["original_probability"]
    assert xai_3d["causal_drop_delta_p"] > 0.15
    assert xai_3d["conformal_coverage_guarantee"] == pytest.approx(0.95)
    zones = xai_3d["zone_volumes_cm3"]
    assert zones["high_confidence_core_95"] > 0.0
    assert zones["uncertain_infiltration_margin"] > 0.0
    assert zones["conformal_outer_safety_bound"] > 0.0
    assert float(np.max(xai_3d["causal_delta_slice"])) > 10.0

    cxr = load_medical_volume(SAMPLES_DIR / "cxr_thorax_nodule.dcm")
    xai_2d = run_counterfactual_xai_2d(cxr.volume[0])
    assert xai_2d["original_probability"] > xai_2d["healthy_twin_probability"]
    assert xai_2d["causal_drop_delta_p"] > 0.0
    assert xai_2d["conformal_coverage_guarantee"] == pytest.approx(0.95)
