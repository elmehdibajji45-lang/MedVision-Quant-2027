"""Phase 1 Core Verification Tests for MedVision-Quant 2027."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
import pytest
import torch
import torch.nn as nn

from backend.core.config import EXPORTS_DIR, SAMPLES_DIR, VRAM_HARD_LIMIT_MB
from backend.core.io_medical import apply_window, load_medical_volume
from backend.core.local_pacs import LocalPACS
from backend.core.longitudinal_4d import compare_longitudinal_4d
from backend.core.mesh_3d import export_mesh_files
from backend.core.radiomics_engine import extract_radiomics
from backend.core.telemetry import get_system_telemetry
from backend.core.vram_manager import BFloat16ProhibitedError, VRAMManager


def test_vram_manager_rejects_bfloat16_and_enforces_mutual_exclusion():
    mgr = VRAMManager(hard_limit_mb=VRAM_HARD_LIMIT_MB)

    # 1. Must forbid bfloat16 dtype and bfloat16 modules
    with pytest.raises(BFloat16ProhibitedError):
        with mgr.acquire("bad_dtype", factory=lambda: nn.Conv3d(1, 4, 3), dtype=torch.bfloat16):
            pass

    bad_mod = nn.Conv3d(1, 4, 3).to(dtype=torch.bfloat16)
    with pytest.raises(BFloat16ProhibitedError):
        mgr.register("bad_mod", bad_mod)

    # 2. Mutual exclusion between two models
    mgr.register("model_a", nn.Sequential(nn.Conv3d(1, 8, 3, padding=1), nn.ReLU()))
    mgr.register("model_b", nn.Sequential(nn.Conv3d(1, 8, 3, padding=1), nn.ReLU()))

    with mgr.acquire("model_a") as (mod_a, dev_a):
        x = torch.randn(1, 1, 32, 32, 32, device=dev_a, dtype=torch.float32)
        y = mod_a(x)
        assert y.shape == (1, 8, 32, 32, 32)
        status_a = mgr.get_status()
        if torch.cuda.is_available():
            assert status_a["cuda_resident_count"] == 1
            assert status_a["active_cuda_model"] == "model_a"

    with mgr.acquire("model_b") as (mod_b, dev_b):
        x = torch.randn(1, 1, 32, 32, 32, device=dev_b, dtype=torch.float32)
        y = mod_b(x)
        assert y.shape == (1, 8, 32, 32, 32)
        status_b = mgr.get_status()
        if torch.cuda.is_available():
            assert status_b["cuda_resident_count"] == 1
            assert status_b["active_cuda_model"] == "model_b"
            assert "model_a" in status_b["offloaded_cpu_models"]
            assert status_b["pytorch_peak_mb"] < VRAM_HARD_LIMIT_MB

    offloaded = mgr.offload_all()
    assert isinstance(offloaded, list)
    assert mgr.get_status()["cuda_resident_count"] == 0


def test_telemetry_offline_and_hardware():
    info = get_system_telemetry()
    assert info["offline_mode"] is True
    assert info["cloud_connections"] == 0
    assert info["vram_cap_mb"] == VRAM_HARD_LIMIT_MB
    assert info["vram_guardrail_ok"] is True
    assert info["ram_total_gb"] > 1.0


def test_phantoms_io_windowing_and_hipaa_anonymization(tmp_path: Path):
    mri_path = SAMPLES_DIR / "brain_mri_t0.nii.gz"
    ct_path = SAMPLES_DIR / "ct_cranial_bone.nii.gz"
    cxr_dcm = SAMPLES_DIR / "cxr_thorax_nodule.dcm"

    assert mri_path.exists(), "Run scripts/generate_phantoms.py first"
    assert ct_path.exists()
    assert cxr_dcm.exists()

    mri = load_medical_volume(mri_path)
    assert mri.modality == "MR"
    assert mri.shape == (128, 160, 160)
    assert mri.spacing == pytest.approx((1.0, 1.0, 1.0), abs=1e-3)

    ct = load_medical_volume(ct_path)
    assert ct.modality == "CT"
    assert float(ct.volume.min()) < -800.0
    assert float(ct.volume.max()) > 1000.0
    bone_slice = apply_window(ct.volume[64], preset="bone", modality="CT")
    assert bone_slice.dtype == np.uint8 and bone_slice.shape == (160, 160)

    # Verify HIPAA scrubbing via PACS ingestion
    pacs = LocalPACS(db_path=tmp_path / "pacs.db", studies_dir=tmp_path / "studies")
    pacs.seed_samples(SAMPLES_DIR)
    studies = pacs.qido_studies()
    assert len(studies) >= 4

    cxr_rec = pacs.ingest_file(cxr_dcm, anonymize=True, study_uid_override="1.2.test.cxr")
    stored_dcm = Path(cxr_rec["primary_file_path"])
    ds = pydicom.dcmread(str(stored_dcm))
    assert str(ds.PatientName).startswith("ANON-")
    assert str(ds.PatientID).startswith("ANON-")
    assert str(getattr(ds, "InstitutionName", "")) == "ANONYMIZED"
    assert str(getattr(ds, "ReferringPhysicianName", "")) == "ANONYMIZED"
    assert getattr(ds, "PatientIdentityRemoved", "") == "YES"
    pacs.close()


def test_radiomics_and_mesh_export(tmp_path: Path):
    mri = load_medical_volume(SAMPLES_DIR / "brain_mri_t0.nii.gz")
    mask = load_medical_volume(SAMPLES_DIR / "brain_mri_t0_mask.nii.gz").volume > 0.5

    rad = extract_radiomics(mri.volume, mask, spacing=mri.spacing)
    assert rad["empty"] is False
    assert 3.0 < rad["volume_cm3"] < 40.0
    assert 15.0 < rad["recist_max_diameter_mm"] < 65.0
    assert rad["surface_area_cm2"] > 5.0
    assert 0.2 < rad["sphericity"] <= 1.0
    assert "glcm_contrast" in rad["texture"]

    mesh_res = export_mesh_files(mask.astype(np.uint8), spacing=mri.spacing, stem="test_tumor", out_dir=tmp_path)
    assert Path(mesh_res["stl_path"]).exists() and Path(mesh_res["stl_path"]).stat().st_size > 1000
    assert Path(mesh_res["obj_path"]).exists() and Path(mesh_res["obj_path"]).stat().st_size > 1000
    assert mesh_res["face_count"] > 100


def test_longitudinal_4d_registration_and_recist():
    t0 = load_medical_volume(SAMPLES_DIR / "brain_mri_t0.nii.gz")
    m0 = load_medical_volume(SAMPLES_DIR / "brain_mri_t0_mask.nii.gz").volume > 0.5
    t1 = load_medical_volume(SAMPLES_DIR / "brain_mri_t1.nii.gz")
    m1 = load_medical_volume(SAMPLES_DIR / "brain_mri_t1_mask.nii.gz").volume > 0.5

    res = compare_longitudinal_4d(t0, m0, t1, m1, days_between=90.0)
    assert res["registration_ncc_after"] >= res["registration_ncc_before"]
    assert res["delta_volume_pct"] > 20.0
    assert res["recist_class"] == "PD"
    assert res["volumetric_doubling_time_days"] is not None and res["volumetric_doubling_time_days"] > 0
    assert res["growth_voxels"] > res["regression_voxels"]
