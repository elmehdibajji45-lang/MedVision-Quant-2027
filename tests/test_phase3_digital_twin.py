"""Phase 3 Verification Tests — 4D Patient Digital Twin Fisher-Kolmogorov PDE & What-If Therapy."""

from __future__ import annotations

import numpy as np
import pytest

from backend.core.config import SAMPLES_DIR
from backend.core.digital_twin_pde import (
    TISSUE_AIR,
    TISSUE_CSF,
    TISSUE_SKULL,
    simulate_digital_twin,
)
from backend.core.io_medical import load_medical_volume


def test_digital_twin_untreated_growth_and_zero_flux_boundaries():
    mri = load_medical_volume(SAMPLES_DIR / "brain_mri_t0.nii.gz")
    mask = load_medical_volume(SAMPLES_DIR / "brain_mri_t0_mask.nii.gz").volume > 0.5
    tissues = load_medical_volume(SAMPLES_DIR / "brain_mri_tissues.nii.gz").volume.astype(np.uint8)

    res = simulate_digital_twin(
        mri_volume=mri.volume,
        tumor_mask=mask,
        tissues=tissues,
        spacing=mri.spacing,
        therapy_mode="natural_history",
    )

    assert res["runtime_seconds"] < 5.0, f"PDE took too long: {res['runtime_seconds']}s"

    # Monotonic untreated growth across 0 -> 3 -> 6 -> 9 -> 12 months
    vols = [m["untreated_volume_cm3"] for m in res["milestones"]]
    assert vols == sorted(vols) and vols[-1] > vols[0] * 1.35

    # Strict anatomical zero-flux boundary respect: zero tumor density in CSF, Skull, or Air
    non_parenchyma = (tissues == TISSUE_AIR) | (tissues == TISSUE_SKULL) | (tissues == TISSUE_CSF)
    for month in (0, 3, 6, 9, 12):
        c_field = res["density_fields_by_month"][month]
        assert float(np.max(c_field[non_parenchyma])) == 0.0
        # Microscopic infiltration halo exists beyond visible core
        assert int(np.sum(res["infiltration_masks_by_month"][month])) > 0


def test_digital_twin_what_if_therapies_shrink_and_compare_cleanly():
    mri = load_medical_volume(SAMPLES_DIR / "brain_mri_t0.nii.gz")
    mask = load_medical_volume(SAMPLES_DIR / "brain_mri_t0_mask.nii.gz").volume > 0.5
    tissues = load_medical_volume(SAMPLES_DIR / "brain_mri_tissues.nii.gz").volume.astype(np.uint8)

    nat = simulate_digital_twin(mri.volume, mask, tissues, mri.spacing, therapy_mode="natural_history")
    resect_5 = simulate_digital_twin(mri.volume, mask, tissues, mri.spacing, therapy_mode="resection", resection_margin_mm=5.0)
    resect_12 = simulate_digital_twin(mri.volume, mask, tissues, mri.spacing, therapy_mode="resection", resection_margin_mm=12.0)
    rt_60 = simulate_digital_twin(mri.volume, mask, tissues, mri.spacing, therapy_mode="radiotherapy", total_dose_gy=60.0)
    comb = simulate_digital_twin(
        mri.volume, mask, tissues, mri.spacing, therapy_mode="combined", resection_margin_mm=5.0, total_dose_gy=60.0
    )

    assert all(r["runtime_seconds"] < 5.0 for r in (nat, resect_5, resect_12, rt_60, comb))

    # Every therapy shrinks projected 12-month volume vs untreated natural history
    assert resect_5["projected_12m_volume_cm3"] < nat["projected_12m_volume_cm3"]
    assert resect_12["projected_12m_volume_cm3"] < resect_5["projected_12m_volume_cm3"]
    assert rt_60["projected_12m_volume_cm3"] < nat["projected_12m_volume_cm3"]
    assert comb["projected_12m_volume_cm3"] < rt_60["projected_12m_volume_cm3"]
    assert comb["recurrence_risk_pct"] < nat["recurrence_risk_pct"]
    assert comb["volume_reduction_vs_untreated_pct"] > 50.0
