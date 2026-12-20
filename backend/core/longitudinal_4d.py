"""
4D Longitudinal Comparator (T0 Baseline vs T1 Follow-Up)
Performs SimpleITK 3D Rigid + Affine registration, computes RECIST 1.1 response,
Volumetric Doubling Time (VDT), and 3D Growth / Regression voxel difference maps.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import SimpleITK as sitk

from backend.core.io_medical import MedicalVolume
from backend.core.radiomics_engine import extract_radiomics


def _run_sitk_rigid_affine(fixed: sitk.Image, moving: sitk.Image) -> sitk.Transform:
    """
    Two-stage multi-resolution SimpleITK registration:
    1. Centered Euler3D Rigid alignment
    2. Affine refinement using Mattes Mutual Information
    """
    fixed_f = sitk.Cast(fixed, sitk.sitkFloat32)
    moving_f = sitk.Cast(moving, sitk.sitkFloat32)

    # Stage 1: Rigid
    initial_rigid = sitk.CenteredTransformInitializer(
        fixed_f,
        moving_f,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    reg_rigid = sitk.ImageRegistrationMethod()
    reg_rigid.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg_rigid.SetMetricSamplingStrategy(reg_rigid.RANDOM)
    reg_rigid.SetMetricSamplingPercentage(0.15, seed=2027)
    reg_rigid.SetInterpolator(sitk.sitkLinear)
    reg_rigid.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.5,
        minStep=1e-3,
        numberOfIterations=60,
        gradientMagnitudeTolerance=1e-5,
    )
    reg_rigid.SetOptimizerScalesFromPhysicalShift()
    reg_rigid.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
    reg_rigid.SetSmoothingSigmasPerLevel(smoothingSigmas=[2.0, 1.0, 0.0])
    reg_rigid.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg_rigid.SetInitialTransform(initial_rigid, inPlace=False)
    rigid_out = reg_rigid.Execute(fixed_f, moving_f)

    # Stage 2: Affine refinement initialized from rigid matrix
    affine_init = sitk.AffineTransform(3)
    if isinstance(rigid_out, sitk.CompositeTransform):
        inner = rigid_out.GetNthTransform(rigid_out.GetNumberOfTransforms() - 1)
    else:
        inner = rigid_out
    if hasattr(inner, "GetMatrix") and hasattr(inner, "GetTranslation") and hasattr(inner, "GetCenter"):
        affine_init.SetCenter(inner.GetCenter())
        affine_init.SetMatrix(inner.GetMatrix())
        affine_init.SetTranslation(inner.GetTranslation())

    reg_aff = sitk.ImageRegistrationMethod()
    reg_aff.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg_aff.SetMetricSamplingStrategy(reg_aff.RANDOM)
    reg_aff.SetMetricSamplingPercentage(0.15, seed=2027)
    reg_aff.SetInterpolator(sitk.sitkLinear)
    reg_aff.SetOptimizerAsRegularStepGradientDescent(
        learningRate=0.8,
        minStep=1e-3,
        numberOfIterations=40,
        gradientMagnitudeTolerance=1e-5,
    )
    reg_aff.SetOptimizerScalesFromPhysicalShift()
    reg_aff.SetShrinkFactorsPerLevel(shrinkFactors=[2, 1])
    reg_aff.SetSmoothingSigmasPerLevel(smoothingSigmas=[1.0, 0.0])
    reg_aff.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg_aff.SetInitialTransform(affine_init, inPlace=False)

    final_tx = reg_aff.Execute(fixed_f, moving_f)
    return final_tx


def classify_recist_1_1(
    base_recist_mm: float,
    follow_recist_mm: float,
    delta_recist_pct: float,
    delta_vol_pct: float,
) -> dict[str, str]:
    """Determine RECIST 1.1 response category (`CR`, `PR`, `SD`, `PD`)."""
    if follow_recist_mm <= 0.01:
        return {"code": "CR", "label": "Complete Response", "color": "emerald"}
    if delta_recist_pct <= -30.0:
        return {"code": "PR", "label": "Partial Response", "color": "emerald"}
    abs_inc_mm = follow_recist_mm - base_recist_mm
    if (delta_recist_pct >= 20.0 and abs_inc_mm >= 5.0) or delta_vol_pct >= 30.0:
        return {"code": "PD", "label": "Progressive Disease", "color": "crimson"}
    return {"code": "SD", "label": "Stable Disease", "color": "amber"}


def compare_longitudinal_4d(
    baseline_vol: MedicalVolume,
    baseline_mask: np.ndarray,
    followup_vol: MedicalVolume,
    followup_mask: np.ndarray,
    days_between: float = 90.0,
) -> dict[str, Any]:
    """
    Register Follow-up (T1) onto Baseline (T0) with SimpleITK Rigid+Affine,
    compute delta volume, delta RECIST 1.1, VDT, and 3D change map.
    """
    t0_sitk = baseline_vol.to_sitk()
    t1_sitk = followup_vol.to_sitk()

    t1_mask_sitk = sitk.GetImageFromArray((followup_mask > 0).astype(np.uint8))
    t1_mask_sitk.CopyInformation(t1_sitk)

    # Align T1 -> T0
    tx = _run_sitk_rigid_affine(t0_sitk, t1_sitk)
    t1_reg_sitk = sitk.Resample(t1_sitk, t0_sitk, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    t1_mask_reg_sitk = sitk.Resample(t1_mask_sitk, t0_sitk, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)

    t1_reg_arr = sitk.GetArrayFromImage(t1_reg_sitk).astype(np.float32)
    t0_msk = (baseline_mask > 0).astype(np.uint8)
    t1_msk_reg = (sitk.GetArrayFromImage(t1_mask_reg_sitk) > 0).astype(np.uint8)

    rad_t0 = extract_radiomics(baseline_vol.volume, t0_msk, spacing=baseline_vol.spacing)
    rad_t1 = extract_radiomics(t1_reg_arr, t1_msk_reg, spacing=baseline_vol.spacing)

    v0 = float(rad_t0["volume_cm3"])
    v1 = float(rad_t1["volume_cm3"])
    r0 = float(rad_t0["recist_max_diameter_mm"])
    r1 = float(rad_t1["recist_max_diameter_mm"])

    delta_v = v1 - v0
    delta_v_pct = ((v1 - v0) / v0 * 100.0) if v0 > 1e-6 else (100.0 if v1 > 0 else 0.0)
    delta_r = r1 - r0
    delta_r_pct = ((r1 - r0) / r0 * 100.0) if r0 > 1e-6 else (100.0 if r1 > 0 else 0.0)

    vdt_days: float | None = None
    if v0 > 1e-6 and v1 > v0 * 1.01 and days_between > 0:
        vdt_days = round(float(days_between * math.log(2.0) / math.log(v1 / v0)), 1)

    recist = classify_recist_1_1(r0, r1, delta_r_pct, delta_v_pct)

    # 3D voxel-wise change map: +1 growth, 0 stable tumor, -1 regression
    change_map = np.zeros_like(t0_msk, dtype=np.int8)
    change_map[(t1_msk_reg == 1) & (t0_msk == 0)] = 1
    change_map[(t0_msk == 1) & (t1_msk_reg == 0)] = -1

    # Registration alignment diagnostics
    before_corr = float(np.corrcoef(baseline_vol.volume.ravel()[::16], followup_vol.volume.ravel()[::16])[0, 1])
    after_corr = float(np.corrcoef(baseline_vol.volume.ravel()[::16], t1_reg_arr.ravel()[::16])[0, 1])

    return {
        "days_between": float(days_between),
        "baseline_volume_cm3": round(v0, 3),
        "followup_volume_cm3": round(v1, 3),
        "delta_volume_cm3": round(delta_v, 3),
        "delta_volume_pct": round(delta_v_pct, 2),
        "baseline_recist_mm": round(r0, 2),
        "followup_recist_mm": round(r1, 2),
        "delta_recist_mm": round(delta_r, 2),
        "delta_recist_pct": round(delta_r_pct, 2),
        "volumetric_doubling_time_days": vdt_days,
        "recist_class": recist["code"],
        "recist_label": recist["label"],
        "recist_color": recist["color"],
        "growth_voxels": int(np.sum(change_map == 1)),
        "regression_voxels": int(np.sum(change_map == -1)),
        "stable_overlap_voxels": int(np.sum((t0_msk == 1) & (t1_msk_reg == 1))),
        "registration_ncc_before": round(before_corr, 4),
        "registration_ncc_after": round(after_corr, 4),
        "radiomics_t0": rad_t0,
        "radiomics_t1": rad_t1,
        "t1_registered_volume": t1_reg_arr,
        "t1_registered_mask": t1_msk_reg,
        "change_map_3d": change_map,
    }
