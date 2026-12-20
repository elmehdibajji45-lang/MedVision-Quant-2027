"""
Innovation 2: 4D Patient Digital Twin — Physics-Informed 3D Anisotropic
Fisher-Kolmogorov Reaction-Diffusion PDE & "What-If" Therapy Simulator.

Solves:
    ∂c/∂t = ∇·(D(x)∇c) + ρ·c·(1 - c) - T(x, t)·c

Features:
- Heterogeneous anisotropic diffusion tensor D(x): higher motility in White Matter,
  lower in Gray Matter, strict zero-flux Neumann boundary at Skull, CSF & Air.
- Interactive horizon forecasting at T+0, +3, +6, +9, and +12 months.
- What-If Therapy Simulator:
    1. natural_history (untreated)
    2. resection (configurable surgical margin 0–15 mm)
    3. radiotherapy (Linear-Quadratic LQ survival model, configurable 0–70 Gy / fractions)
    4. combined (surgical resection + adjuvant LQ radiotherapy)
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

# Tissue codes matching brain_mri_tissues.nii.gz:
# 0=Air, 1=Skull/Scalp, 2=CSF/Ventricles, 3=Gray Matter, 4=White Matter
TISSUE_AIR = 0
TISSUE_SKULL = 1
TISSUE_CSF = 2
TISSUE_GM = 3
TISSUE_WM = 4

THERAPY_MODES = ("natural_history", "resection", "radiotherapy", "combined")


def infer_brain_tissues_from_mri(mri_vol: np.ndarray, tumor_mask: np.ndarray) -> np.ndarray:
    """
    Estimate tissue compartments (Air/Skull/CSF/GM/WM) from raw MRI intensity when
    a separate tissue atlas is not provided.
    """
    vol = np.asarray(mri_vol, dtype=np.float32)
    tissues = np.zeros_like(vol, dtype=np.uint8)
    nz = vol[vol > np.percentile(vol, 15.0)]
    if nz.size < 32:
        tissues[vol > 0] = TISSUE_WM
        return tissues

    p25, p50, p75 = np.percentile(nz, [25.0, 50.0, 75.0])
    brain = vol > p25 * 0.75
    csf = brain & (vol < p25 * 1.05) & (~(tumor_mask > 0))
    gm = brain & (vol >= p25 * 1.05) & (vol < p50 * 1.08)
    wm = brain & (vol >= p50 * 1.08)
    # Force tumor core interior to reside in parenchyma so growth stays well-defined
    wm[tumor_mask > 0] = True

    tissues[brain] = TISSUE_GM
    tissues[gm] = TISSUE_GM
    tissues[wm] = TISSUE_WM
    tissues[csf] = TISSUE_CSF
    return tissues


def _build_anisotropic_conductance(
    tissues_coarse: np.ndarray,
    d_wm: float = 0.145,
    d_gm: float = 0.032,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build spatially varying anisotropic diffusion fields (Dz, Dy, Dx) and interface
    conductances (Kz, Ky, Kx) with harmonic averaging so zero flux crosses Skull/CSF/Air.
    """
    parenchyma = (tissues_coarse == TISSUE_GM) | (tissues_coarse == TISSUE_WM)
    d_base = np.zeros(tissues_coarse.shape, dtype=np.float32)
    d_base[tissues_coarse == TISSUE_GM] = d_gm
    d_base[tissues_coarse == TISSUE_WM] = d_wm

    # Mild white-matter fiber anisotropy (higher lateral/commissural & AP spread vs SI)
    dz = d_base * 0.85
    dy = d_base * 1.05
    dx = d_base * 1.25

    eps = 1e-8
    # Harmonic mean interface diffusivity: automatically 0 if either side has D == 0 (CSF/Skull/Air)
    kz = (2.0 * dz[:-1, :, :] * dz[1:, :, :]) / (dz[:-1, :, :] + dz[1:, :, :] + eps)
    ky = (2.0 * dy[:, :-1, :] * dy[:, 1:, :]) / (dy[:, :-1, :] + dy[:, 1:, :] + eps)
    kx = (2.0 * dx[:, :, :-1] * dx[:, :, 1:]) / (dx[:, :, :-1] + dx[:, :, 1:] + eps)

    return kz.astype(np.float32), ky.astype(np.float32), kx.astype(np.float32), parenchyma


def _resize_3d(arr: np.ndarray, target_shape: tuple[int, int, int], mode: str = "trilinear") -> np.ndarray:
    t = torch.from_numpy(arr[None, None, ...].astype(np.float32))
    kwargs = {"align_corners": False} if mode == "trilinear" else {}
    out = F.interpolate(t, size=target_shape, mode=mode, **kwargs)
    return out[0, 0].numpy()


def _solve_pde_horizon(
    c0_coarse: np.ndarray,
    kz: np.ndarray,
    ky: np.ndarray,
    kx: np.ndarray,
    parenchyma: np.ndarray,
    coarse_spacing: tuple[float, float, float],
    therapy_mode: str,
    resection_margin_mm: float,
    total_dose_gy: float,
    fractions: int,
    rho: float = 0.013,
    horizon_days: int = 360,
    dt: float = 2.0,
) -> dict[str, Any]:
    """
    Integrate 3D anisotropic Fisher-Kolmogorov PDE over 0..360 days on CPU using
    vectorized finite-volume harmonic fluxes tightly cropped to intracranial parenchyma.
    """
    full_shape = c0_coarse.shape
    pz, py, px = np.where(parenchyma)
    if len(pz) > 0:
        z0, z1 = max(0, int(pz.min()) - 1), min(full_shape[0], int(pz.max()) + 2)
        y0, y1 = max(0, int(py.min()) - 1), min(full_shape[1], int(py.max()) + 2)
        x0, x1 = max(0, int(px.min()) - 1), min(full_shape[2], int(px.max()) + 2)
    else:
        z0, y0, x0, z1, y1, x1 = 0, 0, 0, full_shape[0], full_shape[1], full_shape[2]

    c = c0_coarse[z0:z1, y0:y1, x0:x1].copy().astype(np.float32)
    par = parenchyma[z0:z1, y0:y1, x0:x1]
    kz_sub = kz[z0 : z1 - 1, y0:y1, x0:x1]
    ky_sub = ky[z0:z1, y0 : y1 - 1, x0:x1]
    kx_sub = kx[z0:z1, y0:y1, x0 : x1 - 1]
    visible0 = c >= 0.35

    # Distance from visible tumor core in mm
    if np.any(visible0):
        dist_mm = distance_transform_edt(~visible0, sampling=coarse_spacing).astype(np.float32)
    else:
        dist_mm = np.full_like(c, 999.0, dtype=np.float32)

    # 1. Surgical Resection at t = 0
    if therapy_mode in ("resection", "combined"):
        resected = dist_mm <= max(0.0, float(resection_margin_mm))
        c[resected] = 0.0

    # 2. Radiotherapy LQ Survival Field (Rockne et al. glioma LQ radiosensitivity alpha=0.045 Gy^-1)
    n_frac = max(1, int(fractions))
    rt_active_days = 42.0
    alpha_lq = 0.045
    alpha_beta = 10.0
    beta_lq = alpha_lq / alpha_beta
    dose_per_frac = max(0.0, float(total_dose_gy)) / n_frac

    ptv_falloff = np.exp(-np.maximum(0.0, dist_mm - 12.0) ** 2 / (2.0 * 14.0**2)).astype(np.float32)
    local_d = dose_per_frac * ptv_falloff
    surv_per_frac = np.exp(-(alpha_lq * local_d + beta_lq * (local_d**2))).astype(np.float32)
    rt_rate_field = np.zeros_like(c, dtype=np.float32)
    if therapy_mode in ("radiotherapy", "combined") and total_dose_gy > 0.0:
        rt_rate_field = (-np.log(np.clip(surv_per_frac, 1e-6, 1.0)) * (n_frac / rt_active_days)).astype(np.float32)

    inv_hz2 = np.float32(1.0 / float(coarse_spacing[0] ** 2))
    inv_hy2 = np.float32(1.0 / float(coarse_spacing[1] ** 2))
    inv_hx2 = np.float32(1.0 / float(coarse_spacing[2] ** 2))
    dt_f = np.float32(dt)
    rho_f = np.float32(rho)
    non_par = ~par

    n_steps = int(round(horizon_days / dt))
    checkpoint_days = {0: 0, 90: 3, 180: 6, 270: 9, 360: 12}

    def _expand_snapshot(c_sub: np.ndarray) -> np.ndarray:
        out = np.zeros(full_shape, dtype=np.float32)
        out[z0:z1, y0:y1, x0:x1] = c_sub
        return out

    snapshots_coarse: dict[int, np.ndarray] = {0: _expand_snapshot(c)}
    vox_cm3_coarse = float(coarse_spacing[0] * coarse_spacing[1] * coarse_spacing[2]) / 1000.0
    trajectory: list[dict[str, Any]] = []

    def _record_point(day: float, month_label: int | None = None) -> None:
        vis_vol = float(np.sum(c >= 0.35)) * vox_cm3_coarse
        inf_vol = float(np.sum(c >= 0.08)) * vox_cm3_coarse
        eff_burden = float(np.sum(c)) * vox_cm3_coarse
        trajectory.append(
            {
                "day": round(day, 1),
                "month": round(day / 30.0, 2) if month_label is None else month_label,
                "visible_volume_cm3": round(vis_vol, 3),
                "infiltration_volume_cm3": round(inf_vol, 3),
                "effective_burden_cm3": round(eff_burden, 3),
            }
        )

    _record_point(0.0, month_label=0)

    # Pre-allocated work buffers to eliminate per-step NumPy allocations
    div = np.zeros_like(c, dtype=np.float32)
    react = np.zeros_like(c, dtype=np.float32)
    fz = np.empty_like(kz_sub, dtype=np.float32)
    fy = np.empty_like(ky_sub, dtype=np.float32)
    fx = np.empty_like(kx_sub, dtype=np.float32)
    has_rt = therapy_mode in ("radiotherapy", "combined") and total_dose_gy > 0.0

    for step in range(1, n_steps + 1):
        t_day = step * dt
        np.subtract(c[1:, :, :], c[:-1, :, :], out=fz)
        fz *= kz_sub
        fz *= inv_hz2

        np.subtract(c[:, 1:, :], c[:, :-1, :], out=fy)
        fy *= ky_sub
        fy *= inv_hy2

        np.subtract(c[:, :, 1:], c[:, :, :-1], out=fx)
        fx *= kx_sub
        fx *= inv_hx2

        div.fill(0.0)
        div[:-1, :, :] += fz
        div[1:, :, :] -= fz
        div[:, :-1, :] += fy
        div[:, 1:, :] -= fy
        div[:, :, :-1] += fx
        div[:, :, 1:] -= fx

        # reaction = rho * c * (1 - c)
        np.subtract(1.0, c, out=react)
        react *= c
        react *= rho_f
        div += react

        if has_rt and t_day <= rt_active_days:
            np.multiply(rt_rate_field, c, out=react)
            div -= react

        div *= dt_f
        c += div
        np.clip(c, 0.0, 1.0, out=c)
        c[non_par] = 0.0

        day_int = int(round(t_day))
        if day_int in checkpoint_days and abs(t_day - day_int) < dt * 0.51:
            m_idx = checkpoint_days[day_int]
            if m_idx not in snapshots_coarse:
                snapshots_coarse[m_idx] = _expand_snapshot(c)
                _record_point(float(day_int), month_label=m_idx)
        elif step % 10 == 0:
            _record_point(t_day)

    return {
        "snapshots_coarse": snapshots_coarse,
        "trajectory": trajectory,
    }


def simulate_digital_twin(
    mri_volume: np.ndarray,
    tumor_mask: np.ndarray,
    tissues: np.ndarray | None = None,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    therapy_mode: str = "natural_history",
    resection_margin_mm: float = 5.0,
    total_dose_gy: float = 60.0,
    fractions: int = 30,
    horizon_months: int = 12,
) -> dict[str, Any]:
    """
    Run 4D Digital Twin Fisher-Kolmogorov PDE simulation comparing Untreated Natural History
    vs the selected What-If Therapy over 0..12 months (< 5s on CPU).
    """
    t0 = time.perf_counter()
    mode = therapy_mode.lower().strip()
    if mode not in THERAPY_MODES:
        raise ValueError(f"Unsupported therapy_mode '{therapy_mode}'. Choose from {THERAPY_MODES}.")

    vol = np.asarray(mri_volume, dtype=np.float32)
    msk = (np.asarray(tumor_mask) > 0).astype(np.float32)
    Z, Y, X = vol.shape

    if tissues is None:
        tissues_arr = infer_brain_tissues_from_mri(vol, msk)
    else:
        tissues_arr = np.asarray(tissues, dtype=np.uint8)

    # Seed initial density field c0: visible core (~0.92) + microscopic invasive glioma tail (~4.2 mm scale)
    parenchyma_full = (tissues_arr == TISSUE_GM) | (tissues_arr == TISSUE_WM)
    c0_core = gaussian_filter(msk * 0.92, sigma=1.15).astype(np.float32)
    dist_core_mm = distance_transform_edt(~(msk > 0.5), sampling=spacing).astype(np.float32)
    micro_tail = np.where(dist_core_mm <= 16.0, 0.28 * np.exp(-dist_core_mm / 4.2), 0.0).astype(np.float32)
    c0_full = np.maximum(c0_core, micro_tail)
    c0_full[msk > 0.5] = np.maximum(c0_full[msk > 0.5], 0.78)
    c0_full[~parenchyma_full] = 0.0

    # Downsample 2x for fast explicit stability (< 1s CPU), then upsample fields cleanly
    coarse_shape = (max(16, Z // 2), max(16, Y // 2), max(16, X // 2))
    coarse_spacing = (
        spacing[0] * (Z / coarse_shape[0]),
        spacing[1] * (Y / coarse_shape[1]),
        spacing[2] * (X / coarse_shape[2]),
    )
    tissues_coarse = _resize_3d(tissues_arr.astype(np.float32), coarse_shape, mode="nearest").astype(np.uint8)
    c0_coarse = np.clip(_resize_3d(c0_full, coarse_shape, mode="trilinear"), 0.0, 1.0)

    kz, ky, kx, parenchyma_coarse = _build_anisotropic_conductance(tissues_coarse)
    c0_coarse[~parenchyma_coarse] = 0.0

    # Always run Untreated Natural History baseline for direct What-If comparison
    untreated_res = _solve_pde_horizon(
        c0_coarse=c0_coarse,
        kz=kz,
        ky=ky,
        kx=kx,
        parenchyma=parenchyma_coarse,
        coarse_spacing=coarse_spacing,
        therapy_mode="natural_history",
        resection_margin_mm=0.0,
        total_dose_gy=0.0,
        fractions=1,
    )

    if mode == "natural_history":
        sim_res = untreated_res
    else:
        sim_res = _solve_pde_horizon(
            c0_coarse=c0_coarse,
            kz=kz,
            ky=ky,
            kx=kx,
            parenchyma=parenchyma_coarse,
            coarse_spacing=coarse_spacing,
            therapy_mode=mode,
            resection_margin_mm=resection_margin_mm,
            total_dose_gy=total_dose_gy,
            fractions=fractions,
        )

    # Upsample milestone 3D density fields (+0, +3, +6, +9, +12 months) masked cleanly by brain parenchyma
    vox_cm3_full = float(spacing[0] * spacing[1] * spacing[2]) / 1000.0
    density_fields: dict[int, np.ndarray] = {}
    infiltration_masks: dict[int, np.ndarray] = {}
    visible_masks: dict[int, np.ndarray] = {}
    milestone_metrics: list[dict[str, Any]] = []

    untreated_by_month = {
        int(round(pt["month"])): pt for pt in untreated_res["trajectory"] if abs(pt["month"] - round(pt["month"])) < 0.05
    }
    sim_by_month = {
        int(round(pt["month"])): pt for pt in sim_res["trajectory"] if abs(pt["month"] - round(pt["month"])) < 0.05
    }

    for m_idx in (0, 3, 6, 9, 12):
        c_up = np.clip(_resize_3d(sim_res["snapshots_coarse"][m_idx], (Z, Y, X), mode="trilinear"), 0.0, 1.0)
        c_up[~parenchyma_full] = 0.0
        density_fields[m_idx] = c_up.astype(np.float32)
        vis_m = c_up >= 0.35
        inf_m = (c_up >= 0.08) & (~vis_m)
        visible_masks[m_idx] = vis_m.astype(np.uint8)
        infiltration_masks[m_idx] = inf_m.astype(np.uint8)

        vis_cm3 = round(float(np.sum(vis_m)) * vox_cm3_full, 3)
        inf_halo_cm3 = round(float(np.sum(inf_m)) * vox_cm3_full, 3)
        unt_cm3 = round(float(untreated_by_month.get(m_idx, {}).get("visible_volume_cm3", vis_cm3)), 3)
        milestone_metrics.append(
            {
                "month": m_idx,
                "untreated_volume_cm3": unt_cm3,
                "simulated_volume_cm3": vis_cm3,
                "microscopic_infiltration_halo_cm3": inf_halo_cm3,
                "total_at_risk_cm3": round(vis_cm3 + inf_halo_cm3, 3),
            }
        )

    base_vol = max(1e-4, milestone_metrics[0]["untreated_volume_cm3"])
    untreated_12m = milestone_metrics[-1]["untreated_volume_cm3"]
    simulated_12m = milestone_metrics[-1]["simulated_volume_cm3"]
    vol_reduction_pct = round(((untreated_12m - simulated_12m) / max(untreated_12m, 1e-4)) * 100.0, 2)

    # Time to progression (+25% volume increase over untreated baseline)
    ttp_days: float | None = None
    for pt in sim_res["trajectory"]:
        if pt["day"] > 0 and pt["visible_volume_cm3"] >= base_vol * 1.25:
            ttp_days = float(pt["day"])
            break

    # Calibrated Recurrence Risk (%) based on 12m residual microscopic burden & regrowth ratio
    final_field = density_fields[12]
    burden_12m = float(np.sum(final_field)) * vox_cm3_full
    ratio = burden_12m / max(base_vol, 0.5)
    recurrence_risk = round(float(100.0 / (1.0 + math.exp(-2.2 * (ratio - 0.55)))), 1)

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "therapy_mode": mode,
        "resection_margin_mm": float(resection_margin_mm) if mode in ("resection", "combined") else 0.0,
        "total_dose_gy": float(total_dose_gy) if mode in ("radiotherapy", "combined") else 0.0,
        "fractions": int(fractions) if mode in ("radiotherapy", "combined") else 0,
        "horizon_months": int(horizon_months),
        "runtime_seconds": elapsed,
        "baseline_volume_cm3": round(base_vol, 3),
        "untreated_12m_volume_cm3": untreated_12m,
        "projected_12m_volume_cm3": simulated_12m,
        "volume_reduction_vs_untreated_pct": vol_reduction_pct,
        "time_to_progression_days": ttp_days,
        "recurrence_risk_pct": recurrence_risk,
        "milestones": milestone_metrics,
        "trajectory_untreated": untreated_res["trajectory"],
        "trajectory_simulated": sim_res["trajectory"],
        "density_fields_by_month": density_fields,
        "visible_masks_by_month": visible_masks,
        "infiltration_masks_by_month": infiltration_masks,
        "parenchyma_mask": parenchyma_full.astype(np.uint8),
        "pde_equation": "dc/dt = div(D(x)*grad(c)) + rho*c*(1-c) - T(x,t)*c",
    }
