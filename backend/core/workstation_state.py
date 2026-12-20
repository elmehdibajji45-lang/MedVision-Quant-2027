"""
Shared Clinical Workstation State & Orchestration Service.
Manages loaded volumes, segmentation masks, radiomics, Digital Twin simulations,
Counterfactual XAI results, and 4D Longitudinal comparisons in host RAM (32 GB).
"""

from __future__ import annotations

import base64
import io
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from backend.core.config import ADAPTIVE_BENCHMARK_PATH, EXPORTS_DIR, SAMPLES_DIR
from backend.core.digital_twin_pde import simulate_digital_twin
from backend.core.io_medical import MedicalVolume, apply_window, load_medical_volume
from backend.core.local_pacs import local_pacs
from backend.core.longitudinal_4d import compare_longitudinal_4d
from backend.core.mesh_3d import export_mesh_files
from backend.core.radiomics_engine import extract_radiomics
from backend.models.adaptive_quant import (
    run_3way_benchmark,
    run_adaptive_dual_pass,
    run_pure_int8_scout,
)
from backend.models.counterfactual_xai import run_counterfactual_xai_2d, run_counterfactual_xai_3d
from backend.models.ct_bone_3d import segment_ct_bone_3d
from backend.models.mri_tumor_3d import segment_mri_tumor_3d
from backend.models.universal_seg import run_universal_segmentation, segment_prompt_volume


def _gray_to_png_b64(gray_u8: np.ndarray) -> str:
    img = Image.fromarray(gray_u8.astype(np.uint8), mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _rgba_to_png_b64(rgba_u8: np.ndarray) -> str:
    img = Image.fromarray(rgba_u8.astype(np.uint8), mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _mask_to_rgba(
    mask_2d: np.ndarray,
    color_rgb: tuple[int, int, int],
    fill_alpha: int = 85,
    contour_alpha: int = 230,
) -> np.ndarray:
    m = np.asarray(mask_2d) > 0
    rgba = np.zeros((*m.shape, 4), dtype=np.uint8)
    if not np.any(m):
        return rgba
    edge = m ^ binary_erosion(m)
    rgba[m] = [color_rgb[0], color_rgb[1], color_rgb[2], fill_alpha]
    rgba[edge] = [color_rgb[0], color_rgb[1], color_rgb[2], contour_alpha]
    return rgba


def _heatmap_to_rgba(heat_2d: np.ndarray, threshold: float = 0.08, max_alpha: int = 190) -> np.ndarray:
    h = np.asarray(heat_2d, dtype=np.float32)
    hmax = float(np.max(h))
    norm = np.clip(h / max(hmax, 1e-6), 0.0, 1.0)
    rgba = np.zeros((*norm.shape, 4), dtype=np.uint8)
    vis = norm >= threshold
    if not np.any(vis):
        return rgba
    # Medical Violet-to-Amber-to-Red inferno style LUT
    r = np.clip(255.0 * np.minimum(1.0, norm * 2.0), 0, 255).astype(np.uint8)
    g = np.clip(255.0 * np.maximum(0.0, norm * 1.6 - 0.55), 0, 255).astype(np.uint8)
    b = np.clip(255.0 * (1.0 - norm), 0, 255).astype(np.uint8)
    a = np.where(vis, np.clip((norm * max_alpha).astype(np.int32), 25, max_alpha), 0).astype(np.uint8)
    rgba[..., 0] = r
    rgba[..., 1] = g
    rgba[..., 2] = b
    rgba[..., 3] = a
    return rgba


class WorkstationState:
    """Thread-safe cache of clinical studies, masks, radiomics, Digital Twin & XAI states."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.volumes: dict[str, MedicalVolume] = {}
        self.masks: dict[str, np.ndarray] = {}
        self.radiomics: dict[str, dict[str, Any]] = {}
        self.seg_meta: dict[str, dict[str, Any]] = {}
        self.digital_twins: dict[str, dict[str, Any]] = {}
        self.xai_results: dict[str, dict[str, Any]] = {}
        self.longitudinal_4d: dict[str, dict[str, Any]] = {}
        self.active_study_uid: str = "1.2.826.0.1.3680043.2027.1001"

    def bootstrap(self) -> None:
        """Seed sample studies into Local PACS on startup."""
        seeded = local_pacs.seed_samples(SAMPLES_DIR)
        if seeded:
            self.active_study_uid = seeded[0]["study_uid"]

    def get_study_record(self, study_uid: str) -> dict[str, Any]:
        rec = local_pacs.get_study(study_uid)
        if rec is None:
            raise KeyError(f"Study '{study_uid}' not found in Local PACS")
        return rec

    def get_volume(self, study_uid: str) -> MedicalVolume:
        with self._lock:
            if study_uid not in self.volumes:
                path = local_pacs.wado_study_path(study_uid)
                self.volumes[study_uid] = load_medical_volume(path, anonymize=True)
            return self.volumes[study_uid]

    def get_tissues_if_available(self, study_uid: str) -> np.ndarray | None:
        rec = self.get_study_record(study_uid)
        t_file = rec.get("metadata", {}).get("tissues_file")
        if t_file and Path(t_file).exists():
            return load_medical_volume(t_file, anonymize=False).volume.astype(np.uint8)
        default_tissues = SAMPLES_DIR / "brain_mri_tissues.nii.gz"
        if rec.get("modality") == "MR" and default_tissues.exists():
            vol = self.get_volume(study_uid)
            t_arr = load_medical_volume(default_tissues, anonymize=False).volume.astype(np.uint8)
            if t_arr.shape == vol.shape:
                return t_arr
        return None

    def ensure_segmented(self, study_uid: str, mode: str = "auto") -> dict[str, Any]:
        """Run or return cached segmentation + radiomics for a study."""
        with self._lock:
            self.active_study_uid = study_uid
            if study_uid in self.masks and mode == "auto" and study_uid in self.radiomics:
                return {
                    "study_uid": study_uid,
                    "radiomics": self.radiomics[study_uid],
                    **self.seg_meta.get(study_uid, {}),
                }

        med = self.get_volume(study_uid)
        mod = med.modality.upper()
        req_mode = mode.lower().strip()

        if req_mode == "adaptive" or (req_mode == "auto" and mod == "MR" and not med.is_2d):
            res = run_adaptive_dual_pass(med.volume, prefer_cuda=True)
            engine_name = "adaptive_dual_pass"
        elif req_mode == "fp32" and mod == "MR" and not med.is_2d:
            res = segment_mri_tumor_3d(med.volume, prefer_cuda=True)
            engine_name = "mri_tumor_3d_fp32"
        elif req_mode == "int8" and mod == "MR" and not med.is_2d:
            res = run_pure_int8_scout(med.volume)
            engine_name = "pure_int8_scout"
        elif req_mode == "ct_organ" or (req_mode == "organ" and mod == "CT"):
            res = segment_ct_bone_3d(med.volume, target="organ", prefer_cuda=False)
            engine_name = "ct_organ_3d"
        elif req_mode == "ct_bone" or (req_mode == "auto" and mod == "CT" and not med.is_2d):
            res = segment_ct_bone_3d(med.volume, target="bone", prefer_cuda=True)
            engine_name = "ct_bone_3d"
        else:
            res = run_universal_segmentation(med, target=req_mode, prefer_cuda=True)
            engine_name = res.get("engine", "universal")

        mask = (np.asarray(res["mask"]) > 0).astype(np.uint8)
        if mask.ndim == 2:
            mask = mask[np.newaxis, ...]

        rad = extract_radiomics(med.volume, mask, spacing=med.spacing)
        meta = {
            "engine": engine_name,
            "modality": mod,
            "latency_ms": res.get("latency_ms", None),
            "peak_vram_mb": res.get("peak_vram_mb", 0.0),
            "device": res.get("device", res.get("device_used", "cuda:0")),
            "cardiothoracic_ratio": res.get("cardiothoracic_ratio"),
            "xray_findings": res.get("findings"),
            "gradcam_heatmap": res.get("gradcam_heatmap"),
        }

        with self._lock:
            self.masks[study_uid] = mask
            self.radiomics[study_uid] = rad
            self.seg_meta[study_uid] = meta

        return {
            "study_uid": study_uid,
            "radiomics": rad,
            "engine": meta["engine"],
            "modality": meta["modality"],
            "latency_ms": meta["latency_ms"],
            "peak_vram_mb": meta["peak_vram_mb"],
            "device": meta["device"],
            "cardiothoracic_ratio": meta["cardiothoracic_ratio"],
            "xray_findings": meta["xray_findings"],
        }

    def run_prompt_segmentation(
        self,
        study_uid: str,
        slice_z: int,
        point_yx: tuple[int, int] | None = None,
        box_yxyx: tuple[int, int, int, int] | None = None,
    ) -> dict[str, Any]:
        med = self.get_volume(study_uid)
        p_res = segment_prompt_volume(med.volume, slice_z=slice_z, point_yx=point_yx, box_yxyx=box_yxyx)
        mask = p_res["mask_3d"]
        rad = extract_radiomics(med.volume, mask, spacing=med.spacing)
        with self._lock:
            self.masks[study_uid] = mask
            self.radiomics[study_uid] = rad
            self.seg_meta[study_uid] = {
                "engine": "universal_prompt_onnx",
                "modality": med.modality,
                "peak_vram_mb": 0.0,
                "device": "CPU (ONNX Runtime)",
            }
        return {
            "study_uid": study_uid,
            "slice_z": p_res["slice_z"],
            "area_px": p_res["area_px"],
            "onnx_provider": p_res["onnx_provider"],
            "radiomics": rad,
        }

    def render_mpr_slice(
        self,
        study_uid: str,
        axis: str = "axial",
        index: int | None = None,
        preset: str | None = None,
        wl: float | None = None,
        ww: float | None = None,
    ) -> dict[str, Any]:
        """Render a 2D MPR slice (axial/coronal/sagittal) + optional overlay masks as base64 PNGs."""
        med = self.get_volume(study_uid)
        vol = med.volume
        Z, Y, X = vol.shape
        ax = axis.lower().strip()
        if med.is_2d:
            ax = "axial"

        with self._lock:
            mask = self.masks.get(study_uid)
            twin = self.digital_twins.get(study_uid)
            xai = self.xai_results.get(study_uid)
            meta = self.seg_meta.get(study_uid, {})

        if ax == "coronal":
            idx = int(np.clip(index if index is not None else Y // 2, 0, Y - 1))
            sl_2d = vol[:, idx, :]
            m_2d = mask[:, idx, :] if mask is not None else None
            max_idx = Y - 1
        elif ax == "sagittal":
            idx = int(np.clip(index if index is not None else X // 2, 0, X - 1))
            sl_2d = vol[:, :, idx]
            m_2d = mask[:, :, idx] if mask is not None else None
            max_idx = X - 1
        else:
            ax = "axial"
            default_z = Z // 2
            if mask is not None and np.any(mask):
                areas = np.sum(mask > 0, axis=(1, 2))
                default_z = int(np.argmax(areas))
            idx = int(np.clip(index if index is not None else default_z, 0, Z - 1))
            sl_2d = vol[idx, :, :]
            m_2d = mask[idx, :, :] if mask is not None else None
            max_idx = Z - 1

        win_u8 = apply_window(sl_2d, preset=preset, window_level=wl, window_width=ww, modality=med.modality)
        overlays: dict[str, str] = {}

        if m_2d is not None and np.any(m_2d):
            overlays["tumor_core"] = _rgba_to_png_b64(_mask_to_rgba(m_2d, (239, 68, 68), fill_alpha=80, contour_alpha=240))

        # Conformal rings if XAI computed (axial centered or 2D)
        if xai is not None and ax == "axial" and idx == xai.get("slice_z", -1):
            z_core = xai.get("zone_core_slice")
            z_unc = xai.get("zone_uncertain_slice")
            z_safe = xai.get("zone_safety_slice")
            if z_core is not None and z_unc is not None and z_safe is not None:
                ring_rgba = np.zeros((*win_u8.shape, 4), dtype=np.uint8)
                ring_rgba[z_safe > 0] = [6, 182, 212, 70]    # Cyan outer conformal safety bound
                ring_rgba[z_unc > 0] = [245, 158, 11, 115]   # Amber uncertain infiltration margin
                ring_rgba[z_core > 0] = [239, 68, 68, 120]   # Crimson high-confidence core
                overlays["conformal_rings"] = _rgba_to_png_b64(ring_rgba)

        # Digital twin 12m/6m microscopic infiltration & PDE forecast
        if twin is not None and not med.is_2d:
            inf_m = twin["infiltration_masks_by_month"].get(6)
            vis_m = twin["visible_masks_by_month"].get(6)
            if inf_m is not None and vis_m is not None:
                if ax == "coronal":
                    inf_sl, vis_sl = inf_m[:, idx, :], vis_m[:, idx, :]
                elif ax == "sagittal":
                    inf_sl, vis_sl = inf_m[:, :, idx], vis_m[:, :, idx]
                else:
                    inf_sl, vis_sl = inf_m[idx, :, :], vis_m[idx, :, :]
                if np.any(inf_sl):
                    overlays["microscopic_margin"] = _rgba_to_png_b64(_mask_to_rgba(inf_sl, (245, 158, 11), 65, 190))
                if np.any(vis_sl):
                    overlays["pde_forecast"] = _rgba_to_png_b64(_mask_to_rgba(vis_sl, (139, 92, 246), 70, 220))

        # X-Ray Grad-CAM++ overlay
        if meta.get("gradcam_heatmap") is not None and med.is_2d:
            overlays["gradcam"] = _rgba_to_png_b64(_heatmap_to_rgba(meta["gradcam_heatmap"], threshold=0.18, max_alpha=175))

        return {
            "study_uid": study_uid,
            "axis": ax,
            "index": idx,
            "max_index": max_idx,
            "shape_2d": list(win_u8.shape),
            "modality": med.modality,
            "image_b64": _gray_to_png_b64(win_u8),
            "overlays": overlays,
            "intensity_min": round(float(np.min(sl_2d)), 2),
            "intensity_max": round(float(np.max(sl_2d)), 2),
        }

    def run_digital_twin(
        self,
        study_uid: str,
        therapy_mode: str = "natural_history",
        resection_margin_mm: float = 5.0,
        total_dose_gy: float = 60.0,
        fractions: int = 30,
    ) -> dict[str, Any]:
        med = self.get_volume(study_uid)
        if med.is_2d:
            raise ValueError("4D Digital Twin PDE requires a 3D MRI/CT volume.")
        self.ensure_segmented(study_uid)
        with self._lock:
            mask = self.masks[study_uid]
        tissues = self.get_tissues_if_available(study_uid)
        res = simulate_digital_twin(
            mri_volume=med.volume,
            tumor_mask=mask,
            tissues=tissues,
            spacing=med.spacing,
            therapy_mode=therapy_mode,
            resection_margin_mm=resection_margin_mm,
            total_dose_gy=total_dose_gy,
            fractions=fractions,
        )
        with self._lock:
            self.digital_twins[study_uid] = res

        # Build horizon preview slice PNGs at centroid Z
        zs = np.where(mask > 0)[0]
        zc = int(np.mean(zs)) if len(zs) > 0 else med.shape[0] // 2
        base_b64 = _gray_to_png_b64(apply_window(med.volume[zc], modality=med.modality))
        horizon_overlays: dict[str, dict[str, str]] = {}
        for m_idx in (0, 3, 6, 9, 12):
            vis_sl = res["visible_masks_by_month"][m_idx][zc]
            inf_sl = res["infiltration_masks_by_month"][m_idx][zc]
            horizon_overlays[str(m_idx)] = {
                "visible_b64": _rgba_to_png_b64(_mask_to_rgba(vis_sl, (239, 68, 68), 80, 235)),
                "infiltration_b64": _rgba_to_png_b64(_mask_to_rgba(inf_sl, (139, 92, 246), 75, 210)),
            }

        return {
            "study_uid": study_uid,
            "slice_z": zc,
            "base_slice_b64": base_b64,
            "horizon_overlays": horizon_overlays,
            "therapy_mode": res["therapy_mode"],
            "resection_margin_mm": res["resection_margin_mm"],
            "total_dose_gy": res["total_dose_gy"],
            "fractions": res["fractions"],
            "runtime_seconds": res["runtime_seconds"],
            "baseline_volume_cm3": res["baseline_volume_cm3"],
            "untreated_12m_volume_cm3": res["untreated_12m_volume_cm3"],
            "projected_12m_volume_cm3": res["projected_12m_volume_cm3"],
            "volume_reduction_vs_untreated_pct": res["volume_reduction_vs_untreated_pct"],
            "time_to_progression_days": res["time_to_progression_days"],
            "recurrence_risk_pct": res["recurrence_risk_pct"],
            "milestones": res["milestones"],
            "trajectory_untreated": res["trajectory_untreated"],
            "trajectory_simulated": res["trajectory_simulated"],
            "pde_equation": res["pde_equation"],
        }

    def run_xai(self, study_uid: str, slice_z: int | None = None) -> dict[str, Any]:
        med = self.get_volume(study_uid)
        self.ensure_segmented(study_uid)
        with self._lock:
            mask = self.masks[study_uid]

        if med.is_2d:
            xai_raw = run_counterfactual_xai_2d(med.volume[0])
        else:
            xai_raw = run_counterfactual_xai_3d(med.volume, lesion_mask_3d=mask, spacing=med.spacing, slice_z=slice_z)

        with self._lock:
            self.xai_results[study_uid] = xai_raw

        orig_u8 = apply_window(xai_raw["original_slice"], modality=med.modality)
        twin_u8 = apply_window(xai_raw["healthy_twin_slice"], modality=med.modality)

        # Normalize twin slice using original slice range so visual contrast stays 1:1 comparable!
        lo, hi = float(np.percentile(xai_raw["original_slice"], 1.0)), float(np.percentile(xai_raw["original_slice"], 99.5))
        twin_u8 = np.clip((xai_raw["healthy_twin_slice"] - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)

        ring_rgba = np.zeros((*orig_u8.shape, 4), dtype=np.uint8)
        ring_rgba[xai_raw["zone_safety_slice"] > 0] = [6, 182, 212, 80]
        ring_rgba[xai_raw["zone_uncertain_slice"] > 0] = [245, 158, 11, 130]
        ring_rgba[xai_raw["zone_core_slice"] > 0] = [239, 68, 68, 135]

        return {
            "study_uid": study_uid,
            "slice_z": xai_raw["slice_z"],
            "original_probability": xai_raw["original_probability"],
            "healthy_twin_probability": xai_raw["healthy_twin_probability"],
            "causal_drop_delta_p": xai_raw["causal_drop_delta_p"],
            "conformal_alpha": xai_raw["conformal_alpha"],
            "conformal_coverage_guarantee": xai_raw["conformal_coverage_guarantee"],
            "conformal_q_hat": xai_raw["conformal_q_hat"],
            "zone_volumes_cm3": xai_raw.get("zone_volumes_cm3"),
            "zone_areas_px": xai_raw.get("zone_areas_px"),
            "intensity_shift_histogram": xai_raw["intensity_shift_histogram"],
            "original_b64": _gray_to_png_b64(orig_u8),
            "healthy_twin_b64": _gray_to_png_b64(twin_u8),
            "causal_delta_b64": _rgba_to_png_b64(_heatmap_to_rgba(xai_raw["causal_delta_slice"], threshold=0.08, max_alpha=215)),
            "conformal_rings_b64": _rgba_to_png_b64(ring_rgba),
        }

    def run_longitudinal(
        self,
        t0_study_uid: str = "1.2.826.0.1.3680043.2027.1001",
        t1_study_uid: str = "1.2.826.0.1.3680043.2027.1002",
        days_between: float = 90.0,
    ) -> dict[str, Any]:
        vol_t0 = self.get_volume(t0_study_uid)
        vol_t1 = self.get_volume(t1_study_uid)
        self.ensure_segmented(t0_study_uid)
        self.ensure_segmented(t1_study_uid)

        with self._lock:
            m0 = self.masks[t0_study_uid]
            m1 = self.masks[t1_study_uid]

        res = compare_longitudinal_4d(vol_t0, m0, vol_t1, m1, days_between=days_between)
        key = f"{t0_study_uid}__{t1_study_uid}"
        with self._lock:
            self.longitudinal_4d[key] = res
            self.longitudinal_4d["latest"] = res

        # Choose slice with maximal tumor overlap/growth
        change_3d = res["change_map_3d"]
        z_scores = np.sum(np.abs(change_3d) + (m0 > 0), axis=(1, 2))
        zc = int(np.argmax(z_scores)) if np.any(z_scores) else vol_t0.shape[0] // 2

        t0_b64 = _gray_to_png_b64(apply_window(vol_t0.volume[zc], modality=vol_t0.modality))
        t1_b64 = _gray_to_png_b64(apply_window(res["t1_registered_volume"][zc], modality=vol_t1.modality))

        chg_sl = change_3d[zc]
        chg_rgba = np.zeros((*chg_sl.shape, 4), dtype=np.uint8)
        chg_rgba[chg_sl == 1] = [239, 68, 68, 175]   # Growth = Crimson
        chg_rgba[chg_sl == -1] = [59, 130, 246, 175] # Regression = Blue
        stable = (m0[zc] > 0) & (res["t1_registered_mask"][zc] > 0)
        chg_rgba[stable] = [16, 185, 129, 75]        # Stable overlap = Emerald

        return {
            "t0_study_uid": t0_study_uid,
            "t1_study_uid": t1_study_uid,
            "days_between": res["days_between"],
            "baseline_volume_cm3": res["baseline_volume_cm3"],
            "followup_volume_cm3": res["followup_volume_cm3"],
            "delta_volume_cm3": res["delta_volume_cm3"],
            "delta_volume_pct": res["delta_volume_pct"],
            "baseline_recist_mm": res["baseline_recist_mm"],
            "followup_recist_mm": res["followup_recist_mm"],
            "delta_recist_mm": res["delta_recist_mm"],
            "delta_recist_pct": res["delta_recist_pct"],
            "volumetric_doubling_time_days": res["volumetric_doubling_time_days"],
            "recist_class": res["recist_class"],
            "recist_label": res["recist_label"],
            "recist_color": res["recist_color"],
            "growth_voxels": res["growth_voxels"],
            "regression_voxels": res["regression_voxels"],
            "stable_overlap_voxels": res["stable_overlap_voxels"],
            "registration_ncc_before": res["registration_ncc_before"],
            "registration_ncc_after": res["registration_ncc_after"],
            "slice_z": zc,
            "t0_slice_b64": t0_b64,
            "t1_registered_slice_b64": t1_b64,
            "change_heatmap_b64": _rgba_to_png_b64(chg_rgba),
            "t0_contour_b64": _rgba_to_png_b64(_mask_to_rgba(m0[zc], (6, 182, 212), 45, 220)),
            "t1_contour_b64": _rgba_to_png_b64(_mask_to_rgba(res["t1_registered_mask"][zc], (239, 68, 68), 45, 220)),
        }

    def get_ground_truth_for_verifier(self, study_uid: str) -> dict[str, Any]:
        """Collect all computed ground-truth numeric metrics for anti-hallucination checking."""
        gt: dict[str, Any] = {}
        with self._lock:
            rad = self.radiomics.get(study_uid)
            if rad:
                gt["volume_cm3"] = rad.get("volume_cm3")
                gt["recist_max_diameter_mm"] = rad.get("recist_max_diameter_mm")
            twin = self.digital_twins.get(study_uid)
            if twin:
                gt["projected_12m_volume_cm3"] = twin.get("projected_12m_volume_cm3")
                gt["untreated_12m_volume_cm3"] = twin.get("untreated_12m_volume_cm3")
            xai = self.xai_results.get(study_uid)
            if xai:
                gt["causal_drop_delta_p"] = xai.get("causal_drop_delta_p")
            long4d = self.longitudinal_4d.get("latest")
            if long4d:
                gt["recist_class"] = long4d.get("recist_class")
                gt["delta_volume_pct"] = long4d.get("delta_volume_pct")
                gt["followup_volume_cm3"] = long4d.get("followup_volume_cm3")
                gt["baseline_volume_cm3"] = long4d.get("baseline_volume_cm3")
        return gt

    def get_or_run_benchmark(self, force_run: bool = False) -> dict[str, Any]:
        if not force_run and ADAPTIVE_BENCHMARK_PATH.exists():
            return json.loads(ADAPTIVE_BENCHMARK_PATH.read_text(encoding="utf-8"))
        return run_3way_benchmark(save_json=True)


workstation_state = WorkstationState()
