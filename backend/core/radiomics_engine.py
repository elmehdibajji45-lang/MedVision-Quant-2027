"""
Pure-Python / NumPy / SciPy / scikit-image 3D & 2D Radiomics Engine.
Computes calibrated physical measurements using DICOM/NIfTI voxel spacing (zero C++ builds).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, marching_cubes, mesh_surface_area, regionprops


def _axial_recist_diameter_mm(mask_3d: np.ndarray, sy: float, sx: float) -> tuple[float, int, list[list[int]]]:
    """
    Compute exact RECIST 1.1 maximum axial diameter in mm across all slices.
    Uses convex hull vertices per slice for exactness in O(h^2) time.
    """
    best_dist = 0.0
    best_z = 0
    best_pts: list[list[int]] = []

    z_indices = np.where(np.any(mask_3d, axis=(1, 2)))[0]
    for z in z_indices:
        sl = mask_3d[z]
        ys, xs = np.where(sl > 0)
        if len(ys) < 2:
            if len(ys) == 1 and best_dist == 0.0:
                best_dist = float(max(sy, sx))
                best_z = int(z)
                best_pts = [[int(ys[0]), int(xs[0])], [int(ys[0]), int(xs[0])]]
            continue

        coords_px = np.column_stack([ys, xs]).astype(np.float64)
        if len(coords_px) >= 4:
            try:
                hull = ConvexHull(coords_px)
                hull_pts = coords_px[hull.vertices]
            except Exception:
                hull_pts = coords_px[:: max(1, len(coords_px) // 64)]
        else:
            hull_pts = coords_px

        coords_mm = np.column_stack([hull_pts[:, 0] * sy, hull_pts[:, 1] * sx])
        if len(coords_mm) < 2:
            continue
        dists = pdist(coords_mm, metric="euclidean")
        if len(dists) == 0:
            continue
        idx_max = int(np.argmax(dists))
        max_d = float(dists[idx_max])
        if max_d > best_dist:
            best_dist = max_d
            best_z = int(z)
            # Recover endpoints
            n = len(coords_mm)
            # Pairwise condensed index lookup
            cnt = 0
            p_i, p_j = 0, 1
            for i in range(n):
                rem = n - 1 - i
                if idx_max < cnt + rem:
                    p_i = i
                    p_j = i + 1 + (idx_max - cnt)
                    break
                cnt += rem
            best_pts = [
                [int(round(hull_pts[p_i, 0])), int(round(hull_pts[p_i, 1]))],
                [int(round(hull_pts[p_j, 0])), int(round(hull_pts[p_j, 1]))],
            ]

    return best_dist, best_z, best_pts


def _compute_glcm_features(roi_crop: np.ndarray, mask_crop: np.ndarray) -> dict[str, float]:
    """Compute averaged GLCM texture features (32 quantization levels) inside the masked ROI."""
    vals = roi_crop[mask_crop > 0]
    if vals.size < 4:
        return {
            "glcm_contrast": 0.0,
            "glcm_dissimilarity": 0.0,
            "glcm_homogeneity": 1.0,
            "glcm_energy": 1.0,
            "glcm_correlation": 1.0,
            "glcm_asm": 1.0,
        }

    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    if vmax <= vmin + 1e-6:
        return {
            "glcm_contrast": 0.0,
            "glcm_dissimilarity": 0.0,
            "glcm_homogeneity": 1.0,
            "glcm_energy": 1.0,
            "glcm_correlation": 1.0,
            "glcm_asm": 1.0,
        }

    # Choose central axial slice of the ROI with maximum foreground area
    area_per_z = np.sum(mask_crop > 0, axis=(1, 2))
    z_best = int(np.argmax(area_per_z))
    img2d = roi_crop[z_best]
    msk2d = mask_crop[z_best] > 0

    norm = np.clip((img2d - vmin) / (vmax - vmin), 0.0, 1.0)
    # Level 0 reserved for background, foreground quantized into 1..31
    quant = np.zeros_like(norm, dtype=np.uint8)
    quant[msk2d] = np.clip(np.round(norm[msk2d] * 30.0) + 1, 1, 31).astype(np.uint8)

    glcm = graycomatrix(
        quant,
        distances=[1, 2],
        angles=[0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0],
        levels=32,
        symmetric=True,
        normed=False,
    )
    # Exclude background bin (index 0) before normalizing
    fg_glcm = glcm[1:, 1:, :, :].astype(np.float64)
    totals = np.sum(fg_glcm, axis=(0, 1), keepdims=True)
    if np.sum(totals) <= 0:
        return {
            "glcm_contrast": 0.0,
            "glcm_dissimilarity": 0.0,
            "glcm_homogeneity": 1.0,
            "glcm_energy": 1.0,
            "glcm_correlation": 1.0,
            "glcm_asm": 1.0,
        }
    fg_glcm = np.divide(fg_glcm, np.maximum(totals, 1e-12))

    return {
        "glcm_contrast": round(float(np.mean(graycoprops(fg_glcm, "contrast"))), 4),
        "glcm_dissimilarity": round(float(np.mean(graycoprops(fg_glcm, "dissimilarity"))), 4),
        "glcm_homogeneity": round(float(np.mean(graycoprops(fg_glcm, "homogeneity"))), 4),
        "glcm_energy": round(float(np.mean(graycoprops(fg_glcm, "energy"))), 4),
        "glcm_correlation": round(float(np.mean(graycoprops(fg_glcm, "correlation"))), 4),
        "glcm_asm": round(float(np.mean(graycoprops(fg_glcm, "ASM"))), 4),
    }


def extract_radiomics(
    volume: np.ndarray,
    mask: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> dict[str, Any]:
    """
    Compute comprehensive 3D/2D physical-unit radiomics metrics.

    Args:
        volume: ndarray of shape (Z, Y, X) or (Y, X)
        mask: binary ndarray matching volume shape
        spacing: (sz, sy, sx) in mm
    """
    vol = np.asarray(volume, dtype=np.float32)
    msk = np.asarray(mask) > 0
    if vol.ndim == 2:
        vol = vol[np.newaxis, ...]
    if msk.ndim == 2:
        msk = msk[np.newaxis, ...]

    if vol.shape != msk.shape:
        raise ValueError(f"Volume shape {vol.shape} does not match mask shape {msk.shape}")

    sz, sy, sx = float(spacing[0]), float(spacing[1]), float(spacing[2])
    voxel_vol_mm3 = sz * sy * sx
    voxel_count = int(np.sum(msk))

    if voxel_count == 0:
        return {
            "empty": True,
            "voxel_count": 0,
            "volume_cm3": 0.0,
            "volume_mm3": 0.0,
            "recist_max_diameter_mm": 0.0,
            "recist_slice_z": 0,
            "recist_endpoints_yx": [],
            "surface_area_cm2": 0.0,
            "sphericity": 0.0,
            "centroid_zyx": [0.0, 0.0, 0.0],
            "bbox_zyx": [0, 0, 0, 0, 0, 0],
            "intensity": {
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "p10": 0.0,
                "p50": 0.0,
                "p90": 0.0,
                "iqr": 0.0,
                "skewness": 0.0,
                "kurtosis": 0.0,
                "entropy": 0.0,
            },
            "texture": _compute_glcm_features(vol, msk),
        }

    volume_mm3 = float(voxel_count * voxel_vol_mm3)
    volume_cm3 = volume_mm3 / 1000.0

    recist_mm, recist_z, recist_pts = _axial_recist_diameter_mm(msk, sy=sy, sx=sx)

    # Surface area & sphericity
    surface_mm2 = 0.0
    sphericity = 0.0
    zs, ys, xs = np.where(msk)
    z0, z1 = max(0, int(zs.min()) - 1), min(msk.shape[0], int(zs.max()) + 2)
    y0, y1 = max(0, int(ys.min()) - 1), min(msk.shape[1], int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 1), min(msk.shape[2], int(xs.max()) + 2)
    roi_msk = msk[z0:z1, y0:y1, x0:x1]
    roi_vol = vol[z0:z1, y0:y1, x0:x1]

    if msk.shape[0] > 1 and roi_msk.shape[0] >= 2 and roi_msk.shape[1] >= 2 and roi_msk.shape[2] >= 2:
        try:
            padded = np.pad(roi_msk.astype(np.float32), pad_width=1, mode="constant", constant_values=0.0)
            verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=(sz, sy, sx))
            surface_mm2 = float(mesh_surface_area(verts, faces))
            if surface_mm2 > 1e-6:
                sphericity = float((math.pi ** (1.0 / 3.0)) * ((6.0 * volume_mm3) ** (2.0 / 3.0)) / surface_mm2)
                sphericity = min(max(sphericity, 0.0), 1.0)
        except Exception:
            surface_mm2 = 0.0
            sphericity = 0.0
    else:
        # 2D fallback: area & perimeter circularity
        props = regionprops(label(roi_msk[0].astype(np.uint8)))
        if props:
            p_max = max(props, key=lambda p: p.area)
            perim_mm = float(p_max.perimeter) * 0.5 * (sy + sx)
            area_mm2 = float(voxel_count * sy * sx)
            surface_mm2 = perim_mm
            if perim_mm > 1e-6:
                sphericity = min(1.0, float(4.0 * math.pi * area_mm2 / (perim_mm**2)))

    # Intensity statistics
    fg_vals = vol[msk].astype(np.float64)
    p10, p50, p90 = np.percentile(fg_vals, [10.0, 50.0, 90.0])
    p25, p75 = np.percentile(fg_vals, [25.0, 75.0])
    hist, _ = np.histogram(fg_vals, bins=32)
    probs = hist[hist > 0] / float(fg_vals.size)
    shannon_entropy = float(-np.sum(probs * np.log2(probs))) if probs.size > 0 else 0.0
    sk_val = float(skew(fg_vals)) if fg_vals.size > 3 and np.std(fg_vals) > 1e-6 else 0.0
    ku_val = float(kurtosis(fg_vals)) if fg_vals.size > 3 and np.std(fg_vals) > 1e-6 else 0.0

    texture = _compute_glcm_features(roi_vol, roi_msk)

    return {
        "empty": False,
        "voxel_count": voxel_count,
        "volume_cm3": round(volume_cm3, 3),
        "volume_mm3": round(volume_mm3, 2),
        "recist_max_diameter_mm": round(recist_mm, 2),
        "recist_slice_z": recist_z,
        "recist_endpoints_yx": recist_pts,
        "surface_area_cm2": round(surface_mm2 / 100.0, 3),
        "sphericity": round(sphericity, 4),
        "centroid_zyx": [round(float(np.mean(zs)), 2), round(float(np.mean(ys)), 2), round(float(np.mean(xs)), 2)],
        "bbox_zyx": [int(zs.min()), int(ys.min()), int(xs.min()), int(zs.max()), int(ys.max()), int(xs.max())],
        "intensity": {
            "mean": round(float(np.mean(fg_vals)), 3),
            "std": round(float(np.std(fg_vals)), 3),
            "min": round(float(np.min(fg_vals)), 3),
            "max": round(float(np.max(fg_vals)), 3),
            "p10": round(float(p10), 3),
            "p50": round(float(p50), 3),
            "p90": round(float(p90), 3),
            "iqr": round(float(p75 - p25), 3),
            "skewness": round(sk_val, 4),
            "kurtosis": round(ku_val, 4),
            "entropy": round(shannon_entropy, 4),
        },
        "texture": texture,
    }
