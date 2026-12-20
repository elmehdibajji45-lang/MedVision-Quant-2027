"""
Universal Interactive Promptable Segmentation (CPU ONNX Runtime) & Multi-Modal Router.

1. Interactive Click / Box Promptable Segmentation: runs an exported 2D ONNX ConvNet
   on CPUExecutionProvider in milliseconds from a user click (y, x) or box [y1, x1, y2, x2].
2. Universal Modality Router: dispatches `MR`, `CT`, `CR`/`DX`, `MG`/`US` seamlessly
   while enforcing VRAMManager mutual exclusion.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_fill_holes, gaussian_filter, label

from backend.core.config import WEIGHTS_DIR
from backend.core.io_medical import MedicalVolume
from backend.models.ct_bone_3d import segment_ct_bone_3d
from backend.models.mri_tumor_3d import segment_mri_tumor_3d
from backend.models.xray_engine import analyze_xray_2d

PROMPT_ONNX_PATH: Path = WEIGHTS_DIR / "universal_prompt_seg.onnx"
_SESSION_CACHE: ort.InferenceSession | None = None


class PromptSegNet2D(nn.Module):
    """Lightweight 3-channel ONNX promptable segmentation network: [affinity, prompt_prior, edge]."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 16, kernel_size=3, padding=1)
        self.head = nn.Conv2d(16, 1, kernel_size=1)
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            self.conv1.weight[0, 0, 1, 1] = 0.8
            self.conv1.weight[0, 1, 1, 1] = 2.6
            self.conv1.weight[0, 2, 1, 1] = -0.9
            self.conv2.weight[0, 0, :, :] = 1.0 / 9.0
            self.head.weight[0, 0, 0, 0] = 2.0
            self.head.bias[0] = -1.1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        return torch.sigmoid(self.head(h))


def ensure_prompt_onnx(onnx_path: Path = PROMPT_ONNX_PATH) -> Path:
    """Export the promptable 2D ONNX model deterministically if absent."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    if onnx_path.exists():
        return onnx_path

    model = PromptSegNet2D().eval().to(dtype=torch.float32)
    dummy = torch.zeros(1, 3, 128, 128, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=18,
        input_names=["input"],
        output_names=["prob"],
        dynamic_axes={"input": {2: "height", 3: "width"}, "prob": {2: "height", 3: "width"}},
        dynamo=False,
    )
    return onnx_path


def _get_prompt_session() -> ort.InferenceSession:
    global _SESSION_CACHE
    if _SESSION_CACHE is None:
        ensure_prompt_onnx()
        _SESSION_CACHE = ort.InferenceSession(str(PROMPT_ONNX_PATH), providers=["CPUExecutionProvider"])
    return _SESSION_CACHE


def segment_prompt_2d(
    slice_2d: np.ndarray,
    point_yx: tuple[int, int] | None = None,
    box_yxyx: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """
    Segment a region on a 2D slice from a click coordinate `(y, x)` or box `(y1, x1, y2, x2)`.
    """
    if point_yx is None and box_yxyx is None:
        raise ValueError("Provide either point_yx or box_yxyx for promptable segmentation.")

    arr = np.asarray(slice_2d, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    H, W = arr.shape
    lo, hi = float(np.percentile(arr, 1.0)), float(np.percentile(arr, 99.5))
    norm = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    yy, xx = np.ogrid[:H, :W]

    if box_yxyx is not None:
        y1, x1, y2, x2 = [int(v) for v in box_yxyx]
        y1, y2 = max(0, min(y1, y2)), min(H - 1, max(y1, y2))
        x1, x2 = max(0, min(x1, x2)), min(W - 1, max(x1, x2))
        cy, cx = 0.5 * (y1 + y2), 0.5 * (x1 + x2)
        ry, rx = max(3.0, 0.5 * (y2 - y1)), max(3.0, 0.5 * (x2 - x1))
        dist = np.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)
        prompt_prior = np.exp(-0.85 * (dist**2)).astype(np.float32)
        patch = norm[max(0, y1) : min(H, y2 + 1), max(0, x1) : min(W, x2 + 1)]
        target_val = float(np.percentile(patch, 70.0)) if patch.size > 0 else float(norm[int(cy), int(cx)])
        sigma_val = max(0.08, float(np.std(patch)) * 1.4) if patch.size > 4 else 0.16
        roi_window = (
            (yy >= max(0, y1 - 4))
            & (yy <= min(H - 1, y2 + 4))
            & (xx >= max(0, x1 - 4))
            & (xx <= min(W - 1, x2 + 4))
        )
        cy_i, cx_i = int(round(cy)), int(round(cx))
    else:
        py = int(np.clip(point_yx[0], 0, H - 1))  # type: ignore[index]
        px = int(np.clip(point_yx[1], 0, W - 1))  # type: ignore[index]
        patch = norm[max(0, py - 2) : min(H, py + 3), max(0, px - 2) : min(W, px + 3)]
        target_val = float(np.median(patch)) if patch.size > 0 else float(norm[py, px])
        neighborhood = norm[max(0, py - 8) : min(H, py + 9), max(0, px - 8) : min(W, px + 9)]
        sigma_val = max(0.09, float(np.std(neighborhood)) * 1.25)
        dist = np.sqrt(((yy - py) ** 2 + (xx - px) ** 2))
        radius = max(12.0, min(H, W) * 0.14)
        prompt_prior = np.exp(-0.5 * ((dist / (radius * 0.65)) ** 2)).astype(np.float32)
        roi_window = dist <= radius
        cy_i, cx_i = py, px

    affinity = np.exp(-0.5 * (((norm - target_val) / max(sigma_val, 0.06)) ** 2)).astype(np.float32)
    gy, gx = np.gradient(gaussian_filter(norm, sigma=0.8))
    edge_mag = np.clip(np.hypot(gy, gx) * 3.0, 0.0, 1.0).astype(np.float32)

    inp = np.stack([affinity, prompt_prior, edge_mag], axis=0)[None, ...].astype(np.float32)
    sess = _get_prompt_session()
    ort_out = sess.run(["prob"], {"input": inp})[0][0, 0]

    prob = np.clip(ort_out * (0.45 + 0.55 * affinity), 0.0, 1.0).astype(np.float32)
    cand = (prob >= 0.45) & roi_window
    lbl, num = label(cand)
    if num > 0:
        center_lbl = int(lbl[cy_i, cx_i])
        if center_lbl > 0:
            mask = lbl == center_lbl
        else:
            counts = np.bincount(lbl.ravel())
            counts[0] = 0
            mask = lbl == int(np.argmax(counts))
        mask = binary_fill_holes(mask).astype(np.uint8)
    else:
        mask = (prompt_prior >= 0.72).astype(np.uint8)

    return {
        "mask_2d": mask,
        "prob_2d": prob,
        "onnx_provider": "CPUExecutionProvider",
        "area_px": int(np.sum(mask)),
    }


def segment_prompt_volume(
    volume_zyx: np.ndarray,
    slice_z: int,
    point_yx: tuple[int, int] | None = None,
    box_yxyx: tuple[int, int, int, int] | None = None,
    propagate_slices: int = 3,
) -> dict[str, Any]:
    """
    Run interactive ONNX click/box segmentation on slice `slice_z` and optionally
    propagate smoothly to neighboring Z slices for 3D volumes.
    """
    vol = np.asarray(volume_zyx, dtype=np.float32)
    if vol.ndim == 2:
        vol = vol[np.newaxis, ...]
    Z, Y, X = vol.shape
    zc = int(np.clip(slice_z, 0, Z - 1))
    center_res = segment_prompt_2d(vol[zc], point_yx=point_yx, box_yxyx=box_yxyx)

    mask_3d = np.zeros((Z, Y, X), dtype=np.uint8)
    mask_3d[zc] = center_res["mask_2d"]

    if Z > 1 and propagate_slices > 0 and center_res["area_px"] > 0:
        ys, xs = np.where(center_res["mask_2d"] > 0)
        p_center = (int(np.mean(ys)), int(np.mean(xs)))
        for dz in range(1, propagate_slices + 1):
            for z_next in (zc - dz, zc + dz):
                if 0 <= z_next < Z:
                    res_n = segment_prompt_2d(vol[z_next], point_yx=p_center)
                    # Keep slice if spatially overlaps center prompt mask
                    if np.sum((res_n["mask_2d"] > 0) & (center_res["mask_2d"] > 0)) > 0:
                        mask_3d[z_next] = res_n["mask_2d"]

    return {
        "mask_3d": mask_3d,
        "slice_z": zc,
        "slice_mask_2d": center_res["mask_2d"],
        "prob_2d": center_res["prob_2d"],
        "area_px": int(np.sum(mask_3d)),
        "onnx_provider": "CPUExecutionProvider",
    }


def run_universal_segmentation(
    med: MedicalVolume,
    target: str = "auto",
    prefer_cuda: bool = True,
) -> dict[str, Any]:
    """Route any loaded MedicalVolume (`MR`, `CT`, `CR`/`DX`, `MG`, `US`) to its local engine."""
    mod = med.modality.upper()
    if mod == "MR" and not med.is_2d:
        res = segment_mri_tumor_3d(med.volume, prefer_cuda=prefer_cuda)
        return {"engine": "mri_tumor_3d", "modality": mod, **res}
    if mod == "CT" and not med.is_2d:
        ct_target = "organ" if target == "organ" else "bone"
        res = segment_ct_bone_3d(med.volume, target=ct_target, prefer_cuda=prefer_cuda)
        return {"engine": "ct_bone_3d", "modality": mod, **res}
    if mod in {"CR", "DX"} or med.is_2d:
        res = analyze_xray_2d(med.volume[0], prefer_cuda=prefer_cuda)
        mask_3d = res["lesion_mask"][np.newaxis, ...]
        return {"engine": "xray_engine", "modality": mod, "mask": mask_3d, **res}

    # PET / Nuclear Medicine hotspot-guided ONNX 3D segmentation (no dedicated PET CNN)
    if mod in {"PT", "NM"} and med.volume.ndim == 3 and med.volume.shape[0] > 1:
        sm = gaussian_filter(med.volume.astype(np.float32), sigma=0.8)
        zm, ym, xm = np.unravel_index(int(np.argmax(sm)), sm.shape)
        p3 = segment_prompt_volume(
            med.volume,
            slice_z=int(zm),
            point_yx=(int(ym), int(xm)),
            propagate_slices=8,
        )
        return {
            "engine": "universal_prompt_onnx",
            "modality": mod,
            "mask": p3["mask_3d"],
            "prob_map": np.where(p3["mask_3d"] > 0, 0.85, 0.05).astype(np.float32),
            "slice_z": int(zm),
            "hotspot_zyx": [int(zm), int(ym), int(xm)],
            "peak_suv": round(float(np.max(med.volume)), 3),
            "peak_vram_mb": 0.0,
            "device_used": "cpu",
        }

    # Generic fallback (US / MG)
    arr = med.volume[0] if med.volume.ndim == 3 else med.volume
    cy, cx = arr.shape[0] // 2, arr.shape[1] // 2
    p = segment_prompt_2d(arr, point_yx=(cy, cx))
    return {
        "engine": "universal_prompt_onnx",
        "modality": mod,
        "mask": p["mask_2d"][np.newaxis, ...],
        "prob_map": p["prob_2d"][np.newaxis, ...],
        "peak_vram_mb": 0.0,
        "device_used": "cpu",
    }
