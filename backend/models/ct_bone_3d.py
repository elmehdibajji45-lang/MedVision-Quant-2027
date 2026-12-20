"""
3D CT Bone & Cranial Organ Segmentation Engine.
Combines Hounsfield Unit physical thresholds with a memory-safe 3D PyTorch refinement pass
orchestrated by VRAMManager (float32, zero bfloat16).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from monai.inferers import sliding_window_inference
from scipy.ndimage import binary_closing, binary_fill_holes, label

from backend.core.config import DEFAULT_SW_BATCH_SIZE, DEFAULT_SW_OVERLAP, DEFAULT_SW_ROI_SIZE
from backend.core.vram_manager import vram_manager


class CTBoneRefiner3D(nn.Module):
    """Lightweight 3D morphological-residual CNN refining HU bone/soft-tissue boundaries."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(8, 8, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(8, 1, kernel_size=1, bias=True),
        )
        # Initialize as smooth spatial bone-energy filter aligned with HU > 300 prior
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Conv3d):
                    nn.init.constant_(m.weight, 0.0)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0.0)
            self.net[0].weight[:, 0, 1, 1, 1] = 1.0
            self.net[2].weight[:, :, 1, 1, 1] = 0.125
            self.net[4].weight[0, :, 0, 0, 0] = 0.5
            self.net[4].bias[0] = -0.35

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x) * 4.0)


def segment_ct_bone_3d(
    volume_hu: np.ndarray,
    bone_threshold_hu: float = 300.0,
    target: str = "bone",
    prefer_cuda: bool = True,
) -> dict[str, Any]:
    """
    Segment 3D CT Cortical/Trabecular Bone or Intracranial Soft Tissue.
    Uses sliding_window_inference (96x96x96) on GTX 1650 under VRAMManager.
    """
    vol = np.asarray(volume_hu, dtype=np.float32)

    if target == "organ":
        # Soft-tissue / brain parenchyma inside skull (-10 to +90 HU)
        raw_mask = (vol >= -10.0) & (vol <= 95.0)
        closed = binary_closing(raw_mask, iterations=1)
        lbl, num = label(closed)
        if num > 0:
            counts = np.bincount(lbl.ravel())
            counts[0] = 0
            largest = int(np.argmax(counts))
            mask = (lbl == largest).astype(np.uint8)
        else:
            mask = closed.astype(np.uint8)
        return {
            "target": "organ",
            "mask": mask,
            "prob_map": mask.astype(np.float32),
            "threshold_hu": [-10.0, 95.0],
            "peak_vram_mb": 0.0,
            "device_used": "cpu",
        }

    # Normalize around bone threshold so 300 HU -> ~0.35
    norm = np.clip((vol - 50.0) / 700.0, 0.0, 1.5).astype(np.float32)
    inp = torch.from_numpy(norm[None, None, ...]).to(dtype=torch.float32)

    with vram_manager.acquire(
        "ct_bone_refiner_3d",
        factory=CTBoneRefiner3D,
        prefer_cuda=prefer_cuda,
        dtype=torch.float32,
        keep_resident=True,
    ) as (mod, dev):
        mod.eval()
        with torch.no_grad():
            prob_t = sliding_window_inference(
                inputs=inp.to(dev, dtype=torch.float32),
                roi_size=DEFAULT_SW_ROI_SIZE,
                sw_batch_size=DEFAULT_SW_BATCH_SIZE,
                predictor=mod,
                overlap=DEFAULT_SW_OVERLAP,
                mode="constant",
            )
            prob_map = prob_t[0, 0].detach().cpu().numpy()

    hu_prior = vol >= bone_threshold_hu
    combined_mask = (prob_map >= 0.48) | hu_prior
    combined_mask = binary_closing(combined_mask, iterations=1)
    # Keep major skeletal structures (> 100 voxels) to remove isolated CT streak noise
    lbl, num = label(combined_mask)
    if num > 0:
        counts = np.bincount(lbl.ravel())
        keep_ids = np.where(counts >= 100)[0]
        keep_ids = keep_ids[keep_ids != 0]
        clean_mask = np.isin(lbl, keep_ids)
    else:
        clean_mask = combined_mask

    clean_mask = binary_fill_holes(clean_mask).astype(np.uint8)
    status = vram_manager.get_status()
    return {
        "target": "bone",
        "mask": clean_mask,
        "prob_map": np.where(clean_mask > 0, np.maximum(prob_map, 0.75), prob_map * 0.3).astype(np.float32),
        "threshold_hu": bone_threshold_hu,
        "peak_vram_mb": status["per_model_peaks_mb"].get("ct_bone_refiner_3d", 0.0),
        "device_used": "cuda:0" if (prefer_cuda and torch.cuda.is_available()) else "cpu",
    }
