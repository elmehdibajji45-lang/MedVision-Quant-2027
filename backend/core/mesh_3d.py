"""
3D Surface Mesh Extraction (Marching Cubes + Laplacian/Taubin Smoothing)
and .STL / .OBJ Export for CT Bone, MRI Tumor, and Digital Twin Infiltration Shells.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from skimage.measure import marching_cubes

from backend.core.config import EXPORTS_DIR


def build_smoothed_mesh(
    mask_3d: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    level: float = 0.5,
    smooth_iterations: int = 8,
    step_size: int = 1,
) -> trimesh.Trimesh:
    """
    Run Marching Cubes on a 3D binary/probability volume and apply Laplacian/Taubin smoothing.
    Returns a centered, watertight-friendly trimesh.Trimesh in physical mm coordinates.
    """
    arr = np.asarray(mask_3d, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] < 2:
        raise ValueError("3D mask with Z >= 2 is required for Marching Cubes mesh extraction.")
    if np.max(arr) <= level:
        raise ValueError("Mask contains no surface above iso-level.")

    fg_voxels = int(np.sum(arr > level))
    eff_step = max(1, int(step_size))
    if step_size == 1 and fg_voxels > 60000:
        eff_step = 3

    padded = np.pad(arr, pad_width=1, mode="constant", constant_values=0.0)
    verts, faces, _, _ = marching_cubes(padded, level=level, spacing=spacing, step_size=eff_step)

    # Shift vertices back by 1 voxel padding and center around volume centroid for 3D viewport
    verts = verts - np.array([spacing[0], spacing[1], spacing[2]], dtype=np.float64)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)

    eff_smooth = smooth_iterations if len(mesh.faces) <= 25000 else min(3, smooth_iterations)
    if eff_smooth > 0 and len(mesh.faces) > 12:
        try:
            trimesh.smoothing.filter_taubin(mesh, lamb=0.45, nu=-0.47, iterations=eff_smooth)
        except Exception:
            try:
                trimesh.smoothing.filter_laplacian(mesh, iterations=max(2, eff_smooth // 2))
            except Exception:
                pass

    mesh.fix_normals()
    return mesh


def export_mesh_files(
    mask_3d: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    stem: str = "medvision_mesh",
    out_dir: Path = EXPORTS_DIR,
    smooth_iterations: int = 8,
    step_size: int = 1,
) -> dict[str, Any]:
    """
    Extract smoothed 3D mesh and export downloadable .STL and .OBJ files.
    Also returns a compact decimated vertex/face JSON payload for WebGL rendering.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh = build_smoothed_mesh(
        mask_3d=mask_3d,
        spacing=spacing,
        smooth_iterations=smooth_iterations,
        step_size=step_size,
    )

    stl_path = out_dir / f"{stem}.stl"
    obj_path = out_dir / f"{stem}.obj"
    mesh.export(str(stl_path), file_type="stl")
    mesh.export(str(obj_path), file_type="obj")

    # Prepare lightweight WebGL geometry (cap at ~18k faces via step_size=2 if huge)
    preview_mesh = mesh
    if len(mesh.faces) > 18000 and step_size == 1:
        try:
            preview_mesh = build_smoothed_mesh(
                mask_3d=mask_3d,
                spacing=spacing,
                smooth_iterations=max(4, smooth_iterations // 2),
                step_size=2,
            )
        except Exception:
            preview_mesh = mesh

    centered_verts = preview_mesh.vertices - np.mean(preview_mesh.vertices, axis=0, keepdims=True)
    return {
        "stl_path": str(stl_path),
        "obj_path": str(obj_path),
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
        "surface_area_cm2": round(float(mesh.area) / 100.0, 3),
        "volume_cm3": round(abs(float(mesh.volume)) / 1000.0, 3),
        "bounds_mm": mesh.bounds.round(2).tolist(),
        "preview": {
            "vertices": np.round(centered_verts, 2).flatten().tolist(),
            "faces": preview_mesh.faces.astype(np.int32).flatten().tolist(),
            "normals": np.round(preview_mesh.vertex_normals, 3).flatten().tolist(),
        },
    }
