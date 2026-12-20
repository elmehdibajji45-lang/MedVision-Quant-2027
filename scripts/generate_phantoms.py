"""
Synthetic Multi-Modal Medical Phantom Generator for MedVision-Quant 2027.

Generates realistic, anatomically faithful test studies in `data/samples/` so every
workstation workspace runs end-to-end immediately with zero manual downloads:
1. 3D Brain MRI Glioma Longitudinal Pair (T0 Baseline & T1 Follow-up + Tissue Atlas + GT Masks)
2. 3D Cranial/Bone CT Volume with authentic Hounsfield Units (-1000 to +1650 HU)
3. 2D Chest X-Ray (PNG + DICOM with synthetic PHI tags to demonstrate HIPAA anonymization)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import SimpleITK as sitk
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid
from scipy.ndimage import gaussian_filter

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.core.config import SAMPLES_DIR, ensure_directories  # noqa: E402


def _save_nifti(arr_zyx: np.ndarray, out_path: Path, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> None:
    """Save (Z, Y, X) array to canonical (X, Y, Z) NIfTI with physical affine."""
    data_xyz = np.transpose(arr_zyx, (2, 1, 0))
    affine = np.diag([spacing[2], spacing[1], spacing[0], 1.0])
    img = nib.Nifti1Image(data_xyz, affine)
    nib.save(img, str(out_path))


def _save_dicom_2d(
    arr_yx: np.ndarray,
    out_path: Path,
    modality: str = "CR",
    patient_name: str = "DOE^JOHN",
    patient_id: str = "HOSP-2027-4491",
    study_desc: str = "Chest PA Radiograph — Synthetic Nodule",
    rescale_intercept: float = 0.0,
) -> None:
    """Write a valid uncompressed 16-bit DICOM file with synthetic PHI to test HIPAA scrubbing."""
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(out_path), {}, file_meta=meta, preamble=b"\x00" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False

    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.SpecificCharacterSet = "ISO_IR 192"
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.Modality = modality
    ds.StudyDescription = study_desc
    ds.SeriesDescription = study_desc
    ds.PatientName = patient_name
    ds.PatientID = patient_id
    ds.PatientBirthDate = "19740512"
    ds.PatientSex = "M"
    ds.InstitutionName = "Hôpital Universitaire Demo"
    ds.ReferringPhysicianName = "DR^MARTIN"
    ds.AccessionNumber = "ACC-2027-001"
    ds.StudyDate = "20261201"
    ds.Rows, ds.Columns = arr_yx.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelRepresentation = 0
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelSpacing = [0.7, 0.7] if modality in {"CR", "DX"} else [1.0, 1.0]
    ds.SliceThickness = 1.0
    ds.RescaleSlope = 1.0
    ds.RescaleIntercept = float(rescale_intercept)

    shifted = np.clip(arr_yx.astype(np.float32) - rescale_intercept, 0, 65535).astype(np.uint16)
    ds.PixelData = shifted.tobytes()
    ds.save_as(str(out_path), enforce_file_format=True)


def generate_brain_mri_longitudinal(out_dir: Path, rng: np.random.Generator) -> dict:
    """
    Generate realistic 3D Brain MRI (T1-CE/FLAIR hybrid contrast) at T0 and T1.
    Shape: (128, 160, 160), Spacing: (1.0, 1.0, 1.0) mm.
    Tissue labels: 0=Air, 1=Skull/Scalp, 2=CSF/Ventricles, 3=Gray Matter, 4=White Matter.
    """
    Z, Y, X = 128, 160, 160
    zz, yy, xx = np.ogrid[:Z, :Y, :X]
    cz, cy, cx = 64.0, 80.0, 80.0

    # Normalized cranial ellipsoid coordinates
    rz = (zz - cz) / 50.0
    ry = (yy - cy) / 62.0
    rx = (xx - cx) / 52.0
    r_head = np.sqrt(rz**2 + ry**2 + rx**2)

    # Subtle cortical gyral surface folding
    gyri = 0.035 * np.sin(0.24 * xx) * np.cos(0.22 * yy) + 0.025 * np.sin(0.21 * zz + 0.17 * yy)
    r_brain = r_head + gyri

    tissues = np.zeros((Z, Y, X), dtype=np.uint8)
    scalp_outer = r_head <= 1.02
    skull_shell = (r_head <= 0.98) & (r_head > 0.90)
    parenchyma = r_brain <= 0.88

    # Lateral ventricles (butterfly CSF inside brain)
    vent_l = (((zz - 64.0) / 11.0) ** 2 + ((yy - 77.0) / 22.0) ** 2 + ((xx - 72.0) / 7.5) ** 2) <= 1.0
    vent_r = (((zz - 64.0) / 11.0) ** 2 + ((yy - 77.0) / 22.0) ** 2 + ((xx - 88.0) / 7.5) ** 2) <= 1.0
    vent_c = (((zz - 62.0) / 8.0) ** 2 + ((yy - 78.0) / 10.0) ** 2 + ((xx - 80.0) / 4.0) ** 2) <= 1.0
    csf_mask = (vent_l | vent_r | vent_c) | ((r_head <= 0.90) & (r_brain > 0.86))

    # Cortical Gray Matter ribbon vs deep White Matter + Corpus Callosum
    gray_matter = parenchyma & (~csf_mask) & (r_brain > 0.68)
    white_matter = parenchyma & (~csf_mask) & (r_brain <= 0.68)

    tissues[scalp_outer] = 1
    tissues[skull_shell] = 1
    tissues[gray_matter] = 3
    tissues[white_matter] = 4
    tissues[csf_mask] = 2

    # Base MRI signal intensities (T1-post / FLAIR hybrid so WM/GM/CSF/Lesion are crystal clear)
    base_mri = np.zeros((Z, Y, X), dtype=np.float32)
    base_mri[scalp_outer] = 160.0
    base_mri[skull_shell] = 75.0
    base_mri[csf_mask] = 95.0
    base_mri[gray_matter] = 340.0
    base_mri[white_matter] = 470.0
    # Interhemispheric falx subtle dark line
    falx = parenchyma & (np.abs(xx - cx) < 1.2) & (yy < 65) | (parenchyma & (np.abs(xx - cx) < 1.0) & (yy > 95))
    base_mri[falx] = 140.0

    # Smooth anatomical boundaries + realistic Rician noise
    base_mri = gaussian_filter(base_mri, sigma=0.85)
    noise = rng.normal(0.0, 9.0, size=(Z, Y, X)).astype(np.float32)
    base_mri = np.clip(base_mri + noise, 0.0, None)

    def _add_glioma(mri: np.ndarray, center: tuple[float, float, float], radii: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
        tz, ty, tx = center
        az, ay, ax = radii
        dist_n = np.sqrt(
            ((zz - tz) / az) ** 2 + ((yy - ty) / ay) ** 2 + ((xx - tx) / ax) ** 2
        )
        # Lobulated irregular margin
        wobble = (
            0.14 * np.sin(0.32 * (xx - tx) + 0.25 * (yy - ty))
            + 0.10 * np.cos(0.28 * (zz - tz) - 0.21 * (xx - tx))
        )
        eff = dist_n + wobble
        brain_interior = (tissues == 3) | (tissues == 4)

        tumor_core = (eff <= 1.0) & brain_interior
        necrosis = (eff <= 0.45) & brain_interior
        enhancing_rim = (eff > 0.45) & (eff <= 1.0) & brain_interior
        edema = (eff > 1.0) & (eff <= 1.48) & brain_interior

        out = mri.copy()
        out[edema] = out[edema] * 1.18 + 90.0
        out[enhancing_rim] = 890.0 + rng.normal(0.0, 28.0, size=int(np.sum(enhancing_rim))).astype(np.float32)
        out[necrosis] = 260.0 + rng.normal(0.0, 18.0, size=int(np.sum(necrosis))).astype(np.float32)
        out = gaussian_filter(out, sigma=0.55)
        out[out < 10.0] = np.clip(rng.normal(6.0, 2.5, size=int(np.sum(out < 10.0))), 0.0, 20.0)
        return out.astype(np.float32), tumor_core.astype(np.uint8)

    # T0 Glioma (~10.5 cm3, max axial diameter ~31 mm)
    mri_t0, mask_t0 = _add_glioma(base_mri, center=(65.0, 69.0, 97.0), radii=(12.0, 14.5, 13.0))

    # T1 Progressed Glioma (+90 days, grown asymmetrically ~16.5 cm3, ~38 mm)
    mri_t1_raw, mask_t1_raw = _add_glioma(base_mri, center=(66.0, 67.5, 95.5), radii=(14.5, 17.5, 15.8))

    # Apply realistic patient head motion (3.8 deg Z-rotation + 2.2 deg Y-rotation + shift) to T1
    # so SimpleITK 4D registration must genuinely align T1 -> T0
    sitk_t1 = sitk.GetImageFromArray(mri_t1_raw)
    sitk_m1 = sitk.GetImageFromArray(mask_t1_raw)
    tx = sitk.Euler3DTransform()
    tx.SetCenter((80.0, 80.0, 64.0))
    tx.SetRotation(np.deg2rad(1.8), np.deg2rad(-2.4), np.deg2rad(3.8))
    tx.SetTranslation((2.4, -2.0, 1.5))

    mri_t1 = sitk.GetArrayFromImage(
        sitk.Resample(sitk_t1, sitk_t1, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    ).astype(np.float32)
    mask_t1 = (
        sitk.GetArrayFromImage(
            sitk.Resample(sitk_m1, sitk_m1, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        )
        > 0
    ).astype(np.uint8)

    _save_nifti(mri_t0, out_dir / "brain_mri_t0.nii.gz")
    _save_nifti(mask_t0, out_dir / "brain_mri_t0_mask.nii.gz")
    _save_nifti(tissues, out_dir / "brain_mri_tissues.nii.gz")
    _save_nifti(mri_t1, out_dir / "brain_mri_t1.nii.gz")
    _save_nifti(mask_t1, out_dir / "brain_mri_t1_mask.nii.gz")

    return {
        "t0_shape": list(mri_t0.shape),
        "t0_tumor_voxels": int(np.sum(mask_t0)),
        "t1_tumor_voxels": int(np.sum(mask_t1)),
    }


def generate_ct_cranial_bone(out_dir: Path, rng: np.random.Generator) -> dict:
    """
    Generate realistic 3D Cranial/Bone CT phantom with authentic Hounsfield Units (HU).
    Air: -1000, Brain: +38, CSF: +6, Cortical Bone: +1150, Trabecular: +420, Sinuses: -920.
    """
    Z, Y, X = 128, 160, 160
    zz, yy, xx = np.ogrid[:Z, :Y, :X]
    cz, cy, cx = 64.0, 80.0, 80.0

    r_skull = np.sqrt(((zz - cz) / 48.0) ** 2 + ((yy - cy) / 58.0) ** 2 + ((xx - cx) / 49.0) ** 2)
    ct = np.full((Z, Y, X), -1000.0, dtype=np.float32)

    soft_scalp = (r_skull <= 1.03) & (r_skull > 0.96)
    cortical_outer = (r_skull <= 0.96) & (r_skull > 0.89)
    trabecular = (r_skull <= 0.93) & (r_skull > 0.91)
    brain_soft = r_skull <= 0.89

    # Ventricles
    vent = (((zz - 64.0) / 10.0) ** 2 + ((yy - 77.0) / 20.0) ** 2 + ((xx - 80.0) / 14.0) ** 2) <= 1.0
    # Frontal & Maxillary air sinuses (anterior lower slices)
    sinus_l = (((zz - 36.0) / 10.0) ** 2 + ((yy - 35.0) / 11.0) ** 2 + ((xx - 67.0) / 9.0) ** 2) <= 1.0
    sinus_r = (((zz - 36.0) / 10.0) ** 2 + ((yy - 35.0) / 11.0) ** 2 + ((xx - 93.0) / 9.0) ** 2) <= 1.0
    # Cervical vertebrae / skull base pillar
    spine = (((zz - 18.0) / 18.0) ** 2 + ((yy - 95.0) / 12.0) ** 2 + ((xx - 80.0) / 13.0) ** 2) <= 1.0
    # High-density hyperostotic lesion / osteoma landmark on right temporal bone
    osteoma = (((zz - 64.0) / 9.0) ** 2 + ((yy - 72.0) / 10.0) ** 2 + ((xx - 125.0) / 7.0) ** 2) <= 1.0

    ct[soft_scalp] = 45.0
    ct[brain_soft] = 38.0
    ct[vent] = 6.0
    ct[cortical_outer] = 1220.0
    ct[trabecular] = 440.0
    ct[spine] = 980.0
    ct[osteoma] = 1520.0
    ct[sinus_l | sinus_r] = -920.0

    ct = gaussian_filter(ct, sigma=0.65)
    ct += rng.normal(0.0, 14.0, size=(Z, Y, X)).astype(np.float32)
    ct = np.clip(ct, -1024.0, 2000.0).astype(np.float32)

    _save_nifti(ct, out_dir / "ct_cranial_bone.nii.gz")

    # Save axial slice 64 as a real DICOM with authentic HU RescaleIntercept=-1024
    _save_dicom_2d(
        ct[64],
        out_dir / "ct_cranial_slice64.dcm",
        modality="CT",
        patient_name="CT^PHANTOM^CRANIAL",
        patient_id="CT-2027-8812",
        study_desc="CT Cranial Bone Window 3D Phantom (Slice 64)",
        rescale_intercept=-1024.0,
    )
    return {"shape": list(ct.shape), "min_hu": float(ct.min()), "max_hu": float(ct.max())}


def generate_chest_xray(out_dir: Path, rng: np.random.Generator) -> dict:
    """
    Generate realistic 512x512 PA Chest X-Ray (PNG + DICOM) with ribs, heart silhouette,
    clavicles, lungs, and a right mid-upper zone pulmonary nodule + consolidation.
    """
    H, W = 512, 512
    yy, xx = np.ogrid[:H, :W]

    # Thorax outer attenuation body oval
    thorax = (((yy - 270.0) / 210.0) ** 2 + ((xx - 256.0) / 195.0) ** 2) <= 1.0
    img = np.full((H, W), 0.10, dtype=np.float32)
    img[thorax] = 0.58

    # Left & Right lung fields (darker = radiolucent)
    lung_r = (((yy - 235.0) / 152.0) ** 2 + ((xx - 175.0) / 68.0) ** 2) <= 1.0
    lung_l = (((yy - 235.0) / 152.0) ** 2 + ((xx - 337.0) / 68.0) ** 2) <= 1.0
    # Taper apex and flatten diaphragm bases
    apex_mask = yy > (85 + 0.0025 * (xx - 256.0) ** 2)
    diaph_r = yy < (385 - 22.0 * np.exp(-((xx - 175.0) / 55.0) ** 2))
    diaph_l = yy < (392 - 22.0 * np.exp(-((xx - 337.0) / 55.0) ** 2))
    lung_r = lung_r & apex_mask & diaph_r
    lung_l = lung_l & apex_mask & diaph_l

    # Heart & Mediastinum silhouette (radiopaque, slightly shifted to anatomical left = image right)
    spine = (np.abs(xx - 256.0) <= 22.0) & (yy >= 75) & (yy <= 430)
    heart = (((yy - 310.0) / 86.0) ** 2 + ((xx - 278.0) / 62.0) ** 2) <= 1.0
    lungs = (lung_r | lung_l) & (~heart) & (~spine)

    img[lungs] = 0.24
    img[heart] = 0.72
    img[spine] = 0.80

    # Rib cage arches across thorax
    for rib_y in range(115, 375, 28):
        arch = np.exp(-(((yy - (rib_y + 0.0018 * (xx - 256.0) ** 2)) / 5.5) ** 2))
        img[thorax] += 0.11 * arch[thorax]

    # Clavicles
    clav_r = np.exp(-(((yy - (108 - 0.14 * (256 - xx))) / 6.0) ** 2)) * ((xx >= 115) & (xx <= 245))
    clav_l = np.exp(-(((yy - (108 - 0.14 * (xx - 256))) / 6.0) ** 2)) * ((xx >= 267) & (xx <= 397))
    img += 0.16 * (clav_r + clav_l)

    # Vascular bronchopulmonary markings
    vascular = 0.04 * np.sin(0.08 * xx + 0.05 * yy) * np.cos(0.07 * yy - 0.04 * xx)
    img[lungs] += vascular[lungs]

    # Right upper-mid zone focal pulmonary nodule + patchy infiltrate (radiological left = x ~ 168)
    nodule = np.exp(-(((yy - 196.0) ** 2 + (xx - 168.0) ** 2) / (2.0 * 14.0**2)))
    patch = 0.20 * np.exp(-(((yy - 210.0) / 28.0) ** 2 + ((xx - 178.0) / 22.0) ** 2))
    img += 0.42 * nodule + patch

    img = gaussian_filter(img, sigma=1.1)
    img += rng.normal(0.0, 0.015, size=(H, W)).astype(np.float32)
    img = np.clip(img, 0.0, 1.0)

    u8 = (img * 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(out_dir / "cxr_thorax_nodule.png")

    u16 = (img * 4095.0).astype(np.float32)
    _save_dicom_2d(
        u16,
        out_dir / "cxr_thorax_nodule.dcm",
        modality="CR",
        patient_name="BENALI^YOUSSEF",
        patient_id="CHU-MAR-2027-0719",
        study_desc="Chest X-Ray PA — Right Pulmonary Nodule",
        rescale_intercept=0.0,
    )
    return {"shape": [1, H, W], "nodule_center_yx": [196, 168]}


def generate_all_phantoms() -> dict:
    """Create all multi-modal phantom studies and write `data/samples/manifest.json`."""
    ensure_directories()
    rng = np.random.default_rng(2027)

    mri_info = generate_brain_mri_longitudinal(SAMPLES_DIR, rng)
    ct_info = generate_ct_cranial_bone(SAMPLES_DIR, rng)
    cxr_info = generate_chest_xray(SAMPLES_DIR, rng)

    manifest = {
        "generated_by": "scripts/generate_phantoms.py",
        "seed": 2027,
        "studies": [
            {
                "study_uid": "1.2.826.0.1.3680043.2027.1001",
                "study_description": "Brain MRI 3D — Glioma T0 (Baseline)",
                "body_part": "BRAIN",
                "modality": "MR",
                "file": "brain_mri_t0.nii.gz",
                "gt_mask_file": "brain_mri_t0_mask.nii.gz",
                "tissues_file": "brain_mri_tissues.nii.gz",
                "paired_t1_file": "brain_mri_t1.nii.gz",
                "paired_t1_mask_file": "brain_mri_t1_mask.nii.gz",
                "clinical_preset": "brain",
                "meta": mri_info,
            },
            {
                "study_uid": "1.2.826.0.1.3680043.2027.1002",
                "study_description": "Brain MRI 3D — Glioma T1 (+90d Follow-Up)",
                "body_part": "BRAIN",
                "modality": "MR",
                "file": "brain_mri_t1.nii.gz",
                "gt_mask_file": "brain_mri_t1_mask.nii.gz",
                "tissues_file": "brain_mri_tissues.nii.gz",
                "paired_t0_study_uid": "1.2.826.0.1.3680043.2027.1001",
                "clinical_preset": "brain",
                "meta": mri_info,
            },
            {
                "study_uid": "1.2.826.0.1.3680043.2027.2001",
                "study_description": "CT Cranial/Bone 3D — Skull & Osteoma Phantom",
                "body_part": "HEAD",
                "modality": "CT",
                "file": "ct_cranial_bone.nii.gz",
                "clinical_preset": "bone",
                "meta": ct_info,
            },
            {
                "study_uid": "1.2.826.0.1.3680043.2027.3001",
                "study_description": "Chest X-Ray 2D — Right Pulmonary Nodule (DICOM)",
                "body_part": "CHEST",
                "modality": "CR",
                "file": "cxr_thorax_nodule.dcm",
                "clinical_preset": "auto",
                "meta": cxr_info,
            },
        ],
    }

    manifest_path = SAMPLES_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[PHANTOMS] Generated multi-modal phantoms in {SAMPLES_DIR}")
    return manifest


if __name__ == "__main__":
    generate_all_phantoms()
