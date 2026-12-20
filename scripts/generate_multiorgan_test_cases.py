"""
Generate unseen multi-organ validation test cases in `data/samples/test_cases/`:
  1. Unseen 3D Brain MRI (left-hemisphere glioma + DICOM series + GT mask)
  2. Unseen 3D Bone CT (femur shaft + cortical lesion, HU)
  3. Unseen 3D Whole-Body 18F-FDG PET Scan (DICOM series + NIfTI, Modality=PT, SUV g/mL)
Note: Real hospital Bone DICOM (RG3_UNCR.dcm) and Lung Chest X-Ray (MCUCXR_0104_1.png)
already exist on disk and are benchmarked directly alongside these unseen volumes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid
from scipy.ndimage import gaussian_filter

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.core.config import SAMPLES_DIR  # noqa: E402

OUT_DIR = SAMPLES_DIR / "test_cases"


def _save_nifti(arr_zyx: np.ndarray, path: Path, spacing: tuple[float, float, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data_xyz = np.transpose(arr_zyx.astype(np.float32), (2, 1, 0))
    affine = np.diag([spacing[2], spacing[1], spacing[0], 1.0])
    nib.save(nib.Nifti1Image(data_xyz, affine), str(path))


def _save_dicom_series(
    arr_zyx: np.ndarray,
    series_dir: Path,
    modality: str,
    spacing: tuple[float, float, float],
    study_desc: str,
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
) -> None:
    series_dir.mkdir(parents=True, exist_ok=True)
    for f in series_dir.glob("*.dcm"):
        f.unlink()
    study_uid = generate_uid()
    series_uid = generate_uid()
    Z, Y, X = arr_zyx.shape
    sz, sy, sx = spacing

    for z in range(Z):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.ImplementationClassUID = generate_uid()

        out_path = series_dir / f"slice_{z:03d}.dcm"
        ds = FileDataset(str(out_path), {}, file_meta=meta, preamble=b"\x00" * 128)
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.SOPClassUID = meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.Modality = modality
        ds.StudyDescription = study_desc
        ds.SeriesDescription = study_desc
        ds.PatientName = "TEST^UNSEEN^CASE"
        ds.PatientID = f"UNSEEN-{modality}-2027"
        ds.InstanceNumber = z + 1
        ds.ImagePositionPatient = [0.0, 0.0, float(z * sz)]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.PixelSpacing = [float(sy), float(sx)]
        ds.SliceThickness = float(sz)
        ds.Rows, ds.Columns = Y, X
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelRepresentation = 0
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.RescaleSlope = float(rescale_slope)
        ds.RescaleIntercept = float(rescale_intercept)
        stored = np.clip((arr_zyx[z] - rescale_intercept) / rescale_slope, 0, 65535).astype(np.uint16)
        ds.PixelData = stored.tobytes()
        ds.save_as(str(out_path), enforce_file_format=True)


def make_unseen_brain(rng: np.random.Generator) -> None:
    Z, Y, X = 128, 160, 160
    zz, yy, xx = np.ogrid[:Z, :Y, :X]
    rz, ry, rx = (zz - 64.0) / 50.0, (yy - 80.0) / 62.0, (xx - 80.0) / 52.0
    r_head = np.sqrt(rz**2 + ry**2 + rx**2)
    gyri = 0.032 * np.sin(0.23 * xx) * np.cos(0.21 * yy) + 0.022 * np.sin(0.20 * zz + 0.16 * yy)
    r_brain = r_head + gyri

    scalp = r_head <= 1.02
    skull = (r_head <= 0.98) & (r_head > 0.90)
    parenchyma = r_brain <= 0.88
    vent_l = (((zz - 64.0) / 11.0) ** 2 + ((yy - 77.0) / 22.0) ** 2 + ((xx - 72.0) / 7.5) ** 2) <= 1.0
    vent_r = (((zz - 64.0) / 11.0) ** 2 + ((yy - 77.0) / 22.0) ** 2 + ((xx - 88.0) / 7.5) ** 2) <= 1.0
    csf = (vent_l | vent_r) | ((r_head <= 0.90) & (r_brain > 0.86))
    gm = parenchyma & (~csf) & (r_brain > 0.68)
    wm = parenchyma & (~csf) & (r_brain <= 0.68)

    mri = np.zeros((Z, Y, X), dtype=np.float32)
    mri[scalp] = 155.0
    mri[skull] = 70.0
    mri[csf] = 90.0
    mri[gm] = 335.0
    mri[wm] = 465.0
    mri = gaussian_filter(mri, sigma=0.85) + rng.normal(0.0, 9.5, size=(Z, Y, X)).astype(np.float32)

    # Unseen LEFT hemisphere frontal-parietal glioma (distinct from T0 at (65, 69, 97))
    tz, ty, tx = 72.0, 58.0, 56.0
    az, ay, ax = 11.0, 13.5, 11.8
    dist = np.sqrt(((zz - tz) / az) ** 2 + ((yy - ty) / ay) ** 2 + ((xx - tx) / ax) ** 2)
    wobble = 0.12 * np.cos(0.30 * (xx - tx)) + 0.09 * np.sin(0.25 * (zz - tz))
    eff = dist + wobble
    interior = gm | wm
    core = (eff <= 1.0) & interior
    necrosis = (eff <= 0.42) & interior
    rim = (eff > 0.42) & (eff <= 1.0) & interior
    edema = (eff > 1.0) & (eff <= 1.45) & interior

    mri[edema] = mri[edema] * 1.16 + 85.0
    mri[rim] = 875.0 + rng.normal(0.0, 25.0, size=int(np.sum(rim))).astype(np.float32)
    mri[necrosis] = 250.0 + rng.normal(0.0, 16.0, size=int(np.sum(necrosis))).astype(np.float32)
    mri = np.clip(gaussian_filter(mri, sigma=0.5), 0.0, None).astype(np.float32)

    _save_nifti(mri, OUT_DIR / "brain_unseen_left_glioma.nii.gz", (1.0, 1.0, 1.0))
    _save_nifti(core.astype(np.uint8), OUT_DIR / "brain_unseen_left_glioma_mask.nii.gz", (1.0, 1.0, 1.0))
    _save_dicom_series(mri, OUT_DIR / "brain_unseen_dicom", "MR", (1.0, 1.0, 1.0), "Unseen Left Glioma 3D MRI")


def make_unseen_bone_ct(rng: np.random.Generator) -> None:
    Z, Y, X = 128, 128, 128
    zz, yy, xx = np.ogrid[:Z, :Y, :X]
    z_mask = (zz >= 0)
    ct = np.full((Z, Y, X), -1000.0, dtype=np.float32)
    thigh = z_mask & ((((yy - 64.0) / 48.0) ** 2 + ((xx - 64.0) / 46.0) ** 2) <= 1.0)
    r_femur = np.sqrt(((yy - 64.0) / 17.0) ** 2 + ((xx - 64.0) / 16.0) ** 2)
    cortical = z_mask & (r_femur <= 1.0) & (r_femur >= 0.58)
    marrow = z_mask & (r_femur < 0.58)
    callus = (((zz - 64.0) / 14.0) ** 2 + ((yy - 50.0) / 11.0) ** 2 + ((xx - 76.0) / 11.0) ** 2) <= 1.0

    ct[thigh] = 52.0
    ct[marrow] = 360.0
    ct[cortical] = 1320.0
    ct[callus] = 940.0
    ct = np.clip(gaussian_filter(ct, sigma=0.6) + rng.normal(0.0, 14.0, size=(Z, Y, X)), -1024.0, 2000.0).astype(np.float32)
    _save_nifti(ct, OUT_DIR / "bone_unseen_femur_ct.nii.gz", (1.0, 1.0, 1.0))
    _save_dicom_series(ct, OUT_DIR / "bone_unseen_femur_dicom", "CT", (1.0, 1.0, 1.0), "Unseen Femur Cortical CT", 1.0, -1024.0)


def make_wholebody_pet(rng: np.random.Generator) -> None:
    """
    Synthetic 3D Whole-Body 18F-FDG PET (Modality=PT, SUV g/mL scaled with RescaleSlope=0.001).
    Axial slices Z=0 (pelvis) .. Z=127 (head vertex), voxel spacing 4.0 x 4.0 x 4.0 mm (~51 cm height).
    """
    Z, Y, X = 128, 96, 96
    zz, yy, xx = np.ogrid[:Z, :Y, :X]
    suv = np.zeros((Z, Y, X), dtype=np.float32)

    # Torso + Neck + Head body contour
    torso = (zz >= 12) & (zz <= 94) & (((yy - 48.0) / 22.0) ** 2 + ((xx - 48.0) / 30.0) ** 2 <= 1.0)
    head = (zz > 98) & (zz <= 122) & (((zz - 110.0) / 11.0) ** 2 + ((yy - 48.0) / 12.0) ** 2 + ((xx - 48.0) / 10.5) ** 2 <= 1.0)
    suv[torso | head] = 0.75

    # Physiological FDG uptake: Brain (~7.2), Myocardium (~4.8), Liver (~2.5), Bladder (~8.8)
    brain_fdg = ((zz - 110.0) / 8.0) ** 2 + ((yy - 48.0) / 9.5) ** 2 + ((xx - 48.0) / 8.0) ** 2 <= 1.0
    heart_fdg = ((zz - 74.0) / 6.0) ** 2 + ((yy - 42.0) / 6.0) ** 2 + ((xx - 55.0) / 6.0) ** 2 <= 1.0
    liver_fdg = ((zz - 56.0) / 8.0) ** 2 + ((yy - 48.0) / 10.0) ** 2 + ((xx - 34.0) / 9.5) ** 2 <= 1.0
    bladder_fdg = ((zz - 20.0) / 4.5) ** 2 + ((yy - 40.0) / 4.5) ** 2 + ((xx - 48.0) / 5.0) ** 2 <= 1.0

    suv[brain_fdg] = 7.2
    suv[heart_fdg] = 4.8
    suv[liver_fdg] = 2.5
    suv[bladder_fdg] = 8.8

    # Hypermetabolic malignant FDG-avid mediastinal/right-lung tumor (SUVmax ~14.2) + liver focus (~10.6)
    tumor_lung = ((zz - 78.0) / 4.5) ** 2 + ((yy - 46.0) / 4.2) ** 2 + ((xx - 36.0) / 4.2) ** 2 <= 1.0
    tumor_liv = ((zz - 58.0) / 2.8) ** 2 + ((yy - 46.0) / 2.8) ** 2 + ((xx - 32.0) / 2.8) ** 2 <= 1.0
    suv[tumor_lung] = 14.2
    suv[tumor_liv] = 10.6

    suv = gaussian_filter(suv, sigma=0.75) + np.where(torso | head, rng.normal(0.0, 0.18, size=(Z, Y, X)), 0.0)
    suv = np.clip(suv, 0.0, None).astype(np.float32)

    _save_nifti(suv, OUT_DIR / "wholebody_fdg_pet.nii.gz", (4.0, 4.0, 4.0))
    _save_nifti(tumor_lung.astype(np.uint8), OUT_DIR / "wholebody_fdg_pet_mask.nii.gz", (4.0, 4.0, 4.0))
    _save_dicom_series(suv, OUT_DIR / "wholebody_fdg_pet_dicom", "PT", (4.0, 4.0, 4.0), "Whole-Body 18F-FDG PET SUV", 0.001, 0.0)


def main() -> int:
    rng = np.random.default_rng(4042)
    make_unseen_brain(rng)
    make_unseen_bone_ct(rng)
    make_wholebody_pet(rng)
    print(f"[CASES] Generated unseen Brain, Bone CT, and Whole-Body PET test cases in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
