"""
Universal Medical Imaging I/O, HU Windowing, and Automatic HIPAA/RGPD DICOM Anonymizer.

Supports:
- DICOM (.dcm single file or directory series)
- NIfTI (.nii, .nii.gz)
- Standard 2D medical images (.png, .jpg, .jpeg, .bmp)

All internal volumes use shape (Z, Y, X) float32 and physical spacing (sz, sy, sx) in mm.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pydicom
import SimpleITK as sitk
from PIL import Image

WINDOW_PRESETS: dict[str, tuple[float, float]] = {
    "brain": (40.0, 80.0),
    "subdural": (75.0, 215.0),
    "bone": (400.0, 1800.0),
    "lung": (-600.0, 1500.0),
    "soft_tissue": (50.0, 350.0),
    "mediastinum": (50.0, 350.0),
}

HIPAA_SCRUB_TAGS: tuple[str, ...] = (
    "PatientName",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientSex",
    "PatientAge",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "PatientMotherBirthName",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PerformingPhysicianName",
    "OperatorsName",
    "NameOfPhysiciansReadingStudy",
    "RequestingPhysician",
    "AccessionNumber",
    "StudyID",
)


@dataclass
class MedicalVolume:
    """Normalized 3D/2D medical volume with physical spacing and anonymized metadata."""

    volume: np.ndarray  # (Z, Y, X) float32
    spacing: tuple[float, float, float]  # (sz, sy, sx) in mm
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    modality: str = "MR"
    is_2d: bool = False
    patient_id: str = "ANON-PATIENT"
    study_uid: str = ""
    series_uid: str = ""
    source_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(d) for d in self.volume.shape)  # type: ignore[return-value]

    @property
    def voxel_volume_mm3(self) -> float:
        return float(self.spacing[0] * self.spacing[1] * self.spacing[2])

    def to_sitk(self) -> sitk.Image:
        """Convert (Z, Y, X) volume back to SimpleITK Image with physical (sx, sy, sz) spacing."""
        img = sitk.GetImageFromArray(self.volume.astype(np.float32))
        img.SetSpacing((float(self.spacing[2]), float(self.spacing[1]), float(self.spacing[0])))
        img.SetOrigin((float(self.origin[2]), float(self.origin[1]), float(self.origin[0])))
        if len(self.direction) == 9:
            img.SetDirection(self.direction)
        return img


def _pseudonymize_id(raw_id: str) -> str:
    if not raw_id or raw_id.startswith("ANON-"):
        return raw_id or "ANON-UNKNOWN"
    digest = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:10].upper()
    return f"ANON-{digest}"


def anonymize_dicom_dataset(ds: pydicom.Dataset) -> dict[str, Any]:
    """
    Scrub HIPAA/RGPD PHI tags in-place from a pydicom Dataset and remove private tags.
    Returns a structured audit log of scrubbed tags.
    """
    scrubbed_tags: list[str] = []
    original_pid = str(getattr(ds, "PatientID", "") or "UNKNOWN")
    anon_pid = _pseudonymize_id(original_pid)

    if hasattr(ds, "PatientID"):
        ds.PatientID = anon_pid
        scrubbed_tags.append("PatientID->Pseudonymized")

    for tag_name in HIPAA_SCRUB_TAGS:
        if tag_name in ds:
            elem = ds.data_element(tag_name)
            if elem is not None and str(elem.value).strip():
                scrubbed_tags.append(tag_name)
            if tag_name == "PatientName":
                ds.PatientName = anon_pid
            elif tag_name in ("PatientBirthDate", "PatientBirthTime"):
                setattr(ds, tag_name, "")
            else:
                setattr(ds, tag_name, "ANONYMIZED")

    private_removed = False
    try:
        ds.remove_private_tags()
        private_removed = True
    except Exception:
        pass

    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = "MedVision-Quant-2027 Local HIPAA/RGPD Safe-Harbor"

    return {
        "anonymized": True,
        "patient_id": anon_pid,
        "scrubbed_fields": scrubbed_tags,
        "private_tags_removed": private_removed,
    }


def anonymize_dicom_file(src_path: str | Path, dst_path: str | Path | None = None) -> dict[str, Any]:
    """Read a DICOM file, scrub HIPAA/RGPD identifiers, and save to dst_path (or overwrite)."""
    src = Path(src_path)
    dst = Path(dst_path) if dst_path else src
    dst.parent.mkdir(parents=True, exist_ok=True)
    ds = pydicom.dcmread(str(src), force=True)
    audit = anonymize_dicom_dataset(ds)
    ds.save_as(str(dst), enforce_file_format=True)
    audit["output_path"] = str(dst)
    return audit


def detect_modality(
    array: np.ndarray,
    declared_modality: str | None = None,
    filename_hint: str = "",
) -> str:
    """Auto-detect imaging modality (`MR`, `CT`, `CR`, `DX`, `MG`, `US`)."""
    if declared_modality:
        mod = declared_modality.strip().upper()
        if mod in {"MR", "MRI"}:
            return "MR"
        if mod in {"CT", "CAT"}:
            return "CT"
        if mod in {"CR", "DX", "XRAY", "CXR"}:
            return "CR" if mod == "CR" else "DX"
        if mod in {"MG", "US", "PT", "NM"}:
            return mod

    hint = filename_hint.lower()
    if any(k in hint for k in ("pet", "fdg", "suv", "wholebody", "whole_body")):
        return "PT"
    if any(k in hint for k in ("cxr", "xray", "thorax", "chest", "radiograph", "mcucxr", "chncxr")):
        return "CR"
    if any(k in hint for k in ("ct", "skull", "bone", "hu_", "scanner")):
        return "CT"
    if any(k in hint for k in ("mammo", "_mg_")):
        return "MG"
    if any(k in hint for k in ("ultrasound", "_us_", "echo")):
        return "US"
    if any(k in hint for k in ("mri", "brain", "glioma", "flair", "t1", "t2")):
        return "MR"

    # Intensity heuristic for 3D volumes
    if array.ndim == 3 and array.shape[0] > 1:
        vmin = float(np.min(array))
        vmax = float(np.max(array))
        if vmin <= -300.0 and vmax >= 400.0:
            return "CT"
        return "MR"
    return "CR"


def apply_window(
    slice_2d: np.ndarray,
    preset: str | None = None,
    window_level: float | None = None,
    window_width: float | None = None,
    modality: str = "MR",
) -> np.ndarray:
    """
    Apply clinical Window/Level (HU or MRI percentile) returning uint8 [0..255].
    """
    arr = slice_2d.astype(np.float32, copy=False)
    if window_level is not None and window_width is not None and window_width > 0:
        wl, ww = float(window_level), float(window_width)
    elif preset and preset.lower() in WINDOW_PRESETS and (modality == "CT" or preset.lower() in {"bone", "lung", "soft_tissue", "subdural"}):
        wl, ww = WINDOW_PRESETS[preset.lower()]
    elif modality == "CT" and (preset is None or preset.lower() == "auto"):
        wl, ww = WINDOW_PRESETS["brain"]
    else:
        # Robust MRI / X-Ray percentile auto-windowing
        nz = arr[arr > np.min(arr)] if np.any(arr > np.min(arr)) else arr
        lo = float(np.percentile(nz, 1.0))
        hi = float(np.percentile(nz, 99.5))
        if hi <= lo:
            hi = lo + 1.0
        wl = 0.5 * (lo + hi)
        ww = hi - lo

    low = wl - 0.5 * ww
    high = wl + 0.5 * ww
    norm = np.clip((arr - low) / max(high - low, 1e-6), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def load_medical_volume(path: str | Path, anonymize: bool = True) -> MedicalVolume:
    """
    Load a DICOM file, DICOM series directory, NIfTI (.nii/.nii.gz), or 2D image.
    Returns MedicalVolume with (Z, Y, X) float32 array and (sz, sy, sx) spacing in mm.
    """
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Medical input not found: {target}")

    # 1. Directory of DICOM slices
    if target.is_dir():
        dcm_files = sorted(
            [p for p in target.iterdir() if p.is_file() and p.suffix.lower() in {".dcm", ".dicom", ""}]
        )
        if not dcm_files:
            raise ValueError(f"No DICOM files found in directory: {target}")
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(str(target))
        if series_ids:
            file_names = reader.GetGDCMSeriesFileNames(str(target), series_ids[0])
            reader.SetFileNames(file_names)
            sitk_img = reader.Execute()
            arr = sitk.GetArrayFromImage(sitk_img).astype(np.float32)  # (Z, Y, X)
            sx, sy, sz = sitk_img.GetSpacing()
            ox, oy, oz = sitk_img.GetOrigin()
            ds0 = pydicom.dcmread(file_names[0], stop_before_pixels=True, force=True)
            photo = str(getattr(ds0, "PhotometricInterpretation", "MONOCHROME2") or "").upper()
            mono1_inverted = False
            if photo == "MONOCHROME1":
                arr = (float(np.max(arr) + np.min(arr)) - arr).astype(np.float32)
                mono1_inverted = True
            audit = anonymize_dicom_dataset(ds0) if anonymize else {"patient_id": str(getattr(ds0, "PatientID", "ANON"))}
            mod = detect_modality(arr, getattr(ds0, "Modality", None), target.name)
            return MedicalVolume(
                volume=arr,
                spacing=(float(sz), float(sy), float(sx)),
                origin=(float(oz), float(oy), float(ox)),
                direction=tuple(float(v) for v in sitk_img.GetDirection()),
                modality=mod,
                is_2d=(arr.shape[0] == 1),
                patient_id=audit["patient_id"],
                study_uid=str(getattr(ds0, "StudyInstanceUID", "")),
                series_uid=str(getattr(ds0, "SeriesInstanceUID", "")),
                source_path=str(target),
                metadata={"slice_count": arr.shape[0], "anonymization": audit, "monochrome1_inverted": mono1_inverted},
            )
        target = dcm_files[0]

    suffix_lower = target.name.lower()

    # 2. NIfTI (.nii / .nii.gz)
    if suffix_lower.endswith(".nii") or suffix_lower.endswith(".nii.gz"):
        nii = nib.load(str(target))
        canonical = nib.as_closest_canonical(nii)
        data = np.asarray(canonical.dataobj, dtype=np.float32)
        if data.ndim == 4:
            data = data[..., 0]
        if data.ndim == 2:
            data = data[..., np.newaxis]
        # nibabel shape is (X, Y, Z) -> transpose to (Z, Y, X)
        vol = np.transpose(data, (2, 1, 0)).copy()
        zooms = canonical.header.get_zooms()[:3]
        sx, sy, sz = float(zooms[0]), float(zooms[1]), float(zooms[2]) if len(zooms) >= 3 else 1.0
        mod = detect_modality(vol, None, target.name)
        return MedicalVolume(
            volume=vol,
            spacing=(sz, sy, sx),
            modality=mod,
            is_2d=(vol.shape[0] == 1),
            patient_id=_pseudonymize_id(target.stem.split(".")[0]),
            source_path=str(target),
            metadata={"format": "NIfTI", "anonymization": {"anonymized": True, "scrubbed_fields": []}},
        )

    # 3. Single DICOM (.dcm)
    if suffix_lower.endswith(".dcm") or suffix_lower.endswith(".dicom"):
        ds = pydicom.dcmread(str(target), force=True)
        photo = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2") or "").upper()
        audit = anonymize_dicom_dataset(ds) if anonymize else {"patient_id": str(getattr(ds, "PatientID", "ANON"))}
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept

        if arr.ndim == 3 and arr.shape[-1] in (3, 4):
            arr = np.mean(arr[..., :3], axis=-1)
        mono1_inverted = False
        if photo == "MONOCHROME1":
            arr = (float(np.max(arr) + np.min(arr)) - arr).astype(np.float32)
            mono1_inverted = True
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]  # (1, Y, X)
            is_2d = True
        else:
            is_2d = arr.shape[0] == 1

        px_sp = getattr(ds, "PixelSpacing", None) or getattr(ds, "ImagerPixelSpacing", [1.0, 1.0])
        sy = float(px_sp[0]) if len(px_sp) >= 1 else 1.0
        sx = float(px_sp[1]) if len(px_sp) >= 2 else sy
        sz = float(getattr(ds, "SliceThickness", 1.0) or 1.0)
        mod = detect_modality(arr, getattr(ds, "Modality", None), target.name)
        return MedicalVolume(
            volume=arr,
            spacing=(sz, sy, sx),
            modality=mod,
            is_2d=is_2d,
            patient_id=audit["patient_id"],
            study_uid=str(getattr(ds, "StudyInstanceUID", "")),
            series_uid=str(getattr(ds, "SeriesInstanceUID", "")),
            source_path=str(target),
            metadata={"format": "DICOM", "anonymization": audit, "monochrome1_inverted": mono1_inverted},
        )

    # 4. 2D PNG / JPG / BMP
    if suffix_lower.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
        img = Image.open(target).convert("L")
        arr2d = np.asarray(img, dtype=np.float32)
        vol = arr2d[np.newaxis, ...]
        mod = detect_modality(vol, None, target.name)
        return MedicalVolume(
            volume=vol,
            spacing=(1.0, 1.0, 1.0),
            modality=mod,
            is_2d=True,
            patient_id=_pseudonymize_id(target.stem),
            source_path=str(target),
            metadata={"format": target.suffix.upper().lstrip("."), "anonymization": {"anonymized": True}},
        )

    raise ValueError(f"Unsupported medical image format: {target}")
