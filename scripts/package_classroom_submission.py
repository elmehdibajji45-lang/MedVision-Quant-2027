"""Build clean Classroom submission folder (`remise_classroom/`) with ZERO datasets, .venv, or node_modules."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ACADEMIC = ROOT / "academic"
OUT_DIR = ROOT / "remise_classroom"
PREFIX = "Groupe_X_GDIAS_MedVision_Quant_2027"

EXCLUDE_DIRS = {
    ".venv",
    "node_modules",
    ".next",
    ".pytest_cache",
    "__pycache__",
    ".git",
    "remise_classroom",
    "data",
}
EXCLUDE_EXTS = {".dcm", ".nii", ".nii.gz", ".nrrd", ".npz", ".pth", ".onnx", ".sqlite", ".db", ".stl", ".obj"}


def _should_exclude(rel: Path) -> bool:
    for part in rel.parts:
        if part in EXCLUDE_DIRS:
            return True
    name_l = rel.name.lower()
    if any(name_l.endswith(ext) for ext in EXCLUDE_EXTS):
        return True
    # Avoid duplicating heavy compiled PDFs/PPTX inside Code.zip (they are submitted alongside the zip)
    if rel.parts[0] == "academic" and rel.suffix.lower() in {".pdf", ".pptx", ".docx", ".md"}:
        return True
    if rel.name == "debug.log":
        return True
    return False


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy renamed deliverables
    copies = [
        (ACADEMIC / "MedVision_Quant_2027_Rapport_Academique_BAJJI.pdf", OUT_DIR / f"{PREFIX}_Rapport.pdf"),
        (ACADEMIC / "MedVision_Quant_2027_Presentation_BAJJI.pptx", OUT_DIR / f"{PREFIX}_Presentation.pptx"),
        (ACADEMIC / "MedVision_Quant_2027_Presentation_BAJJI.pdf", OUT_DIR / f"{PREFIX}_Presentation.pdf"),
    ]
    for src, dst in copies:
        if not src.exists():
            raise FileNotFoundError(f"Missing deliverable: {src}")
        shutil.copy2(src, dst)
        print(f"[COPY] {dst.name} ({dst.stat().st_size / 1024:.1f} KB)")

    # 2. Build clean Code .zip without datasets
    zip_path = OUT_DIR / f"{PREFIX}_Code.zip"
    count = 0
    dataset_hits: list[str] = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(ROOT.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(ROOT)
            if _should_exclude(rel):
                continue
            arc = Path("MedVision-Quant-2027") / rel
            zf.write(f, arcname=str(arc))
            count += 1
            if any(rel.name.lower().endswith(e) for e in (".dcm", ".nii", ".nii.gz", ".nrrd")):
                dataset_hits.append(str(rel))

    print(f"[ZIP] {zip_path.name}: {count} files, {zip_path.stat().st_size / (1024*1024):.2f} MB, dataset_hits={len(dataset_hits)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
