"""
Embedded Local DICOM PACS (Zero-Docker) backed by SQLite + Local Filesystem.
Provides DICOMweb-compatible QIDO-RS, WADO-RS, and STOW-RS operations with
automatic HIPAA/RGPD anonymization on ingestion.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pydicom

from backend.core.config import PACS_DB_PATH, PACS_STUDIES_DIR, SAMPLES_DIR, ensure_directories
from backend.core.io_medical import anonymize_dicom_file, load_medical_volume


class LocalPACS:
    """SQLite + local filesystem PACS with DICOMweb QIDO/WADO/STOW semantics."""

    def __init__(self, db_path: Path = PACS_DB_PATH, studies_dir: Path = PACS_STUDIES_DIR) -> None:
        ensure_directories()
        self.db_path = Path(db_path)
        self.studies_dir = Path(studies_dir)
        self.studies_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS studies (
                    study_uid TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    study_description TEXT NOT NULL,
                    study_date TEXT NOT NULL,
                    body_part TEXT DEFAULT '',
                    is_sample INTEGER DEFAULT 0,
                    anonymized INTEGER DEFAULT 1,
                    primary_file_path TEXT NOT NULL,
                    metadata_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS series (
                    series_uid TEXT PRIMARY KEY,
                    study_uid TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    series_description TEXT NOT NULL,
                    shape_json TEXT NOT NULL,
                    spacing_json TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    FOREIGN KEY (study_uid) REFERENCES studies(study_uid)
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS instances (
                    sop_uid TEXT PRIMARY KEY,
                    series_uid TEXT NOT NULL,
                    study_uid TEXT NOT NULL,
                    instance_number INTEGER DEFAULT 1,
                    file_path TEXT NOT NULL,
                    FOREIGN KEY (series_uid) REFERENCES series(series_uid)
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def ingest_file(
        self,
        source_path: str | Path,
        study_description: str = "",
        body_part: str = "",
        anonymize: bool = True,
        is_sample: bool = False,
        extra_meta: dict[str, Any] | None = None,
        study_uid_override: str | None = None,
    ) -> dict[str, Any]:
        """
        Ingest a DICOM, NIfTI, or 2D medical image into Local PACS (STOW-RS).
        Automatically scrubs HIPAA/RGPD tags on DICOM files.
        """
        src = Path(source_path)
        if not src.exists():
            raise FileNotFoundError(f"Cannot ingest missing file: {src}")

        med = load_medical_volume(src, anonymize=anonymize)
        study_uid = study_uid_override or med.study_uid or f"1.2.826.0.1.3680043.2027.{uuid.uuid4().int % 10**10}"
        series_uid = med.series_uid or f"{study_uid}.1"
        sop_uid = f"{series_uid}.1"

        study_folder = self.studies_dir / study_uid
        study_folder.mkdir(parents=True, exist_ok=True)
        dest_file = study_folder / src.name

        anon_audit: dict[str, Any] = med.metadata.get("anonymization", {"anonymized": True})
        if src.is_dir():
            # Copy directory contents and anonymize each DICOM slice
            if dest_file.exists():
                shutil.rmtree(dest_file)
            shutil.copytree(src, dest_file)
            for item in dest_file.iterdir():
                if item.is_file() and item.suffix.lower() in {".dcm", ".dicom", ""}:
                    if anonymize:
                        anon_audit = anonymize_dicom_file(item, item)
        elif src.suffix.lower() in {".dcm", ".dicom"} and anonymize:
            anon_audit = anonymize_dicom_file(src, dest_file)
        else:
            if src.resolve() != dest_file.resolve():
                shutil.copy2(src, dest_file)

        now_iso = datetime.now(timezone.utc).isoformat()
        study_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        desc = study_description or f"{med.modality} Clinical Study — {src.name}"

        meta_payload = {
            "source_filename": src.name,
            "is_2d": med.is_2d,
            "shape": list(med.shape),
            "spacing": list(med.spacing),
            "anonymization": anon_audit,
        }
        if extra_meta:
            meta_payload.update(extra_meta)

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT OR REPLACE INTO studies (
                    study_uid, patient_id, modality, study_description, study_date,
                    body_part, is_sample, anonymized, primary_file_path, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    study_uid,
                    med.patient_id,
                    med.modality,
                    desc,
                    study_date,
                    body_part,
                    1 if is_sample else 0,
                    1 if anonymize else 0,
                    str(dest_file),
                    json.dumps(meta_payload),
                    now_iso,
                ),
            )
            cur.execute(
                """
                INSERT OR REPLACE INTO series (
                    series_uid, study_uid, modality, series_description,
                    shape_json, spacing_json, file_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    series_uid,
                    study_uid,
                    med.modality,
                    desc,
                    json.dumps(list(med.shape)),
                    json.dumps(list(med.spacing)),
                    str(dest_file),
                ),
            )
            cur.execute(
                """
                INSERT OR REPLACE INTO instances (
                    sop_uid, series_uid, study_uid, instance_number, file_path
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (sop_uid, series_uid, study_uid, 1, str(dest_file)),
            )
            self._conn.commit()

        return self.get_study(study_uid)  # type: ignore[return-value]

    def qido_studies(self, modality: str | None = None, patient_id: str | None = None) -> list[dict[str, Any]]:
        """QIDO-RS query returning stored PACS studies."""
        with self._lock:
            query = "SELECT * FROM studies WHERE 1=1"
            params: list[Any] = []
            if modality:
                query += " AND UPPER(modality) = UPPER(?)"
                params.append(modality)
            if patient_id:
                query += " AND patient_id = ?"
                params.append(patient_id)
            query += " ORDER BY is_sample DESC, study_uid ASC, created_at DESC"
            rows = self._conn.execute(query, params).fetchall()
            return [self._row_to_study_dict(r) for r in rows]

    def get_study(self, study_uid: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM studies WHERE study_uid = ?", (study_uid,)).fetchone()
            return self._row_to_study_dict(row) if row else None

    def qido_series(self, study_uid: str) -> list[dict[str, Any]]:
        """QIDO-RS query returning series for a given study."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM series WHERE study_uid = ?", (study_uid,)).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                out.append(
                    {
                        "series_uid": r["series_uid"],
                        "study_uid": r["study_uid"],
                        "modality": r["modality"],
                        "series_description": r["series_description"],
                        "shape": json.loads(r["shape_json"]),
                        "spacing": json.loads(r["spacing_json"]),
                        "file_path": r["file_path"],
                    }
                )
            return out

    def wado_study_path(self, study_uid: str) -> Path:
        """WADO-RS lookup returning the primary file path for a stored study."""
        study = self.get_study(study_uid)
        if study is None:
            raise KeyError(f"Study '{study_uid}' not found in Local PACS")
        path = Path(study["primary_file_path"])
        if not path.exists():
            raise FileNotFoundError(f"PACS study file missing on disk: {path}")
        return path

    def seed_samples(self, samples_dir: Path = SAMPLES_DIR) -> list[dict[str, Any]]:
        """Idempotently register synthetic phantom studies from `data/samples/manifest.json`."""
        manifest_path = Path(samples_dir) / "manifest.json"
        if not manifest_path.exists():
            return []
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        seeded: list[dict[str, Any]] = []
        for entry in manifest.get("studies", []):
            study_uid = entry["study_uid"]
            file_rel = entry["file"]
            file_path = Path(samples_dir) / file_rel
            if not file_path.exists():
                continue
            existing = self.get_study(study_uid)
            if existing is not None and Path(existing["primary_file_path"]).exists():
                seeded.append(existing)
                continue
            extra = {k: v for k, v in entry.items() if k not in {"study_uid", "file", "study_description", "body_part"}}
            # Resolve companion relative paths to absolute paths inside samples_dir
            for key in ("gt_mask_file", "tissues_file", "paired_t1_file", "paired_t1_mask_file", "paired_t0_study_uid"):
                if key in extra and isinstance(extra[key], str) and key.endswith("_file"):
                    extra[key] = str(Path(samples_dir) / extra[key])
            rec = self.ingest_file(
                source_path=file_path,
                study_description=entry.get("study_description", file_rel),
                body_part=entry.get("body_part", ""),
                anonymize=True,
                is_sample=True,
                extra_meta=extra,
                study_uid_override=study_uid,
            )
            seeded.append(rec)
        return seeded

    @staticmethod
    def _row_to_study_dict(row: sqlite3.Row) -> dict[str, Any]:
        meta = json.loads(row["metadata_json"] or "{}")
        return {
            "study_uid": row["study_uid"],
            "patient_id": row["patient_id"],
            "modality": row["modality"],
            "study_description": row["study_description"],
            "study_date": row["study_date"],
            "body_part": row["body_part"],
            "is_sample": bool(row["is_sample"]),
            "anonymized": bool(row["anonymized"]),
            "primary_file_path": row["primary_file_path"],
            "shape": meta.get("shape", []),
            "spacing": meta.get("spacing", []),
            "is_2d": meta.get("is_2d", False),
            "metadata": meta,
            "created_at": row["created_at"],
        }


local_pacs = LocalPACS()
