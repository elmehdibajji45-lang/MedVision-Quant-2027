"""
MedVision-Quant 2027 (Genesis Local Edition) — FastAPI Clinical Workstation Server.
100% Offline Local Execution (Zero Cloud, Zero Docker Mandatory).
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.agent.copilot import run_copilot_chat
from backend.agent.voice_control import parse_voice_intent, transcribe_audio_offline
from backend.core.config import EXPORTS_DIR, PACS_STUDIES_DIR, ensure_directories
from backend.core.dicom_export import export_dicom_seg, generate_clinical_pdf
from backend.core.io_medical import apply_window
from backend.core.local_pacs import local_pacs
from backend.core.mesh_3d import export_mesh_files
from backend.core.telemetry import get_system_telemetry
from backend.core.workstation_state import _gray_to_png_b64, _mask_to_rgba, _rgba_to_png_b64, workstation_state


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_directories()
    workstation_state.bootstrap()
    yield


app = FastAPI(
    title="MedVision-Quant 2027 (Genesis Local Edition)",
    version="2027.1.0",
    description="100% Offline Multi-Modal Medical Imaging, Digital Twin & Edge-Quantized Workstation",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:3000",
        "http://localhost:3000",
        "http://127.0.0.1:3001",
        "http://localhost:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class SegmentRequest(BaseModel):
    mode: str = Field(default="auto", description="auto|adaptive|fp32|int8|ct_bone|ct_organ|xray")


class PromptSegmentRequest(BaseModel):
    slice_z: int = 0
    point_yx: list[int] | None = None
    box_yxyx: list[int] | None = None


class DigitalTwinRequest(BaseModel):
    study_uid: str = "1.2.826.0.1.3680043.2027.1001"
    therapy_mode: str = "natural_history"
    resection_margin_mm: float = Field(default=5.0, ge=0.0, le=15.0)
    total_dose_gy: float = Field(default=60.0, ge=0.0, le=70.0)
    fractions: int = Field(default=30, ge=1, le=45)


class XAIRequest(BaseModel):
    study_uid: str = "1.2.826.0.1.3680043.2027.1001"
    slice_z: int | None = None


class LongitudinalRequest(BaseModel):
    t0_study_uid: str = "1.2.826.0.1.3680043.2027.1001"
    t1_study_uid: str = "1.2.826.0.1.3680043.2027.1002"
    days_between: float = Field(default=90.0, gt=0.0)


class ExportRequest(BaseModel):
    study_uid: str = "1.2.826.0.1.3680043.2027.1001"


class CopilotRequest(BaseModel):
    prompt: str
    study_uid: str | None = None


class VoiceCommandRequest(BaseModel):
    transcript: str


# ---------------------------------------------------------------------------
# System Health & Live Hardware Telemetry
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "edition": "Genesis Local Edition", "offline_mode": True}


@app.get("/api/system/telemetry")
def system_telemetry() -> dict[str, Any]:
    return get_system_telemetry()


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(get_system_telemetry())
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return
    except Exception:
        return


# ---------------------------------------------------------------------------
# Native Embedded Local PACS (DICOMweb QIDO-RS / STOW-RS / WADO-RS)
# ---------------------------------------------------------------------------
@app.get("/dicomweb/studies")
def qido_studies(modality: str | None = None, patient_id: str | None = None) -> list[dict[str, Any]]:
    return local_pacs.qido_studies(modality=modality, patient_id=patient_id)


@app.get("/dicomweb/studies/{study_uid}/series")
def qido_series(study_uid: str) -> list[dict[str, Any]]:
    series = local_pacs.qido_series(study_uid)
    if not series:
        raise HTTPException(status_code=404, detail=f"Study '{study_uid}' not found")
    return series


@app.post("/dicomweb/studies")
async def stow_upload_study(
    file: UploadFile = File(...),
    study_description: str = Form(default=""),
    body_part: str = Form(default=""),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename")
    staging_dir = PACS_STUDIES_DIR / "_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = staging_dir / Path(file.filename).name
    content = await file.read()
    tmp_path.write_bytes(content)
    try:
        rec = local_pacs.ingest_file(
            source_path=tmp_path,
            study_description=study_description,
            body_part=body_part,
            anonymize=True,
            is_sample=False,
        )
        workstation_state.active_study_uid = rec["study_uid"]
        return rec
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/dicomweb/studies/{study_uid}/download")
def wado_download_study(study_uid: str) -> FileResponse:
    try:
        path = local_pacs.wado_study_path(study_uid)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(str(path), filename=path.name)


# ---------------------------------------------------------------------------
# Workspace 1 — MPR Viewer, Multi-Modal Segmentation, ONNX Prompt & 3D Mesh
# ---------------------------------------------------------------------------
@app.get("/api/studies/{study_uid}/volume-info")
def get_volume_info(study_uid: str) -> dict[str, Any]:
    try:
        rec = workstation_state.get_study_record(study_uid)
        med = workstation_state.get_volume(study_uid)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    Z, Y, X = med.shape
    return {
        "study_uid": study_uid,
        "study_description": rec["study_description"],
        "patient_id": med.patient_id,
        "modality": med.modality,
        "is_2d": med.is_2d,
        "shape": list(med.shape),
        "spacing": list(med.spacing),
        "default_indices": {"axial": Z // 2, "coronal": Y // 2, "sagittal": X // 2},
        "intensity_min": round(float(np.min(med.volume)), 2),
        "intensity_max": round(float(np.max(med.volume)), 2),
        "radiomics": workstation_state.radiomics.get(study_uid),
    }


@app.get("/api/studies/{study_uid}/slice")
def get_mpr_slice(
    study_uid: str,
    axis: str = Query(default="axial"),
    index: int | None = Query(default=None),
    preset: str | None = Query(default=None),
    wl: float | None = Query(default=None),
    ww: float | None = Query(default=None),
) -> dict[str, Any]:
    try:
        return workstation_state.render_mpr_slice(study_uid, axis=axis, index=index, preset=preset, wl=wl, ww=ww)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/studies/{study_uid}/segment")
def segment_study(study_uid: str, req: SegmentRequest) -> dict[str, Any]:
    try:
        return workstation_state.ensure_segmented(study_uid, mode=req.mode)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/studies/{study_uid}/prompt-segment")
def prompt_segment_study(study_uid: str, req: PromptSegmentRequest) -> dict[str, Any]:
    try:
        pt = (int(req.point_yx[0]), int(req.point_yx[1])) if req.point_yx and len(req.point_yx) == 2 else None
        bx = (
            (int(req.box_yxyx[0]), int(req.box_yxyx[1]), int(req.box_yxyx[2]), int(req.box_yxyx[3]))
            if req.box_yxyx and len(req.box_yxyx) == 4
            else None
        )
        return workstation_state.run_prompt_segmentation(study_uid, slice_z=req.slice_z, point_yx=pt, box_yxyx=bx)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/studies/{study_uid}/mesh")
def extract_study_mesh(study_uid: str) -> dict[str, Any]:
    try:
        med = workstation_state.get_volume(study_uid)
        if med.is_2d:
            raise HTTPException(status_code=400, detail="3D STL/OBJ mesh requires a 3D volume.")
        workstation_state.ensure_segmented(study_uid)
        mask = workstation_state.masks[study_uid]
        stem = f"mesh_{study_uid.split('.')[-1]}"
        mesh_res = export_mesh_files(mask, spacing=med.spacing, stem=stem, out_dir=EXPORTS_DIR)
        stl_name = Path(mesh_res["stl_path"]).name
        obj_name = Path(mesh_res["obj_path"]).name
        return {
            **mesh_res,
            "stl_url": f"/api/exports/{stl_name}",
            "obj_url": f"/api/exports/{obj_name}",
        }
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Workspace 2 — 4D Digital Twin Studio
# ---------------------------------------------------------------------------
@app.post("/api/digital-twin/simulate")
def digital_twin_simulate(req: DigitalTwinRequest) -> dict[str, Any]:
    try:
        return workstation_state.run_digital_twin(
            study_uid=req.study_uid,
            therapy_mode=req.therapy_mode,
            resection_margin_mm=req.resection_margin_mm,
            total_dose_gy=req.total_dose_gy,
            fractions=req.fractions,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Workspace 3 — Counterfactual Healthy Twin XAI
# ---------------------------------------------------------------------------
@app.post("/api/xai/counterfactual")
def counterfactual_xai(req: XAIRequest) -> dict[str, Any]:
    try:
        return workstation_state.run_xai(study_uid=req.study_uid, slice_z=req.slice_z)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Workspace 4 — Adaptive Quantization Lab (Live GTX 1650 Benchmark)
# ---------------------------------------------------------------------------
@app.get("/api/quantization/benchmark")
def get_benchmark() -> dict[str, Any]:
    return workstation_state.get_or_run_benchmark(force_run=False)


@app.post("/api/quantization/benchmark")
def run_benchmark_live() -> dict[str, Any]:
    return workstation_state.get_or_run_benchmark(force_run=True)


# ---------------------------------------------------------------------------
# Workspace 5 — 4D Longitudinal Comparator (T0 vs T1)
# ---------------------------------------------------------------------------
@app.post("/api/longitudinal/compare")
def compare_longitudinal(req: LongitudinalRequest) -> dict[str, Any]:
    try:
        return workstation_state.run_longitudinal(
            t0_study_uid=req.t0_study_uid,
            t1_study_uid=req.t1_study_uid,
            days_between=req.days_between,
        )
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Clinical Exports (.STL / .OBJ / DICOM-SEG / Clinical PDF)
# ---------------------------------------------------------------------------
@app.post("/api/exports/dicom-seg")
def export_study_dicom_seg(req: ExportRequest) -> dict[str, Any]:
    med = workstation_state.get_volume(req.study_uid)
    workstation_state.ensure_segmented(req.study_uid)
    mask = workstation_state.masks[req.study_uid]
    stem = f"dicomseg_{req.study_uid.split('.')[-1]}"
    out_path = export_dicom_seg(
        mask_3d=mask,
        spacing=med.spacing,
        patient_id=med.patient_id,
        study_uid=req.study_uid,
        stem=stem,
    )
    return {"filename": out_path.name, "download_url": f"/api/exports/{out_path.name}"}


@app.post("/api/exports/clinical-pdf")
def export_study_pdf(req: ExportRequest) -> dict[str, Any]:
    rec = workstation_state.get_study_record(req.study_uid)
    med = workstation_state.get_volume(req.study_uid)
    workstation_state.ensure_segmented(req.study_uid)
    mask = workstation_state.masks[req.study_uid]
    rad = workstation_state.radiomics[req.study_uid]

    twin_res = workstation_state.digital_twins.get(req.study_uid)
    if twin_res is None and not med.is_2d and med.modality == "MR":
        workstation_state.run_digital_twin(req.study_uid, therapy_mode="combined", resection_margin_mm=5.0, total_dose_gy=60.0)
        twin_res = workstation_state.digital_twins.get(req.study_uid)

    xai_raw = workstation_state.xai_results.get(req.study_uid)
    if xai_raw is None:
        workstation_state.run_xai(req.study_uid)
        xai_raw = workstation_state.xai_results.get(req.study_uid)

    long_res = workstation_state.longitudinal_4d.get("latest")
    if long_res is None and not med.is_2d and med.modality == "MR":
        workstation_state.run_longitudinal()
        long_res = workstation_state.longitudinal_4d.get("latest")

    copilot_summary = run_copilot_chat("Generate RANO/RECIST Summary", study_uid=req.study_uid)
    stem = f"clinical_report_{req.study_uid.split('.')[-1]}"
    pdf_path = generate_clinical_pdf(
        study_info=rec,
        volume=med.volume,
        mask=mask,
        radiomics=rad,
        twin_res=twin_res,
        xai_res=xai_raw,
        longitudinal_res=long_res,
        verified_facts=copilot_summary["verified_facts"],
        stem=stem,
    )
    return {"filename": pdf_path.name, "download_url": f"/api/exports/{pdf_path.name}"}


@app.get("/api/exports/{filename}")
def download_export(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = EXPORTS_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Export file '{safe_name}' not found")
    return FileResponse(str(target), filename=safe_name)


# ---------------------------------------------------------------------------
# Zero-Hallucination Clinical Copilot & Offline Sterile Voice Control
# ---------------------------------------------------------------------------
@app.post("/api/copilot/chat")
def copilot_chat(req: CopilotRequest) -> dict[str, Any]:
    return run_copilot_chat(prompt=req.prompt, study_uid=req.study_uid)


@app.post("/api/voice/command")
def voice_command(req: VoiceCommandRequest) -> dict[str, Any]:
    return parse_voice_intent(req.transcript)


@app.post("/api/voice/transcribe")
async def voice_transcribe(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    return transcribe_audio_offline(raw, suffix=suffix)
