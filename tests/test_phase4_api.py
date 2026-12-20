"""Phase 4 Verification Tests — FastAPI Endpoints, Clinical PDF/DICOM-SEG, Copilot Verifier & Voice Control."""

from __future__ import annotations

from pathlib import Path

import pydicom
import pytest
from fastapi.testclient import TestClient

from backend.agent.verifier import verify_and_correct_text
from backend.agent.voice_control import parse_voice_intent
from backend.core.config import EXPORTS_DIR, SAMPLES_DIR
from backend.main import app


def test_anti_hallucination_verifier_catches_and_autocorrects_mismatches():
    gt = {
        "volume_cm3": 10.42,
        "recist_max_diameter_mm": 32.5,
        "projected_12m_volume_cm3": 2.15,
        "untreated_12m_volume_cm3": 78.4,
        "delta_volume_pct": 54.2,
        "recist_class": "PD",
    }
    hallucinated = (
        "The baseline tumor volume is 99.5 cm³ with a RECIST max diameter of 88.0 mm. "
        "At 12 months the projected Digital Twin volume is 150.0 cm³. "
        "Longitudinal volume change is -12.0% and RECIST 1.1 class is CR."
    )
    res = verify_and_correct_text(hallucinated, gt)
    assert res["passed"] is False
    assert res["hallucination_count"] >= 4
    assert "10.42 cm³" in res["verified_text"]
    assert "32.5 mm" in res["verified_text"]
    assert "2.15 cm³" in res["verified_text"]
    assert "PD" in res["verified_text"]

    # Clean text passes with 0 corrections
    clean = "Baseline volume is 10.42 cm³ (RECIST max diameter 32.5 mm); RECIST 1.1 class is PD."
    res_clean = verify_and_correct_text(clean, gt)
    assert res_clean["passed"] is True
    assert res_clean["hallucination_count"] == 0


def test_sterile_voice_commands_intent_parser():
    cases = [
        ("Segment tumor", "segment_tumor", {}),
        ("Simulate 6 months", "simulate_digital_twin", {"horizon_months": 6}),
        ("Apply radiotherapy 60 gray", "apply_radiotherapy", {"total_dose_gy": 60.0}),
        ("Show healthy twin", "show_healthy_twin", {}),
        ("Switch to bone window", "set_window", {"preset": "bone"}),
        ("Run quantization benchmark", "run_benchmark", {}),
        ("Export 3D STL", "export_stl", {}),
        ("Generate clinical PDF", "export_pdf", {}),
    ]
    for phrase, expected_action, expected_kv in cases:
        out = parse_voice_intent(phrase)
        assert out["matched"] is True, f"Failed to match: {phrase}"
        assert out["action"] == expected_action
        for k, v in expected_kv.items():
            assert out["params"][k] == v


def test_fastapi_end_to_end_endpoints():
    mri_uid = "1.2.826.0.1.3680043.2027.1001"
    with TestClient(app) as client:
        # 1. Health & Telemetry
        r_health = client.get("/api/health")
        assert r_health.status_code == 200 and r_health.json()["offline_mode"] is True

        r_tel = client.get("/api/system/telemetry")
        assert r_tel.status_code == 200
        tel = r_tel.json()
        assert tel["offline_mode"] is True and tel["cloud_connections"] == 0
        assert tel["vram_guardrail_ok"] is True

        # 2. Local PACS QIDO / STOW / WADO
        studies = client.get("/dicomweb/studies").json()
        assert len(studies) >= 4
        series = client.get(f"/dicomweb/studies/{mri_uid}/series").json()
        assert len(series) >= 1

        dcm_bytes = (SAMPLES_DIR / "cxr_thorax_nodule.dcm").read_bytes()
        r_stow = client.post(
            "/dicomweb/studies",
            files={"file": ("uploaded_cxr.dcm", dcm_bytes, "application/dicom")},
            data={"study_description": "Uploaded Test CXR", "body_part": "CHEST"},
        )
        assert r_stow.status_code == 200
        up_uid = r_stow.json()["study_uid"]
        assert client.get(f"/dicomweb/studies/{up_uid}/download").status_code == 200

        # 3. MPR Volume Info, Segmentation, Prompt ONNX, Slices, 3D Mesh
        assert client.get(f"/api/studies/{mri_uid}/volume-info").status_code == 200
        seg = client.post(f"/api/studies/{mri_uid}/segment", json={"mode": "adaptive"}).json()
        assert seg["radiomics"]["volume_cm3"] > 1.0
        assert seg["peak_vram_mb"] < 3300.0

        prompt_res = client.post(
            f"/api/studies/{mri_uid}/prompt-segment",
            json={"slice_z": 65, "point_yx": [69, 97]},
        ).json()
        assert prompt_res["area_px"] > 10

        # Re-run adaptive MRI seg so full tumor mask is cached for downstream Digital Twin/XAI
        client.post(f"/api/studies/{mri_uid}/segment", json={"mode": "adaptive"})

        sl = client.get(f"/api/studies/{mri_uid}/slice?axis=axial&index=65").json()
        assert sl["image_b64"].startswith("data:image/png;base64,")
        assert "tumor_core" in sl["overlays"]

        mesh = client.get(f"/api/studies/{mri_uid}/mesh").json()
        assert mesh["face_count"] > 100
        assert client.get(mesh["stl_url"]).status_code == 200
        assert client.get(mesh["obj_url"]).status_code == 200

        # 4. Digital Twin PDE
        twin = client.post(
            "/api/digital-twin/simulate",
            json={
                "study_uid": mri_uid,
                "therapy_mode": "combined",
                "resection_margin_mm": 5.0,
                "total_dose_gy": 60.0,
            },
        ).json()
        assert twin["runtime_seconds"] < 5.0
        assert twin["projected_12m_volume_cm3"] < twin["untreated_12m_volume_cm3"]
        assert "6" in twin["horizon_overlays"]

        # 5. Counterfactual XAI
        xai = client.post("/api/xai/counterfactual", json={"study_uid": mri_uid}).json()
        assert xai["causal_drop_delta_p"] > 0.1
        assert xai["original_b64"].startswith("data:image/png;base64,")
        assert xai["healthy_twin_b64"].startswith("data:image/png;base64,")

        # 6. Quantization Benchmark GET
        bench = client.get("/api/quantization/benchmark").json()
        assert len(bench["modes"]) == 3

        # 7. Longitudinal 4D
        l4d = client.post(
            "/api/longitudinal/compare",
            json={"t0_study_uid": mri_uid, "t1_study_uid": "1.2.826.0.1.3680043.2027.1002"},
        ).json()
        assert l4d["recist_class"] in ("CR", "PR", "SD", "PD")
        assert l4d["t0_slice_b64"].startswith("data:image/png;base64,")

        # 8. DICOM-SEG & Clinical PDF Exports
        dseg = client.post("/api/exports/dicom-seg", json={"study_uid": mri_uid}).json()
        r_dseg_file = client.get(dseg["download_url"])
        assert r_dseg_file.status_code == 200
        ds = pydicom.dcmread(str(EXPORTS_DIR / dseg["filename"]))
        assert ds.Modality == "SEG"

        pdf = client.post("/api/exports/clinical-pdf", json={"study_uid": mri_uid}).json()
        r_pdf_file = client.get(pdf["download_url"])
        assert r_pdf_file.status_code == 200 and r_pdf_file.content[:4] == b"%PDF"

        # 9. Copilot Chat & Voice API
        for q in (
            "Generate RANO/RECIST Summary",
            "Compare Surgery vs 60Gy Radiotherapy",
            "Audit Quantization Safety",
        ):
            chat = client.post("/api/copilot/chat", json={"prompt": q, "study_uid": mri_uid}).json()
            assert len(chat["tool_trace"]) >= 1
            assert len(chat["verified_facts"]) >= 1
            assert chat["hallucination_count"] == 0

        v_cmd = client.post("/api/voice/command", json={"transcript": "Apply radiotherapy 60 gray"}).json()
        assert v_cmd["matched"] is True and v_cmd["action"] == "apply_radiotherapy"
