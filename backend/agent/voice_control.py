"""
100% Offline Sterile Operating Room Voice Control:
- Deterministic clinical intent parser supporting all workstation voice commands
- Offline audio transcription via `faster-whisper` (`tiny`/`base` INT8 on CPU)
  when local model cache is available, plus instant transcript intent dispatch for
  browser Web Speech API.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

_WHISPER_MODEL: Any = None


def parse_voice_intent(transcript: str) -> dict[str, Any]:
    """
    Deterministic clinical intent parser mapping spoken OR commands to exact workstation actions.
    """
    raw = (transcript or "").strip()
    text = raw.lower()
    text = re.sub(r"[^\w\s.\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return {"matched": False, "action": "unknown", "params": {}, "transcript": raw, "confirmation": "Empty command."}

    # 1. Segment tumor / lesion
    if any(k in text for k in ("segment", "detect tumor", "find tumor", "run segmentation")):
        return {
            "matched": True,
            "action": "segment_tumor",
            "params": {"mode": "adaptive"},
            "transcript": raw,
            "confirmation": "Running Adaptive Dual-Pass (INT8 -> FP32) tumor segmentation.",
        }

    # 2. Simulate N months on 4D Digital Twin
    m_sim = re.search(r"(?:simulate|forecast|predict|digital twin).*?(\d+)\s*(?:month|months|m)\b", text)
    if m_sim or "simulate" in text or "digital twin" in text:
        months = int(m_sim.group(1)) if m_sim else 6
        months = min(12, max(0, int(round(months / 3.0) * 3)))
        return {
            "matched": True,
            "action": "simulate_digital_twin",
            "params": {"horizon_months": months, "therapy_mode": "natural_history"},
            "transcript": raw,
            "confirmation": f"Simulating 4D Digital Twin forecast to T+{months} months.",
        }

    # 3. Apply radiotherapy X gray
    if "radiotherapy" in text or "radiation" in text or "gray" in text or "gy" in text:
        m_gy = re.search(r"(\d+(?:\.\d+)?)\s*(?:gray|grays|gy)\b", text)
        dose = float(m_gy.group(1)) if m_gy else 60.0
        dose = float(min(70.0, max(0.0, dose)))
        return {
            "matched": True,
            "action": "apply_radiotherapy",
            "params": {"therapy_mode": "radiotherapy", "total_dose_gy": dose},
            "transcript": raw,
            "confirmation": f"Applying Linear-Quadratic radiotherapy ({dose:.0f} Gy) in Digital Twin Studio.",
        }

    # 4. Apply surgical resection
    if "resection" in text or "surgery" in text or "resect" in text:
        m_mm = re.search(r"(\d+(?:\.\d+)?)\s*mm\b", text)
        margin = float(m_mm.group(1)) if m_mm else 5.0
        margin = float(min(15.0, max(0.0, margin)))
        return {
            "matched": True,
            "action": "apply_resection",
            "params": {"therapy_mode": "resection", "resection_margin_mm": margin},
            "transcript": raw,
            "confirmation": f"Applying surgical resection ({margin:.0f} mm margin) in Digital Twin Studio.",
        }

    # 5. Show Healthy Twin Counterfactual XAI
    if "healthy twin" in text or "counterfactual" in text or "conformal" in text:
        return {
            "matched": True,
            "action": "show_healthy_twin",
            "params": {},
            "transcript": raw,
            "confirmation": "Opening Counterfactual Healthy Twin XAI & Conformal Uncertainty Rings.",
        }

    # 6. Switch HU window preset (Bone, Brain, Lung, Soft Tissue)
    if "window" in text or any(w in text for w in ("bone", "lung", "brain", "soft tissue")):
        preset = "brain"
        if "bone" in text:
            preset = "bone"
        elif "lung" in text:
            preset = "lung"
        elif "soft" in text:
            preset = "soft_tissue"
        return {
            "matched": True,
            "action": "set_window",
            "params": {"preset": preset},
            "transcript": raw,
            "confirmation": f"Switching MPR diagnostic viewport to {preset.replace('_', ' ').title()} window.",
        }

    # 7. Run quantization benchmark
    if "benchmark" in text or "quantization" in text or "adaptive" in text:
        return {
            "matched": True,
            "action": "run_benchmark",
            "params": {},
            "transcript": raw,
            "confirmation": "Launching live GTX 1650 vs CPU INT8 3-way quantization benchmark.",
        }

    # 8. Export 3D STL
    if "stl" in text or "3d mesh" in text or "export mesh" in text:
        return {
            "matched": True,
            "action": "export_stl",
            "params": {},
            "transcript": raw,
            "confirmation": "Extracting smoothed 3D Marching Cubes mesh and exporting .STL.",
        }

    # 9. Generate Clinical PDF
    if "pdf" in text or "report" in text:
        return {
            "matched": True,
            "action": "export_pdf",
            "params": {},
            "transcript": raw,
            "confirmation": "Generating verified offline Clinical PDF Report.",
        }

    # 10. Longitudinal T0 vs T1 Comparator
    if "longitudinal" in text or "compare" in text or "recist" in text:
        return {
            "matched": True,
            "action": "compare_4d",
            "params": {},
            "transcript": raw,
            "confirmation": "Opening 4D Longitudinal T0 vs T1 RECIST 1.1 Comparator.",
        }

    return {
        "matched": False,
        "action": "unknown",
        "params": {},
        "transcript": raw,
        "confirmation": f"Unrecognized sterile voice command: '{raw}'.",
    }


def transcribe_audio_offline(audio_bytes: bytes, suffix: str = ".wav") -> dict[str, Any]:
    """
    Transcribe local audio buffer 100% offline using `faster-whisper` INT8 on CPU,
    then parse the clinical command intent.
    """
    global _WHISPER_MODEL
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        return {
            "ok": False,
            "error": f"faster-whisper unavailable: {exc}",
            "transcript": "",
            "intent": parse_voice_intent(""),
        }

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = Path(tmp.name)

    try:
        if _WHISPER_MODEL is None:
            # Strict offline check first (local_files_only=True so we never stall on missing network)
            try:
                _WHISPER_MODEL = WhisperModel("tiny.en", device="cpu", compute_type="int8", local_files_only=True)
            except Exception:
                _WHISPER_MODEL = WhisperModel("tiny", device="cpu", compute_type="int8", local_files_only=True)

        segments, info = _WHISPER_MODEL.transcribe(str(tmp_path), beam_size=1, vad_filter=True)
        transcript = " ".join(seg.text.strip() for seg in segments).strip()
        intent = parse_voice_intent(transcript)
        return {
            "ok": True,
            "engine": "faster-whisper (CPU INT8)",
            "language": getattr(info, "language", "en"),
            "transcript": transcript,
            "intent": intent,
        }
    except Exception as exc:
        return {
            "ok": False,
            "engine": "faster-whisper (CPU INT8)",
            "error": f"Local Whisper weights not cached offline ({exc}); use browser Web Speech API or cache tiny.en locally.",
            "transcript": "",
            "intent": parse_voice_intent(""),
        }
    finally:
        tmp_path.unlink(missing_ok=True)
