"""
Global configuration for MedVision-Quant 2027 (Genesis Local Edition).
Strictly uses pathlib relative to repository root (zero hardcoded paths).
"""

from __future__ import annotations

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR: Path = BASE_DIR / "backend"
DATA_DIR: Path = BASE_DIR / "data"
SAMPLES_DIR: Path = DATA_DIR / "samples"
PACS_DIR: Path = DATA_DIR / "pacs"
PACS_STUDIES_DIR: Path = PACS_DIR / "studies"
PACS_DB_PATH: Path = PACS_DIR / "local_pacs.db"
EXPORTS_DIR: Path = DATA_DIR / "exports"
WEIGHTS_DIR: Path = DATA_DIR / "weights"
BENCHMARKS_DIR: Path = BASE_DIR / "benchmarks"
ADAPTIVE_BENCHMARK_PATH: Path = BENCHMARKS_DIR / "adaptive_benchmark.json"

# Hardware constraints: NVIDIA GTX 1650 (4 GB VRAM, Turing, NO Tensor Cores)
VRAM_HARD_LIMIT_MB: float = 3300.0  # Strictly < 3.3 GB
TOTAL_VRAM_MB_FALLBACK: float = 4096.0
DEFAULT_SW_ROI_SIZE: tuple[int, int, int] = (96, 96, 96)
DEFAULT_SW_BATCH_SIZE: int = 1
DEFAULT_SW_OVERLAP: float = 0.25

# 100% Offline local LLM endpoint (Ollama)
OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
OLLAMA_PREFERRED_MODELS: tuple[str, ...] = (
    "medgemma",
    "qwen2.5:3b",
    "llama3.2:3b",
)


def ensure_directories() -> None:
    """Create all required runtime directories if missing."""
    for folder in (
        DATA_DIR,
        SAMPLES_DIR,
        PACS_DIR,
        PACS_STUDIES_DIR,
        EXPORTS_DIR,
        WEIGHTS_DIR,
        BENCHMARKS_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)
