"""
One-command orchestrator rebuilding measured metrics, 300-DPI academic figures,
French Academic Report (.md, .pdf, .docx), and 14-slide 16:9 Presentation (.pptx, .pdf).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from academic import build_academic_report, build_presentation, collect_and_plot_metrics


def main() -> int:
    collect_and_plot_metrics.main()
    build_academic_report.main()
    build_presentation.main()
    print("[ACADEMIC] All MedVision-Quant 2027 academic deliverables generated cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
