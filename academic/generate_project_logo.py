"""Generate a crisp, transparent high-DPI custom logo for MedVision-Quant 2027."""

from __future__ import annotations

from pathlib import Path
from playwright.sync_api import sync_playwright

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
SVG_PATH = ASSETS_DIR / "logo_medvision_quant_2027.svg"
PNG_PATH = ASSETS_DIR / "logo_medvision_quant_2027.png"

SVG_CONTENT = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 135" width="540" height="135">
  <defs>
    <linearGradient id="navyGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#16324F"/>
      <stop offset="100%" stop-color="#0E7490"/>
    </linearGradient>
    <linearGradient id="tealGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0E7490"/>
      <stop offset="100%" stop-color="#0284C7"/>
    </linearGradient>
  </defs>

  <!-- Left Geometric Emblem: 3D Voxel Hexagon + Medical Reticle + Pulse -->
  <g transform="translate(18, 12)">
    <!-- Outer subtle hexagonal voxel frame -->
    <polygon points="56,6 102,31 102,81 56,106 10,81 10,31"
             fill="#F8FAFC" stroke="url(#navyGrad)" stroke-width="3.6" stroke-linejoin="round"/>
    <!-- Inner isometric axial slice plane -->
    <polygon points="56,21 88,39 88,73 56,91 24,73 24,39"
             fill="none" stroke="#94A3B8" stroke-width="1.3" stroke-dasharray="3 2.5"/>
    <!-- Precision crosshairs -->
    <line x1="56" y1="14" x2="56" y2="28" stroke="#0E7490" stroke-width="2" stroke-linecap="round"/>
    <line x1="56" y1="84" x2="56" y2="98" stroke="#0E7490" stroke-width="2" stroke-linecap="round"/>
    <line x1="18" y1="56" x2="29" y2="56" stroke="#0E7490" stroke-width="2" stroke-linecap="round"/>
    <line x1="83" y1="56" x2="94" y2="56" stroke="#0E7490" stroke-width="2" stroke-linecap="round"/>
    <!-- Central pulse / tumor quantification wave -->
    <polyline points="22,56 38,56 45,38 54,75 63,31 71,62 78,56 90,56"
              fill="none" stroke="url(#tealGrad)" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>
    <!-- Quantized corner nodes -->
    <circle cx="56" cy="6" r="3.4" fill="#16324F"/>
    <circle cx="102" cy="81" r="3.4" fill="#0E7490"/>
    <circle cx="10" cy="81" r="3.4" fill="#0E7490"/>
  </g>

  <!-- Vertical separator -->
  <line x1="142" y1="24" x2="142" y2="111" stroke="#CBD5E1" stroke-width="1.8"/>

  <!-- Wordmark -->
  <text x="160" y="61" font-family="Georgia, 'Times New Roman', serif" font-size="34" font-weight="700" fill="#16324F" letter-spacing="-0.4">
    MedVision<tspan fill="#0E7490">-Quant</tspan>
  </text>

  <!-- Year Pill + Subtitle -->
  <rect x="160" y="75" width="58" height="24" rx="4" fill="#16324F"/>
  <text x="189" y="92" text-anchor="middle" font-family="'Segoe UI', Arial, sans-serif" font-size="13.5" font-weight="700" fill="#FFFFFF" letter-spacing="1.2">
    2027
  </text>
  <text x="230" y="91" font-family="'Segoe UI', Arial, sans-serif" font-size="11.2" font-weight="600" fill="#475569" letter-spacing="1.1">
    IMAGERIE MULTI-MODALE &amp; JUMEAU 4D
  </text>
</svg>
"""


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    SVG_PATH.write_text(SVG_CONTENT, encoding="utf-8")

    html = f"""<!DOCTYPE html>
<html><body style="margin:0;padding:0;background:transparent;">
{SVG_CONTENT}
</body></html>"""

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 540, "height": 135}, device_scale_factor=3)
        page.set_content(html)
        page.locator("svg").screenshot(path=str(PNG_PATH), omit_background=True)
        browser.close()

    print(f"[LOGO] Generated {SVG_PATH} and {PNG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
