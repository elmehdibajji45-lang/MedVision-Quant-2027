"""
Build a 14-slide 16:9 French Project Defense Presentation (.pptx + matching 16:9 PDF)
for MedVision-Quant 2027 authored by El Mehdi BAJJI, embedding SupTech Sante Essaouira
and UIB logos, real measured benchmarks/PDE/XAI metrics, 300-DPI figures, and UI screenshots.
"""

from __future__ import annotations

import html as html_lib
import json
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ACADEMIC_DIR = ROOT_DIR / "academic"
ASSETS_DIR = ACADEMIC_DIR / "assets"
FIGURES_DIR = ACADEMIC_DIR / "figures"
METRICS_PATH = ACADEMIC_DIR / "measured_metrics.json"

LOGO_SUPTECH = ASSETS_DIR / "logo_suptech_sante.png"
LOGO_UIB = ASSETS_DIR / "logo_uib.png"

OUT_PPTX = ACADEMIC_DIR / "MedVision_Quant_2027_Presentation_BAJJI.pptx"
OUT_SLIDES_PDF = ACADEMIC_DIR / "MedVision_Quant_2027_Presentation_BAJJI.pdf"

import fitz
from PIL import Image
from playwright.sync_api import sync_playwright
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Palette (Navy / Teal / Slate / Emerald / Amber)
NAVY = RGBColor(0x1F, 0x4E, 0x79)
DARK = RGBColor(0x0F, 0x17, 0x2A)
TEAL = RGBColor(0x0E, 0x74, 0x90)
EMERALD = RGBColor(0x04, 0x78, 0x57)
AMBER = RGBColor(0xB4, 0x53, 0x09)
CRIMSON = RGBColor(0xBE, 0x12, 0x3C)
VIOLET = RGBColor(0x6D, 0x28, 0xD9)
SLATE_BG = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
TEXT = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.500)


def _fit_image_box(slide, img_path: Path, left_in: float, top_in: float, max_w_in: float, max_h_in: float) -> None:
    if not img_path.exists():
        return
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / max(ih, 1)
    w, h = max_w_in, max_w_in / ratio
    if h > max_h_in:
        h = max_h_in
        w = h * ratio
    x = left_in + (max_w_in - w) / 2.0
    y = top_in + (max_h_in - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_card(slide, left_in: float, top_in: float, w_in: float, h_in: float, accent: RGBColor = TEAL, bg: RGBColor = WHITE):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left_in), Inches(top_in), Inches(w_in), Inches(h_in))
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = bg
    card.line.color.rgb = BORDER
    card.line.width = Pt(1.0)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left_in), Inches(top_in), Inches(w_in), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    return card


def _add_bullets(slide, left_in: float, top_in: float, w_in: float, h_in: float, items: list[tuple[str, str]], font_pt: int = 12) -> None:
    tb = slide.shapes.add_textbox(Inches(left_in), Inches(top_in), Inches(w_in), Inches(h_in))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(6)
        r0 = p.add_run()
        r0.text = "▸ "
        r0.font.bold = True
        r0.font.size = Pt(font_pt)
        r0.font.color.rgb = TEAL
        if lead:
            r1 = p.add_run()
            r1.text = f"{lead} : "
            r1.font.bold = True
            r1.font.size = Pt(font_pt)
            r1.font.color.rgb = DARK
        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(font_pt)
        r2.font.color.rgb = TEXT


def _add_kpi_box(slide, left_in: float, top_in: float, w_in: float, h_in: float, val: str, lbl: str, accent: RGBColor) -> None:
    _add_card(slide, left_in, top_in, w_in, h_in, accent=accent)
    tb = slide.shapes.add_textbox(Inches(left_in + 0.08), Inches(top_in + 0.10), Inches(w_in - 0.16), Inches(h_in - 0.14))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = val
    r1.font.name = "Consolas"
    r1.font.bold = True
    r1.font.size = Pt(20)
    r1.font.color.rgb = accent
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(2)
    r2 = p2.add_run()
    r2.text = lbl
    r2.font.size = Pt(9.5)
    r2.font.color.rgb = MUTED


def _add_table(slide, left_in: float, top_in: float, w_in: float, h_in: float, rows: list[list[str]], font_pt: int = 10) -> None:
    nrows = len(rows)
    ncols = len(rows[0])
    tbl_shape = slide.shapes.add_table(nrows, ncols, Inches(left_in), Inches(top_in), Inches(w_in), Inches(h_in))
    tbl = tbl_shape.table
    for r_i, row in enumerate(rows):
        for c_i, val in enumerate(row):
            cell = tbl.cell(r_i, c_i)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r_i == 0 else (WHITE if r_i % 2 == 1 else RGBColor(0xF1, 0xF5, 0xF9))
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = val
            run.font.size = Pt(font_pt)
            run.font.bold = (r_i == 0 or c_i == 0)
            run.font.color.rgb = WHITE if r_i == 0 else DARK


def _add_chrome(slide, title: str, subtitle: str, page_num: int, total_pages: int = 14) -> None:
    _set_bg(slide, SLATE_BG)
    # Crisp white top band so SupTech & UIB logos always sit on pure white
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(0.88))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = WHITE
    hdr.line.fill.background()

    accent_line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.88), SLIDE_W, Inches(0.05))
    accent_line.fill.solid()
    accent_line.fill.fore_color.rgb = TEAL
    accent_line.line.fill.background()

    # Compact school logos (left = SupTech Sante, right = UIB)
    _fit_image_box(slide, LOGO_SUPTECH, 0.28, 0.14, 1.35, 0.58)
    _fit_image_box(slide, LOGO_UIB, 11.48, 0.16, 1.55, 0.54)

    tb = slide.shapes.add_textbox(Inches(1.78), Inches(0.08), Inches(9.55), Inches(0.74))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = title
    r1.font.bold = True
    r1.font.size = Pt(18.5)
    r1.font.color.rgb = NAVY
    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = subtitle
    r2.font.size = Pt(10.5)
    r2.font.color.rgb = TEAL

    # Footer
    ftr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(7.14), SLIDE_W, Inches(0.36))
    ftr.fill.solid()
    ftr.fill.fore_color.rgb = DARK
    ftr.line.fill.background()
    ftb = slide.shapes.add_textbox(Inches(0.35), Inches(7.17), Inches(12.6), Inches(0.28))
    fp = ftb.text_frame.paragraphs[0]
    fr1 = fp.add_run()
    fr1.text = f"SupTech Santé Essaouira & UIB  |  GDIAS 2 (2026–2027)  |  MedVision-Quant 2027 — El Mehdi BAJJI"
    fr1.font.size = Pt(9.0)
    fr1.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    ftb_r = slide.shapes.add_textbox(Inches(11.6), Inches(7.17), Inches(1.4), Inches(0.28))
    fp_r = ftb_r.text_frame.paragraphs[0]
    fp_r.alignment = PP_ALIGN.RIGHT
    fr2 = fp_r.add_run()
    fr2.text = f"{page_num} / {total_pages}"
    fr2.font.bold = True
    fr2.font.size = Pt(9.5)
    fr2.font.color.rgb = RGBColor(0x38, 0xBD, 0xF8)


def build_pptx(m: dict) -> None:
    tel = m["telemetry"]
    bench = m["quantization_benchmark"]
    modes = {x["id"]: x for x in bench["modes"]}
    kpis = bench["kpis"]
    fp32, int8, dual = modes["full_fp32"], modes["pure_int8"], modes["adaptive_dual_pass"]
    mri = m["multimodal"]["mri_t0"]
    ct = m["multimodal"]["ct_cranial"]
    cxr = m["multimodal"]["cxr_thorax"]
    pde = m["digital_twin_pde"]
    x3 = m["counterfactual_xai"]["mri_3d"]
    x2 = m["counterfactual_xai"]["cxr_2d"]
    lg = m["longitudinal_4d"]
    cv = m["copilot_voice"]

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]
    total = 14

    # -----------------------------------------------------------------------
    # SLIDE 1 — Cover Slide (Light crisp top logo band + Deep Obsidian main)
    # -----------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, DARK)
    top_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(1.28))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = WHITE
    top_bar.line.fill.background()
    rule = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.28), SLIDE_W, Inches(0.06))
    rule.fill.solid()
    rule.fill.fore_color.rgb = RGBColor(0x06, 0xB6, 0xD4)
    rule.line.fill.background()

    _fit_image_box(s1, LOGO_SUPTECH, 0.45, 0.16, 2.30, 0.96)
    _fit_image_box(s1, LOGO_UIB, 10.25, 0.22, 2.65, 0.85)

    tb_inst = s1.shapes.add_textbox(Inches(2.90), Inches(0.18), Inches(7.20), Inches(0.95))
    tf_i = tb_inst.text_frame
    tf_i.word_wrap = True
    pi = tf_i.paragraphs[0]
    pi.alignment = PP_ALIGN.CENTER
    ri = pi.add_run()
    ri.text = "SupTech Santé Essaouira & Université Internationale Bleue (UIB)\nCycle Ingénieur 2ème Année — Filière GDIAS 2 — 2026–2027"
    ri.font.bold = True
    ri.font.size = Pt(12.5)
    ri.font.color.rgb = NAVY

    tb_main = s1.shapes.add_textbox(Inches(0.8), Inches(1.75), Inches(11.73), Inches(2.5))
    tf_m = tb_main.text_frame
    tf_m.word_wrap = True
    pm0 = tf_m.paragraphs[0]
    pm0.alignment = PP_ALIGN.CENTER
    rm0 = pm0.add_run()
    rm0.text = "SOUTENANCE DE PROJET D'INGÉNIERIE BIOMÉDICALE"
    rm0.font.bold = True
    rm0.font.size = Pt(12)
    rm0.font.color.rgb = RGBColor(0x38, 0xBD, 0xF8)

    pm1 = tf_m.add_paragraph()
    pm1.alignment = PP_ALIGN.CENTER
    pm1.space_before = Pt(10)
    rm1 = pm1.add_run()
    rm1.text = "MedVision-Quant 2027 (Genesis Local Edition)"
    rm1.font.bold = True
    rm1.font.size = Pt(34)
    rm1.font.color.rgb = WHITE

    pm2 = tf_m.add_paragraph()
    pm2.alignment = PP_ALIGN.CENTER
    pm2.space_before = Pt(10)
    rm2 = pm2.add_run()
    rm2.text = (
        "Station Clinique 100 % Hors-Ligne d'Imagerie Multi-Modale, Jumeau Numérique Oncologique 4D (EDP),\n"
        "IA Explicable Contrefactuelle & Quantification Edge GPU (NVIDIA GTX 1650 Ti — 4 Go VRAM)"
    )
    rm2.font.size = Pt(14)
    rm2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    _add_kpi_box(s1, 0.80, 4.35, 2.75, 1.15, f"{kpis['speedup_vs_fp32']:.2f}×", "Accélération Dual-Pass", RGBColor(0x06, 0xB6, 0xD4))
    _add_kpi_box(s1, 3.80, 4.35, 2.75, 1.15, f"−{kpis['vram_saved_pct']:.1f}%", "Économie VRAM CUDA", VIOLET)
    _add_kpi_box(s1, 6.80, 4.35, 2.75, 1.15, f"−{x3['causal_drop_delta_p']*100:.1f}%", "Chute Causale ΔP XAI", EMERALD)
    _add_kpi_box(s1, 9.80, 4.35, 2.75, 1.15, "13 / 13", "Tests Pytest + E2E OK", TEAL)

    tb_auth = s1.shapes.add_textbox(Inches(0.8), Inches(6.05), Inches(11.73), Inches(0.95))
    tf_a = tb_auth.text_frame
    pa = tf_a.paragraphs[0]
    pa.alignment = PP_ALIGN.CENTER
    ra1 = pa.add_run()
    ra1.text = "Réalisé par : El Mehdi BAJJI"
    ra1.font.bold = True
    ra1.font.size = Pt(16)
    ra1.font.color.rgb = WHITE
    pa2 = tf_a.add_paragraph()
    pa2.alignment = PP_ALIGN.CENTER
    ra2 = pa2.add_run()
    ra2.text = f"Matériel vérifié : {tel['device_name']} (4 Go VRAM) • {tel['ram_total_gb']:.1f} Go RAM • Windows 11 • Zéro Cloud & Zéro Docker"
    ra2.font.size = Pt(11)
    ra2.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

    # -----------------------------------------------------------------------
    # SLIDE 2 — 1. Contexte Médical & Problématique
    # -----------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    _add_chrome(s2, "1. Contexte Médical & Problématique (Clinique + Matérielle)", "Souveraineté 100 % hors-ligne sur NVIDIA GTX 1650 Ti (4 Go VRAM Turing)", 2, total)
    _add_card(s2, 0.45, 1.15, 6.05, 5.72, accent=AMBER)
    tb = s2.shapes.add_textbox(Inches(0.65), Inches(1.30), Inches(5.65), Inches(0.4))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text = "Besoins Cliniques & Verrous Matériels"
    r.font.bold = True; r.font.size = Pt(14); r.font.color.rgb = NAVY
    _add_bullets(s2, 0.65, 1.80, 5.65, 4.90, [
        ("Limites de l'Analyse Statique", "L'IRM seule masque l'infiltration microscopique du gliome et n'estime ni RECIST 1.1 ni réponse thérapeutique."),
        ("Souveraineté Hospitalière", r"Zéro cloud, zéro API externe et zéro Docker obligatoire (lancement natif .\scripts\dev.ps1)."),
        ("Architecture Turing (GTX 1650 Ti)", "Absence de Tensor Cores → interdiction stricte de torch.bfloat16 ; garde-fou < 3 300 Mo VRAM."),
        ("Valorisation des 32 Go RAM", "Exploitée pour l'EDP 4D, ONNX INT8 CPU, recalage SimpleITK et déchargement des poids GPU."),
    ], font_pt=12)

    _add_card(s2, 6.80, 1.15, 6.08, 5.72, accent=NAVY)
    tb2 = s2.shapes.add_textbox(Inches(7.0), Inches(1.30), Inches(5.65), Inches(0.4))
    r2 = tb2.text_frame.paragraphs[0].add_run()
    r2.text = "Réponse Technique : MedVision-Quant 2027"
    r2.font.bold = True; r2.font.size = Pt(14); r2.font.color.rgb = NAVY
    _add_bullets(s2, 7.0, 1.80, 5.65, 4.90, [
        ("Exclusion Mutuelle CUDA", "Un seul modèle PyTorch actif sur GPU à la fois ; offload RAM + gc.collect() + empty_cache()."),
        ("Dual-Pass INT8 → FP32", "Éclaireur CPU ONNX 39 Ko puis zoom chirurgical MONAI (96×96×96, overlap 0.25) sur GPU."),
        ("PACS Local SQLite + DICOMweb", "Routes QIDO/STOW/WADO-RS natives + purge automatique de 22 balises PHI (RGPD/HIPAA)."),
        ("Station Unifiée 5 Espaces", "MPR/3D Three.js, Jumeau Numérique 4D, Healthy Twin XAI, Quantization Lab et Suivi RECIST."),
    ], font_pt=12)

    # -----------------------------------------------------------------------
    # SLIDE 3 — 2. Données Utilisées (Sources, Volume & Prétraitement)
    # -----------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    _add_chrome(s3, "2. Données Utilisées — Sources, Volume & Prétraitement", "AUCUN dataset envoyé dans l'archive .zip — sources officielles & chaîne Imaging Enhancing", 3, total)
    _add_table(s3, 0.45, 1.12, 12.43, 3.05, [
        ["Modalité / Organe", "Source Officielle (Non redistribuée)", "Effectif & Dimensions", "Prétraitement (Imaging Enhancing)"],
        ["IRM Cérébrale (T0/T1/Unseen)", "Référentiel BraTS (MICCAI) + Fantômes calibrés (seed 2027/4042)", "3 vol. 3D (128×160×160, 1 mm)", "Auto [P1 ; P99,5], Z-score [-3 ; 5], atlas 5 tissus"],
        ["CT Crânien & Fémur 3D", "TCIA (Cancer Imaging Archive) + Fantômes Hounsfield", "2 vol. 3D (128³, 1 mm) + .dcm", "Calibration HU (intercept −1024), fenêtre Bone 400/1800"],
        ["Poumon & Os Réels", "NLM NIH Montgomery CXR (138 PA) + DICOM clinique RG3_UNCR", "512×512 PNG + 1760×1760 DICOM", "Inversion MONOCHROME1 auto, 22 tags PHI purgés, 224²"],
        ["Corps Entier PET 18F-FDG", "Standard AutoPET (TCIA FDG-PET/CT) — Modality PT", "1 vol. 3D (128×96×96, 4 mm)", "RescaleSlope 0,001 → SUV (SUVmax 14,53), gradient + ONNX"],
    ], font_pt=9.5)

    _add_card(s3, 0.45, 4.35, 12.43, 2.52, accent=TEAL)
    t3b = s3.shapes.add_textbox(Inches(0.65), Inches(4.48), Inches(12.0), Inches(0.35))
    r3b = t3b.text_frame.paragraphs[0].add_run()
    r3b.text = "Justifications du Pipeline de Préparation & Reproductibilité Locale"
    r3b.font.bold = True; r3b.font.size = Pt(13); r3b.font.color.rgb = TEAL
    _add_bullets(s3, 0.65, 4.86, 12.0, 1.95, [
        ("Calibration Physique Exacte", "Extraction systématique des espacements réels (sz, sy, sx en mm) pour rendre volumes (cm³) et RECIST 1.1 (mm) fiables."),
        ("Anonymisation & Conformité", "Pseudonymisation SHA-256 (PatientID → ANON-...) et suppression des private tags dès l'ingestion PACS SQLite."),
        ("Reproductibilité 100 % Autonome", "Les fantômes d'entraînement et de test sont régénérés localement par scripts/setup.ps1 et generate_multiorgan_test_cases.py."),
    ], font_pt=11)

    # -----------------------------------------------------------------------
    # SLIDE 4 — 3. Méthodes (a) : Architecture Globale & Noyau Multi-Modal
    # -----------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    _add_chrome(s4, "3. Méthodes (a) — Architecture Hors-Ligne & Chaîne Multi-Modale", "Couplage FastAPI, VRAMManager, SimpleITK, Radiomique physique & Three.js", 4, total)
    _add_card(s4, 0.45, 1.15, 7.65, 5.75, accent=NAVY)
    _fit_image_box(s4, FIGURES_DIR / "fig1_architecture_offline.png", 0.57, 1.27, 7.41, 5.50)

    _add_card(s4, 8.28, 1.15, 4.60, 5.75, accent=TEAL)
    t4b = s4.shapes.add_textbox(Inches(8.48), Inches(1.30), Inches(4.20), Inches(0.4))
    r4b = t4b.text_frame.paragraphs[0].add_run()
    r4b.text = "Justifications Techniques Clés"
    r4b.font.bold = True; r4b.font.size = Pt(13.5); r4b.font.color.rgb = NAVY
    _add_bullets(s4, 8.48, 1.78, 4.20, 4.95, [
        ("Moteurs Spécialisés", "MONAI UNet 3D (IRM), CTBoneRefiner3D (CT), ResNet-18 + Grad-CAM++ (CXR) et PromptSegNet2D (ONNX)."),
        ("Radiomique sans C++", "Volume cm³, RECIST 1.1 (ConvexHull), sphéricité et 6 descripteurs GLCM en pur NumPy/SciPy (compatible Win11)."),
        ("Maillage Taubin", "Marching Cubes + lissage Taubin (λ=0,45, ν=−0,47) préservant le volume lors de l'export .STL/.OBJ."),
        ("Recalage 4D SimpleITK", "Rigid + Affine (Mattes MI) entre T0 et T1 avant soustraction voxel à voxel."),
    ], font_pt=10.8)

    # -----------------------------------------------------------------------
    # SLIDE 5 — 3. Méthodes (b) : Quantification Adaptative Dual-Pass
    # -----------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    _add_chrome(s5, "3. Méthodes (b) — Quantification Adaptative Dual-Pass (INT8 → FP32)", "Transformer la contrainte de 4 Go VRAM en pipeline hiérarchique rapide", 5, total)
    _add_card(s5, 0.45, 1.18, 5.95, 3.65, accent=TEAL)
    t5 = s5.shapes.add_textbox(Inches(0.65), Inches(1.34), Inches(5.55), Inches(0.4))
    rt5 = t5.text_frame.paragraphs[0].add_run()
    rt5.text = "Passe 1 : Éclaireur Grossier CPU ONNX INT8"
    rt5.font.bold = True; rt5.font.size = Pt(14); rt5.font.color.rgb = TEAL
    _add_bullets(s5, 0.65, 1.85, 5.55, 2.85, [
        ("Architecture 2.5D Multi-Coupes", "Scout25DUNet sur grille 24×32×32 quantifiée dynamiquement en QInt8."),
        ("Empreinte Minimale", f"{int8['model_size_mb']*1024:.1f} Ko sur disque et 0,00 Mo de VRAM CUDA consommée."),
        ("Localisation ROI", f"Détecte la boîte tumorale en {dual['pass1_int8_ms']:.2f} ms (aucune perte sur fond sain)."),
    ], font_pt=12)

    _add_card(s5, 6.90, 1.18, 5.98, 3.65, accent=VIOLET)
    t5b = s5.shapes.add_textbox(Inches(7.10), Inches(1.34), Inches(5.58), Inches(0.4))
    rt5b = t5b.text_frame.paragraphs[0].add_run()
    rt5b.text = "Passe 2 : Zoom Chirurgical GTX 1650 Ti FP32"
    rt5b.font.bold = True; rt5b.font.size = Pt(14); rt5b.font.color.rgb = VIOLET
    _add_bullets(s5, 7.10, 1.85, 5.58, 2.85, [
        ("Recadrage 96 × 96 × 96", f"Cible uniquement la ROI détectée ({dual['roi_bounds']}) au lieu de 8 fenêtres."),
        ("Précision FP32 Pure", f"Exécutée en {dual['pass2_fp32_ms']:.2f} ms sur cuda:0 sans bfloat16."),
        ("Fidélité Augmentée", f"Dice {dual['dice']:.4f} ({kpis['dice_retention_pct']:.1f} %) et NSD@2mm {dual['nsd_2mm']:.4f}."),
    ], font_pt=12)

    _add_card(s5, 0.45, 5.05, 12.43, 1.85, accent=AMBER, bg=RGBColor(0xFF, 0xFB, 0xEB))
    tb5c = s5.shapes.add_textbox(Inches(0.70), Inches(5.22), Inches(11.9), Inches(1.55))
    tf5c = tb5c.text_frame; tf5c.word_wrap = True
    p5c = tf5c.paragraphs[0]
    r5a = p5c.add_run(); r5a.text = "Enseignement Expérimental Clé : "; r5a.font.bold = True; r5a.font.size = Pt(13); r5a.font.color.rgb = AMBER
    r5b = p5c.add_run()
    r5b.text = (
        f"La quantification statique QDQ sur couches Conv3d/Upsample 3D provoque un effondrement du Dice (0,00). "
        f"La formulation 2.5D dynamique (QuantType.QInt8) préserve un Dice éclaireur de {int8['dice']:.4f} et NSD@2mm de {int8['nsd_2mm']:.4f} "
        f"tout en divisant par ~120 la taille modèle ({fp32['model_size_mb']:.2f} Mo → {int8['model_size_mb']*1024:.1f} Ko)."
    )
    r5b.font.size = Pt(12); r5b.font.color.rgb = TEXT

    # -----------------------------------------------------------------------
    # SLIDE 6 — 3. Méthodes (c) : Jumeau Numérique, XAI & Copilote
    # -----------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    _add_chrome(s6, "3. Méthodes (c) — Jumeau 4D (EDP), XAI Contrefactuel & Copilote Vérifié", "Modélisation biophysique CPU, preuve causale et sécurité clinique anti-hallucination", 6, total)
    _add_card(s6, 0.45, 1.15, 4.00, 5.72, accent=VIOLET)
    eq6 = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.60), Inches(1.32), Inches(3.70), Inches(0.62))
    eq6.fill.solid(); eq6.fill.fore_color.rgb = DARK; eq6.line.color.rgb = VIOLET
    ep6 = eq6.text_frame.paragraphs[0]; ep6.alignment = PP_ALIGN.CENTER
    er6 = ep6.add_run(); er6.text = "∂c/∂t = ∇·(D(x)∇c) + ρc(1−c) − Tc"
    er6.font.name = "Consolas"; er6.font.bold = True; er6.font.size = Pt(11); er6.font.color.rgb = RGBColor(0xE9, 0xD5, 0xFF)
    _add_bullets(s6, 0.60, 2.08, 3.70, 4.65, [
        ("EDP Fisher–Kolmogorov", "Résolution 3D CPU en < 4,1 s avec anisotropie D(x) Substance Blanche/Grise."),
        ("Conditions de Neumann", "Flux nul n·(D∇c)=0 strict aux parois Crâne & ventricules LCR."),
        ("Thérapies « What-If »", "Chirurgie (0–15 mm) + Radiothérapie LQ (0–70 Gy, α/β=10 Gy) sur 12 mois."),
    ], font_pt=11)

    _add_card(s6, 4.66, 1.15, 4.00, 5.72, accent=EMERALD)
    t6b = s6.shapes.add_textbox(Inches(4.82), Inches(1.32), Inches(3.68), Inches(0.4))
    r6b = t6b.text_frame.paragraphs[0].add_run(); r6b.text = "XAI Contrefactuel & Conformal"
    r6b.font.bold = True; r6b.font.size = Pt(13.5); r6b.font.color.rgb = EMERALD
    _add_bullets(s6, 4.82, 1.85, 3.68, 4.85, [
        ("Jumeau Sain Contrefactuel", "Inpainting harmonique guidé par l'hémisphère sain puis ré-évaluation IA."),
        ("Preuve Causale ΔP", "Mesure exacte de la chute P(Pathologie) entre Original et Jumeau Sain."),
        ("Incertitude Conformelle 95 %", "MC-TTA calibrant 3 zones concentriques (Cœur ≥95 %, Marge, Enveloppe sûre)."),
    ], font_pt=11)

    _add_card(s6, 8.88, 1.15, 4.00, 5.72, accent=CRIMSON)
    t6c = s6.shapes.add_textbox(Inches(9.04), Inches(1.32), Inches(3.68), Inches(0.4))
    r6c = t6c.text_frame.paragraphs[0].add_run(); r6c.text = "Copilote & Voix Stérile OR"
    r6c.font.bold = True; r6c.font.size = Pt(13.5); r6c.font.color.rgb = CRIMSON
    _add_bullets(s6, 9.04, 1.85, 3.68, 4.85, [
        ("Ollama Local + Repli", "Appels directs aux moteurs radiomics_engine et digital_twin_pde sans cloud."),
        ("Vérificateur Chiffré", "Audit déterministe de chaque chiffre (cm³, mm, %, TTP) avec badges vérifiés."),
        ("Voix Mains Libres OR", f"faster-whisper INT8 CPU + Web Speech : {cv['voice_commands_recognized']}/{cv['voice_commands_tested']} commandes validées."),
    ], font_pt=11)

    # -----------------------------------------------------------------------
    # SLIDE 7 — 4. Démonstration Live (a) : Station MPR 3D, CT/CXR & Copilote
    # -----------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    _add_chrome(s7, "4. Démonstration (a) — Station MPR/3D, Multi-Modal & Copilote", "Captures live sur GTX 1650 Ti : basculement IRM/CT/Radio + Copilote vérifié", 7, total)
    _add_card(s7, 0.45, 1.12, 8.20, 5.76, accent=TEAL)
    t7a = s7.shapes.add_textbox(Inches(0.62), Inches(1.22), Inches(7.90), Inches(0.32))
    r7a = t7a.text_frame.paragraphs[0].add_run()
    r7a.text = f"Espace 1 (IRM T0) : {mri['radiomics']['volume_cm3']:.2f} cm³ • {mri['mesh_faces']} faces STL • {mri['peak_vram_mb']:.1f} Mo VRAM"
    r7a.font.bold = True; r7a.font.size = Pt(10.5); r7a.font.color.rgb = NAVY
    _fit_image_box(s7, FIGURES_DIR / "ui_workspace1_mpr_3d.png", 0.55, 1.56, 8.00, 5.20)

    _add_card(s7, 8.83, 1.12, 4.05, 5.76, accent=CRIMSON)
    t7b = s7.shapes.add_textbox(Inches(8.98), Inches(1.22), Inches(3.75), Inches(0.32))
    r7b = t7b.text_frame.paragraphs[0].add_run()
    r7b.text = "Copilote Vérifié + CT & CXR"
    r7b.font.bold = True; r7b.font.size = Pt(10.5); r7b.font.color.rgb = CRIMSON
    _fit_image_box(s7, FIGURES_DIR / "ui_copilot_drawer.png", 8.93, 1.56, 3.85, 3.20)
    _fit_image_box(s7, FIGURES_DIR / "ui_workspace1_ct_bone.png", 8.93, 4.86, 1.88, 1.88)
    _fit_image_box(s7, FIGURES_DIR / "ui_workspace1_cxr_gradcam.png", 10.90, 4.86, 1.88, 1.88)

    # -----------------------------------------------------------------------
    # SLIDE 8 — 4. Démonstration Live (b) : Jumeau 4D, XAI & Suivi 4D
    # -----------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    _add_chrome(s8, "4. Démonstration (b) — Jumeau 4D, Healthy Twin XAI & RECIST", "Espaces interactifs 2, 3 et 5 : prédiction 12 mois, rideau Healthy Twin et RECIST 1.1", 8, total)
    _add_card(s8, 0.45, 1.15, 4.02, 5.72, accent=VIOLET)
    t8a = s8.shapes.add_textbox(Inches(0.60), Inches(1.26), Inches(3.72), Inches(0.36))
    r8a = t8a.text_frame.paragraphs[0].add_run(); r8a.text = "Espace 2 : Jumeau Numérique 4D"
    r8a.font.bold = True; r8a.font.size = Pt(11); r8a.font.color.rgb = VIOLET
    _fit_image_box(s8, FIGURES_DIR / "ui_workspace2_digital_twin.png", 0.55, 1.65, 3.82, 4.25)
    _add_bullets(s8, 0.60, 6.00, 3.72, 0.80, [("Simulation EDP", "Horizons T+0→12m, marge 0–15 mm, RT 0–70 Gy.")], font_pt=9.5)

    _add_card(s8, 4.65, 1.15, 4.02, 5.72, accent=EMERALD)
    t8b = s8.shapes.add_textbox(Inches(4.80), Inches(1.26), Inches(3.72), Inches(0.36))
    r8b = t8b.text_frame.paragraphs[0].add_run(); r8b.text = "Espace 3 : Healthy Twin XAI"
    r8b.font.bold = True; r8b.font.size = Pt(11); r8b.font.color.rgb = EMERALD
    _fit_image_box(s8, FIGURES_DIR / "ui_workspace3_counterfactual_xai.png", 4.75, 1.65, 3.82, 4.25)
    _add_bullets(s8, 4.80, 6.00, 3.72, 0.80, [("Preuve Causale", f"Rideau Original/Sain (ΔP −{x3['causal_drop_delta_p']*100:.1f} %, Conformal 95 %).")], font_pt=9.5)

    _add_card(s8, 8.85, 1.15, 4.03, 5.72, accent=TEAL)
    t8c = s8.shapes.add_textbox(Inches(9.00), Inches(1.26), Inches(3.72), Inches(0.36))
    r8c = t8c.text_frame.paragraphs[0].add_run(); r8c.text = "Espace 5 : Longitudinal 4D T0/T1"
    r8c.font.bold = True; r8c.font.size = Pt(11); r8c.font.color.rgb = TEAL
    _fit_image_box(s8, FIGURES_DIR / "ui_workspace5_longitudinal_4d.png", 8.95, 1.65, 3.83, 4.25)
    _add_bullets(s8, 9.00, 6.00, 3.72, 0.80, [("Suivi SimpleITK", f"NCC {lg['registration_ncc_after']:.3f}, VDT {lg['volumetric_doubling_time_days']:.0f} j, {lg['recist_class']}.")], font_pt=9.5)

    # -----------------------------------------------------------------------
    # SLIDE 9 — 5. Résultats Chiffrés (a) : Benchmark 3 Voies GTX 1650 Ti
    # -----------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    _add_chrome(s9, "5. Résultats Chiffrés (a) — Benchmark 3 Voies sur GTX 1650 Ti", "Médianes mesurées sur 3 essais — benchmarks/adaptive_benchmark.json & Radiomique", 9, total)
    _add_card(s9, 0.45, 1.12, 7.05, 3.65, accent=TEAL)
    _fit_image_box(s9, FIGURES_DIR / "fig2_quantization_benchmark.png", 0.55, 1.22, 6.85, 3.45)

    _add_card(s9, 7.68, 1.12, 5.20, 5.75, accent=NAVY)
    _fit_image_box(s9, FIGURES_DIR / "ui_workspace4_quantization_lab.png", 7.78, 1.25, 5.00, 5.45)

    _add_table(s9, 0.45, 4.92, 7.05, 1.95, [
        ["Régime", "Latence (ms)", "VRAM CUDA", "Taille", "Dice 3D", "NSD@2mm"],
        ["Full FP32 Global", f"{fp32['latency_ms']:.2f}", f"{fp32['peak_vram_mb']:.2f} Mo", f"{fp32['model_size_mb']:.2f} Mo", f"{fp32['dice']:.4f}", f"{fp32['nsd_2mm']:.4f}"],
        ["Pure INT8 (CPU)", f"{int8['latency_ms']:.2f}", "0,00 Mo", f"{int8['model_size_mb']:.4f} Mo", f"{int8['dice']:.4f}", f"{int8['nsd_2mm']:.4f}"],
        ["Adaptive Dual-Pass", f"{dual['latency_ms']:.2f} (1,34×)", f"{dual['peak_vram_mb']:.2f} Mo (−32,9%)", f"{dual['model_size_mb']:.4f} Mo", f"{dual['dice']:.4f}", f"{dual['nsd_2mm']:.4f}"],
    ], font_pt=9.5)

    # -----------------------------------------------------------------------
    # SLIDE 10 — 5. Résultats Chiffrés (b) : Thérapies 4D & Suivi RECIST 1.1
    # -----------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    _add_chrome(s10, "5. Résultats Chiffrés (b) — Thérapies 4D (0–12m) & Suivi Longitudinal", "Comparaison quantitative des 4 protocoles (CPU) et recalage SimpleITK T0/T1", 10, total)
    _add_card(s10, 0.45, 1.12, 12.43, 3.45, accent=VIOLET)
    _fit_image_box(s10, FIGURES_DIR / "fig3_digital_twin_therapies.png", 0.65, 1.18, 12.0, 3.32)

    _add_table(s10, 0.45, 4.70, 12.43, 2.15, [
        ["Protocole Thérapeutique / Suivi", "Temps", "Vol. T+6m / T0", "Vol. T+12m / T1", "Écart / Réduction", "TTP / Cinétique", "Risque / Classe"],
        ["Histoire Naturelle (Non traité)", f"{pde['natural_history']['runtime_seconds']:.2f} s", f"{pde['natural_history']['milestones'][2]['simulated_volume_cm3']:.2f} cm³", f"{pde['natural_history']['projected_12m_volume_cm3']:.2f} cm³", "Réf. (137,29 cm³)", f"{pde['natural_history']['time_to_progression_days']:.0f} j", f"{pde['natural_history']['recurrence_risk_pct']:.1f} %"],
        ["Résection Chirurgicale (5 mm)", f"{pde['resection']['runtime_seconds']:.2f} s", f"{pde['resection']['milestones'][2]['simulated_volume_cm3']:.2f} cm³", f"{pde['resection']['projected_12m_volume_cm3']:.2f} cm³", f"−{pde['resection']['volume_reduction_vs_untreated_pct']:.2f} %", f"{pde['resection']['time_to_progression_days']:.0f} j", f"{pde['resection']['recurrence_risk_pct']:.1f} %"],
        ["Radiothérapie LQ (60 Gy / 30 fx)", f"{pde['radiotherapy']['runtime_seconds']:.2f} s", f"{pde['radiotherapy']['milestones'][2]['simulated_volume_cm3']:.2f} cm³", f"{pde['radiotherapy']['projected_12m_volume_cm3']:.2f} cm³", f"−{pde['radiotherapy']['volume_reduction_vs_untreated_pct']:.2f} %", f"{pde['radiotherapy']['time_to_progression_days']:.0f} j", f"{pde['radiotherapy']['recurrence_risk_pct']:.1f} %"],
        ["Combiné 5 mm + 60 Gy", f"{pde['combined']['runtime_seconds']:.2f} s", "0,00 cm³", "0,00 cm³", "−100,00 %", "> 360 j (Aucun)", f"{pde['combined']['recurrence_risk_pct']:.1f} %"],
        ["Suivi 4D SimpleITK (+90 j)", "NCC 0,94→0,99", f"{lg['baseline_volume_cm3']:.2f} cm³", f"{lg['followup_volume_cm3']:.2f} cm³", f"+{lg['delta_volume_pct']:.1f}% (+{lg['delta_recist_mm']:.1f} mm)", f"VDT {lg['volumetric_doubling_time_days']:.0f} j", f"{lg['recist_class']} ({lg['recist_label']})"],
    ], font_pt=9.2)

    # -----------------------------------------------------------------------
    # SLIDE 11 — 5. Résultats Chiffrés (c) : Banc Multi-Organes & Cas Réels
    # -----------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    _add_chrome(s11, "5. Résultats Chiffrés (c) — Validation Multi-Organes & Examens Réels", "Essais directs sur Os (CT + RG3_UNCR), Cerveau unseen, Poumon réel Montgomery & PET 18F-FDG", 11, total)
    _add_card(s11, 0.45, 1.12, 12.43, 3.62, accent=TEAL)
    _fit_image_box(s11, FIGURES_DIR / "fig5_multiorgan_real_validation.png", 0.60, 1.18, 12.13, 3.48)

    _add_table(s11, 0.45, 4.86, 12.43, 2.02, [
        ["Organe / Cas testé", "Moteur (device)", "Latence Warm", "Pic VRAM", "Mesures Clés & Fidélité Observée"],
        ["Os CT 3D Unseen (128³)", "ct_bone_3d (cuda:0)", "319,66 ms", "101,98 Mo", "Vol. 125,503 cm³, RECIST 48,1 mm, 886,6 HU (+ ONNX 53,8 ms)"],
        ["Os DICOM Réel (RG3_UNCR.dcm)", "prompt_onnx (CPU)", "895,30 ms", "0,00 Mo", "Inversion MONOCHROME1 auto, 7 PHI scrubbés, 26 058 px"],
        ["Cerveau IRM Unseen (128×160²)", "adaptive_dual_pass", "176,31 ms", "48,45 Mo", "Dice 0,6192 | NSD 0,4947 | Vol. 3,614 cm³ | XAI ΔP = −99,4 %"],
        ["Poumon Réel Montgomery (TB)", "xray_2d_resnet18", "67,75 ms", "202,79 Mo", "CTR = 0,398 | Effusion 0,6698 | Domain-shift ΔP = 0,0 %"],
        ["PET Corps Entier 18F-FDG (PT)", "universal_prompt_onnx", "88,28 ms", "0,00 Mo", "Hotspot exact [78,46,36], SUVmax = 14,533 | Dice repli = 0,0885"],
    ], font_pt=9.0)

    # -----------------------------------------------------------------------
    # SLIDE 12 — 6. Limites & Cas d'Échec Analysés
    # -----------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    _add_chrome(s12, "6. Limites, Cas d'Échec Expérimentaux & Pistes Correctives", "Analyse transparente des défauts observés sur données réelles et hors-distribution", 12, total)
    _add_card(s12, 0.45, 1.15, 6.08, 5.72, accent=CRIMSON)
    t12a = s12.shapes.add_textbox(Inches(0.65), Inches(1.30), Inches(5.68), Inches(0.4))
    r12a = t12a.text_frame.paragraphs[0].add_run(); r12a.text = "Cas d'Échec & Limites Identifiées"
    r12a.font.bold = True; r12a.font.size = Pt(14); r12a.font.color.rgb = CRIMSON
    _add_bullets(s12, 0.65, 1.80, 5.68, 4.90, [
        ("Quantification QDQ 3D (Résolu)", "La quantification statique sur Conv3d saturait les activations (Dice = 0,00) → remplacée par 2.5D QInt8."),
        ("Polarité MONOCHROME1 (Résolu)", "Les clichés cliniques à air blanc (RG3_UNCR.dcm) cassaient la fenêtre Auto → inversion max+min−I ajoutée."),
        ("Domain-Shift CXR TB (Limite)", "Sur tuberculose réelle Montgomery (MCUCXR_0104_1), ΔP XAI = 0 % : le CNN synthétique prédit un épanchement."),
        ("PET-CT sans Poids 3D (Limite)", "SUVmax = 14,53 localisé, mais fallback ONNX propage un disque ±8 coupes (Dice = 0,0885, NSD = 0,0)."),
    ], font_pt=11.5)

    _add_card(s12, 6.80, 1.15, 6.08, 5.72, accent=AMBER)
    t12b = s12.shapes.add_textbox(Inches(7.00), Inches(1.30), Inches(5.68), Inches(0.4))
    r12b = t12b.text_frame.paragraphs[0].add_run(); r12b.text = "Solutions & Améliorations Ciblées"
    r12b.font.bold = True; r12b.font.size = Pt(14); r12b.font.color.rgb = AMBER
    _add_bullets(s12, 7.00, 1.80, 5.68, 4.90, [
        ("Transfert sur Cohortes Réelles", "Fine-tuner les poids sur BraTS (IRM), Montgomery/Shenzhen/CheXpert (Thorax) et AutoPET (FDG-PET/CT)."),
        ("Seuillage SUV Adaptatif PET", "Ajouter un segmenteur 3D calibré à 41 % du SUVmax local dès la détection du pic métabolique."),
        ("Tractographie DTI pour D(x)", "Remplacer la carte isotrope par compartiments par de véritables tenseurs de diffusion directionnels."),
        ("Interopérabilité DICOM-RT", "Exporter les marges conformelles 95 % directement vers les consoles de planification radiothérapeutique."),
    ], font_pt=11.5)

    # -----------------------------------------------------------------------
    # SLIDE 13 — 6. Validation Logicielle Complète & Perspectives Cliniques
    # -----------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    _add_chrome(s13, "6. Validation Logicielle Complète, Exports & Perspectives Cliniques", "Tests automatisés bout-en-bout après modifications finales — Zéro régression", 13, total)
    _add_table(s13, 0.45, 1.20, 12.43, 3.65, [
        ["Suite de Vérification", "Cible & Périmètre", "Couverture", "Statut Mesuré"],
        ["Pytest Phase 1 (Core)", "VRAMManager (rejet bfloat16), PACS, MONOCHROME1, Radiomique, STL, 4D", "5 tests", "5 / 5 PASSED"],
        ["Pytest Phase 2 (IA)", "IRM/CT/CXR/ONNX Prompt, Benchmark 3 voies GTX 1650 Ti, XAI 3D/2D", "3 tests", "3 / 3 PASSED"],
        ["Pytest Phase 3 (EDP 4D)", "Croissance monotone, Neumann nul Crâne/LCR, Résection/RT/Combiné", "2 tests", "2 / 2 PASSED"],
        ["Pytest Phase 4 (API)", "Vérificateur anti-hallucination, Voix OR, FastAPI REST/PDF/STL", "3 tests", "3 / 3 PASSED"],
        ["Build Next.js + E2E Playwright", "5 Espaces, basculement IRM/CT/CXR, Copilote, .STL & PDF HTTP 200", "5/5 UI + Exports", "0 erreur console/TS"],
    ], font_pt=10.5)

    _add_kpi_box(s13, 0.45, 5.15, 2.90, 1.65, "13 / 13", "Tests Backend Pytest\nRéussis sur GTX 1650 Ti", EMERALD)
    _add_kpi_box(s13, 3.63, 5.15, 2.90, 1.65, ".STL / .OBJ", "Export Impression 3D\nMarching Cubes + Taubin", TEAL)
    _add_kpi_box(s13, 6.81, 5.15, 2.90, 1.65, "DICOM-SEG", "Masque Normalisé\n& Stockage PACS SQLite", VIOLET)
    _add_kpi_box(s13, 9.99, 5.15, 2.90, 1.65, "PDF ReportLab", "Rapport Clinique Auto\navec Courbes & Captures", NAVY)

    # -----------------------------------------------------------------------
    # SLIDE 14 — 7. Répartition du Travail & Déclaration Outils IA
    # -----------------------------------------------------------------------
    s14 = prs.slides.add_slide(blank)
    _add_chrome(s14, "7. Répartition du Travail (Individuel) & Déclaration d'Usage de l'IA", "Bilan d'organisation du projet (100 % El Mehdi BAJJI) — Transparence académique", 14, total)
    _add_card(s14, 0.45, 1.15, 6.35, 3.95, accent=NAVY)
    t14a = s14.shapes.add_textbox(Inches(0.65), Inches(1.30), Inches(5.95), Inches(0.4))
    r14a = t14a.text_frame.paragraphs[0].add_run(); r14a.text = "Travail Individuel — El Mehdi BAJJI (100 %)"
    r14a.font.bold = True; r14a.font.size = Pt(14); r14a.font.color.rgb = NAVY
    _add_bullets(s14, 0.65, 1.80, 5.95, 3.15, [
        ("Architecture & I/O Médicale", "VRAMManager (<3,3 Go), PACS SQLite/DICOMweb, anonymisation HIPAA et inversion MONOCHROME1."),
        ("Moteurs IA & Quantification", "Pipeline Dual-Pass INT8→FP32, CTBoneRefiner3D, ResNet-18 Grad-CAM++ et ONNX Prompt."),
        ("Biophysique & XAI", "Solveur EDP Fisher–Kolmogorov + LQ, Healthy Twin Contrefactuel, Conformal 95 % et recalage 4D."),
        ("UI Next.js 15 & Validation", "5 espaces cliniques WebGL/Recharts, Copilote vérifié, Voix OR et banc multi-organes."),
    ], font_pt=11)

    _add_card(s14, 7.00, 1.15, 5.88, 3.95, accent=EMERALD)
    t14b = s14.shapes.add_textbox(Inches(7.20), Inches(1.30), Inches(5.48), Inches(0.4))
    r14b = t14b.text_frame.paragraphs[0].add_run(); r14b.text = "Déclaration d'Outils d'IA & Vérification"
    r14b.font.bold = True; r14b.font.size = Pt(14); r14b.font.color.rgb = EMERALD
    _add_bullets(s14, 7.20, 1.80, 5.48, 3.15, [
        ("Volet Interface UI", "Assistance IA limitée à la construction des composants Next.js 15 / Three.js (MPR & 3D)."),
        ("Volet Copilote Local", "Appui pour le connecteur hors-ligne Ollama et le vérificateur déterministe des mesures."),
        ("Cœur Scientifique 100 % Auteur", "Pipeline DICOM/HU, Dual-Pass GPU, EDP 4D, benchmarks GTX 1650 Ti et analyses vérifiés localement."),
    ], font_pt=11)

    thanks = s14.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(5.30), Inches(12.43), Inches(1.55))
    thanks.fill.solid(); thanks.fill.fore_color.rgb = DARK; thanks.line.color.rgb = TEAL; thanks.line.width = Pt(2.0)
    tp = thanks.text_frame.paragraphs[0]; tp.alignment = PP_ALIGN.CENTER
    tr1 = tp.add_run()
    tr1.text = "Merci pour votre attention — Questions & Démonstration Live"
    tr1.font.bold = True; tr1.font.size = Pt(20); tr1.font.color.rgb = WHITE
    tp2 = thanks.text_frame.add_paragraph(); tp2.alignment = PP_ALIGN.CENTER; tp2.space_before = Pt(6)
    tr2 = tp2.add_run()
    tr2.text = "El Mehdi BAJJI  •  SupTech Santé Essaouira & UIB  •  GDIAS 2 (2026–2027)  •  MedVision-Quant 2027"
    tr2.font.size = Pt(12); tr2.font.color.rgb = RGBColor(0x38, 0xBD, 0xF8)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"[PPTX] Généré : {OUT_PPTX} ({len(prs.slides)} diapositives)")


def build_slides_pdf(m: dict) -> int:
    """Compile crisp 14-slide 16:9 widescreen PDF companion via Playwright Chromium (100% offline)."""
    tel = m["telemetry"]
    bench = m["quantization_benchmark"]
    modes = {x["id"]: x for x in bench["modes"]}
    kpis = bench["kpis"]
    fp32, int8, dual = modes["full_fp32"], modes["pure_int8"], modes["adaptive_dual_pass"]
    mri, ct, cxr = m["multimodal"]["mri_t0"], m["multimodal"]["ct_cranial"], m["multimodal"]["cxr_thorax"]
    pde = m["digital_twin_pde"]
    x3, x2 = m["counterfactual_xai"]["mri_3d"], m["counterfactual_xai"]["cxr_2d"]
    lg = m["longitudinal_4d"]
    cv = m["copilot_voice"]

    def _u(name: str) -> str:
        return (FIGURES_DIR / name).resolve().as_uri()

    suptech_uri = LOGO_SUPTECH.resolve().as_uri()
    uib_uri = LOGO_UIB.resolve().as_uri()

    def _hdr(title: str, sub: str, num: int) -> str:
        return f"""
        <div class="s-hdr">
          <img class="s-logo-l" src="{suptech_uri}" />
          <div class="s-hdr-txt">
            <div class="s-title">{html_lib.escape(title)}</div>
            <div class="s-sub">{html_lib.escape(sub)}</div>
          </div>
          <img class="s-logo-r" src="{uib_uri}" />
        </div>
        <div class="s-ftr">
          <span>SupTech Santé Essaouira &amp; UIB &nbsp;|&nbsp; GDIAS 2 (2026–2027) &nbsp;|&nbsp; MedVision-Quant 2027 — El Mehdi BAJJI</span>
          <span class="s-pg">{num} / 14</span>
        </div>"""

    slides = [
        # Slide 1: Cover
        f"""<div class="slide slide-cover">
          <div class="cover-top">
            <img class="c-logo-l" src="{suptech_uri}" />
            <div class="c-inst">SupTech Santé Essaouira &amp; Université Internationale Bleue (UIB)<br/>Cycle Ingénieur 2<sup>ème</sup> Année — Filière GDIAS 2 — 2026–2027</div>
            <img class="c-logo-r" src="{uib_uri}" />
          </div>
          <div class="cover-body">
            <div class="pill">Soutenance de Projet d'Ingénierie Biomédicale</div>
            <h1>MedVision-Quant 2027 <span class="cyan">(Genesis Local Edition)</span></h1>
            <p class="lead">Station Clinique 100 % Hors-Ligne d'Imagerie Multi-Modale, Jumeau Numérique Oncologique 4D (EDP),<br/>IA Explicable Contrefactuelle &amp; Quantification Edge GPU (NVIDIA GTX 1650 Ti — 4 Go VRAM)</p>
            <div class="kpi-row">
              <div class="kpi"><b class="cyan">{kpis['speedup_vs_fp32']:.2f}×</b><span>Accélération Dual-Pass</span></div>
              <div class="kpi"><b class="violet">−{kpis['vram_saved_pct']:.1f}%</b><span>Économie VRAM CUDA</span></div>
              <div class="kpi"><b class="emerald">−{x3['causal_drop_delta_p']*100:.1f}%</b><span>Chute Causale ΔP XAI</span></div>
              <div class="kpi"><b class="teal">13 / 13</b><span>Tests Pytest + E2E OK</span></div>
            </div>
            <div class="author">Réalisé par : <strong>El Mehdi BAJJI</strong></div>
            <div class="hw">{tel['device_name']} (4 Go VRAM sans bfloat16) • {tel['ram_total_gb']:.1f} Go RAM • Windows 11 • Zéro Cloud &amp; Zéro Docker</div>
          </div>
        </div>""",
        # Slide 2 — 1. Contexte Médical & Problématique
        f"""<div class="slide">{_hdr("1. Contexte Médical & Problématique (Clinique + Matérielle)", "Souveraineté 100 % hors-ligne sur NVIDIA GTX 1650 Ti (4 Go VRAM Turing)", 2)}
          <div class="grid2">
            <div class="card card-amber">
              <h3>Besoins Cliniques &amp; Verrous Matériels</h3>
              <ul>
                <li><strong>Limites de l'Analyse Statique :</strong> L'IRM seule masque l'infiltration microscopique et n'estime ni RECIST 1.1 ni réponse thérapeutique.</li>
                <li><strong>Souveraineté Hospitalière :</strong> Zéro cloud, zéro API externe et zéro Docker obligatoire (<code>scripts/dev.ps1</code>).</li>
                <li><strong>Architecture Turing (GTX 1650 Ti) :</strong> Sans Tensor Cores → interdiction de <code>torch.bfloat16</code> ; garde-fou &lt; 3 300 Mo VRAM.</li>
                <li><strong>Valorisation des 32 Go RAM :</strong> Dédiés à l'EDP 4D, ONNX INT8 CPU, SimpleITK et offload des poids GPU.</li>
              </ul>
            </div>
            <div class="card card-navy">
              <h3>Réponse Technique : MedVision-Quant 2027</h3>
              <ul>
                <li><strong>Exclusion Mutuelle CUDA :</strong> Un seul modèle GPU actif max ; déchargement RAM + <code>gc.collect()</code> + <code>empty_cache()</code>.</li>
                <li><strong>Dual-Pass INT8 → FP32 :</strong> Éclaireur CPU ONNX 39 Ko puis zoom chirurgical MONAI (96³, overlap 0.25) sur GPU.</li>
                <li><strong>PACS Local SQLite + DICOMweb :</strong> Routes QIDO/STOW/WADO-RS natives + purge 22 tags PHI (RGPD/HIPAA).</li>
                <li><strong>Station Unifiée 5 Espaces :</strong> MPR/3D Three.js, Jumeau 4D, Healthy Twin XAI, Quantization Lab et Suivi RECIST.</li>
              </ul>
            </div>
          </div></div>""",
        # Slide 3 — 2. Données Utilisées
        f"""<div class="slide">{_hdr("2. Données Utilisées — Sources, Volume & Prétraitement", "AUCUN dataset envoyé dans l'archive .zip — sources officielles & chaîne Imaging Enhancing", 3)}
          <table style="font-size:9.3pt;">
            <tr><th>Modalité / Organe</th><th>Source Officielle (Non redistribuée)</th><th>Effectif &amp; Dimensions</th><th>Prétraitement (Imaging Enhancing)</th></tr>
            <tr><td><b>IRM Cérébrale (T0/T1/Unseen)</b></td><td>Référentiel BraTS (MICCAI) + Fantômes calibrés (seed 2027/4042)</td><td>3 vol. 3D (128×160×160, 1 mm)</td><td>Auto [P1 ; P99,5], Z-score [−3 ; 5], atlas 5 tissus</td></tr>
            <tr><td><b>CT Crânien &amp; Fémur 3D</b></td><td>TCIA (Cancer Imaging Archive) + Fantômes Hounsfield</td><td>2 vol. 3D (128³, 1 mm) + .dcm</td><td>Calibration HU (intercept −1024), fenêtre Bone 400/1800</td></tr>
            <tr><td><b>Poumon &amp; Os Réels</b></td><td>NLM NIH Montgomery CXR (138 PA) + DICOM clinique RG3_UNCR</td><td>512×512 PNG + 1760×1760 .dcm</td><td>Inversion MONOCHROME1 auto, 22 tags PHI purgés, 224²</td></tr>
            <tr><td><b>Corps Entier PET 18F-FDG</b></td><td>Standard AutoPET (TCIA FDG-PET/CT) — Modality PT</td><td>1 vol. 3D (128×96×96, 4 mm)</td><td>RescaleSlope 0,001 → SUV (SUVmax 14,53), gradient + ONNX</td></tr>
          </table>
          <div class="card card-teal" style="margin-top:12px;">
            <h3>Justifications du Pipeline de Préparation &amp; Reproductibilité Locale</h3>
            <ul>
              <li><strong>Calibration Physique Exacte :</strong> Extraction des espacements réels (sz, sy, sx en mm) pour fiabiliser volumes (cm³) et RECIST 1.1 (mm).</li>
              <li><strong>Anonymisation &amp; Conformité :</strong> Pseudonymisation SHA-256 (<code>PatientID → ANON-...</code>) et suppression des balises privées à l'ingestion PACS.</li>
              <li><strong>Reproductibilité 100 % Autonome :</strong> Régénération locale des fantômes via <code>scripts/setup.ps1</code> et <code>generate_multiorgan_test_cases.py</code>.</li>
            </ul>
          </div></div>""",
        # Slide 4 — 3. Méthodes (a) Architecture & Multi-Modal
        f"""<div class="slide">{_hdr("3. Méthodes (a) — Architecture Hors-Ligne & Chaîne Multi-Modale", "Couplage FastAPI, VRAMManager, SimpleITK, Radiomique physique & Three.js", 4)}
          <div class="grid-60-40">
            <div class="card card-navy img-pad"><img src="{_u('fig1_architecture_offline.png')}" /></div>
            <div class="card card-teal">
              <h3>Justifications Techniques Clés</h3>
              <ul>
                <li><strong>Moteurs Spécialisés :</strong> MONAI UNet 3D (IRM), CTBoneRefiner3D (CT), ResNet-18 + Grad-CAM++ (CXR) et PromptSegNet2D (ONNX).</li>
                <li><strong>Radiomique sans C++ :</strong> Volume cm³, RECIST 1.1 (ConvexHull), sphéricité et 6 descripteurs GLCM en pur NumPy/SciPy (Win11).</li>
                <li><strong>Maillage Taubin :</strong> Marching Cubes + lissage Taubin (λ=0,45, ν=−0,47) préservant le volume lors de l'export <code>.STL/.OBJ</code>.</li>
                <li><strong>Recalage 4D SimpleITK :</strong> Rigid + Affine (Mattes MI) entre T0 et T1 avant soustraction voxel à voxel.</li>
              </ul>
            </div>
          </div></div>""",
        # Slide 5 — 3. Méthodes (b) Quantification Dual-Pass
        f"""<div class="slide">{_hdr("3. Méthodes (b) — Quantification Adaptative Dual-Pass (INT8 → FP32)", "Transformer la contrainte de 4 Go VRAM en pipeline hiérarchique rapide", 5)}
          <div class="grid2" style="height:64%;">
            <div class="card card-teal">
              <h3>Passe 1 : Éclaireur Grossier CPU ONNX INT8</h3>
              <ul>
                <li><strong>Architecture 2.5D :</strong> <code>Scout25DUNet</code> sur grille 24×32×32 quantifiée dynamiquement (<code>QInt8</code>).</li>
                <li><strong>Empreinte :</strong> {int8['model_size_mb']*1024:.1f} Ko disque et <strong>0,00 Mo VRAM CUDA</strong>.</li>
                <li><strong>Rapidité :</strong> Isole la ROI tumorale en <strong>{dual['pass1_int8_ms']:.2f} ms</strong>.</li>
              </ul>
            </div>
            <div class="card card-violet">
              <h3>Passe 2 : Zoom Chirurgical GTX 1650 Ti FP32</h3>
              <ul>
                <li><strong>Recadrage 96×96×96 :</strong> Cible uniquement la ROI <code>{dual['roi_bounds']}</code>.</li>
                <li><strong>Précision FP32 :</strong> Exécutée en <strong>{dual['pass2_fp32_ms']:.2f} ms</strong> sur <code>cuda:0</code>.</li>
                <li><strong>Fidélité :</strong> Dice <strong>{dual['dice']:.4f}</strong> ({kpis['dice_retention_pct']:.1f}%) et NSD@2mm <strong>{dual['nsd_2mm']:.4f}</strong>.</li>
              </ul>
            </div>
          </div>
          <div class="banner-warn"><strong>Enseignement Expérimental Clé :</strong> La quantification statique QDQ 3D détruit le Dice (0,00). Le passage 2.5D dynamique (QInt8) restaure un Dice éclaireur de {int8['dice']:.4f} et réduit la taille modèle d'un facteur ~120 ({fp32['model_size_mb']:.2f} Mo → {int8['model_size_mb']*1024:.1f} Ko).</div></div>""",
        # Slide 6 — 3. Méthodes (c) Jumeau 4D, XAI & Copilote
        f"""<div class="slide">{_hdr("3. Méthodes (c) — Jumeau 4D (EDP), XAI Contrefactuel & Copilote Vérifié", "Modélisation biophysique CPU, preuve causale et sécurité clinique anti-hallucination", 6)}
          <div class="grid3">
            <div class="card card-violet">
              <div class="eq-dark" style="font-size:10.5pt;padding:9px;margin-bottom:10px;">∂c/∂t = ∇·(D(x)∇c) + ρc(1−c) − Tc</div>
              <ul>
                <li><strong>EDP Fisher–Kolmogorov :</strong> Résolution 3D CPU en &lt; 4,1 s avec anisotropie Substance Blanche/Grise.</li>
                <li><strong>Conditions de Neumann :</strong> Flux nul <b>n</b>·(D∇c)=0 aux parois Crâne &amp; ventricules LCR.</li>
                <li><strong>Thérapies « What-If » :</strong> Chirurgie (0–15 mm) + Radiothérapie LQ (0–70 Gy, α/β=10 Gy) sur 12 mois.</li>
              </ul>
            </div>
            <div class="card card-emerald">
              <h3>XAI Contrefactuel &amp; Conformal</h3>
              <ul>
                <li><strong>Jumeau Sain Contrefactuel :</strong> Inpainting harmonique guidé par l'hémisphère sain puis ré-évaluation IA.</li>
                <li><strong>Preuve Causale ΔP :</strong> Chute exacte de P(Pathologie) entre Original et Jumeau Sain.</li>
                <li><strong>Incertitude Conformelle 95 % :</strong> MC-TTA calibrant 3 zones (Cœur ≥95 %, Marge, Enveloppe sûre).</li>
              </ul>
            </div>
            <div class="card card-crimson">
              <h3>Copilote &amp; Voix Stérile OR</h3>
              <ul>
                <li><strong>Ollama Local + Repli :</strong> Appels directs aux moteurs <code>radiomics_engine</code> et <code>digital_twin_pde</code> sans cloud.</li>
                <li><strong>Vérificateur Chiffré :</strong> Audit déterministe de chaque chiffre (cm³, mm, %, TTP) avec badges vérifiés.</li>
                <li><strong>Voix Mains Libres OR :</strong> <code>faster-whisper</code> INT8 CPU + Web Speech : <strong>{cv['voice_commands_recognized']}/{cv['voice_commands_tested']}</strong> commandes validées.</li>
              </ul>
            </div>
          </div></div>""",
        # Slide 7 — 4. Démonstration (a) Station MPR 3D, CT/CXR & Copilote
        f"""<div class="slide">{_hdr("4. Démonstration (a) — Station MPR/3D, Multi-Modal & Copilote", "Captures live sur GTX 1650 Ti : basculement IRM/CT/Radio + Copilote vérifié", 7)}
          <div class="grid-64">
            <div class="card card-teal img-cap-box">
              <div class="cap-top">Espace 1 (IRM T0) : {mri['radiomics']['volume_cm3']:.2f} cm³ • {mri['mesh_faces']} faces STL • {mri['peak_vram_mb']:.1f} Mo VRAM</div>
              <img style="max-height:4.95in;" src="{_u('ui_workspace1_mpr_3d.png')}" />
            </div>
            <div class="card card-crimson img-cap-box">
              <div class="cap-top">Copilote Vérifié + Modes CT &amp; CXR</div>
              <img style="max-height:2.85in;" src="{_u('ui_copilot_drawer.png')}" />
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:6px;">
                <img style="max-height:1.75in;" src="{_u('ui_workspace1_ct_bone.png')}" />
                <img style="max-height:1.75in;" src="{_u('ui_workspace1_cxr_gradcam.png')}" />
              </div>
            </div>
          </div></div>""",
        # Slide 8 — 4. Démonstration (b) Jumeau 4D, XAI & Suivi 4D
        f"""<div class="slide">{_hdr("4. Démonstration (b) — Jumeau 4D, Healthy Twin XAI & RECIST", "Espaces interactifs 2, 3 et 5 : prédiction 12 mois, rideau Healthy Twin et RECIST 1.1", 8)}
          <div class="grid3">
            <div class="card card-violet img-cap-box">
              <div class="cap-top">Espace 2 : Jumeau Numérique 4D</div>
              <img style="max-height:4.1in;" src="{_u('ui_workspace2_digital_twin.png')}" />
              <div style="font-size:9.3pt;color:#475569;">Horizons T+0→12m, marge 0–15 mm, RT 0–70 Gy.</div>
            </div>
            <div class="card card-emerald img-cap-box">
              <div class="cap-top">Espace 3 : Healthy Twin XAI</div>
              <img style="max-height:4.1in;" src="{_u('ui_workspace3_counterfactual_xai.png')}" />
              <div style="font-size:9.3pt;color:#475569;">Rideau Avant/Après (ΔP −{x3['causal_drop_delta_p']*100:.1f} %, Conformal 95 %).</div>
            </div>
            <div class="card card-teal img-cap-box">
              <div class="cap-top">Espace 5 : Longitudinal 4D T0/T1</div>
              <img style="max-height:4.1in;" src="{_u('ui_workspace5_longitudinal_4d.png')}" />
              <div style="font-size:9.3pt;color:#475569;">SimpleITK NCC {lg['registration_ncc_after']:.3f}, VDT {lg['volumetric_doubling_time_days']:.0f} j ({lg['recist_class']}).</div>
            </div>
          </div></div>""",
        # Slide 9 — 5. Résultats Chiffrés (a) Benchmark 3 Voies
        f"""<div class="slide">{_hdr("5. Résultats Chiffrés (a) — Benchmark 3 Voies sur GTX 1650 Ti", "Médianes mesurées sur 3 passes après préchauffage — benchmarks/adaptive_benchmark.json", 9)}
          <div class="grid-60-40">
            <div class="left-stack">
              <div class="card card-teal img-sm"><img src="{_u('fig2_quantization_benchmark.png')}" /></div>
              <table>
                <tr><th>Régime</th><th>Latence</th><th>VRAM</th><th>Taille</th><th>Dice</th><th>NSD@2mm</th></tr>
                <tr><td>Full FP32</td><td>{fp32['latency_ms']:.2f} ms</td><td>{fp32['peak_vram_mb']:.2f} Mo</td><td>{fp32['model_size_mb']:.2f} Mo</td><td>{fp32['dice']:.4f}</td><td>{fp32['nsd_2mm']:.4f}</td></tr>
                <tr><td>Pure INT8</td><td>{int8['latency_ms']:.2f} ms</td><td>0,00 Mo</td><td>{int8['model_size_mb']:.4f} Mo</td><td>{int8['dice']:.4f}</td><td>{int8['nsd_2mm']:.4f}</td></tr>
                <tr><td><b>Dual-Pass</b></td><td><b>{dual['latency_ms']:.2f} ms (1,34×)</b></td><td><b>{dual['peak_vram_mb']:.2f} Mo</b></td><td>{dual['model_size_mb']:.4f} Mo</td><td><b>{dual['dice']:.4f}</b></td><td><b>{dual['nsd_2mm']:.4f}</b></td></tr>
              </table>
            </div>
            <div class="card card-navy img-pad"><img src="{_u('ui_workspace4_quantization_lab.png')}" /></div>
          </div></div>""",
        # Slide 10 — 5. Résultats Chiffrés (b) Thérapies 4D & Longitudinal
        f"""<div class="slide">{_hdr("5. Résultats Chiffrés (b) — Thérapies 4D (0–12m) & Suivi Longitudinal", "Comparaison quantitative des 4 protocoles (CPU) et recalage SimpleITK T0/T1", 10)}
          <div class="card card-violet img-wide"><img style="max-height:3.15in;" src="{_u('fig3_digital_twin_therapies.png')}" /></div>
          <table style="margin-top:8px;font-size:9.1pt;">
            <tr><th>Protocole Thérapeutique / Suivi</th><th>Temps</th><th>Vol. T+6m / T0</th><th>Vol. T+12m / T1</th><th>Réduction / Écart</th><th>TTP / Cinétique</th><th>Risque / Classe</th></tr>
            <tr><td><b>Histoire Naturelle</b></td><td>{pde['natural_history']['runtime_seconds']:.2f} s</td><td>{pde['natural_history']['milestones'][2]['simulated_volume_cm3']:.2f} cm³</td><td>{pde['natural_history']['projected_12m_volume_cm3']:.2f} cm³</td><td>Réf. (137,29 cm³)</td><td>{pde['natural_history']['time_to_progression_days']:.0f} j</td><td>{pde['natural_history']['recurrence_risk_pct']:.1f}%</td></tr>
            <tr><td><b>Résection (5 mm)</b></td><td>{pde['resection']['runtime_seconds']:.2f} s</td><td>{pde['resection']['milestones'][2]['simulated_volume_cm3']:.2f} cm³</td><td>{pde['resection']['projected_12m_volume_cm3']:.2f} cm³</td><td>−{pde['resection']['volume_reduction_vs_untreated_pct']:.2f}%</td><td>{pde['resection']['time_to_progression_days']:.0f} j</td><td>{pde['resection']['recurrence_risk_pct']:.1f}%</td></tr>
            <tr><td><b>Radiothérapie LQ (60 Gy)</b></td><td>{pde['radiotherapy']['runtime_seconds']:.2f} s</td><td>{pde['radiotherapy']['milestones'][2]['simulated_volume_cm3']:.2f} cm³</td><td>{pde['radiotherapy']['projected_12m_volume_cm3']:.2f} cm³</td><td>−{pde['radiotherapy']['volume_reduction_vs_untreated_pct']:.2f}%</td><td>{pde['radiotherapy']['time_to_progression_days']:.0f} j</td><td>{pde['radiotherapy']['recurrence_risk_pct']:.1f}%</td></tr>
            <tr><td><b>Combiné 5 mm + 60 Gy</b></td><td><b>{pde['combined']['runtime_seconds']:.2f} s</b></td><td><b>0,00 cm³</b></td><td><b>0,00 cm³</b></td><td><b>−100,00%</b></td><td><b>&gt; 360 j</b></td><td><b>{pde['combined']['recurrence_risk_pct']:.1f}%</b></td></tr>
            <tr><td><b>Suivi 4D SimpleITK (+90 j)</b></td><td>NCC 0,94→0,99</td><td>{lg['baseline_volume_cm3']:.2f} cm³</td><td>{lg['followup_volume_cm3']:.2f} cm³</td><td>+{lg['delta_volume_pct']:.1f}% (+{lg['delta_recist_mm']:.1f} mm)</td><td>VDT {lg['volumetric_doubling_time_days']:.0f} j</td><td><b>{lg['recist_class']} ({lg['recist_label']})</b></td></tr>
          </table></div>""",
        # Slide 11 — 5. Résultats Chiffrés (c) Validation Multi-Organes
        f"""<div class="slide">{_hdr("5. Résultats Chiffrés (c) — Validation Multi-Organes & Examens Réels", "Essais directs sur Os (CT + RG3_UNCR), Cerveau unseen, Poumon réel Montgomery & PET 18F-FDG", 11)}
          <div class="card card-teal img-wide"><img style="max-height:3.25in;" src="{_u('fig5_multiorgan_real_validation.png')}" /></div>
          <table style="margin-top:8px;font-size:8.9pt;">
            <tr><th>Organe / Cas testé</th><th>Moteur (device)</th><th>Latence Warm</th><th>Pic VRAM</th><th>Mesures Clés &amp; Fidélité Observée</th></tr>
            <tr><td><b>Os CT 3D Unseen (128³)</b></td><td><code>ct_bone_3d</code> (cuda:0)</td><td>319,66 ms</td><td>101,98 Mo</td><td>Vol. 125,503 cm³, RECIST 48,1 mm, 886,6 HU (+ ONNX 53,8 ms)</td></tr>
            <tr><td><b>Os DICOM Réel (RG3_UNCR.dcm)</b></td><td><code>prompt_onnx</code> (CPU)</td><td>895,30 ms</td><td>0,00 Mo</td><td>Inversion <b>MONOCHROME1</b> auto, 7 PHI scrubbés, 26 058 px</td></tr>
            <tr><td><b>Cerveau IRM Unseen (128×160²)</b></td><td><code>adaptive_dual_pass</code></td><td>176,31 ms</td><td>48,45 Mo</td><td><b>Dice 0,6192</b> | NSD 0,4947 | Vol. 3,614 cm³ | <b>XAI ΔP = −99,4 %</b></td></tr>
            <tr><td><b>Poumon Réel Montgomery (TB)</b></td><td><code>xray_2d_resnet18</code></td><td>67,75 ms</td><td>202,79 Mo</td><td><b>CTR = 0,398</b> | Effusion 0,6698 | Domain-shift ΔP = 0,0 %</td></tr>
            <tr><td><b>PET Corps Entier 18F-FDG (PT)</b></td><td><code>universal_prompt_onnx</code></td><td>88,28 ms</td><td>0,00 Mo</td><td>Hotspot [78,46,36], <b>SUVmax = 14,533</b> | Dice repli = 0,0885</td></tr>
          </table></div>""",
        # Slide 12 — 6. Limites & Cas d'Échec Analysés
        f"""<div class="slide">{_hdr("6. Limites, Cas d'Échec Expérimentaux & Pistes Correctives", "Analyse transparente des défauts observés sur données réelles et hors-distribution", 12)}
          <div class="grid2">
            <div class="card card-crimson">
              <h3>Cas d'Échec &amp; Limites Identifiées</h3>
              <ul>
                <li><strong>Quantification QDQ 3D (Résolu) :</strong> La quantification statique sur Conv3d saturait les activations (Dice = 0,00) → remplacée par 2.5D QInt8.</li>
                <li><strong>Polarité MONOCHROME1 (Résolu) :</strong> Les clichés cliniques à air blanc (<code>RG3_UNCR.dcm</code>) cassaient la fenêtre Auto → inversion <code>max+min−I</code> ajoutée.</li>
                <li><strong>Domain-Shift CXR TB (Limite) :</strong> Sur tuberculose réelle Montgomery (<code>MCUCXR_0104_1</code>), ΔP XAI = 0 % : le CNN synthétique prédit un épanchement.</li>
                <li><strong>PET-CT sans Poids 3D (Limite) :</strong> SUVmax = 14,53 localisé, mais fallback ONNX propage un disque ±8 coupes (Dice = 0,0885, NSD = 0,0).</li>
              </ul>
            </div>
            <div class="card card-amber">
              <h3>Solutions &amp; Améliorations Ciblées</h3>
              <ul>
                <li><strong>Transfert sur Cohortes Réelles :</strong> Fine-tuner sur BraTS (IRM), Montgomery/Shenzhen/CheXpert (Thorax) et AutoPET (FDG-PET/CT).</li>
                <li><strong>Seuillage SUV Adaptatif PET :</strong> Ajouter un segmenteur 3D calibré à 41 % du SUVmax local dès détection du pic métabolique.</li>
                <li><strong>Tractographie DTI pour D(x) :</strong> Remplacer la carte isotrope par compartiments par de véritables tenseurs de diffusion directionnels.</li>
                <li><strong>Interopérabilité DICOM-RT :</strong> Exporter les marges conformelles 95 % directement vers les consoles de radiothérapie.</li>
              </ul>
            </div>
          </div></div>""",
        # Slide 13 — 6. Validation Logicielle Complète
        f"""<div class="slide">{_hdr("6. Validation Logicielle Complète, Exports & Perspectives Cliniques", "Tests automatisés bout-en-bout après modifications finales — Zéro régression", 13)}
          <table>
            <tr><th>Suite de Vérification</th><th>Cible &amp; Périmètre</th><th>Couverture</th><th>Statut Mesuré</th></tr>
            <tr><td><b>Pytest Phase 1 (Core)</b></td><td>VRAMManager (rejet bfloat16), PACS, MONOCHROME1, Radiomique, STL, 4D</td><td>5 tests</td><td><span class="ok">5 / 5 PASSED</span></td></tr>
            <tr><td><b>Pytest Phase 2 (IA)</b></td><td>IRM/CT/CXR/ONNX Prompt, Benchmark 3 voies GTX 1650 Ti, XAI</td><td>3 tests</td><td><span class="ok">3 / 3 PASSED</span></td></tr>
            <tr><td><b>Pytest Phase 3 (EDP 4D)</b></td><td>Croissance monotone, Neumann nul Crâne/LCR, Résection/RT/Combiné</td><td>2 tests</td><td><span class="ok">2 / 2 PASSED</span></td></tr>
            <tr><td><b>Pytest Phase 4 (API)</b></td><td>Vérificateur anti-hallucination, Voix OR, FastAPI REST/PDF/STL</td><td>3 tests</td><td><span class="ok">3 / 3 PASSED</span></td></tr>
            <tr><td><b>Next.js Build + Playwright E2E</b></td><td>5 Espaces, basculement IRM/CT/CXR, Copilote, .STL &amp; PDF HTTP 200</td><td>5/5 UI + Exports</td><td><span class="ok">0 erreur TS / console</span></td></tr>
          </table>
          <div class="kpi-row4">
            <div class="kpi-bot"><b class="emerald">13 / 13</b><span>Tests Pytest OK (GTX 1650 Ti)</span></div>
            <div class="kpi-bot"><b class="teal">.STL / .OBJ</b><span>Maillage 3D Taubin</span></div>
            <div class="kpi-bot"><b class="violet">DICOM-SEG</b><span>Stockage PACS SQLite</span></div>
            <div class="kpi-bot"><b class="navy">PDF ReportLab</b><span>Rapport Clinique Auto</span></div>
          </div></div>""",
        # Slide 14 — 7. Répartition du Travail & Usage IA
        f"""<div class="slide">{_hdr("7. Répartition du Travail (Individuel) & Déclaration d'Usage de l'IA", "Bilan d'organisation du projet (100 % El Mehdi BAJJI) — Transparence académique", 14)}
          <div class="grid2" style="height:60%;">
            <div class="card card-navy">
              <h3>Travail Individuel — El Mehdi BAJJI (100 %)</h3>
              <ul>
                <li><strong>Architecture &amp; I/O Médicale :</strong> VRAMManager (&lt;3,3 Go), PACS SQLite/DICOMweb, anonymisation HIPAA, MONOCHROME1.</li>
                <li><strong>Moteurs IA &amp; Quantification :</strong> Dual-Pass INT8→FP32, CTBoneRefiner3D, ResNet-18 Grad-CAM++ et ONNX Prompt.</li>
                <li><strong>Biophysique &amp; XAI :</strong> Solveur EDP Fisher–Kolmogorov + LQ, Healthy Twin Contrefactuel, Conformal 95 % et recalage 4D.</li>
                <li><strong>UI Next.js 15 &amp; Validation :</strong> 5 espaces cliniques WebGL/Recharts, Copilote vérifié, Voix OR et banc multi-organes.</li>
              </ul>
            </div>
            <div class="card card-emerald">
              <h3>Déclaration d'Outils d'IA &amp; Périmètre</h3>
              <ul>
                <li><strong>Volet Interface UI :</strong> Assistance IA limitée à la construction des composants Next.js 15 / Three.js (MPR &amp; 3D).</li>
                <li><strong>Volet Copilote Local :</strong> Appui pour le connecteur hors-ligne Ollama et le vérificateur déterministe des mesures.</li>
                <li><strong>Cœur Scientifique 100 % Auteur :</strong> Pipeline DICOM/HU, Dual-Pass GPU, EDP 4D, benchmarks GTX 1650 Ti et analyses vérifiés localement.</li>
              </ul>
            </div>
          </div>
          <div class="thanks">
            <div class="thx-t">Merci pour votre attention — Questions &amp; Démonstration Live</div>
            <div class="thx-s">El Mehdi BAJJI &nbsp;•&nbsp; SupTech Santé Essaouira &amp; UIB &nbsp;•&nbsp; GDIAS 2 (2026–2027) &nbsp;•&nbsp; MedVision-Quant 2027</div>
          </div></div>""",
    ]

    css = """
    @page { size: 13.333in 7.5in; margin: 0; }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 0; font-family: 'Segoe UI', Calibri, Arial, sans-serif; color: #1e293b; }
    .slide {
      width: 13.333in; height: 7.5in; position: relative;
      background: #f8fafc; overflow: hidden;
      padding: 1.05in 0.42in 0.48in 0.42in;
      page-break-after: always;
    }
    .slide:last-child { page-break-after: auto; }
    .s-hdr {
      position: absolute; top: 0; left: 0; right: 0; height: 0.88in;
      background: #ffffff; border-bottom: 4px solid #0e7490;
      display: flex; align-items: center; justify-content: space-between; padding: 0 0.30in;
    }
    .s-logo-l { height: 0.56in; width: auto; }
    .s-logo-r { height: 0.50in; width: auto; }
    .s-hdr-txt { text-align: center; flex: 1; padding: 0 14px; }
    .s-title { font-size: 16.5pt; font-weight: 800; color: #1f4e79; }
    .s-sub { font-size: 10pt; font-weight: 600; color: #0e7490; }
    .s-ftr {
      position: absolute; bottom: 0; left: 0; right: 0; height: 0.34in;
      background: #0f172a; color: #cbd5e1; font-size: 8.8pt;
      display: flex; align-items: center; justify-content: space-between; padding: 0 0.35in;
    }
    .s-pg { font-weight: 800; color: #38bdf8; }
    .slide-cover { padding: 0; background: #0f172a; color: white; }
    .cover-top {
      height: 1.25in; background: white; border-bottom: 5px solid #06b6d4;
      display: flex; align-items: center; justify-content: space-between; padding: 0 0.45in;
    }
    .c-logo-l { height: 0.88in; width: auto; }
    .c-logo-r { height: 0.78in; width: auto; }
    .c-inst { text-align: center; font-size: 12pt; font-weight: 700; color: #1f4e79; line-height: 1.35; }
    .cover-body { padding: 0.42in 0.75in; text-align: center; }
    .pill { display: inline-block; padding: 5px 16px; border-radius: 20px; background: #1e293b; border: 1px solid #06b6d4; color: #38bdf8; font-weight: 700; font-size: 10.5pt; letter-spacing: 0.8px; }
    .cover-body h1 { font-size: 32pt; margin: 16px 0 8px; color: white; }
    .lead { font-size: 13.5pt; color: #cbd5e1; margin: 0 0 26px; line-height: 1.45; }
    .kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; margin-bottom: 28px; }
    .kpi { background: #1e293b; border: 1px solid #334155; border-top: 4px solid #06b6d4; border-radius: 8px; padding: 14px; }
    .kpi b { display: block; font-family: Consolas, monospace; font-size: 22pt; }
    .kpi span { font-size: 9.5pt; color: #94a3b8; }
    .author { font-size: 16pt; color: white; margin-bottom: 6px; }
    .hw { font-size: 10.5pt; color: #94a3b8; }
    .cyan { color: #38bdf8; } .violet { color: #a78bfa; } .emerald { color: #34d399; } .teal { color: #0e7490; } .navy { color: #1f4e79; }
    .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; height: 95%; }
    .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 14px; height: 95%; }
    .grid-64 { display: grid; grid-template-columns: 0.65fr 0.35fr; gap: 16px; height: 95%; }
    .grid-as { display: grid; grid-template-columns: 0.43fr 0.57fr; gap: 18px; height: 95%; }
    .grid-60-40 { display: grid; grid-template-columns: 0.56fr 0.44fr; gap: 16px; height: 96%; }
    .left-stack { display: flex; flex-direction: column; gap: 10px; justify-content: space-between; }
    .card { background: white; border: 1px solid #cbd5e1; border-top: 4px solid #0e7490; border-radius: 8px; padding: 14px 18px; }
    .card-amber { border-top-color: #b45309; } .card-navy { border-top-color: #1f4e79; }
    .card-violet { border-top-color: #6d28d9; } .card-emerald { border-top-color: #047857; }
    .card-crimson { border-top-color: #be123c; }
    .card h3 { margin: 0 0 10px; font-size: 13.5pt; color: #1f4e79; }
    .card ul { margin: 0; padding-left: 18px; font-size: 11.2pt; line-height: 1.5; }
    .card li { margin-bottom: 7px; }
    .full-img { height: 95%; display: flex; align-items: center; justify-content: center; padding: 8px; }
    .full-img img, .img-pad img { max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 4px; }
    .img-pad { display: flex; align-items: center; justify-content: center; padding: 8px; }
    .img-sm { padding: 6px; text-align: center; } .img-sm img { max-height: 3.35in; max-width: 100%; object-fit: contain; }
    .img-wide { padding: 6px; text-align: center; } .img-wide img { max-height: 3.35in; max-width: 100%; object-fit: contain; }
    .img-cap-box { display: flex; flex-direction: column; justify-content: space-between; padding: 10px; }
    .img-cap-box img { max-height: 4.9in; max-width: 100%; object-fit: contain; margin: auto; }
    .cap-top { font-size: 10.5pt; font-weight: 700; color: #1f4e79; margin-bottom: 6px; }
    table { width: 100%; border-collapse: collapse; font-size: 9.8pt; background: white; }
    th { background: #1f4e79; color: white; padding: 6px 8px; text-align: left; }
    td { padding: 5.5px 8px; border: 1px solid #cbd5e1; }
    tr:nth-child(even) td { background: #f1f5f9; }
    .banner-warn { margin-top: 14px; background: #fffbeb; border: 1px solid #fcd34d; border-left: 5px solid #b45309; padding: 12px 16px; border-radius: 6px; font-size: 11pt; color: #78350f; }
    .eq-dark { background: #0f172a; color: #e9d5ff; font-family: Consolas, monospace; font-weight: 700; font-size: 12.5pt; padding: 12px; border-radius: 6px; text-align: center; border: 1.5px solid #6d28d9; }
    .kpi-row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px; }
    .kpi-sm { background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 8px; text-align: center; }
    .kpi-sm b { display: block; font-size: 17pt; font-family: Consolas, monospace; } .kpi-sm span { font-size: 8.8pt; color: #475569; }
    .kpi-row4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 22px; }
    .kpi-bot { background: white; border: 1px solid #cbd5e1; border-top: 4px solid #0e7490; border-radius: 8px; padding: 16px 10px; text-align: center; }
    .kpi-bot b { display: block; font-size: 18pt; font-family: Consolas, monospace; margin-bottom: 4px; }
    .kpi-bot span { font-size: 9.5pt; color: #475569; }
    .ok { display: inline-block; padding: 2px 8px; border-radius: 4px; background: #dcfce7; color: #166534; font-weight: 700; font-size: 9pt; }
    .thanks { margin-top: 16px; background: #0f172a; border: 2px solid #0e7490; border-radius: 10px; padding: 22px; text-align: center; color: white; }
    .thx-t { font-size: 18pt; font-weight: 800; } .thx-s { font-size: 11pt; color: #38bdf8; margin-top: 6px; }
    """

    full_html = f"<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'><style>{css}</style></head><body>{''.join(slides)}</body></html>"
    with tempfile.NamedTemporaryFile("w", suffix=".html", dir=ACADEMIC_DIR, encoding="utf-8", delete=False) as tmp:
        tmp.write(full_html)
        tmp_path = Path(tmp.name)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.goto(tmp_path.resolve().as_uri(), wait_until="load", timeout=15000)
            page.pdf(path=str(OUT_SLIDES_PDF), width="13.333in", height="7.5in", print_background=True, margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
            browser.close()
    finally:
        tmp_path.unlink(missing_ok=True)

    with fitz.open(str(OUT_SLIDES_PDF)) as pdf_doc:
        n_pages = len(pdf_doc)
    print(f"[SLIDES PDF] Généré : {OUT_SLIDES_PDF} ({n_pages} diapositives)")
    return n_pages


def main() -> int:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    build_pptx(metrics)
    build_slides_pdf(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
