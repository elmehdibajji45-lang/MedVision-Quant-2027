"""
Build an authentic, human-style French Engineering Academic Report (.md, .pdf, .docx)
for MedVision-Quant 2027 authored by El Mehdi BAJJI following the 5-chapter structure:
  1. Introduction et Contexte Medical
  2. Pretraitement et Amelioration des Images Medicales (Imaging Enhancing)
  3. Jeu de Donnees Utilise et Caracteristiques Techniques (Dataset & Infos)
  4. Methodes Scientifiques et Technologies Implementees
  5. Resultats Experimentaux, Validation et Conclusion

Features:
  - SupTech Sante Essaouira + UIB dual institutional header logos
  - Custom MedVision-Quant 2027 emblem logo centered on the cover page
  - Two-pass dynamically paginated Sommaire + Booktabs tables + Stacked math fractions
  - Natural French engineering prose grounded strictly in measured local data.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ACADEMIC_DIR = ROOT_DIR / "academic"
ASSETS_DIR = ACADEMIC_DIR / "assets"
FIGURES_DIR = ACADEMIC_DIR / "figures"
METRICS_PATH = ACADEMIC_DIR / "measured_metrics.json"
CSS_PATH = ACADEMIC_DIR / "rapport_academique_medvision.css"

LOGO_SUPTECH = ASSETS_DIR / "logo_suptech_sante.png"
LOGO_UIB = ASSETS_DIR / "logo_uib.png"
LOGO_PROJECT = ASSETS_DIR / "logo_medvision_quant_2027.png"

OUT_MD = ACADEMIC_DIR / "MedVision_Quant_2027_Rapport_Academique_BAJJI.md"
OUT_PDF = ACADEMIC_DIR / "MedVision_Quant_2027_Rapport_Academique_BAJJI.pdf"
OUT_DOCX = ACADEMIC_DIR / "MedVision_Quant_2027_Rapport_Academique_BAJJI.docx"

import fitz
import markdown
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor
from playwright.sync_api import sync_playwright


def _uri(path: Path) -> str:
    return path.resolve().as_uri()


def _protect_html_blocks(md_text: str) -> tuple[str, dict[str, str]]:
    """Extract raw HTML sections cleanly so python-markdown preserves nested structures."""
    placeholders: dict[str, str] = {}
    idx = 0

    def _stash(block: str) -> str:
        nonlocal idx
        key = f"@@RAW_HTML_{idx}@@"
        idx += 1
        placeholders[key] = block
        return f"\n\n{key}\n\n"

    marker = "\n# Sommaire"
    if '<div class="cover-page">' in md_text and marker in md_text:
        head, tail = md_text.split(marker, 1)
        md_text = _stash(head) + marker + tail

    fig_pat = re.compile(
        r'<div class="fig-box">\s*<img[^>]*/?>\s*<div class="fig-cap">.*?</div>\s*</div>',
        flags=re.DOTALL,
    )
    md_text = fig_pat.sub(lambda m: _stash(m.group(0)), md_text)

    for tag_pat in (
        r'<ul class="toc-list">.*?</ul>',
        r'<div class="math-display">.*?</div>',
        r'<div class="note-marge">.*?</div>',
        r'<div class="tbl-caption">.*?</div>',
    ):
        md_text = re.sub(tag_pat, lambda m: _stash(m.group(0)), md_text, flags=re.DOTALL)

    return md_text, placeholders


def _render_pdf_once(md_text: str, out_pdf: Path) -> int:
    protected, placeholders = _protect_html_blocks(md_text)
    html_body = markdown.markdown(protected, extensions=["tables", "fenced_code", "sane_lists"])
    for key, block in placeholders.items():
        html_body = html_body.replace(f"<p>{key}</p>", block).replace(key, block)

    css_text = CSS_PATH.read_text(encoding="utf-8")
    html = f"""<!DOCTYPE html>
<html lang="fr">
<head><meta charset="utf-8"><style>{css_text}</style></head>
<body>{html_body}</body>
</html>"""

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", dir=ACADEMIC_DIR, encoding="utf-8", delete=False) as tmp:
        tmp.write(html)
        tmp_path = Path(tmp.name)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.goto(tmp_path.resolve().as_uri(), wait_until="load", timeout=15000)
            page.pdf(
                path=str(out_pdf),
                format="A4",
                print_background=True,
                margin={"top": "1.75cm", "bottom": "1.75cm", "left": "1.6cm", "right": "1.6cm"},
            )
            browser.close()
    finally:
        tmp_path.unlink(missing_ok=True)

    with fitz.open(str(out_pdf)) as pdf_doc:
        return len(pdf_doc)


def compile_pdf(md_text: str, out_pdf: Path) -> tuple[int, str]:
    """Two-pass PDF build so the Sommaire receives exact, real page numbers."""
    _render_pdf_once(md_text, out_pdf)

    toc_targets = [
        ("1. Introduction et Contexte Médical", "1. Introduction et Contexte Médical"),
        ("1.1 Problématique clinique en neuro-oncologie", "1.1 Problématique clinique en neuro-oncologie et radiologie multi-modale"),
        ("1.2 Souveraineté hospitalière et contraintes matérielles", "1.2 Souveraineté hospitalière et contraintes matérielles (GTX 1650 Ti)"),
        ("1.3 Objectifs techniques du mini-projet", "1.3 Objectifs techniques du mini-projet"),
        ("2. Prétraitement et Amélioration des Images Médicales", "2. Prétraitement et Amélioration des Images Médicales (Imaging Enhancing)"),
        ("2.1 Uniformisation physique, échelle Hounsfield et anonymisation", "2.1 Uniformisation physique, échelle Hounsfield et anonymisation RGPD/HIPAA"),
        ("2.2 Fenêtrage radiologique", "2.2 Fenêtrage radiologique (Window/Level) et rehaussement adaptatif"),
        ("2.3 Normalisation statistique dédiée aux modèles", "2.3 Normalisation statistique dédiée aux modèles (Z-score, seuillage HU, gradients)"),
        ("2.4 Amélioration géométrique et surfacique", "2.4 Amélioration géométrique et surfacique (Recalage SimpleITK et lissage Taubin)"),
        ("3. Jeu de Données Utilisé et Caractéristiques Techniques", "3. Jeu de Données Utilisé et Caractéristiques Techniques (Dataset &amp; Infos)"),
        ("3.1 Justification et reproductibilité du jeu de données", "3.1 Justification et reproductibilité du jeu de données calibré"),
        ("3.2 Description détaillée des examens", "3.2 Description détaillée des examens IRM 3D, CT 3D et Radiographie 2D"),
        ("3.3 Sources externes des données", "3.3 Sources externes des données et indexation PACS SQLite"),
        ("4. Méthodes Scientifiques et Technologies Implémentées", "4. Méthodes Scientifiques et Technologies Implémentées"),
        ("4.1 Orchestration logicielle et exclusion mutuelle", "4.1 Orchestration logicielle et exclusion mutuelle CUDA (VRAMManager)"),
        ("4.2 Quantification adaptative Dual-Pass", "4.2 Quantification adaptative Dual-Pass (INT8 → FP32) et moteurs multi-modaux"),
        ("4.3 Extraction radiomique physique et maillage 3D", "4.3 Extraction radiomique physique et maillage 3D"),
        ("4.4 Jumeau numérique 4D par équation de Fisher", "4.4 Jumeau numérique 4D par équation de Fisher–Kolmogorov et modèle LQ"),
        ("4.5 IA explicable contrefactuelle", "4.5 IA explicable contrefactuelle « Jumeau Sain » et bandes conformelles"),
        ("4.6 Copilote vérifié, commande vocale", "4.6 Copilote vérifié, commande vocale stérile et recalage 4D"),
        ("5. Résultats Expérimentaux, Validation et Conclusion", "5. Résultats Expérimentaux, Validation et Conclusion"),
        ("5.1 Benchmark matériel à 3 voies sur GTX 1650 Ti", "5.1 Benchmark matériel à 3 voies sur GTX 1650 Ti"),
        ("5.2 Analyse multi-modale et restitutions 3D", "5.2 Analyse multi-modale et restitutions 3D dans la station Next.js 15"),
        ("5.3 Validation transversale multi-organes", "5.3 Validation transversale multi-organes et examens réels (Os, Cerveau, Poumon, PET)"),
        ("5.4 Simulations thérapeutiques", "5.4 Simulations thérapeutiques du Jumeau Numérique 4D (0 à 12 mois)"),
        ("5.5 Preuve causale contrefactuelle et suivi longitudinal", "5.5 Preuve causale contrefactuelle et suivi longitudinal RECIST 1.1"),
        ("5.6 Bilan de vérification, cas d'échec", "5.6 Bilan de vérification, cas d'échec, outils d'IA et conclusion générale"),
        ("Références Bibliographiques", "Références Bibliographiques"),
    ]

    page_map: dict[str, int] = {}
    with fitz.open(str(out_pdf)) as pdf_doc:
        for pno in range(2, len(pdf_doc)):  # Skip cover (0) & Sommaire (1)
            txt = pdf_doc[pno].get_text("text")
            for needle, toc_lbl in toc_targets:
                if toc_lbl not in page_map and needle in txt:
                    page_map[toc_lbl] = pno + 1

    updated_md = md_text
    for _needle, toc_lbl in toc_targets:
        pg = page_map.get(toc_lbl)
        if pg is not None:
            updated_md = re.sub(
                rf"(<span>{re.escape(toc_lbl)}</span>)<span[^>]*>.*?</span>",
                rf'\1<span class="toc-tag">p. {pg}</span>',
                updated_md,
                count=1,
            )

    n_pages = _render_pdf_once(updated_md, out_pdf)
    print(f"[PDF] Généré : {out_pdf} ({n_pages} pages, sommaire paginé)")
    return n_pages, updated_md


def build_report_markdown(m: dict) -> str:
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

    def _m(mode_key: str, month: int, field: str = "simulated_volume_cm3") -> float:
        for pt in pde[mode_key]["milestones"]:
            if int(pt["month"]) == month:
                return float(pt[field])
        return 0.0

    cover_html = f"""<div class="cover-page">
  <div>
    <div class="cover-logos-bar">
      <img class="logo-left" src="{_uri(LOGO_SUPTECH)}" alt="SupTech Santé Essaouira" />
      <img class="logo-right" src="{_uri(LOGO_UIB)}" alt="Université Internationale Bleue (UIB)" />
    </div>
    <div class="cover-inst">
      <div class="cover-inst-main">
        École Supérieure en Génie Biomédical et des Techniques de Santé — SupTech Santé Essaouira<br/>
        Université Internationale Bleue (UIB)
      </div>
      <div class="cover-inst-sub">
        Cycle Ingénieur — 2<sup>ème</sup> Année &nbsp;|&nbsp; Filière : Génie Digital et Intelligence Artificielle en Santé (GDIAS 2)
      </div>
    </div>
  </div>

  <div class="cover-hero">
    <img class="cover-project-logo" src="{_uri(LOGO_PROJECT)}" alt="Logo MedVision-Quant 2027" />
    <div class="cover-nature">Mini-Projet d'Imagerie Médicale</div>
    <div class="cover-title">
      Station Clinique Hors-Ligne d'Imagerie Multi-Modale, Prétraitement Quantitatif, Jumeau Numérique Oncologique 4D et IA Edge Quantifiée
    </div>
    <p class="cover-subtitle">
      Architecture locale sous Windows 11 et NVIDIA GTX 1650 Ti (4 Go VRAM) : Rehaussement multi-échelle, Segmentation INT8→FP32, Modélisation EDP et Suivi RECIST 1.1
    </p>
  </div>

  <div>
    <table class="cover-author-block">
      <tr>
        <td class="lbl">Réalisé par</td>
        <td class="val"><strong>El Mehdi BAJJI</strong> — Élève-ingénieur en 2<sup>ème</sup> année GDIAS</td>
      </tr>
      <tr>
        <td class="lbl">Établissements</td>
        <td class="val">SupTech Santé Essaouira &amp; Université Internationale Bleue (UIB)</td>
      </tr>
      <tr>
        <td class="lbl">Plateforme d'exécution</td>
        <td class="val">Windows 11 — {tel['device_name']} ({tel['vram_total_mb']:.0f} Mo VRAM, sans Tensor Cores) &amp; {tel['ram_total_gb']:.2f} Go RAM</td>
      </tr>
      <tr>
        <td class="lbl">Environnement logiciel</td>
        <td class="val">Python 3.13 (PyTorch, MONAI, ONNX Runtime, SimpleITK, FastAPI) &amp; Next.js 15 / Three.js</td>
      </tr>
      <tr>
        <td class="lbl">Année universitaire</td>
        <td class="val">2026 – 2027</td>
      </tr>
    </table>
  </div>

  <div class="cover-bottom-note">
    Mini-projet d'imagerie médicale réalisé intégralement en exécution locale hors-ligne (zéro cloud, zéro Docker obligatoire).<br/>
    Toutes les mesures, courbes et captures présentées proviennent directement des essais reproductibles sur la station cible.
  </div>
</div>
"""

    md = f"""{cover_html}

# Sommaire &amp; Abréviations

<ul class="toc-list">
  <li class="toc-chap"><span>1. Introduction et Contexte Médical</span><span></span></li>
  <li class="toc-sec"><span>1.1 Problématique clinique en neuro-oncologie et radiologie multi-modale</span><span></span></li>
  <li class="toc-sec"><span>1.2 Souveraineté hospitalière et contraintes matérielles (GTX 1650 Ti)</span><span></span></li>
  <li class="toc-sec"><span>1.3 Objectifs techniques du mini-projet</span><span></span></li>
  <li class="toc-chap"><span>2. Prétraitement et Amélioration des Images Médicales (Imaging Enhancing)</span><span></span></li>
  <li class="toc-sec"><span>2.1 Uniformisation physique, échelle Hounsfield et anonymisation RGPD/HIPAA</span><span></span></li>
  <li class="toc-sec"><span>2.2 Fenêtrage radiologique (Window/Level) et rehaussement adaptatif</span><span></span></li>
  <li class="toc-sec"><span>2.3 Normalisation statistique dédiée aux modèles (Z-score, seuillage HU, gradients)</span><span></span></li>
  <li class="toc-sec"><span>2.4 Amélioration géométrique et surfacique (Recalage SimpleITK et lissage Taubin)</span><span></span></li>
  <li class="toc-chap"><span>3. Jeu de Données Utilisé et Caractéristiques Techniques (Dataset &amp; Infos)</span><span></span></li>
  <li class="toc-sec"><span>3.1 Justification et reproductibilité du jeu de données calibré</span><span></span></li>
  <li class="toc-sec"><span>3.2 Description détaillée des examens IRM 3D, CT 3D et Radiographie 2D</span><span></span></li>
  <li class="toc-sec"><span>3.3 Sources externes des données et indexation PACS SQLite</span><span></span></li>
  <li class="toc-chap"><span>4. Méthodes Scientifiques et Technologies Implémentées</span><span></span></li>
  <li class="toc-sec"><span>4.1 Orchestration logicielle et exclusion mutuelle CUDA (VRAMManager)</span><span></span></li>
  <li class="toc-sec"><span>4.2 Quantification adaptative Dual-Pass (INT8 → FP32) et moteurs multi-modaux</span><span></span></li>
  <li class="toc-sec"><span>4.3 Extraction radiomique physique et maillage 3D</span><span></span></li>
  <li class="toc-sec"><span>4.4 Jumeau numérique 4D par équation de Fisher–Kolmogorov et modèle LQ</span><span></span></li>
  <li class="toc-sec"><span>4.5 IA explicable contrefactuelle « Jumeau Sain » et bandes conformelles</span><span></span></li>
  <li class="toc-sec"><span>4.6 Copilote vérifié, commande vocale stérile et recalage 4D</span><span></span></li>
  <li class="toc-chap"><span>5. Résultats Expérimentaux, Validation et Conclusion</span><span></span></li>
  <li class="toc-sec"><span>5.1 Benchmark matériel à 3 voies sur GTX 1650 Ti</span><span></span></li>
  <li class="toc-sec"><span>5.2 Analyse multi-modale et restitutions 3D dans la station Next.js 15</span><span></span></li>
  <li class="toc-sec"><span>5.3 Validation transversale multi-organes et examens réels (Os, Cerveau, Poumon, PET)</span><span></span></li>
  <li class="toc-sec"><span>5.4 Simulations thérapeutiques du Jumeau Numérique 4D (0 à 12 mois)</span><span></span></li>
  <li class="toc-sec"><span>5.5 Preuve causale contrefactuelle et suivi longitudinal RECIST 1.1</span><span></span></li>
  <li class="toc-sec"><span>5.6 Bilan de vérification, cas d'échec, outils d'IA et conclusion générale</span><span></span></li>
  <li class="toc-chap"><span>Références Bibliographiques</span><span></span></li>
</ul>

## Liste des Abréviations

| Sigle | Signification Complète | Rôle dans MedVision-Quant 2027 |
| :--- | :--- | :--- |
| **CUDA / VRAM** | Compute Unified Device Architecture / Video RAM | Mémoire GPU GTX 1650 Ti plafonnée logiciellement sous 3 300 Mo |
| **CTR** | Cardiothoracic Ratio (Ratio Cardiothoracique) | Indicateur de cardiomégalie sur radiographie thoracique PA |
| **DICOM / NIfTI** | Digital Imaging and Communications in Medicine / Neuroimaging Informatics | Formats cliniques normalisés d'acquisition 2D et volumique 3D |
| **EDP** | Équation aux Dérivées Partielles | Simulation spatio-temporelle de l'infiltration tumorale (Fisher–Kolmogorov) |
| **GLCM** | Gray-Level Co-occurrence Matrix | Quantification de l'hétérogénéité texturale intra-tumorale (32 niveaux) |
| **HU** | Unités Hounsfield (Hounsfield Units) | Échelle physique calibrée des densités tomodensitométriques (CT) |
| **LCR** | Liquide Céphalo-Rachidien | Compartiment anatomique ventriculaire et sous-arachnoïdien |
| **LQ** | Modèle Linéaire-Quadratique | Fraction de survie cellulaire après irradiation fractionnée (Gy) |
| **NCC** | Normalized Cross-Correlation | Mesure de fidélité d'alignement avant et après recalage 4D |
| **ONNX / INT8** | Open Neural Network Exchange / Quantifié 8 bits | Exécution CPU rapide du réseau éclaireur et de la segmentation interactive |
| **PACS** | Picture Archiving and Communication System | Serveur local SQLite/DICOMweb (QIDO-RS, STOW-RS, WADO-RS) |
| **RECIST 1.1** | Response Evaluation Criteria in Solid Tumors | Standard international de mesure du plus grand diamètre axial lésionnel |
| **VDT** | Volumetric Doubling Time | Temps de doublement volumétrique estimé entre <i>T</i><sub>0</sub> et <i>T</i><sub>1</sub> |
| **WL / WW** | Window Level / Window Width | Fenêtrage radiologique de contraste des images 12–16 bits |
| **XAI** | Explainable Artificial Intelligence | Preuve causale par Jumeau Sain contrefactuel et incertitude conformelle |

# 1. Introduction et Contexte Médical

## 1.1 Problématique clinique en neuro-oncologie et radiologie multi-modale

L'interprétation des examens d'imagerie médicale constitue aujourd'hui le pivot du diagnostic, du bilan d'extension et du suivi thérapeutique en oncologie. Toutefois, l'analyse purement visuelle réalisée sur console radiologique se heurte à plusieurs limites bien identifiées en pratique clinique. Dans le cas des tumeurs cérébrales primitives comme le gliome, la bordure rehaussée visible en IRM pondérée <i>T</i><sub>1</sub> après injection de gadolinium ne reflète que la fraction dense du tissu néoplasique : des cellules tumorales isolées migrent en réalité bien au-delà de cette frontière apparente, en suivant préférentiellement les faisceaux myélinisés de la substance blanche. Sans outil mathématique capable d'estimer cette diffusion invisible et de simuler la réponse biologique à une chirurgie ou à une radiothérapie, l'évaluation des marges de résection et du risque de récidive reste largement empirique.

Parallèlement, un service de radiologie ou un bloc opératoire manipule rarement une seule modalité isolée. Le praticien est amené à consulter dans la même journée une IRM cérébrale volumétrique pour suivre l'évolution d'un gliome entre deux visites (<i>T</i><sub>0</sub> et <i>T</i><sub>1</sub>), un scanner tomodensitométrique (CT) en unités Hounsfield pour inspecter la trame osseuse crânienne ou un ostéome, et une radiographie thoracique 2D pour dépister un nodule pulmonaire ou mesurer un ratio cardiothoracique. Or, les outils actuels dispersent souvent ces modalités entre plusieurs logiciels spécialisés, et expriment peu de grandeurs physiques normalisées telles que le volume tumoral réel en cm³, le plus grand diamètre axial **RECIST 1.1** en millimètres, les descripteurs texturaux **GLCM** ou le temps de doublement volumétrique.

## 1.2 Souveraineté hospitalière et contraintes matérielles (GTX 1650 Ti)

Une grande partie des plateformes d'IA médicale récemment publiées présuppose l'accès à des grappes GPU distantes dans le cloud ou à des serveurs équipés de cartes professionnelles à très large mémoire (24 à 80 Go de VRAM). En milieu clinique courant, cette architecture pose deux difficultés majeures. Sur le plan réglementaire et éthique, l'exportation de dossiers DICOM hors de l'établissement expose les données de santé aux risques de fuite et complique la conformité aux cadres RGPD, HIPAA et à la loi 09-08. Sur le plan matériel, un poste hospitalier ou universitaire standard fonctionne sous **Windows 11** avec un GPU grand public de capacité modeste, ici une **NVIDIA GeForce GTX 1650 Ti dotée de 4 096 Mo de VRAM** (architecture Turing).

Ce composant impose des contraintes techniques précises qui ont guidé l'ensemble de notre ingénierie. D'abord, la famille GTX 1650 ne possède **aucun Tensor Core**, ce qui rend le format numérique `torch.bfloat16` incompatible sur CUDA et oblige à travailler en simple précision `float32` sur GPU ou en quantification entière `INT8` sur CPU. Ensuite, Windows et le rendu graphique du navigateur consomment déjà près de `1,7` à `2,0 Go` de mémoire vidéo ; la part disponible pour les modèles de deep learning doit donc rester strictement inférieure à **`3 300 Mo`** afin d'éviter tout dépassement mémoire (`Out Of Memory`). En contrepartie, la machine dispose de **`31,75 Go` de RAM système**, une ressource abondante que nous avons exploitée pour décharger les poids inactifs, exécuter l'inférence quantifiée ONNX, effectuer le recalage SimpleITK et résoudre des équations aux dérivées partielles 3D.

## 1.3 Objectifs techniques du mini-projet

Face à ce cahier des charges, **MedVision-Quant 2027** s'est donné pour objectif de concevoir, d'implémenter et de mesurer expérimentalement une station clinique **100 % hors-ligne** et **sans conteneurisation Docker obligatoire**, réunissant :
1. une chaîne complète d'ingestion, d'anonymisation RGPD/HIPAA et d'amélioration d'images multi-modales (IRM, CT, radiographie) archivée dans un PACS local SQLite ;
2. une architecture hybride CPU/GPU (`Adaptive Dual-Pass INT8 → FP32`) réduisant la latence et l'occupation VRAM sans perte de précision de contour ;
3. un jumeau numérique 4D résolvant localement sur CPU une équation de Fisher–Kolmogorov anisotrope pour comparer quatre protocoles thérapeutiques sur 12 mois ;
4. des mécanismes d'explicabilité causale (« Jumeau Sain » contrefactuel et zones conformelles à 95 %), un comparateur longitudinal 4D et un copilote clinique vérifié accompagnés d'une interface web interactive.

# 2. Prétraitement et Amélioration des Images Médicales (Imaging Enhancing)

En imagerie médicale quantitative, les données brutes issues d'un scanner, d'une IRM ou d'un capteur plan radiographique ne peuvent jamais être affichées ni transmises directement à un réseau neuronal sans préparation. Les intensités brutes varient sur `12` à `16 bits` (ou en nombres flottants arbitraires en IRM), contiennent parfois du bruit d'acquisition et s'accompagnent de métadonnées sensibles. Nous avons donc regroupé dans `backend/core/io_medical.py` et dans les différents moteurs de segmentation une chaîne structurée de prétraitement et d'amélioration d'images (*Imaging Enhancing*), détaillée étape par étape ci-dessous.

## 2.1 Uniformisation physique, échelle Hounsfield et anonymisation RGPD/HIPAA

Dès la lecture d'un fichier DICOM (`.dcm` ou série complète d'un dossier), d'un volume NIfTI (`.nii`, `.nii.gz`) ou d'une image standard (`.png`, `.jpg`), la fonction `load_medical_volume()` convertit les données vers une représentation interne unique `(Z, Y, X)` de type `float32`. Contrairement aux approches qui ignorent la géométrie de l'appareil, notre chargeur extrait systématiquement l'espacement voxel physique `(sz, sy, sx)` en millimètres, l'origine spatiale et la matrice de direction afin que toute mesure ultérieure (volume, surface, RECIST) reste exacte en unités réelles. Pour les coupes DICOM de tomodensitométrie, l'intensité brute stockée en entier non signé `16 bits` est immédiatement recalibrée en **unités Hounsfield (HU)** via la transformation linéaire :

<div class="math-display">
  <i>I</i><sub>HU</sub> &nbsp;=&nbsp; <i>m</i><sub>slope</sub> · <i>I</i><sub>brute</sub> &nbsp;+&nbsp; <i>b</i><sub>intercept</sub>
</div>

où `RescaleIntercept` vaut typiquement `−1024` en scanner crânien afin de replacer l'air à `−1000 HU`, l'eau/LCR autour de `0 HU` et l'os cortical dense au-delà de `+1000 HU`. Simultanément, le module d'anonymisation `anonymize_dicom_dataset()` purge `22` balises nominatives (`PatientName`, `PatientBirthDate`, `InstitutionName`, `ReferringPhysicianName`, `AccessionNumber`, etc.), supprime les balises propriétaires privées (`remove_private_tags()`) et remplace `PatientID` par un pseudonyme irréversible SHA-256 tronqué (`ANON-...`).

## 2.2 Fenêtrage radiologique (Window/Level) et rehaussement adaptatif

L'œil humain et les écrans conventionnels `8 bits` (`0` à `255` niveaux de gris) sont incapables de restituer simultanément les `2 600` à `4 096` niveaux de dynamique d'un examen CT ou IRM : sans transformation de contraste, une tumeur cérébrale ou une fracture fine apparaîtrait noyée dans une teinte grise uniforme. La fonction `apply_window()` applique donc un **rehaussement de contraste par fenêtrage linéaire borné** paramétré par le niveau central `WL` (*Window Level*) et la largeur de fenêtre `WW` (*Window Width*) :

<div class="math-display">
  <i>I</i><sub>affichée</sub> &nbsp;=&nbsp; 255 × clip
  <span style="font-size:1.25em;">(</span>
  <span class="frac"><span class="num"><i>I</i> − (<i>WL</i> − <i>WW</i> / 2)</span><span class="den"><i>WW</i></span></span>
  , 0, 1
  <span style="font-size:1.25em;">)</span>
</div>

Six préréglages cliniques normalisés sont disponibles dans l'interface et côté serveur : **Brain** (`WL = 40`, `WW = 80`), **Subdural** (`75 / 215`), **Bone** (`400 / 1800` pour isoler les structures osseuses corticales et trabéculaires), **Lung** (`−600 / 1500` pour le parenchyme pulmonaire aéré), **Soft Tissue** et **Mediastinum** (`50 / 350`). Pour l'IRM et la radiographie thoracique, dont l'échelle d'intensité n'est pas absolue d'un constructeur à l'autre, le mode `Auto` met en œuvre un **rehaussement adaptatif par percentiles robustes** : le programme écarte le fond noir en sélectionnant uniquement les voxels supérieurs au minimum, calcule le 1<sup>er</sup> percentile (<i>P</i><sub>1</sub>) et le 99,5<sup>ème</sup> percentile (<i>P</i><sub>99,5</sub>), puis étire dynamiquement la plage utile `[P₁, P₉₉,₅]` sur `[0, 255]`. Cette technique supprime l'effet écrasant des artéfacts métalliques ou des pics isolés tout en révélant nettement le contraste entre substance blanche, substance grise et anneau tumoral.

## 2.3 Normalisation statistique dédiée aux modèles (Z-score, seuillage HU, gradients)

En amont de l'inférence neuronale, chaque modalité bénéficie d'un rehaussement spécifique du signal utile pour stabiliser l'apprentissage et la prédiction :

* **IRM Cérébrale 3D (`normalize_mri_volume`) :** Afin d'éviter que le vaste volume d'air entourant la tête ne fausse les statistiques globales, le calcul de la moyenne μ<sub>nz</sub> et de l'écart-type σ<sub>nz</sub> s'effectue uniquement sur les voxels non nuls de l'encéphale (échantillonnés rapidement avec un pas `::2`). Le volume est ensuite centré-réduit par **normalisation Z-score** puis borné dans l'intervalle `[−3, 5]` :
<div class="math-display">
  <i>I</i><sub>Z</sub> &nbsp;=&nbsp; clip
  <span style="font-size:1.25em;">(</span>
  <span class="frac"><span class="num"><i>I</i> − μ<sub>nz</sub></span><span class="den">σ<sub>nz</sub> + 10<sup>−5</sup></span></span>
  , −3, 5
  <span style="font-size:1.25em;">)</span>
</div>

* **Scanner CT Osseux (`segment_ct_bone_3d`) :** Les valeurs Hounsfield subissent un recalibrage linéaire centré autour du seuil osseux (`I_norm = clip((I_HU − 50) / 700, 0, 1,5)`), ce qui amène l'os cortical/trabéculaire (`≥ 300 HU`) au-dessus de `~0,35`. Après inférence par `CTBoneRefiner3D`, un post-traitement morphologique applique une fermeture binaire (`binary_closing`), élimine les stries isolées inférieures à `100` voxels par étiquetage de composantes connexes et comble les cavités internes (`binary_fill_holes`).
* **Radiographie Thorax (`xray_engine.py`) :** L'image 2D est normalisée par étirement `[1 %, 99,5 %]` puis rééchantillonnée bilinéairement à `224 × 224` pixels avant standardisation vers le réseau ResNet-18, tandis qu'un lissage gaussien (`σ = 2,0`) stabilise l'extraction des profils d'intensité thoracique servant à mesurer automatiquement la largeur médiastinale et pulmonaire.
* **Segmentation Interactive ONNX (`PromptSegNet2D`) :** Pour guider le réseau léger sur un simple clic ou une boîte englobante du radiologue, nous construisons une **image multi-canaux d'amélioration locale** composée de trois cartes complémentaires : (1) une carte d'affinité gaussienne d'intensité autour du pixel ou du patch ciblé, (2) un a priori spatial gaussien décroissant depuis la région pointée, et (3) une **carte de rehaussement des contours** obtenue par norme du gradient `hypot(∂ₓ, ∂ᵧ)` appliquée après filtrage gaussien léger (`σ = 0,8`).

## 2.4 Amélioration géométrique et surfacique (Recalage SimpleITK et lissage Taubin)

L'amélioration ne porte pas uniquement sur les niveaux de gris : elle concerne aussi l'alignement géométrique et le rendu volumique. Entre deux examens successifs <i>T</i><sub>0</sub> et <i>T</i><sub>1</sub>, les mouvements ou inclinaisons de la tête du patient perturbent toute soustraction voxel à voxel. Notre chaîne longitudinale (`longitudinal_4d.py`) applique un recalage 3D en deux étages (Rigide puis Affine) optimisant l'**Information Mutuelle de Mattes**, suivi d'un rééchantillonnage trilinéaire pour les intensités et au plus proche voisin pour les masques binaires afin de préserver la netteté des frontières tumorales.

Enfin, les surfaces 3D extraites directement par *Marching Cubes* présentent naturellement un effet d'escalier dû à la grille discrète des voxels. Le module `mesh_3d.py` applique donc un **lissage itératif de Taubin** (`λ = 0,45`, `ν = −0,47`, `6` à `8` itérations, avec repli Laplacien si nécessaire) suivi d'une réorientation des normales (`fix_normals()`). Contrairement à un lissage Laplacien simple qui rétracte artificiellement le volume tumoral, le filtre de Taubin alterne contraction et expansion pour lisser les facettes tout en conservant le volume physique réel pour l'export `.STL` et la visualisation Three.js.

<div class="tbl-caption">Tableau 2.1 — Synthèse des opérations de prétraitement et d'amélioration appliquées par modalité.</div>

| Modalité | Calibration &amp; Filtrage | Rehaussement de Contraste | Normalisation Modèle IA | Post-Traitement &amp; Géométrie |
| :--- | :--- | :--- | :--- | :--- |
| **IRM Cérébrale 3D** | Conversion `float32`, grille `(128,160,160)` | Auto-fenêtrage robuste `[P₁ ; P₉₉,₅]` | Z-score non nul écrêté `[−3 ; 5]` | Recalage Rigide+Affine ; Taubin `8` itér. |
| **CT Crânien 3D** | Calibration HU (`RescaleIntercept = −1024`) | Presets `Bone (400/1800)`, `Brain (40/80)` | Recalibrage `(HU − 50) / 700` `[0 ; 1,5]` | Fermeture + filtre `< 100` vox. + Taubin `6` itér. |
| **Radio Thorax 2D** | Anonymisation DICOM `22` tags + SHA-256 | Percentiles `[1 % ; 99,5 %]` + `σ = 2,0` (CTR) | Redimensionnement bilinéaire `224 × 224` | Carte Grad-CAM++ bilinéaire sur `512 × 512` |
| **Prompt ONNX 2D** | Étirement `[1 % ; 99,5 %]` sur coupe active | Affinité intensité + gradient `σ = 0,8` | Tenseur `3` canaux (affinité, prior, bords) | Remplissage topologique `binary_fill_holes` |

# 3. Jeu de Données Utilisé et Caractéristiques Techniques (Dataset &amp; Infos)

## 3.1 Justification et reproductibilité du jeu de données calibré

Pour garantir un fonctionnement immédiat 100 % autonome dès l'installation (`scripts/setup.ps1`) sans téléchargement externe ni utilisation de données hospitalières non anonymisées, nous avons développé un générateur de fantômes anatomiques multi-modaux (`scripts/generate_phantoms.py`) piloté par une graine pseudo-aléatoire fixe (`seed = 2027`). Ce jeu de données, stocké dans `data/samples/` et indexé dans `data/samples/manifest.json`, reproduit fidèlement les caractéristiques physiques, géométriques et pathologiques des acquisitions cliniques réelles : échelle Hounsfield tomodensitométrique, compartimentation anatomique cérébrale, hétérogénéité interne du gliome (nécrose centrale, anneau rehaussé, œdème), mouvements crâniens réalistes entre deux consultations et balises DICOM nominatives factices destinées à éprouver le module d'anonymisation.

## 3.2 Description détaillée des examens IRM 3D, CT 3D et Radiographie 2D

Le jeu de données comprend au total **neuf fichiers d'imagerie et d'annotations** regroupés en **quatre études cliniques complètes**, dont les propriétés exactes sont consignées dans le Tableau 3.1.

<div class="tbl-caption">Tableau 3.1 — Inventaire exhaustif et caractéristiques techniques du jeu de données (<code>data/samples/</code>).</div>

| Étude / Fichiers | Modalité &amp; Format | Grille &amp; Résolution | Plage d'Intensité / Labels | Spécificités Anatomiques &amp; Cliniques |
| :--- | :--- | :---: | :--- | :--- |
| **1. IRM Baseline (<i>T</i><sub>0</sub>)**<br/>`brain_mri_t0.nii.gz`<br/>`brain_mri_t0_mask.nii.gz`<br/>`brain_mri_tissues.nii.gz` | `MR` — NIfTI 3D (`float32` + `uint8`) | `128×160×160` (`3\u00a0276\u00a0800` vox.)<br/>`1,0×1,0×1,0\u00a0mm` | Fond 0, Scalp 160, Os 75, LCR 95, Subst. Grise 340, Subst. Blanche 470 ; Bruit σ = 9,0 | 5 classes tissulaires (`0`: Air, `1`: Crâne, `2`: LCR, `3`: GM, `4`: WM) ; Gliome lobulé centre `(65, 69, 97)` de **7\u00a0793 voxels** terrain-vérité avec nécrose (~260), couronne rehaussée (~890) et œdème (`×1,18 + 90`) |
| **2. IRM Suivi (+90 j, <i>T</i><sub>1</sub>)**<br/>`brain_mri_t1.nii.gz`<br/>`brain_mri_t1_mask.nii.gz` | `MR` — NIfTI 3D compressé | `128×160×160` vox.<br/>`1,0×1,0×1,0\u00a0mm` | Contraste identique à <i>T</i><sub>0</sub> après transformation `Euler3DTransform` | Tumeur élargie à **13\u00a0886 voxels** terrain-vérité ; désalignement synthétique volontaire : rotations `(1,8°, −2,4°, +3,8°)` et translation `(2,4 ; −2,0 ; 1,5)\u00a0mm` |
| **3. CT Crânien 3D &amp; Coupe**<br/>`ct_cranial_bone.nii.gz`<br/>`ct_cranial_slice64.dcm` | `CT` — NIfTI 3D + DICOM `16\u00a0bits` (`Z = 64`) | `128×160×160` vox.<br/>`1,0×1,0×1,0\u00a0mm` | **−1024,0 à +1567,69\u00a0HU** (σ<sub>bruit</sub> = 14\u00a0HU)<br/>`RescaleIntercept = −1024` | Air (−1000 HU), sinus (−920 HU), LCR (+6 HU), encéphale (+38 HU), scalp (+45 HU), os trabéculaire (+440 HU), rachis (+980 HU), os cortical (+1220 HU) et **ostéome temporal droit (+1520\u00a0HU)** |
| **4. Radio Thorax PA 2D**<br/>`cxr_thorax_nodule.dcm`<br/>`cxr_thorax_nodule.png` | `CR` — DICOM `16\u00a0bits` + PNG `8\u00a0bits` | `1×512×512` px<br/>`0,7×0,7\u00a0mm` | `[0 ; 1]` normalisé → `[0 ; 4095]` (DICOM) / `[0 ; 255]` (PNG) | Champs pulmonaires avec côtes, clavicules, rachis, cœur, trame vasculaire et **nodule pulmonaire droit** en `(196, 168)` ; balises PHI factices (`BENALI^YOUSSEF`, `CHU-MAR-2027-0719`) |

Deux propriétés du jeu de données méritent d'être soulignées sur le plan expérimental. Premièrement, la paire IRM longitudinale (`1001` et `1002`) intègre une véritable rotation et translation dans l'espace 3D via `SimpleITK.Euler3DTransform` : les algorithmes de comparaison ne peuvent donc pas se contenter d'une simple différence soustractive directe sans commettre d'erreur géométrique, ce qui oblige le moteur `longitudinal_4d.py` à résoudre un véritable problème d'optimisation spatiale. Deuxièmement, l'atlas tissulaire `brain_mri_tissues.nii.gz` fournit la géométrie anatomique exacte (substance blanche, grise, LCR ventriculaire et boîte crânienne) exploitée directement par le solveur d'EDP du Jumeau Numérique pour calculer le tenseur de diffusivité hétérogène.

## 3.3 Sources externes des données et indexation PACS SQLite

Conformément aux bonnes pratiques académiques et à la protection des données médicales, les jeux d'images externes utilisés pour nos essais hors-distribution ne sont pas redistribués dans l'archive du code ; leurs sources officielles et caractéristiques sont récapitulées ci-dessous :

* **Poumon — Radiographie Thoracique Réelle (`MCUCXR_0104_1.png`, `512 × 512`) :** issue de la base clinique publique **Montgomery County Chest X-Ray Set** publiée par l'*U.S. National Library of Medicine (NIH)* (`https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip`), contenant `138` radiographies PA (`80` normales, `58` tuberculoses pathologiques confirmées).
* **Os — Radiographie DICOM Clinique Réelle (`RG3_UNCR.dcm`, `1760 × 1760`, `MONOCHROME1`) :** cliché extrémité osseuse issu du corpus pédagogique radiologique local permettant d'éprouver l'inversion automatique `MONOCHROME1` et la pseudonymisation de `7` champs PHI réels (`ANON-DBFAF3E044`), complété par des volumes CT de référence **TCIA (The Cancer Imaging Archive)**.
* **Cerveau &amp; PET Corps Entier (Unseen `seed = 4042`) :** volumes d'évaluation indépendants générés par `scripts/generate_multiorgan_test_cases.py` selon les distributions d'intensité des challenges **BraTS (RSNA-ASNR-MICCAI)** pour l'IRM hémisphérique gauche et **AutoPET (TCIA FDG-PET/CT)** pour le corps entier 18F-FDG (`Modality = PT`, `RescaleSlope = 0,001`).

Au démarrage du serveur FastAPI, le module `backend/core/local_pacs.py` scanne `data/samples/manifest.json` et enregistre automatiquement les études de référence dans une base relationnelle **SQLite** locale (`studies`, `series`, `instances`), sans nécessiter de serveur Docker Orthanc. Le serveur expose les points d'accès normalisés **DICOMweb** (`GET /dicomweb/studies` pour `QIDO-RS`, `GET /dicomweb/studies/{{uid}}/series` pour `WADO-RS`, `POST /dicomweb/studies` pour l'import `STOW-RS` de nouveaux examens par le clinicien), tout en conservant les études de référence triées en tête de liste (`ORDER BY is_sample DESC, study_uid ASC`).

# 4. Méthodes Scientifiques et Technologies Implémentées

## 4.1 Orchestration logicielle et exclusion mutuelle CUDA (VRAMManager)

L'ensemble de la plateforme repose sur une architecture découplée : un backend asynchrone **FastAPI / Uvicorn** exposant une vingtaine de routes REST et un flux **WebSocket** de télémétrie matérielle (`pynvml` + `psutil`), et un front-end clinique développé sous **Next.js 15 / TypeScript / Tailwind CSS** intégrant **Three.js** (rendu 3D WebGL interactif des maillages) et **Recharts** (courbes de croissance et benchmarks). L'ensemble démarre en une commande PowerShell (`scripts/dev.ps1`).

Sur le plan système, `backend/core/vram_manager.py` arbitre strictement l'utilisation des `4 Go` de VRAM de la GTX 1650 Ti selon le principe d'**exclusion mutuelle CUDA** :
* toute requête spécifiant `torch.bfloat16` est bloquée immédiatement par une exception `ValueError` ;
* un verrou d'exécution (`_exec_lock`) assure qu'au plus **un seul modèle neuronal PyTorch réside sur `cuda:0`** à un instant donné, tandis qu'un verrou séparé (`_state_lock`) laisse les lectures de télémétrie non bloquantes ;
* avant de monter un nouveau modèle sur GPU, l'ancien modèle actif est transféré vers les `31,75 Go` de RAM (`to("cpu")`), suivi d'un `gc.collect()` et d'un `torch.cuda.empty_cache()`, garantissant une consommation nettement inférieure au plafond de `3 300 Mo` ;
* toute inférence 3D volumétrique s'appuie sur `monai.inferers.sliding_window_inference` avec des fenêtres `roi_size = (96, 96, 96)`, `sw_batch_size = 1` et `overlap = 0,25`.

<div class="fig-box">
  <img src="{_uri(FIGURES_DIR / 'fig1_architecture_offline.png')}" alt="Architecture logique et matérielle MedVision-Quant 2027" />
  <div class="fig-cap"><strong>Figure 4.1 —</strong> Architecture complète hors-ligne de MedVision-Quant 2027 reliant la station Next.js 15, le PACS SQLite, le gestionnaire VRAMManager et les moteurs de calcul locaux.</div>
</div>

## 4.2 Quantification adaptative Dual-Pass (INT8 → FP32) et moteurs multi-modaux

Afin de contourner le coût d'une analyse `FP32` par fenêtre glissante sur l'intégralité d'un volume cérébral (`8` fenêtres `96³` pour `128 × 160 × 160`), nous avons implémenté dans `backend/models/adaptive_quant.py` une architecture en deux passes complémentaires :

1. **Passe 1 — Éclaireur INT8 sur CPU (ONNX Runtime) :** Le volume est rapidement rééchantillonné en grille `24 × 32 × 32` puis découpé en piles 2.5D de `3` coupes adjacentes (`[z−1, z, z+1]`). Un réseau U-Net léger `Scout25DUNet` exporté au format ONNX (`opset 18`) et quantifié dynamiquement en entiers 8 bits (`QuantType.QInt8`) s'exécute sur `CPUExecutionProvider` (`4` threads intra-op) sans mobiliser un seul mégaoctet de VRAM GPU. Il extrait par composante connexe la boîte englobante `96 × 96 × 96` centrée sur la lésion (`roi_bounds`).
2. **Passe 2 — Zoom chirurgical FP32 sur GTX 1650 Ti :** Seule la sous-région ciblée par la Passe 1 est soumise en `float32` au réseau 3D MONAI `UNet` (`channels=(16, 32, 64, 128)`, `BatchNorm3d`, `dropout=0,10`, ~`1,2M` paramètres) sur `cuda:0`.

Lors du développement, nos premiers essais de **quantification statique QDQ** sur un réseau convolutionnel **3D** complet (`Conv3d` + `Upsample`) sous ONNX Runtime CPU ont entraîné un effondrement total des prédictions (`Dice = 0,0`) dû à la saturation des plages d'activation 3D. La formulation **2.5D à quantification dynamique `QInt8`** a entièrement résolu ce problème en ramenant l'empreinte du scout à **`39,0 Ko` (`0,0381 Mo`)** tout en maintenant un Dice éclaireur de **`0,8450`**.

En complément de l'IRM 3D, trois moteurs spécialisés assurent la polyvalence multi-modale sous le contrôle de `VRAMManager` : `CTBoneRefiner3D` pour la segmentation osseuse tomodensitométrique (`ct_bone_3d.py`), un classifieur `ResNet-18` monocanal couplé à l'explicabilité **Grad-CAM++** et au calcul géométrique du **Ratio Cardiothoracique (`CTR`)** pour la radiographie thoracique (`xray_engine.py`), et `PromptSegNet2D` en ONNX CPU pour la segmentation interactive par clic ou boîte (`universal_seg.py`).

## 4.3 Extraction radiomique physique et maillage 3D

Le moteur `radiomics_engine.py` calcule sans aucune dépendance C++ externe (pure pile Python/NumPy/SciPy/scikit-image) les biomarqueurs géométriques et texturaux en unités physiques exactes (`sz, sy, sx` en `mm`) :
* **Volumétrie et RECIST 1.1 :** volume réel en `cm³` et `mm³` (`N_voxels × sz·sy·sx`), et recherche exacte du **plus grand diamètre axial RECIST 1.1** (`mm`) sur toutes les coupes en calculant les distances euclidiennes entre sommets de l'enveloppe convexe (`scipy.spatial.ConvexHull`).
* **Morphologie surfacique :** extraction locale d'isosurface par *Marching Cubes* donnant l'aire surfacique <i>A</i> (`cm²`) et la **sphéricité de Wadell** :
<div class="math-display">
  Ψ &nbsp;=&nbsp;
  <span class="frac"><span class="num">π<sup>1/3</sup> · (6 <i>V</i>)<sup>2/3</sup></span><span class="den"><i>A</i></span></span>
  ∈ [0, 1]
</div>

* **Statistiques et texture GLCM :** moyenne, écart-type, percentiles `P₁₀`, `P₅₀`, `P₉₀`, intervalle interquartile, asymétrie (*skewness*), aplatissement (*kurtosis*), entropie de Shannon à 32 classes, ainsi que `6` descripteurs de matrice de co-occurrence (**GLCM** : *contrast*, *dissimilarity*, *homogeneity*, *energy*, *correlation*, *ASM*) évalués sur la coupe axiale d'aire maximale (quantifiée en `31` niveaux de premier plan, distances `1` et `2`, `4` directions `0°, 45°, 90°, 135°`).
* **Reconstruction 3D exportable :** `mesh_3d.py` applique *Marching Cubes* (avec pas adaptatif `step_size = 3` lorsque les voxels actifs dépassent `60 000` comme sur le crâne CT complet) puis lissage de Taubin pour exporter les maillages `.STL` et `.OBJ`.

## 4.4 Jumeau numérique 4D par équation de Fisher–Kolmogorov et modèle LQ

Pour estimer l'évolution spatio-temporelle de la tumeur entre `0` et `12` mois sans recourir au GPU, `digital_twin_pde.py` résout sur CPU (par différences finies explicites vectorisées sur grille grossière `2×` avec pas temporel `Δt = 2,0 jours`) l'équation réaction-diffusion anisotrope de **Fisher–Kolmogorov** :

<div class="math-display">
  <span class="frac"><span class="num">∂<i>c</i></span><span class="den">∂<i>t</i></span></span>
  &nbsp;=&nbsp; ∇ · ( <i>D</i>(<b>x</b>) ∇<i>c</i> ) &nbsp;+&nbsp; ρ · <i>c</i>(1 − <i>c</i>) &nbsp;−&nbsp; <i>T</i>(<b>x</b>, <i>t</i>) · <i>c</i>
</div>

La conductivité spatiale <i>D</i>(<b>x</b>) est déduite automatiquement de l'atlas tissulaire (`brain_mri_tissues.nii.gz`) avec une mobilité cellulaire nettement plus élevée le long des fibres de **substance blanche** que dans la **substance grise**, tandis qu'une **condition aux limites de Neumann nulle** (<b>n</b> · (<i>D</i> ∇<i>c</i>) = 0) bloque strictement toute diffusion hors du parenchyme cérébral (ventricules LCR, os crânien et air). À l'instant initial, la concentration visible est complétée par un halo microscopique invisible décroissant selon la distance géodésique <i>d</i> au contour visible :

<div class="math-display">
  <i>c</i><sub>halo</sub>(<i>d</i>) &nbsp;=&nbsp; 0,28 · exp( −<i>d</i> / 4,2 mm )
</div>

Quatre régimes thérapeutiques « What-If » peuvent être simulés et comparés : (1) **Histoire Naturelle** sans traitement (`T = 0`), (2) **Résection Chirurgicale** supprimant dès `t = 0` les cellules tumorales dans une marge paramétrable de `0` à `15 mm`, (3) **Radiothérapie fractionnée** (`0` à `70 Gy`) utilisant le taux d'attrition dérivé du modèle **Linéaire-Quadratique (LQ)** calibré pour les gliomes (`α = 0,045 Gy⁻¹`, ratio `α/β = 10 Gy`) :

<div class="math-display">
  <i>S</i>(<i>d</i><sub>fx</sub>) &nbsp;=&nbsp; exp( −α <i>d</i><sub>fx</sub> − β <i>d</i><sub>fx</sub><sup>2</sup> )
</div>

et (4) **Thérapie Combinée (Résection + Radiothérapie)**. Le solveur retourne à la fois le volume visible (`c ≥ 0,35`), le halo microscopique périphérique (`0,08 ≤ c < 0,35`), le temps jusqu'à progression (**TTP**, seuil `+25 %` sur le volume baseline) et un score calibré de risque de récidive à 12 mois.

## 4.5 IA explicable contrefactuelle « Jumeau Sain » et bandes conformelles

Le module `counterfactual_xai.py` va au-delà des simples cartes d'activation en construisant une preuve causale contrefactuelle. Dans la région lésionnelle masquée, l'image pathologique est remplacée par une reconstruction saine anatomiquement cohérente (**inpainting harmonique itératif multi-échelle** guidé par la symétrie controlatérale de l'hémisphère sain en IRM 3D, ou par interpolation harmonique locale en radiographie 2D). L'image originale et son **Jumeau Sain** sont ensuite ré-évalués par le même réseau neuronal afin de mesurer la chute probabiliste causale directe Δ<i>P</i> = <i>P</i><sub>original</sub> − <i>P</i><sub>jumeau sain</sub> ainsi que la carte pixel à pixel `|Original − Jumeau Sain|`.

En parallèle, plusieurs inférences par **Test-Time Augmentation / MC Dropout** génèrent une distribution de cartes de probabilité permettant de calibrer **trois zones concentriques d'incertitude conformelle** au niveau de risque α = 0,05 (garantie statistique de couverture `1 − α ≥ 95 %`) : un cœur haute confiance (`≥ 95 %`), une marge d'infiltration incertaine, et une enveloppe extérieure de sécurité.

## 4.6 Copilote vérifié, commande vocale stérile et recalage 4D

L'assistance au diagnostic intègre trois briques complémentaires :
* **Copilote Anti-Hallucination (`copilot.py`, `verifier.py`) :** interroge **Ollama en local (`127.0.0.1:11434`)** avec appel direct des outils de calcul (`radiomics_engine`, `digital_twin_pde`, `adaptive_quant`), et bascule automatiquement sur un moteur clinique déterministe structuré si aucun modèle Ollama n'est chargé. Chaque réponse textuelle est auditée par `verifier.py`, qui confronte les mesures citées (`cm³`, `mm`, `%`, `TTP`) aux sorties réelles des moteurs, corrige toute discordance et génère des pastilles de vérification.
* **Commande Vocale Stérile (`voice_control.py`) :** associe la transcription acoustique locale **`faster-whisper` (INT8 sur CPU)** à un analyseur d'intention déterministe reconnaissant les commandes opératoires sans toucher au clavier ni à la souris.
* **Comparateur Longitudinal 4D (`longitudinal_4d.py`) :** aligne l'examen <i>T</i><sub>1</sub> sur <i>T</i><sub>0</sub> par recalage SimpleITK **Rigide puis Affine (Information Mutuelle de Mattes)**, calcule ΔVolume (`%`), ΔRECIST (`mm`), le Temps de Doublement Volumétrique (**VDT**) et la classe **RECIST 1.1** (`CR`, `PR`, `SD`, `PD`).

# 5. Résultats Expérimentaux, Validation et Conclusion

## 5.1 Benchmark matériel à 3 voies sur GTX 1650 Ti

Le banc d'essai automatisé `run_3way_benchmark()` exécute sur le volume IRM `128 × 160 × 160` un préchauffage CUDA/ONNX suivi de **trois essais chronométrés par mode** dont la médiane est consignée dans `benchmarks/adaptive_benchmark.json`. Cette méthodologie sur trois essais a été retenue après avoir constaté qu'une mesure unique subissait parfois des fluctuations d'ordonnancement Windows (oscillant entre `0,98×` et `1,15×` lors de pics CPU brefs).

<div class="tbl-caption">Tableau 5.1 — Benchmark matériel mesuré sur NVIDIA GeForce GTX 1650 Ti et CPU hôte (médiane de 3 essais).</div>

| Régime d'Inférence | Chemin d'Exécution | Latence Médiane | Pic VRAM CUDA | Empreinte Disque | Dice 3D | NSD @ 2 mm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A. Full FP32 Global** | `cuda:0` (`8` fenêtres `96³`) | {fp32['latency_ms']:.2f}\u00a0ms | {fp32['peak_vram_mb']:.2f}\u00a0Mo | {fp32['model_size_mb']:.3f}\u00a0Mo | {fp32['dice']:.4f} | {fp32['nsd_2mm']:.4f} |
| **B. Pure INT8 (Scout)** | `CPUExecutionProvider` ONNX | {int8['latency_ms']:.2f}\u00a0ms | 0,00\u00a0Mo | {int8['model_size_mb']:.4f}\u00a0Mo | {int8['dice']:.4f} | {int8['nsd_2mm']:.4f} |
| **C. Adaptive Dual-Pass** | `CPU INT8` ({dual['pass1_int8_ms']:.2f}\u00a0ms) → `cuda:0 FP32` ({dual['pass2_fp32_ms']:.2f}\u00a0ms) | **{dual['latency_ms']:.2f}\u00a0ms** | **{dual['peak_vram_mb']:.2f}\u00a0Mo** | {dual['model_size_mb']:.4f}\u00a0Mo *(scout)* | **{dual['dice']:.4f}** | **{dual['nsd_2mm']:.4f}** |

Par rapport à l'inférence FP32 sur le volume complet, l'architecture **Adaptive Dual-Pass** apporte une accélération réelle de **`{kpis['speedup_vs_fp32']:.2f}×`**, économise **`{kpis['vram_saved_pct']:.2f} %`** de VRAM CUDA (`{dual['peak_vram_mb']:.2f}` contre `{fp32['peak_vram_mb']:.2f} Mo`), réduit la taille du modèle d'exploration de **`{kpis['footprint_reduction_mb']:.3f} Mo`** (divisée par ~120) et conserve **`{kpis['dice_retention_pct']:.2f} %`** du Dice (`{kpis['nsd_retention_pct']:.2f} %` du NSD à 2 mm) en focalisant la haute précision sur la fenêtre tumorale `[18, 21, 52, 114, 117, 148]`.

<div class="fig-box">
  <img src="{_uri(FIGURES_DIR / 'fig2_quantization_benchmark.png')}" alt="Graphique comparatif 3 voies GTX 1650 Ti" />
  <div class="fig-cap"><strong>Figure 5.1 —</strong> Comparaison expérimentale des latences médianes, des pics de VRAM CUDA et de la fidélité Dice / NSD@2mm entre Full FP32, Pure INT8 et Adaptive Dual-Pass.</div>
</div>

<div class="fig-box">
  <img src="{_uri(FIGURES_DIR / 'ui_workspace4_quantization_lab.png')}" alt="Espace 4 Quantization Lab" />
  <div class="fig-cap"><strong>Figure 5.2 —</strong> Espace 4 (<em>Quantization Lab</em>) restituant en temps réel les métriques extraites de <code>benchmarks/adaptive_benchmark.json</code> dans l'interface Next.js.</div>
</div>

## 5.2 Analyse multi-modale et restitutions 3D dans la station Next.js 15

L'exécution successive des moteurs sur nos trois modalités montre une parfaite maîtrise de la consommation mémoire GPU et une extraction radiomique cohérente avec les géométries synthétiques générées.

<div class="tbl-caption">Tableau 5.2 — Mesures radiomiques, latences et empreintes VRAM relevées sur les trois modalités de test.</div>

| Modalité &amp; Examen | Moteur Exécuté | Temps Pipeline | Pic VRAM | Volume / Classe | RECIST 1.1 &amp; Descripteurs Clés |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **IRM Cérébrale 3D (<i>T</i><sub>0</sub>)** | `adaptive_dual_pass` | {mri['latency_ms']:.2f}\u00a0ms | {mri['peak_vram_mb']:.2f}\u00a0Mo | {mri['radiomics']['volume_cm3']:.3f}\u00a0cm³ | {mri['radiomics']['recist_max_diameter_mm']:.2f}\u00a0mm ; Aire {mri['radiomics']['surface_area_cm2']:.2f}\u00a0cm² ; Sphéricité {mri['radiomics']['sphericity']:.4f} ; {mri['mesh_faces']} faces STL |
| **CT Crânien 3D (Os)** | `ct_bone_refiner_3d` | {ct['latency_ms']:.2f}\u00a0ms | {ct['peak_vram_mb']:.2f}\u00a0Mo | {ct['radiomics']['volume_cm3']:.3f}\u00a0cm³ | {ct['radiomics']['recist_max_diameter_mm']:.2f}\u00a0mm ; Moy. {ct['radiomics']['intensity']['mean']:.1f}\u00a0HU ; {ct['mesh_faces']} faces STL |
| **Radio Thorax 2D** | `xray_2d_resnet18` | {cxr['latency_ms']:.2f}\u00a0ms | {cxr['peak_vram_mb']:.2f}\u00a0Mo | {cxr['primary_finding']} ({cxr['primary_probability']*100:.1f}\u00a0%) | Ratio CTR = {cxr['ctr_ratio']:.2f} ({cxr['ctr_status']}) ; ROI {cxr['radiomics']['volume_cm3']:.3f}\u00a0cm³ |

Les Figures 5.3, 5.4 et 5.5 illustrent la station de travail en conditions réelles d'utilisation lors du basculement entre l'IRM cérébrale 3D (maillage tumoral de `7 868` triangles), le CT crânien 3D (maillage osseux lissé de `19 466` triangles mettant clairement en relief l'ostéome temporal droit) et la radiographie thoracique 2D avec superposition de la carte Grad-CAM++.

<div class="fig-box">
  <img src="{_uri(FIGURES_DIR / 'ui_workspace1_mpr_3d.png')}" alt="Espace 1 IRM Cérébrale MPR et 3D" />
  <div class="fig-cap"><strong>Figure 5.3 —</strong> Espace 1 (<em>MPR &amp; 3D Viewer</em>) sur IRM cérébrale <i>T</i><sub>0</sub> : vues orthogonales synchronisées, maillage Three.js (7 868 triangles) et panneau radiomique en direct.</div>
</div>

<div class="fig-box">
  <img src="{_uri(FIGURES_DIR / 'ui_workspace1_ct_bone.png')}" alt="Espace 1 CT Crânien 3D" />
  <div class="fig-cap"><strong>Figure 5.4 —</strong> Basculement vers le scanner CT crânien 3D : reconstruction osseuse complète (19 466 triangles) après filtrage Taubin.</div>
</div>

<div class="fig-box">
  <img src="{_uri(FIGURES_DIR / 'ui_workspace1_cxr_gradcam.png')}" alt="Espace 1 Radiographie Thorax" />
  <div class="fig-cap"><strong>Figure 5.5 —</strong> Mode Radiographie Thoracique 2D affichant la carte de saillance Grad-CAM++ centrée sur le nodule pulmonaire droit et le CTR estimé (0,35 — Normal).</div>
</div>

## 5.3 Validation transversale multi-organes et examens réels (Os, Cerveau, Poumon, PET)

Afin d'éprouver la robustesse du système au-delà des quatre études de démonstration initiales, nous avons soumis le pipeline `scripts/test_dicom.py` à **quatre cas anatomiques distincts** sur la GTX 1650 Ti : deux examens hospitaliers réels (`RG3_UNCR.dcm` et `MCUCXR_0104_1.png` du jeu Montgomery NIH) et trois volumes DICOM indépendants unseen (`bone_unseen_femur_dicom`, `brain_unseen_dicom`, `wholebody_fdg_pet_dicom`). Les résultats réels mesurés figurent au Tableau 5.3 et à la Figure 5.6.

<div class="tbl-caption">Tableau 5.3 — Banc expérimental multi-organes hors-distribution et examens cliniques réels sur GTX 1650 Ti.</div>

| Cas Anatomique &amp; Source | Modalité &amp; Dimensions | Moteur Exécuté (`device`) | Latence Cold / Warm | Pic VRAM | Résultats Quantitatifs &amp; Analyse Critique |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Os — CT Fémur 3D** (`unseen`) | `CT` DICOM (`128×128×128`, `1 mm`) | `ct_bone_3d` (`cuda:0`) + ONNX | `955,31` / **`319,66 ms`** | **`101,98 Mo`** | Corticale + cal osseux segmentés (`125,503 cm³`, RECIST `48,1 mm`, moy. `886,6 HU`) |
| **Os — Cliché Réel** (`RG3_UNCR.dcm`) | `CR` DICOM (`1×1760×1760`) | `prompt_onnx` (`CPU`) | `895,30 ms` | **`0,00 Mo`** | Inversion **`MONOCHROME1`** auto (`true`), `7` champs PHI purgés, `26 058 px` (`26,06 cm³`) |
| **Cerveau — IRM 3D** (`unseen` vs GT) | `MR` DICOM (`128×160×160`, `1 mm`) | `adaptive_dual_pass` (`INT8→FP32`) | `1 181,42` / **`176,31 ms`** | **`48,45 Mo`** | **Dice = `0,6192`**, NSD = `0,4947`, Vol. `3,614 cm³` ; **XAI ΔP = −99,39 %** (`0,9939 → 0,0`) |
| **Poumon — Radio Réelle** (`MCUCXR_0104_1`) | `CR` PNG Hôpital Montgomery (`512×512`) | `xray_2d_resnet18` (`cuda:0`) | `1 235,19` / **`67,75 ms`** | **`202,79 Mo`** | **CTR = `0,398`** ; *domain-shift* TB : prédit `Pleural Effusion` (`0,6698`), **XAI ΔP = 0,0 %** |
| **Corps Entier — PET** (`18F-FDG PT` vs GT) | `PT` DICOM (`128×96×96`, `4 mm`) | `universal_prompt_onnx` (`CPU`) | `94,95` / **`88,28 ms`** | **`0,00 Mo`** | Foyer hypermétabolique exact `[78, 46, 36]`, **SUVmax = `14,533`** ; repli ONNX **Dice = `0,0885`** |

<div class="fig-box">
  <img src="{_uri(FIGURES_DIR / 'fig5_multiorgan_real_validation.png')}" alt="Validation multi-organes Os, Cerveau, Poumon réel et PET" />
  <div class="fig-cap"><strong>Figure 5.6 —</strong> Restitutions visuelles du banc multi-organes : CT Os 3D (1), IRM Cerveau unseen avec XAI causal (2), Radiographie réelle tuberculose Montgomery (3) et PET Corps Entier 18F-FDG (4).</div>
</div>

## 5.4 Simulations thérapeutiques du Jumeau Numérique 4D (0 à 12 mois)

Résolu en **`3,11` à `4,07` secondes** exclusivement sur le CPU, le modèle de Fisher–Kolmogorov reproduit fidèlement la cinétique tumorale attendue sur l'horizon d'un an (volume visible initial de `10,432 cm³` dans le masque binaire, correspondant à `10,746 cm³` après lissage initial de la condition de départ `c₀`).

<div class="tbl-caption">Tableau 5.4 — Comparaison des quatre scénarios thérapeutiques simulés sur 12 mois (100 % CPU).</div>

| Protocole Thérapeutique | Temps CPU | Vol. <i>T</i><sub>0</sub> (cm³) | Vol. <i>T</i>+6m (cm³) | Vol. <i>T</i>+12m (cm³) | Écart vs Non Traité | TTP (+25\u00a0%) | Risque Récidive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Histoire Naturelle (Non traité)** | {pde['natural_history']['runtime_seconds']:.3f}\u00a0s | {_m('natural_history', 0):.3f} | {_m('natural_history', 6):.3f} | {_m('natural_history', 12):.3f} *(réf. {pde['natural_history']['untreated_12m_volume_cm3']:.3f})* | — | {pde['natural_history']['time_to_progression_days']:.0f}\u00a0j | {pde['natural_history']['recurrence_risk_pct']:.1f}\u00a0% |
| **Résection Chirurgicale (5 mm)** | {pde['resection']['runtime_seconds']:.3f}\u00a0s | {_m('resection', 0):.3f} | {_m('resection', 6):.3f} | {pde['resection']['projected_12m_volume_cm3']:.3f} | −{pde['resection']['volume_reduction_vs_untreated_pct']:.2f}\u00a0% | {pde['resection']['time_to_progression_days']:.0f}\u00a0j | {pde['resection']['recurrence_risk_pct']:.1f}\u00a0% |
| **Radiothérapie LQ (60 Gy / 30 fx)** | {pde['radiotherapy']['runtime_seconds']:.3f}\u00a0s | {_m('radiotherapy', 0):.3f} | {_m('radiotherapy', 6):.3f} | {pde['radiotherapy']['projected_12m_volume_cm3']:.3f} | −{pde['radiotherapy']['volume_reduction_vs_untreated_pct']:.2f}\u00a0% | {pde['radiotherapy']['time_to_progression_days']:.0f}\u00a0j | {pde['radiotherapy']['recurrence_risk_pct']:.1f}\u00a0% |
| **Combiné (5 mm + 60 Gy)** | **{pde['combined']['runtime_seconds']:.3f}\u00a0s** | {_m('combined', 0):.3f} | {_m('combined', 6):.3f} | **{pde['combined']['projected_12m_volume_cm3']:.3f}** | **−{pde['combined']['volume_reduction_vs_untreated_pct']:.2f}\u00a0%** | Aucun (> 360 j) | **{pde['combined']['recurrence_risk_pct']:.1f}\u00a0%** |

On observe un phénomène biologiquement réaliste : bien que la chirurgie seule (`5 mm`) annule le volume macroscopique jusqu'à `T+6` mois, les cellules microscopiques résiduelles au-delà de la marge (`87,53 cm³` de halo à 6 mois) amorcent une reprise tumorale à `T+9` mois (`25,89 cm³`) puis atteignent `113,43 cm³` à 12 mois. L'association **Résection + Radiothérapie 60 Gy** réduit au contraire le halo résiduel à `0,052 cm³` à 12 mois, maintient le volume visible nul sur l'ensemble de l'année et fait chuter l'indicateur de risque de récidive de `100,0 %` à **`50,1 %`**.

<div class="fig-box">
  <img src="{_uri(FIGURES_DIR / 'fig3_digital_twin_therapies.png')}" alt="Trajectoires 4D du jumeau numérique" />
  <div class="fig-cap"><strong>Figure 5.7 —</strong> Courbes de croissance volumétrique sur 12 mois (A) et comparaison des volumes finaux avec risque de récidive estimé (B).</div>
</div>

<div class="fig-box">
  <img src="{_uri(FIGURES_DIR / 'ui_workspace2_digital_twin.png')}" alt="Interface Studio Jumeau Numérique" />
  <div class="fig-cap"><strong>Figure 5.8 —</strong> Espace 2 (<em>4D Digital Twin</em>) montrant la prédiction combinée à T+6 mois et la comparaison dynamique avec l'histoire naturelle non traitée.</div>
</div>

## 5.5 Preuve causale contrefactuelle et suivi longitudinal RECIST 1.1

En IRM cérébrale 3D, le remplacement harmonique de la lésion par un parenchyme sain contrefactuel fait passer la probabilité de pathologie de **`{x3['original_probability']*100:.2f} %`** à **`{x3['healthy_twin_probability']*100:.2f} %`**, attestant une attribution causale directe **Δ<i>P</i> = −{x3['causal_drop_delta_p']*100:.2f} %**. Sur la radiographie thoracique 2D (`{x2['primary_finding']}`), le même test abaisse la probabilité de `{x2['original_probability']*100:.2f} %` à `{x2['healthy_twin_probability']*100:.2f} %` (**Δ<i>P</i> = −{x2['causal_drop_delta_p']*100:.2f} %**). Les trois bandes d'incertitude conformelle (`α = 0,05`, couverture théorique `≥ 95 %`, quantile `q̂ = {x3['conformal_q_hat']:.4f}`) découpent l'espace tumoral en un cœur certain de **`{x3['zone_volumes_cm3']['high_confidence_core_95']:.3f} cm³`**, une marge incertaine de **`{x3['zone_volumes_cm3']['uncertain_infiltration_margin']:.3f} cm³`** et une enveloppe extérieure de sécurité de **`{x3['zone_volumes_cm3']['conformal_outer_safety_bound']:.3f} cm³`**.

Sur le suivi longitudinal à `+{lg['days_between']:.0f}` jours entre <i>T</i><sub>0</sub> et <i>T</i><sub>1</sub>, le recalage 3D SimpleITK Rigide + Affine améliore la corrélation croisée normalisée de **`{lg['registration_ncc_before']:.4f}`** à **`{lg['registration_ncc_after']:.4f}`**. La mesure après alignement indique une progression modérée de `{lg['baseline_volume_cm3']:.3f} cm³` (`{lg['baseline_recist_mm']:.2f} mm`) à `{lg['followup_volume_cm3']:.3f} cm³` (`{lg['followup_recist_mm']:.2f} mm`), soit `+11,30 %` en volume (`+7,15 %` en diamètre RECIST, `VDT = {lg['volumetric_doubling_time_days']:.1f} jours`, `{lg['growth_voxels']}` voxels en croissance et `{lg['regression_voxels']}` en régression), classée **`{lg['recist_class']} — {lg['recist_label']}`** selon les seuils RECIST 1.1. Par ailleurs, l'analyseur vocal stérile reconnaît avec succès **`{cv['voice_commands_recognized']}` commandes sur `{cv['voice_commands_tested']}` (`100 %`)**, et le vérificateur du copilote valide chaque grandeur chiffrée restituée à l'écran.

<div class="fig-box">
  <img src="{_uri(FIGURES_DIR / 'fig4_xai_conformal_longitudinal.png')}" alt="Quantification XAI Conformal et Suivi 4D" />
  <div class="fig-cap"><strong>Figure 5.9 —</strong> Volumes des trois zones conformelles (A) et évolution volumétrique / RECIST entre <i>T</i><sub>0</sub> et <i>T</i><sub>1</sub> après recalage SimpleITK (B).</div>
</div>

<div class="fig-box">
  <img src="{_uri(FIGURES_DIR / 'ui_workspace3_counterfactual_xai.png')}" alt="Espace 3 Healthy Twin XAI" />
  <div class="fig-cap"><strong>Figure 5.10 —</strong> Espace 3 (<em>Healthy Twin XAI</em>) : rideau interactif Avant/Après, chute causale ΔP et histogramme comparatif des intensités ROI.</div>
</div>

<div class="fig-box">
  <img src="{_uri(FIGURES_DIR / 'ui_workspace5_longitudinal_4d.png')}" alt="Espace 5 Comparateur Longitudinal 4D" />
  <div class="fig-cap"><strong>Figure 5.11 —</strong> Espace 5 (<em>4D Longitudinal</em>) affichant les vues synchronisées baseline et suivi recalé avec le statut RECIST 1.1.</div>
</div>

<div class="fig-box">
  <img src="{_uri(FIGURES_DIR / 'ui_copilot_drawer.png')}" alt="Tiroir Copilote Anti-Hallucination" />
  <div class="fig-cap"><strong>Figure 5.12 —</strong> Tiroir du copilote clinique affichant les appels aux moteurs réels et les badges de vérification factuelle en bas de réponse.</div>
</div>

## 5.6 Bilan de vérification, cas d'échec, outils d'IA et conclusion générale

L'ensemble de la chaîne logicielle a été soumis à une batterie complète de vérifications automatisées après les modifications applicatives finales : tests unitaires et d'intégration API sous `pytest`, compilation stricte TypeScript/Next.js et pilotage complet des cinq espaces dans Chromium headless via Playwright (incluant les téléchargements HTTP 200 des exports `.STL` et PDF clinique ReportLab).

<div class="tbl-caption">Tableau 5.5 — Synthèse des campagnes de tests unitaires, d'intégration et E2E exécutées sur la station.</div>

| Niveau de Vérification | Périmètre Contrôlé | Outil / Commande | Résultat Observé |
| :--- | :--- | :--- | :--- |
| **Tests Core &amp; PACS (Phase 1)** | `VRAMManager` (rejet `bfloat16`), télémétrie, anonymisation HIPAA, `MONOCHROME1`, `.STL`, 4D | `pytest tests/ -v` | `5 / 5 PASSED` |
| **Tests IA &amp; Benchmark (Phase 2)** | Moteurs IRM/CT/CXR/ONNX prompt, benchmark 3 voies réel, XAI 3D/2D | `pytest tests/ -v` | `3 / 3 PASSED` |
| **Tests Jumeau 4D (Phase 3)** | Croissance monotone, flux nul Crâne/LCR, thérapies What-If (`< 5 s` CPU) | `pytest tests/ -v` | `2 / 2 PASSED` |
| **Tests API &amp; Agents (Phase 4)** | Vérificateur anti-hallucination, parser vocal stérile, endpoints FastAPI &amp; PDF | `pytest tests/ -v` | `3 / 3 PASSED` |
| **Compilation Front-End** | Vérification TypeScript stricte et génération du bundle production Next.js 15 | `npm run build` | `0 erreur TS/Lint` |
| **Vérification E2E Navigateur** | 5 espaces cliniques, bascule IRM/CT/CXR, Copilote, exports `.STL` &amp; PDF HTTP 200 | Playwright Chromium | `0 erreur console/page` |

### Cas d'échec observés, limites et perspectives

L'évaluation rigoureuse sur des cas réels et hors-distribution a mis en évidence quatre enseignements majeurs :
1. **Quantification statique QDQ 3D (`Dice = 0,00`) :** résolue en remplaçant la passe 3D statique par un éclaireur 2.5D dynamique `QInt8` (`Dice = 0,8450`).
2. **Polarité DICOM `MONOCHROME1` (`RG3_UNCR.dcm`) :** les clichés radiologiques à air blanc perturbaient la normalisation avant l'ajout de l'inversion automatique (`max + min − I`) dans `io_medical.py`.
3. **Glissement de domaine en radiographie thoracique (`MCUCXR_0104_1.png`) :** entraîné sur des motifs pulmonaires synthétiques, `xray_engine` prédit `Pleural Effusion` (`66,98 %`) avec `ΔP = 0,0 %` sur une tuberculose réelle de Montgomery, confirmant la nécessité d'un fine-tuning sur **Montgomery/Shenzhen** et **CheXpert**.
4. **Absence de réseau 3D dédié au PET-CT (`Dice = 0,0885`) :** sur le PET 18F-FDG corps entier, la détection du foyer (`SUVmax = 14,533`) réussit, mais le repli par propagation sphérique ONNX surestime le volume (`443,58 cm³`), ce qui motive l'ajout d'un seuillage adaptatif `≥ 41 % SUVmax` ou d'un UNet **AutoPET** ainsi que le couplage avec la tractographie **DTI** et l'export **DICOM-RT**.

### Déclaration d'utilisation des outils d'intelligence artificielle

Conformément aux directives pédagogiques, des outils d'intelligence artificielle (LLM / assistant de développement) ont été utilisés exclusivement sur **deux volets techniques délimités** du projet (travail individuel — El Mehdi BAJJI) :
1. **Interface utilisateur web (`frontend/`) :** appui au développement des composants **Next.js 15 / TypeScript / Three.js** (affichage MPR synchronisé, visualiseur 3D et mise en page des panneaux radiomiques).
2. **Création du copilote clinique local (`backend/agent/`) :** mise en place du connecteur hors-ligne **Ollama**, du routage d'appels d'outils et du vérificateur chiffré anti-hallucination.

En revanche, toute la chaîne scientifique d'imagerie médicale (prétraitement Hounsfield / `MONOCHROME1`, moteurs de segmentation, quantification Dual-Pass, équations EDP de Fisher–Kolmogorov, recalage SimpleITK), l'exécution des benchmarks sur GTX 1650 Ti et l'analyse des cas d'échec ont été réalisés et vérifiés localement par l'auteur.

# Références Bibliographiques

1. **Swanson, K. R., Bridge, C., Murray, J. D., &amp; Alvord, E. C.** (2003). *Virtual and real brain tumors: using mathematical modeling to quantify glioma growth and invasion.* Journal of the Neurological Sciences, 216(1), 1–10.
2. **Rockne, R., Rockhill, J. K., Mrugala, M., et al.** (2010). *Predicting the efficacy of radiotherapy in individual glioblastoma patients in vivo: a mathematical modeling approach.* Physics in Medicine &amp; Biology, 55(12), 3271–3285.
3. **Cardoso, M. J., Li, W., Brown, R., et al.** (2022). *MONAI: An open-source framework for deep learning in healthcare.* arXiv preprint arXiv:2211.02701.
4. **Angelopoulos, A. N., &amp; Bates, S.** (2023). *Conformal Prediction: A Gentle Introduction.* Foundations and Trends in Machine Learning, 16(4), 494–591.
5. **Eisenhauer, E. A., Therasse, P., Bogaerts, J., et al.** (2009). *New response evaluation criteria in solid tumours: Revised RECIST guideline (version 1.1).* European Journal of Cancer, 45(2), 228–247.
6. **Lowekamp, B. C., Chen, D. T., Ibáñez, L., &amp; Blezek, D.** (2013). *The Design of SimpleITK.* Frontiers in Neuroinformatics, 7, 45.
7. **Zwanenburg, A., Vallières, M., Abdalah, M. A., et al.** (2020). *The Image Biomarker Standardization Initiative (IBSI): Standardized Quantitative Radiomics.* Radiology, 295(2), 328–338.
8. **Chattopadhay, A., Sarkar, A., Howlader, P., &amp; Balasubramanian, V. N.** (2018). *Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks.* IEEE Winter Conference on Applications of Computer Vision (WACV), 839–847.
"""
    return md


def _set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_booktabs_borders(cell, top_sz: str | None = None, bottom_sz: str | None = None, color: str = "16324F") -> None:
    top_xml = f'<w:top w:val="single" w:sz="{top_sz}" w:color="{color}"/>' if top_sz else '<w:top w:val="none"/>'
    bot_xml = f'<w:bottom w:val="single" w:sz="{bottom_sz}" w:color="{color}"/>' if bottom_sz else '<w:bottom w:val="none"/>'
    cell._tc.get_or_add_tcPr().append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>{top_xml}<w:left w:val="none"/>{bot_xml}<w:right w:val="none"/></w:tcBorders>'
        )
    )


def _set_cell_margins(cell, top=70, bottom=70, left=100, right=100) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _add_page_number(run) -> None:
    for xml in (
        r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"),
        r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"),
        r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"),
        r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"),
    ):
        run._r.append(parse_xml(xml))


def _strip_tags(s: str) -> str:
    s = re.sub(r'<span class="frac">\s*<span class="num">(.*?)</span>\s*<span class="den">(.*?)</span>\s*</span>', r"(\1) / (\2)", s, flags=re.DOTALL)
    s = s.replace("<br/>", " — ").replace("<br>", " — ")
    s = re.sub(r"<em>(.*?)</em>", r"*\1*", s)
    s = re.sub(r"<strong>(.*?)</strong>", r"**\1**", s)
    s = re.sub(r"<b>(.*?)</b>", r"**\1**", s)
    s = re.sub(r"<i>(.*?)</i>", r"*\1*", s)
    s = re.sub(r"<code>(.*?)</code>", r"`\1`", s)
    s = re.sub(r"<(?!/?(?:sup|sub)\b)[^>]+>", "", s)
    return s.replace("&amp;", "&").replace("&nbsp;", " ").strip()


def _add_formatted_runs(p, text: str) -> None:
    text = _strip_tags(text).replace("$", "")
    tokens = re.split(r"(<sup>.*?</sup>|<sub>.*?</sub>|\*\*.*?\*\*|`[^`]+`|\*[^*]+\*)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("<sup>") and tok.endswith("</sup>"):
            r = p.add_run(re.sub(r"<[^>]+>", "", tok[5:-6]))
            r.font.superscript = True
        elif tok.startswith("<sub>") and tok.endswith("</sub>"):
            r = p.add_run(re.sub(r"<[^>]+>", "", tok[5:-6]))
            r.font.subscript = True
        elif tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9.0)
            r.font.color.rgb = RGBColor(0x0E, 0x74, 0x90)
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.italic = True
        else:
            p.add_run(tok)


def build_docx(md_text: str, out_docx: Path, m: dict) -> None:
    tel = m["telemetry"]
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.0)
        sec.right_margin = Cm(2.0)
        sec.different_first_page_header_footer = True

        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rh = hdr.add_run("SupTech Santé Essaouira & UIB — GDIAS 2 | MedVision-Quant 2027 — El Mehdi BAJJI")
        rh.font.size = Pt(8.5)
        rh.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rf1 = ftr.add_run("Mini-projet d'imagerie médicale (2026–2027)   |   Page ")
        rf1.font.size = Pt(8.5)
        rf1.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        rpg = ftr.add_run()
        rpg.font.size = Pt(8.5)
        rpg.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        _add_page_number(rpg)

    normal = doc.styles["Normal"]
    normal.font.name = "Georgia"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # --- Page de garde ---
    logo_tbl = doc.add_table(rows=1, cols=2)
    logo_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c in logo_tbl.rows[0].cells:
        _set_booktabs_borders(c, bottom_sz="12", color="16324F")
    pl = logo_tbl.rows[0].cells[0].paragraphs[0]
    pl.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if LOGO_SUPTECH.exists():
        pl.add_run().add_picture(str(LOGO_SUPTECH), height=Inches(0.66))
    pr = logo_tbl.rows[0].cells[1].paragraphs[0]
    pr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if LOGO_UIB.exists():
        pr.add_run().add_picture(str(LOGO_UIB), height=Inches(0.56))

    p_inst = doc.add_paragraph()
    p_inst.paragraph_format.space_before = Pt(10)
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ri = p_inst.add_run(
        "École Supérieure en Génie Biomédical et des Techniques de Santé — SupTech Santé Essaouira\n"
        "Université Internationale Bleue (UIB)\n"
        "Cycle Ingénieur 2ème Année — Filière Génie Digital et Intelligence Artificielle en Santé (GDIAS 2)"
    )
    ri.bold = True
    ri.font.name = "Segoe UI"
    ri.font.size = Pt(10.0)
    ri.font.color.rgb = RGBColor(0x16, 0x32, 0x4F)

    if LOGO_PROJECT.exists():
        p_proj = doc.add_paragraph()
        p_proj.paragraph_format.space_before = Pt(22)
        p_proj.paragraph_format.space_after = Pt(12)
        p_proj.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_proj.add_run().add_picture(str(LOGO_PROJECT), width=Inches(3.6))

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_after = Pt(20)
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rk = p_title.add_run("MINI-PROJET D'IMAGERIE MÉDICALE\n\n")
    rk.bold = True
    rk.font.name = "Segoe UI"
    rk.font.size = Pt(9.8)
    rk.font.color.rgb = RGBColor(0x0E, 0x74, 0x90)
    rt = p_title.add_run(
        "Station Clinique Hors-Ligne d'Imagerie Multi-Modale, Prétraitement Quantitatif, "
        "Jumeau Numérique Oncologique 4D et IA Edge Quantifiée\n\n"
    )
    rt.bold = True
    rt.font.size = Pt(17.5)
    rt.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    rs = p_title.add_run(
        "Architecture locale sous Windows 11 et NVIDIA GTX 1650 Ti (4 Go VRAM) : Rehaussement multi-échelle, "
        "Segmentation INT8→FP32, Modélisation EDP et Suivi RECIST 1.1"
    )
    rs.italic = True
    rs.font.size = Pt(11.0)
    rs.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    meta_rows = [
        ("Réalisé par", "El Mehdi BAJJI — Élève-ingénieur en 2ème année GDIAS"),
        ("Établissements", "SupTech Santé Essaouira & Université Internationale Bleue (UIB)"),
        ("Plateforme cible", f"Windows 11 — {tel['device_name']} ({tel['vram_total_mb']:.0f} Mo VRAM, sans Tensor Cores) & {tel['ram_total_gb']:.2f} Go RAM"),
        ("Année universitaire", "2026 – 2027"),
    ]
    tbl_meta = doc.add_table(rows=len(meta_rows), cols=2)
    tbl_meta.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (k, v) in enumerate(meta_rows):
        c0, c1 = tbl_meta.rows[idx].cells
        _set_booktabs_borders(c0, top_sz="8" if idx == 0 else None, bottom_sz="8" if idx == len(meta_rows) - 1 else "4", color="CBD5E1")
        _set_booktabs_borders(c1, top_sz="8" if idx == 0 else None, bottom_sz="8" if idx == len(meta_rows) - 1 else "4", color="CBD5E1")
        _set_cell_margins(c0, 55, 55, 90, 90)
        _set_cell_margins(c1, 55, 55, 90, 90)
        rk_c = c0.paragraphs[0].add_run(k)
        rk_c.bold = True
        rk_c.font.name = "Segoe UI"
        rk_c.font.size = Pt(9.5)
        rk_c.font.color.rgb = RGBColor(0x16, 0x32, 0x4F)
        rv_c = c1.paragraphs[0].add_run(v)
        rv_c.font.name = "Segoe UI"
        rv_c.font.size = Pt(9.5)

    doc.add_page_break()

    marker = "# Sommaire"
    body_md = marker + md_text.split(marker, 1)[1] if marker in md_text else md_text
    lines = body_md.splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1
            continue

        if s == '<ul class="toc-list">':
            i += 1
            while i < len(lines) and lines[i].strip() != "</ul>":
                inner = lines[i].strip()
                txt = _strip_tags(inner)
                if txt:
                    p_t = doc.add_paragraph()
                    p_t.paragraph_format.space_after = Pt(2)
                    if 'class="toc-chap"' in inner:
                        r = p_t.add_run(txt)
                        r.bold = True
                        r.font.name = "Segoe UI"
                        r.font.size = Pt(10.0)
                        r.font.color.rgb = RGBColor(0x16, 0x32, 0x4F)
                    else:
                        p_t.paragraph_format.left_indent = Cm(0.6)
                        r = p_t.add_run(txt)
                        r.font.name = "Segoe UI"
                        r.font.size = Pt(9.2)
                        r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
                i += 1
            i += 1
            continue

        if s == '<div class="fig-box">':
            img_path = None
            cap_text = ""
            i += 1
            while i < len(lines) and lines[i].strip() != "</div>":
                inner = lines[i].strip()
                m_img = re.search(r'src="file:///([^"]+)"', inner)
                if m_img:
                    img_path = Path(m_img.group(1))
                m_cap = re.search(r'<div class="fig-cap">(.*?)</div>', inner)
                if m_cap:
                    cap_text = _strip_tags(m_cap.group(1))
                i += 1
            if img_path and img_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.add_run().add_picture(str(img_path), width=Inches(6.0))
            if cap_text:
                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _add_formatted_runs(p_cap, cap_text)
                for r in p_cap.runs:
                    r.italic = True
                    r.font.name = "Segoe UI"
                    r.font.size = Pt(8.8)
                    r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
            i += 1
            continue

        if s.startswith('<div class="tbl-caption">'):
            p_tc = doc.add_paragraph()
            p_tc.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_tc.paragraph_format.space_before = Pt(8)
            p_tc.paragraph_format.space_after = Pt(2)
            _add_formatted_runs(p_tc, _strip_tags(s))
            for r in p_tc.runs:
                r.bold = True
                r.font.name = "Segoe UI"
                r.font.size = Pt(9.0)
            i += 1
            continue

        if s.startswith('<div class="math-display">'):
            i += 1
            block = []
            while i < len(lines) and lines[i].strip() != "</div>":
                txt_ln = lines[i].strip()
                if txt_ln:
                    block.append(txt_ln)
                i += 1
            pm = doc.add_paragraph()
            pm.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pm.paragraph_format.space_before = Pt(6)
            pm.paragraph_format.space_after = Pt(6)
            _add_formatted_runs(pm, " ".join(block))
            for r in pm.runs:
                r.font.name = "Cambria"
                r.font.size = Pt(11.0)
            i += 1
            continue

        if s.startswith("# "):
            if "Sommaire" not in s:
                doc.add_page_break()
            h = doc.add_heading(_strip_tags(s[2:]), level=1)
            for r in h.runs:
                r.font.name = "Segoe UI"
                r.font.color.rgb = RGBColor(0x16, 0x32, 0x4F)
                r.font.size = Pt(15.0)
            i += 1
            continue
        if s.startswith("## "):
            h = doc.add_heading(_strip_tags(s[3:]), level=2)
            for r in h.runs:
                r.font.name = "Segoe UI"
                r.font.color.rgb = RGBColor(0x16, 0x32, 0x4F)
                r.font.size = Pt(12.0)
            i += 1
            continue
        if s.startswith("### "):
            h = doc.add_heading(_strip_tags(s[4:]), level=3)
            for r in h.runs:
                r.font.name = "Segoe UI"
                r.font.color.rgb = RGBColor(0x0E, 0x74, 0x90)
                r.font.size = Pt(10.5)
            i += 1
            continue

        if s.startswith("|"):
            tbl_rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row_txt = lines[i].strip()
                if not re.match(r"^\|[\s:\-|]+\|$", row_txt):
                    tbl_rows.append([c.strip() for c in row_txt.strip("|").split("|")])
                i += 1
            if tbl_rows:
                ncols = max(len(r) for r in tbl_rows)
                t = doc.add_table(rows=len(tbl_rows), cols=ncols)
                t.alignment = WD_TABLE_ALIGNMENT.CENTER
                for r_idx, row in enumerate(tbl_rows):
                    is_hdr = r_idx == 0
                    is_last = r_idx == len(tbl_rows) - 1
                    for c_idx in range(ncols):
                        cell = t.rows[r_idx].cells[c_idx]
                        _set_cell_margins(cell, 50, 50, 75, 75)
                        _set_booktabs_borders(
                            cell,
                            top_sz="12" if is_hdr else None,
                            bottom_sz="10" if is_hdr else ("12" if is_last else "4"),
                            color="16324F" if (is_hdr or is_last) else "E2E8F0",
                        )
                        if not is_hdr and r_idx % 2 == 0:
                            _set_cell_bg(cell, "F8FAFC")
                        p_cell = cell.paragraphs[0]
                        val = row[c_idx] if c_idx < len(row) else ""
                        if is_hdr:
                            _add_formatted_runs(p_cell, _strip_tags(val).replace("**", "").replace("`", ""))
                            for r in p_cell.runs:
                                r.bold = True
                                r.font.name = "Segoe UI"
                                r.font.size = Pt(8.8)
                                r.font.color.rgb = RGBColor(0x16, 0x32, 0x4F)
                        else:
                            _add_formatted_runs(p_cell, val)
                            for r in p_cell.runs:
                                r.font.name = "Segoe UI"
                                r.font.size = Pt(8.7)
            continue

        if s.startswith("* ") or re.match(r"^\d+\.\s+", s):
            is_num = not s.startswith("* ")
            txt = re.sub(r"^(\*\s+|\d+\.\s+)", "", s)
            p_l = doc.add_paragraph(style="List Number" if is_num else "List Bullet")
            p_l.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            _add_formatted_runs(p_l, txt)
            i += 1
            continue

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(6)
        _add_formatted_runs(p, s)
        i += 1

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    print(f"[DOCX] Généré : {out_docx}")


def main() -> int:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    md_text = build_report_markdown(metrics)
    n_pages, md_paginated = compile_pdf(md_text, OUT_PDF)
    OUT_MD.write_text(md_paginated, encoding="utf-8")
    print(f"[MD] Généré : {OUT_MD} ({n_pages} pages référencées)")
    build_docx(md_paginated, OUT_DOCX, metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
