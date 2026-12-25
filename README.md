# MedVision-Quant 2027 (Genesis Local Edition)

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-CUDA_FP32-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/ONNX_Runtime-INT8-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX Runtime" />
  <img src="https://img.shields.io/badge/FastAPI-DICOMweb_PACS-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Next.js_15-Three.js_3D-000000?style=flat-square&logo=nextdotjs&logoColor=white" alt="Next.js 15" />
  <img src="https://img.shields.io/badge/VRAM-%3C3.3_GB_(GTX_1650_Ti)-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="GTX 1650 Ti" />
  <img src="https://img.shields.io/badge/Deployment-100%25_Offline-10b981?style=flat-square" alt="100% Offline" />
</p>

> **English Summary:** 100% offline multi-modal medical imaging workstation featuring an Adaptive Dual-Pass CPU INT8 → GPU FP32 segmentation engine (**1.34× speedup, −32.89% peak VRAM**), a 4D anisotropic Fisher-Kolmogorov tumor digital twin, counterfactual healthy-twin XAI, and a deterministic-verified local clinical copilot—engineered to run under **3.3 GB VRAM** on a consumer GTX 1650 Ti.

**Station Clinique 100 % Hors-Ligne d'Imagerie Médicale Multi-Modale, Jumeau Numérique Oncologique 4D, IA Explicable Contrefactuelle & Quantification Edge GPU**  
Conçue pour un poste **Windows 11** autonome équipé d'une **NVIDIA GTX 1650 / 1650 Ti (4 Go VRAM Turing, sans Tensor Cores)** et **32 Go RAM**, avec **zéro dépendance cloud** et **zéro Docker obligatoire**.

- **Auteur :** El Mehdi BAJJI — Cycle Ingénieur 2ème Année, Filière **GDIAS 2** (*Génie Digital et Intelligence Artificielle en Santé*)
- **Établissements :** SupTech Santé Essaouira & Université Internationale Bleue (UIB) — Année Universitaire 2026–2027
- **Remise Classroom :** Les datasets lourds ne sont **pas** inclus dans l'archive `.zip` du code (leurs sources exactes sont indiquées ci-dessous).

---

## Architecture Système

```mermaid
flowchart TB
    UI["Next.js 15 Workstation UI (5 Workspaces + Three.js 3D + Recharts + Voice OR)"]
    API["FastAPI Backend + Embedded DICOMweb PACS (SQLite + Local Filesystem)"]
    VRAM["Smart VRAM Orchestrator (GPU Mutual Exclusion, <3.3 GB Cap, NO bfloat16)"]

    subgraph Engines["4 Breakthrough Local Engines"]
        E1["1. Adaptive Dual-Pass Engine\nCPU ONNX INT8 Scout -> GTX 1650 FP32 Surgical Zoom"]
        E2["2. 4D Patient Digital Twin\n3D Anisotropic Fisher-Kolmogorov PDE + LQ Radiotherapy"]
        E3["3. Counterfactual Healthy Twin XAI\nHarmonic Contralateral Inpainting + Conformal 95% Rings"]
        E4["4. Zero-Hallucination Copilot & Sterile Voice\nLocal Ollama / Deterministic Fallback + Verifier + Whisper INT8"]
    end

    UI <-->|REST / DICOMweb / WS| API
    API --> VRAM
    VRAM --> E1
    API --> E2
    VRAM --> E3
    API --> E4
```

---

## Sources des Données & Reproduction Locale (Sans Datasets dans le `.zip`)

Conformément aux consignes de remise, aucun jeu de données médicales lourd (`.dcm`, `.nii.gz`) n'est inclus dans l'archive du code source. Les sources et moyens de reproduction sont :

| Modalité / Organe | Source Externe / Référentiel Officiel | URL / Accès Officiel | Préparation Locale & Reproductibilité |
| :--- | :--- | :--- | :--- |
| **IRM Cérébrale 3D (Gliome $T_0/T_1$)** | Étalonnage anatomique & contrastes d'après **BraTS** (RSNA-ASNR-MICCAI Brain Tumor Segmentation Challenge) + Générateur synthétique calibré | https://www.synapse.org/brats (ou TCIA / Kaggle BraTS) | Recréé localement en 1 commande via `.\.venv\Scripts\python.exe scripts\generate_phantoms.py` et `scripts\generate_multiorgan_test_cases.py` |
| **Poumon — Radiographie Thoracique PA** | **Montgomery County Chest X-Ray Set** — U.S. National Library of Medicine (NIH) *(cas réel anormal testé : `MCUCXR_0104_1.png`)* | https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip (ou Kaggle *Pulmonary Chest X-Ray Abnormalities*) | Étirement `[1%, 99.5%]`, redimensionnement `512×512` / `224×224`, anonymisation métadonnées |
| **Os — Radiographie & CT Crânien / Fémur** | Cas clinique DICOM réel (`RG3_UNCR.dcm`, `1760×1760 MONOCHROME1`) issu de dépôt pédagogique radiologique + **TCIA (The Cancer Imaging Archive)** | https://www.cancerimagingarchive.net/ | Détection/inversion automatique `MONOCHROME1`, calibration Hounsfield (`slope=1, intercept=-1024`), fenêtrage `Bone (400/1800)` |
| **Corps Entier — 18F-FDG PET** | Étalonnage SUV d'après **AutoPET Whole-Body FDG-PET/CT** (TCIA / MICCAI) | https://autopet.grand-challenge.org/ | Génération locale `wholebody_fdg_pet_dicom` (`RescaleSlope=0.001`, SUVmax `14.533`) via `scripts/generate_multiorgan_test_cases.py` |

---

## Comment Exécuter le Code (Windows 11)

### 1. Installation automatique et génération des fantômes locaux
```powershell
# Crée .venv, installe PyTorch CUDA, MONAI, SimpleITK, ONNX Runtime, FastAPI,
# installe les dépendances Next.js dans frontend/, puis génère les fantômes dans data/samples/
.\scripts\setup.ps1
```

### 2. Lancement en un clic de la station complète (Backend FastAPI + Frontend Next.js)
```powershell
.\scripts\dev.ps1
```
Ouvre automatiquement l'interface clinique dans le navigateur (`http://localhost:3000` et API `http://localhost:8000/docs`).

### 3. Tester un fichier DICOM / NIfTI / PNG quelconque en ligne de commande
```powershell
# Test multi-modal complet + radiomique + XAI + export PNG/JSON dans data/exports/
.\.venv\Scripts\python.exe scripts\test_dicom.py "chemin\vers\examen.dcm"

# Exemple avec boîte englobante ONNX et masque Ground Truth (.nii.gz)
.\.venv\Scripts\python.exe scripts\generate_multiorgan_test_cases.py
.\.venv\Scripts\python.exe scripts\test_dicom.py "data\samples\test_cases\brain_unseen_dicom" --gt "data\samples\test_cases\brain_unseen_left_glioma_mask.nii.gz"
```

### 4. Suite de tests automatisés et livrables académiques
```powershell
# 13 tests unitaires & d'intégration API (Phases 1 à 4)
.\.venv\Scripts\python.exe -m pytest tests\ -v

# Vérification E2E complète Playwright (5 espaces cliniques, Copilote, exports .STL & PDF)
.\.venv\Scripts\python.exe tests\e2e_verify_workstation.py

# Régénération du rapport académique (.md, .pdf, .docx) et des slides (.pptx, .pdf)
.\.venv\Scripts\python.exe academic\build_academic_deliverables.py
```

---

## Résultats Chiffrés Clés (`NVIDIA GTX 1650 Ti 4 Go VRAM` + `32 Go RAM`)

### Benchmark Quantification 3 Voies (`benchmarks/adaptive_benchmark.json`)
| Régime | Exécution | Latence Médiane | Pic VRAM CUDA | Taille Modèle | Dice 3D | NSD @ 2 mm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Full FP32** | CUDA Global (`cuda:0`) | 210.32 ms | 167.57 Mo | 4.580 Mo | 0.8104 | 0.7983 |
| **Pure INT8** | CPU ONNX Runtime (`QInt8`) | 136.59 ms | 0.00 Mo | 0.0381 Mo | 0.8450 | 0.9122 |
| **Adaptive Dual-Pass** | CPU INT8 (`102.47 ms`) → GTX 1650 FP32 (`54.11 ms`) | **157.43 ms** (**1.34×**) | **112.45 Mo** (**−32.89%**) | **0.0381 Mo** scout | **0.8319** | **0.8318** |

### Banc Multi-Organes & Examens Réels (`scripts/test_dicom.py`)
| Cas testé | Moteur (`device`) | Warm Latency | Peak VRAM | Résultats / Limites observées |
| :--- | :--- | :---: | :---: | :--- |
| **Os CT 3D Unseen** (`128³`) | `ct_bone_3d` (`cuda:0`) | 319.66 ms | 101.98 Mo | Vol. `125.503 cm³`, RECIST `48.1 mm`, `886.6 HU` |
| **Os Radio réelle** (`RG3_UNCR.dcm`) | `prompt_onnx` (`CPU`) | 895.30 ms | 0.00 Mo | `MONOCHROME1` auto-inversé, `7` PHI scrubbés |
| **Cerveau IRM 3D Unseen** (`128×160×160`) | `adaptive_dual_pass` | 176.31 ms | 48.45 Mo | **Dice `0.6192`**, NSD `0.4947`, **XAI ΔP = `−99.4%`** |
| **Poumon réel** (`MCUCXR_0104_1.png`) | `xray_engine` (`cuda:0`) | 67.75 ms | 202.79 Mo | **CTR `0.398`** ; limite domain-shift TB (`ΔP = 0%`) |
| **PET Corps Entier** (`128×96×96`) | `universal_prompt_onnx` | 88.28 ms | 0.00 Mo | **SUVmax `14.533`** trouvé ; limite : sans réseau PET dédié (**Dice `0.0885`**) |

---

## Déclaration de Transparence (Outils d'IA Utilisés)

Des outils d'assistance par IA générative (LLM / assistant de codage) ont été utilisés uniquement sur deux volets techniques précis :
1. **Développement de l'interface graphique (`frontend/`) :** aide à l'intégration des composants **Next.js 15 / TypeScript / Three.js** et de l'ergonomie radiologique.
2. **Création du copilote clinique local (`backend/agent/`) :** intégration de l'assistant **Ollama** hors-ligne, des appels d'outils locaux et du mécanisme de vérification déterministe.

L'ensemble de la chaîne d'imagerie médicale (prétraitement DICOM/HU, moteurs de segmentation, quantification Dual-Pass, solveur EDP 4D, recalage SimpleITK), les benchmarks sur GTX 1650 Ti et l'analyse des résultats ont été conçus, exécutés et validés localement par l'auteur.
