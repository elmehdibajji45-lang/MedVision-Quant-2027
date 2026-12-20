"""
Clinical Exports: DICOM-SEG Binary Mask Export + Publication-Grade ReportLab PDF Report.
Embeds anonymized headers, diagnostic contour slices, Counterfactual Healthy Twin XAI,
4D Digital Twin trajectory curves, and anti-hallucination verified summary.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, SegmentationStorage, generate_uid
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.core.config import EXPORTS_DIR
from backend.core.io_medical import apply_window


def export_dicom_seg(
    mask_3d: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    patient_id: str = "ANON-PATIENT",
    study_uid: str = "",
    segment_label: str = "AI Tumor Segmentation",
    stem: str = "medvision_seg",
    out_dir: Path = EXPORTS_DIR,
) -> Path:
    """
    Export a 3D/2D binary segmentation mask as a valid DICOM Segmentation (DICOM-SEG) file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}_seg.dcm"

    arr = (np.asarray(mask_3d) > 0).astype(np.uint8)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    Z, Y, X = arr.shape

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SegmentationStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(out_path), {}, file_meta=meta, preamble=b"\x00" * 128)
    ds.SpecificCharacterSet = "ISO_IR 192"

    ds.SOPClassUID = SegmentationStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = study_uid or generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.Modality = "SEG"
    ds.SeriesDescription = f"MedVision-Quant 2027 — {segment_label}"
    ds.PatientName = patient_id
    ds.PatientID = patient_id
    ds.PatientIdentityRemoved = "YES"
    ds.SegmentationType = "BINARY"
    ds.ContentLabel = "MEDVISION_SEG"
    ds.ContentDescription = segment_label
    ds.ContentCreatorName = "MedVision-Quant-2027^AI"
    ds.InstanceNumber = 1
    ds.NumberOfFrames = str(Z)
    ds.Rows = Y
    ds.Columns = X
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.LossyImageCompression = "00"
    ds.PixelSpacing = [float(spacing[1]), float(spacing[2])]
    ds.SliceThickness = float(spacing[0])

    seg_item = Dataset()
    seg_item.SegmentNumber = 1
    seg_item.SegmentLabel = segment_label
    seg_item.SegmentAlgorithmType = "AUTOMATIC"
    seg_item.SegmentAlgorithmName = "MedVision-Quant-2027"
    ds.SegmentSequence = Sequence([seg_item])

    ds.PixelData = arr.tobytes()
    ds.save_as(str(out_path), enforce_file_format=True)
    return out_path


def _fig_to_rl_image(fig: plt.Figure, width_cm: float, height_cm: float) -> RLImage:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return RLImage(buf, width=width_cm * cm, height=height_cm * cm)


def _render_diagnostic_slice_fig(
    volume: np.ndarray,
    mask: np.ndarray,
    modality: str,
    slice_z: int,
    recist_pts: list[list[int]] | None = None,
) -> plt.Figure:
    z = int(np.clip(slice_z, 0, volume.shape[0] - 1))
    sl = apply_window(volume[z], modality=modality)
    m_sl = mask[z] > 0

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), facecolor="#0B1120")
    titles = [f"Diagnostic Slice (Z={z}) + AI Contour", "Segmented ROI + RECIST 1.1 Caliper"]
    for idx, ax in enumerate(axes):
        ax.imshow(sl, cmap="gray")
        if np.any(m_sl):
            ax.contour(m_sl.astype(float), levels=[0.5], colors=["#06B6D4" if idx == 0 else "#EF4444"], linewidths=1.6)
            if idx == 1:
                rgba = np.zeros((*m_sl.shape, 4), dtype=np.float32)
                rgba[m_sl] = [0.94, 0.27, 0.27, 0.28]
                ax.imshow(rgba)
        if idx == 1 and recist_pts and len(recist_pts) == 2:
            p1, p2 = recist_pts
            ax.plot([p1[1], p2[1]], [p1[0], p2[0]], color="#FACC15", linewidth=2.0, marker="o", markersize=4)
        ax.set_title(titles[idx], color="#E2E8F0", fontsize=10, fontweight="bold", pad=6)
        ax.axis("off")
    plt.tight_layout(pad=0.6)
    return fig


def _render_xai_fig(xai_res: dict[str, Any]) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), facecolor="#0B1120")
    orig = apply_window(xai_res["original_slice"])
    twin = apply_window(xai_res["healthy_twin_slice"])
    delta = xai_res["causal_delta_slice"]

    axes[0].imshow(orig, cmap="gray")
    axes[0].set_title(f"Original (P={xai_res['original_probability']:.2f})", color="#E2E8F0", fontsize=9.5, fontweight="bold")
    axes[1].imshow(twin, cmap="gray")
    axes[1].set_title(f"Healthy Twin (P={xai_res['healthy_twin_probability']:.2f})", color="#10B981", fontsize=9.5, fontweight="bold")
    axes[2].imshow(orig, cmap="gray", alpha=0.65)
    axes[2].imshow(delta, cmap="inferno", alpha=0.65)
    axes[2].set_title(f"Causal Delta (dP={xai_res['causal_drop_delta_p']:.2f})", color="#F59E0B", fontsize=9.5, fontweight="bold")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout(pad=0.5)
    return fig


def _render_twin_curve_fig(twin_res: dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9.0, 3.4), facecolor="#0B1120")
    ax.set_facecolor("#0F172A")
    ms = twin_res["milestones"]
    months = [m["month"] for m in ms]
    untreated = [m["untreated_volume_cm3"] for m in ms]
    simulated = [m["simulated_volume_cm3"] for m in ms]

    ax.plot(months, untreated, color="#EF4444", linewidth=2.4, marker="o", label="Natural History (Untreated)")
    ax.plot(
        months,
        simulated,
        color="#8B5CF6",
        linewidth=2.4,
        marker="s",
        label=f"Simulated ({twin_res['therapy_mode'].replace('_', ' ').title()})",
    )
    ax.fill_between(months, simulated, untreated, color="#8B5CF6", alpha=0.14)
    ax.set_xlabel("Forecast Horizon (Months)", color="#CBD5E1", fontsize=9)
    ax.set_ylabel("Tumor Volume (cm3)", color="#CBD5E1", fontsize=9)
    ax.set_title("4D Patient Digital Twin — Fisher-Kolmogorov PDE Forecast", color="#F8FAFC", fontsize=10, fontweight="bold")
    ax.tick_params(colors="#94A3B8")
    ax.grid(color="#1E293B", linestyle="--", linewidth=0.7)
    ax.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=8.5)
    plt.tight_layout()
    return fig


def generate_clinical_pdf(
    study_info: dict[str, Any],
    volume: np.ndarray,
    mask: np.ndarray,
    radiomics: dict[str, Any],
    twin_res: dict[str, Any] | None = None,
    xai_res: dict[str, Any] | None = None,
    longitudinal_res: dict[str, Any] | None = None,
    verified_facts: list[dict[str, Any]] | None = None,
    stem: str = "clinical_report",
    out_dir: Path = EXPORTS_DIR,
) -> Path:
    """Generate a publication-grade offline Clinical PDF Report via ReportLab."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
    )
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("MVTitle", parent=styles["Heading1"], fontSize=16, textColor=colors.HexColor("#0E7490"), spaceAfter=4)
    sub_st = ParagraphStyle("MVSub", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#475569"), spaceAfter=10)
    h2_st = ParagraphStyle("MVH2", parent=styles["Heading2"], fontSize=11.5, textColor=colors.HexColor("#0F172A"), spaceBefore=8, spaceAfter=4)
    body_st = ParagraphStyle("MVBody", parent=styles["Normal"], fontSize=9.2, textColor=colors.HexColor("#1E293B"), leading=13)

    story: list[Any] = []
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story.append(Paragraph("MedVision-Quant 2027 (Genesis Local Edition) — Clinical Quantitative Report", title_st))
    story.append(
        Paragraph(
            f"<b>Execution Mode:</b> 100% OFFLINE LOCAL WORKSTATION (Zero Cloud) &nbsp;|&nbsp; "
            f"<b>Generated:</b> {now_str} &nbsp;|&nbsp; <b>HIPAA/RGPD:</b> Anonymized",
            sub_st,
        )
    )

    # Study Metadata Table
    meta_data = [
        ["Anonymized Patient ID", study_info.get("patient_id", "ANON-PATIENT"), "Modality", study_info.get("modality", "MR")],
        ["Study Description", study_info.get("study_description", "Clinical Study"), "Volume Shape", str(study_info.get("shape", list(volume.shape)))],
        ["Study UID", str(study_info.get("study_uid", "LOCAL"))[:36], "Voxel Spacing (mm)", str(study_info.get("spacing", [1.0, 1.0, 1.0]))],
    ]
    tbl_meta = Table(meta_data, colWidths=[3.8 * cm, 5.8 * cm, 3.2 * cm, 5.0 * cm])
    tbl_meta.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E0F2FE")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#E0F2FE")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(tbl_meta)
    story.append(Spacer(1, 0.3 * cm))

    # Radiomics Summary Table
    story.append(Paragraph("1. Quantitative 3D/2D Radiomics Summary", h2_st))
    inten = radiomics.get("intensity", {})
    tex = radiomics.get("texture", {})
    rad_rows = [
        ["Metric", "Measured Value", "Metric", "Measured Value"],
        ["Tumor / ROI Volume", f"{radiomics.get('volume_cm3', 0.0)} cm3", "RECIST 1.1 Max Diameter", f"{radiomics.get('recist_max_diameter_mm', 0.0)} mm"],
        ["Surface Area", f"{radiomics.get('surface_area_cm2', 0.0)} cm2", "Sphericity", f"{radiomics.get('sphericity', 0.0)}"],
        ["Mean / P90 Intensity", f"{inten.get('mean', 0.0)} / {inten.get('p90', 0.0)}", "GLCM Contrast / Homogeneity", f"{tex.get('glcm_contrast', 0.0)} / {tex.get('glcm_homogeneity', 0.0)}"],
    ]
    tbl_rad = Table(rad_rows, colWidths=[4.2 * cm, 4.7 * cm, 4.4 * cm, 4.5 * cm])
    tbl_rad.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.3),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(tbl_rad)
    story.append(Spacer(1, 0.25 * cm))

    # Diagnostic Slice Image
    slice_z = int(radiomics.get("recist_slice_z", volume.shape[0] // 2))
    fig_slice = _render_diagnostic_slice_fig(
        volume=volume,
        mask=mask,
        modality=study_info.get("modality", "MR"),
        slice_z=slice_z,
        recist_pts=radiomics.get("recist_endpoints_yx"),
    )
    story.append(_fig_to_rl_image(fig_slice, width_cm=16.5, height_cm=7.1))
    story.append(Spacer(1, 0.2 * cm))

    # Counterfactual XAI Section
    if xai_res is not None:
        story.append(Paragraph("2. Counterfactual Healthy Twin XAI & Conformal Uncertainty", h2_st))
        zones = xai_res.get("zone_volumes_cm3") or xai_res.get("zone_areas_px", {})
        story.append(
            Paragraph(
                f"<b>Original P(Pathology):</b> {xai_res['original_probability']:.3f} &rarr; "
                f"<b>Healthy Twin P(Pathology):</b> {xai_res['healthy_twin_probability']:.3f} &nbsp;|&nbsp; "
                f"<b>Causal Drop &Delta;P:</b> {xai_res['causal_drop_delta_p']:.3f} &nbsp;|&nbsp; "
                f"<b>Conformal Coverage:</b> {int(xai_res['conformal_coverage_guarantee']*100)}% "
                f"(Zones: {zones})",
                body_st,
            )
        )
        story.append(Spacer(1, 0.15 * cm))
        story.append(_fig_to_rl_image(_render_xai_fig(xai_res), width_cm=17.0, height_cm=5.2))
        story.append(Spacer(1, 0.2 * cm))

    # 4D Digital Twin Section
    if twin_res is not None:
        story.append(Paragraph("3. 4D Patient Digital Twin — PDE Therapy Forecast", h2_st))
        ttp = f"{twin_res['time_to_progression_days']} days" if twin_res.get("time_to_progression_days") else "Not Reached (>360d)"
        story.append(
            Paragraph(
                f"<b>Simulated Regimen:</b> {twin_res['therapy_mode'].replace('_', ' ').title()} "
                f"(Margin: {twin_res.get('resection_margin_mm', 0)} mm, Dose: {twin_res.get('total_dose_gy', 0)} Gy) &nbsp;|&nbsp; "
                f"<b>Untreated 12m:</b> {twin_res['untreated_12m_volume_cm3']} cm3 &nbsp;|&nbsp; "
                f"<b>Projected 12m:</b> {twin_res['projected_12m_volume_cm3']} cm3 "
                f"(&minus;{twin_res['volume_reduction_vs_untreated_pct']}%) &nbsp;|&nbsp; "
                f"<b>Time-to-Progression:</b> {ttp} &nbsp;|&nbsp; <b>Recurrence Risk:</b> {twin_res['recurrence_risk_pct']}%",
                body_st,
            )
        )
        story.append(Spacer(1, 0.15 * cm))
        story.append(_fig_to_rl_image(_render_twin_curve_fig(twin_res), width_cm=16.5, height_cm=6.2))
        story.append(Spacer(1, 0.2 * cm))

    # Longitudinal 4D Section
    if longitudinal_res is not None:
        story.append(Paragraph("4. 4D Longitudinal Registration (T0 vs T1)", h2_st))
        story.append(
            Paragraph(
                f"<b>RECIST 1.1 Response:</b> {longitudinal_res['recist_class']} ({longitudinal_res['recist_label']}) &nbsp;|&nbsp; "
                f"<b>Delta Volume:</b> {longitudinal_res['delta_volume_pct']:+.2f}% "
                f"({longitudinal_res['baseline_volume_cm3']} &rarr; {longitudinal_res['followup_volume_cm3']} cm3) &nbsp;|&nbsp; "
                f"<b>Delta RECIST:</b> {longitudinal_res['delta_recist_mm']:+.2f} mm &nbsp;|&nbsp; "
                f"<b>VDT:</b> {longitudinal_res.get('volumetric_doubling_time_days', 'N/A')} days",
                body_st,
            )
        )
        story.append(Spacer(1, 0.2 * cm))

    # Verified Facts Footer
    if verified_facts:
        story.append(Paragraph("5. Anti-Hallucination Verified Claims Audit", h2_st))
        facts_str = " &nbsp;|&nbsp; ".join(
            f"[VERIFIED] {f['claim']}: {f['value']}" for f in verified_facts
        )
        story.append(Paragraph(facts_str, body_st))

    doc.build(story)
    return pdf_path
