"""Generate crisp 2x2 multi-organ validation figure (Bone, Brain, Lung, PET) from exported PNG previews."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ROOT / "data" / "exports"
OUT = ROOT / "academic" / "figures" / "fig5_multiorgan_real_validation.png"

PANELS = [
    (
        EXPORTS / "test_dicom_bone_unseen_femur_dicom_result.png",
        "1. Os CT 3D Unseen (128³) + DICOM Réel RG3_UNCR",
        "ct_bone_3d: 319.66 ms | 101.98 Mo VRAM | Vol 125.50 cm³ (RG3: MONOCHROME1 895 ms)",
    ),
    (
        EXPORTS / "test_dicom_brain_unseen_dicom_result.png",
        "2. Cerveau IRM 3D Unseen (128×160×160)",
        "Dual-Pass INT8→FP32: 176.31 ms | 48.45 Mo VRAM | Dice 0.6192 | XAI ΔP = −99.4%",
    ),
    (
        EXPORTS / "test_dicom_MCUCXR_0104_1_result.png",
        "3. Poumon — Radiographie Réelle Hôpital Montgomery (TB)",
        "xray_2d_resnet18: 67.75 ms | 202.79 Mo VRAM | CTR 0.398 | Limite: domain-shift ΔP 0%",
    ),
    (
        EXPORTS / "test_dicom_wholebody_fdg_pet_dicom_result.png",
        "4. Corps Entier PET Scan 18F-FDG (Modality PT, 128×96×96)",
        "ONNX CPU: 88.28 ms | 0.0 Mo VRAM | SUVmax 14.533 [78,46,36] | Limite: Dice 0.0885",
    ),
]


def main() -> int:
    cols, rows = 2, 2
    pw, ph = 920, 400
    pad_x, pad_y = 26, 26
    hdr_h = 56
    W = cols * pw + (cols + 1) * pad_x
    H = rows * (ph + hdr_h) + (rows + 1) * pad_y

    canvas = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)

    try:
        font_t = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 19)
        font_s = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 15)
    except Exception:
        font_t = ImageFont.load_default()
        font_s = ImageFont.load_default()

    for idx, (img_path, title, sub) in enumerate(PANELS):
        r, c = divmod(idx, 2)
        x0 = pad_x + c * (pw + pad_x)
        y0 = pad_y + r * (ph + hdr_h + pad_y)

        draw.rounded_rectangle([x0, y0, x0 + pw, y0 + ph + hdr_h], radius=10, fill=(13, 20, 34), outline=(30, 41, 59), width=2)
        draw.text((x0 + 14, y0 + 8), title, fill=(56, 189, 248), font=font_t)
        draw.text((x0 + 14, y0 + 32), sub, fill=(203, 213, 225), font=font_s)

        im = Image.open(img_path).convert("RGB")
        im.thumbnail((pw - 16, ph - 12), Image.Resampling.LANCZOS)
        ix = x0 + (pw - im.width) // 2
        iy = y0 + hdr_h + (ph - im.height) // 2
        canvas.paste(im, (ix, iy))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT, quality=95)
    print(f"[FIG5] Generated {OUT} ({W}x{H})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
