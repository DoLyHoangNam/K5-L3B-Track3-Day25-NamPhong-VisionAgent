"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = map(float, box)
    px1 = max(0, min(img_w, int(round(x1 / 1000.0 * img_w))))
    py1 = max(0, min(img_h, int(round(y1 / 1000.0 * img_h))))
    px2 = max(0, min(img_w, int(round(x2 / 1000.0 * img_w))))
    py2 = max(0, min(img_h, int(round(y2 / 1000.0 * img_h))))
    return [px1, py1, px2, py2]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    line_w = max(3, int(round(min(w, h) * 0.006)))
    font = ImageFont.load_default()

    def _draw_labeled_box(box, color, label: str):
        if not box:
            return
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = 3
        ly = y1 - th - 2 * pad
        if ly < 0:
            ly = y1
        draw.rectangle([x1, ly, min(w, x1 + tw + 2 * pad), min(h, ly + th + 2 * pad)], fill=color)
        draw.text((x1 + pad, ly + pad), label, fill=(255, 255, 255), font=font)

    _draw_labeled_box(gold_box, GOLD_COLOR, "GOLD")
    _draw_labeled_box(pred_box, PRED_COLOR, "PRED")

    if caption:
        tb = draw.textbbox((0, 0), caption, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = 4
        draw.rectangle([0, 0, min(w, tw + 2 * pad), min(h, th + 2 * pad)], fill=(0, 0, 0))
        draw.text((pad, pad), caption, fill=(255, 255, 255), font=font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="PNG")
    return out_path
