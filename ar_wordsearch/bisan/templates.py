import string
import sys
from pathlib import Path

import cv2
import numpy as np

LETTERS = string.ascii_uppercase
TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "data" / "templates" 

CELL_PX = 64
BACKGROUND_KERNEL = 27
BLACK_FILL = 3
MIN_AREA_RATIO = 0.008
LINE_LEVEL = 210
LINE_PIECE = 0.2
LINE_FILL = 0.75
MAX_INK_LEVEL = 185
INK_THRESHOLD = 0.65
TEMPLATE_BLURS = (0.0, 2.0, 4.0, 6.0, 8.0)

def build_template_bank(fonts: list[str], size: int = 32) -> dict[str, list[np.ndarray]]:
    bank: dict[str, list[np.ndarray]] = {ch: [] for ch in LETTERS}
    for font in fonts:
        for ch in LETTERS:
            if font == "hershey":
                img = _render_hershey(ch)
            elif font.lower().endswith((".ttf", ".otf")):
                img = _render_ttf(ch, font)
            else:
                path = TEMPLATES_DIR / font / f"{ch}.png"
                img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
                img = 255 - img
            for sigma in TEMPLATE_BLURS:
                page = 255 - img
                if sigma:
                    page = cv2.GaussianBlur(page, (0, 0), sigma)
                bank[ch].append(normalize_letter(page, size))
    return bank


def default_fonts() -> list[str]:
    fonts = sorted(p.name for p in TEMPLATES_DIR.glob("*") if p.is_dir())
    return fonts or ["hershey"]


def flatten_illumination(gray: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (BACKGROUND_KERNEL,) * 2)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    return cv2.divide(gray, background, scale=255)


def clear_edge_artifacts(page: np.ndarray, gray: np.ndarray) -> None:
    h, w = page.shape
    band = int(0.2 * CELL_PX)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(page < 128) * 255)
    x, y, bw, bh = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
    in_band = (x + bw <= band) | (y + bh <= band) | (x >= w - band) | (y >= h - band)
    touches = (x <= 1) | (y <= 1) | (x + bw >= w - 1) | (y + bh >= h - 1)
    artifact = in_band & touches
    artifact[0] = False 
    mask = np.uint8(artifact[labels])

    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray <= BLACK_FILL))
    for i in range(1, n):
        x0, y0, width, height = stats[i, :4]
        if x0 == 0 or y0 == 0 or x0 + width == w or y0 + height == h:
            mask[labels == i] = 1

    if mask.any():
        page[cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0] = 255


def clear_grid_lines(page: np.ndarray, rows: int, cols: int) -> None:
    for img, lines, spans in ((page, rows, cols), (page.T, cols, rows)):
        band = int(0.15 * CELL_PX)
        for i in range(lines + 1):
            y0 = max(0, i * CELL_PX - band)
            strip = img[y0:i * CELL_PX + band]
            parts = (strip < LINE_LEVEL).reshape(len(strip), spans, CELL_PX)
            for row, span in zip(*np.nonzero(parts.mean(axis=2) > LINE_FILL)):
                y = y0 + row
                img[max(0, y - 2):y + 3, span * CELL_PX:(span + 1) * CELL_PX] = 255


def normalize_letter(img: np.ndarray, size: int = 32, margin: int = 0) -> np.ndarray:
    empty = np.zeros((size, size), np.uint8)
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[0] - 2 * margin, gray.shape[1] - 2 * margin
    core = gray[margin:margin + h, margin:margin + w]
    darkest = np.percentile(core, 0.3)
    if darkest >= MAX_INK_LEVEL:
        return empty

    ink = np.uint8(gray <= darkest + INK_THRESHOLD * (255 - darkest)) * 255
    _remove_grid_lines(ink, min(h, w))

    n, labels, stats, centers = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = [i for i in range(1, n)
            if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA_RATIO * h * w
            and stats[i, cv2.CC_STAT_WIDTH] < 0.95 * w
            and stats[i, cv2.CC_STAT_HEIGHT] < 0.95 * h
            and margin <= centers[i][0] < margin + w
            and margin <= centers[i][1] < margin + h]
    keep = [i for i in keep if not _is_line_piece(stats[i], centers[i], h, w, margin)]
    if not keep:
        return empty

    biggest = max(stats[i, cv2.CC_STAT_AREA] for i in keep)
    keep = [i for i in keep if stats[i, cv2.CC_STAT_AREA] >= 0.2 * biggest]
    x0 = min(stats[i, 0] for i in keep)
    y0 = min(stats[i, 1] for i in keep)
    x1 = max(stats[i, 0] + stats[i, 2] for i in keep)
    y1 = max(stats[i, 1] + stats[i, 3] for i in keep)
    wanted = np.zeros(n, np.uint8)
    wanted[keep] = 255
    mask = cv2.dilate(wanted[labels[y0:y1, x0:x1]], np.ones((3, 3), np.uint8))
    level = (255.0 - gray[y0:y1, x0:x1]) / (255.0 - darkest)
    glyph = np.uint8(np.clip(level, 0, 1) * 255)
    glyph[mask == 0] = 0

    scale = (size - 4) / max(glyph.shape)
    new_w = max(1, round(glyph.shape[1] * scale))
    new_h = max(1, round(glyph.shape[0] * scale))
    interpolation = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
    glyph = cv2.resize(glyph, (new_w, new_h), interpolation=interpolation)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    empty[top:top + new_h, left:left + new_w] = glyph
    return empty

def _is_line_piece(stat: np.ndarray, center: np.ndarray, h: int, w: int, margin: int) -> bool:
    x, y = (center[0] - margin) / w, (center[1] - margin) / h
    thin_x = stat[cv2.CC_STAT_WIDTH] < LINE_PIECE * w
    thin_y = stat[cv2.CC_STAT_HEIGHT] < LINE_PIECE * h
    return (thin_x and not LINE_PIECE < x < 1 - LINE_PIECE) or (thin_y and not LINE_PIECE < y < 1 - LINE_PIECE)

def count_holes(glyph: np.ndarray) -> int:
    binary = (glyph > 127).astype(np.uint8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    return sum(1 for c, info in zip(contours, hierarchy[0])
               if info[3] >= 0 and cv2.contourArea(c) >= 4)


def aspect_ratio(glyph: np.ndarray) -> float:
    _, _, w, h = cv2.boundingRect((glyph > 127).astype(np.uint8))
    return w / h if h else 1.0


def _remove_grid_lines(ink: np.ndarray, cell: int) -> None:
    length = int(0.9 * cell)
    filled = ink > 0
    if filled.sum(axis=0).max() < length and filled.sum(axis=1).max() < length:
        return
    for shape in ((length, 1), (1, length)):
        lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, shape),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0)
        ink[lines > 0] = 0


def _render_hershey(ch: str) -> np.ndarray:
    img = np.zeros((96, 96), np.uint8)
    cv2.putText(img, ch, (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 5, cv2.LINE_AA)
    return img


def _render_ttf(ch: str, font_path: str) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("L", (96, 96), 0)
    ImageDraw.Draw(img).text((48, 48), ch, fill=255, anchor="mm",
                             font=ImageFont.truetype(font_path, 64))
    return np.array(img)


def _generate(font_paths: list[str]) -> None:
    for font_path in font_paths:
        folder = TEMPLATES_DIR / Path(font_path).stem.split("[")[0]
        folder.mkdir(parents=True, exist_ok=True)
        for ch in LETTERS:
            ok, png = cv2.imencode(".png", 255 - _render_ttf(ch, font_path))
            if ok:
                png.tofile(folder / f"{ch}.png")
        print("wrote", folder)


def _generate_opencv() -> None:
    for name, face in (("OpenCV-Regular", cv2.FONT_HERSHEY_SIMPLEX), ("OpenCV-Bold", cv2.FONT_HERSHEY_DUPLEX)):
        folder = TEMPLATES_DIR / name
        folder.mkdir(parents=True, exist_ok=True)
        for ch in LETTERS:
            img = np.full((96, 96), 255, np.uint8)
            (w, h), _ = cv2.getTextSize(ch, face, 2.0, 3)
            cv2.putText(img, ch, ((96 - w) // 2, (96 + h) // 2), face, 2.0, 0, 3, cv2.LINE_AA)
            ok, png = cv2.imencode(".png", img)
            if ok:
                png.tofile(folder / f"{ch}.png")
        print("wrote", folder)


if __name__ == "__main__":
    if sys.argv[1:] == ["opencv"]:
        _generate_opencv()
    else:
        _generate(sys.argv[1:])

