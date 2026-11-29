import datetime
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, ImageFile
from ultralytics import YOLO

ImageFile.LOAD_TRUNCATED_IMAGES = True

SEASON_NAMES = ["Весна", "Лето", "Осень", "Зима"]
DET_DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
# Для масок сегментации на macOS MPS оставляем безопасный CPU
SEG_DEVICE = 0 if torch.cuda.is_available() else "cpu"


def get_exif_date_and_season(img_or_path):
    """Возвращает (datetime.date | None, season_idx: 0..3 или -1)."""
    try:
        if isinstance(img_or_path, str):
            with Image.open(img_or_path) as img:
                exif = img.getexif()
        else:
            exif = img_or_path.getexif()

        if exif:
            raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)
            if raw:
                dt = datetime.datetime.strptime(str(raw)[:10], "%Y:%m:%d").date()
                m = dt.month
                s_idx = 0 if m in (3, 4, 5) else 1 if m in (6, 7, 8) else 2 if m in (9, 10, 11) else 3
                return dt, s_idx
    except Exception:
        pass
    return None, -1


def letterbox(img: Image.Image, size: int = 336, fill=(114, 114, 114)) -> Image.Image:
    """Масштабирует с сохранением пропорций и добавляет поля до квадрата."""
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def detect_all_horses(rgb_pil: Image.Image, det_model: YOLO, conf: float = 0.25, max_horses: int = 8) -> list[tuple[int, int, int, int]]:
    """Находит всех лошадей в кадре и сортирует их по приоритету (размер + близость к центру)."""
    w, h = rgb_pil.size
    img_area = float(w * h)
    res = det_model(rgb_pil, classes=[17], conf=conf, device=DET_DEVICE, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []

    boxes = res.boxes.xyxy.cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    cx_img, cy_img = w / 2.0, h / 2.0
    dists = np.hypot(
        ((boxes[:, 0] + boxes[:, 2]) / 2.0 - cx_img) / max(1.0, w),
        ((boxes[:, 1] + boxes[:, 3]) / 2.0 - cy_img) / max(1.0, h),
    )
    scores = areas / (1.0 + 2.5 * dists)

    order = [i for i in np.argsort(-scores) if areas[i] >= 0.015 * img_area][:max_horses]
    if not order:
        order = [int(np.argmax(scores))]

    return [tuple(map(int, boxes[i])) for i in order]


def crop_bbox(rgb_pil: Image.Image, box: tuple[int, int, int, int], pad_ratio: float = 0.05) -> Image.Image:
    w, h = rgb_pil.size
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad_ratio, (y2 - y1) * pad_ratio
    return rgb_pil.crop((
        max(0, int(x1 - dx)),
        max(0, int(y1 - dy)),
        min(w, int(x2 + dx)),
        min(h, int(y2 + dy)),
    ))


def draw_numbered_boxes(rgb_pil: Image.Image, boxes: list[tuple[int, int, int, int]], selected_idx: int = 0) -> Image.Image:
    """Рисует пронумерованные рамки (#1, #2, ...) с выделением выбранной лошади."""
    img = np.array(rgb_pil).copy()
    h, w, _ = img.shape
    base_thick = max(2, int(min(h, w) * 0.004))
    font_scale = max(0.7, min(h, w) / 900.0)

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        is_sel = (i == selected_idx)
        color = (40, 220, 90) if is_sel else (255, 195, 35)
        thick = base_thick * 2 if is_sel else base_thick
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)

        label = f"#{i + 1}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(2, thick // 2))
        ty1 = max(0, y1 - th - 12)
        ty2 = ty1 + th + 12
        tx2 = min(w, x1 + tw + 14)
        cv2.rectangle(img, (x1, ty1), (tx2, ty2), color, -1)
        cv2.putText(
            img, label, (x1 + 6, ty2 - 6),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (15, 15, 15),
            max(2, thick // 2), cv2.LINE_AA,
        )

    return Image.fromarray(img)


def extract_clean_horse(rgb_pil: Image.Image, seg_model: YOLO, pad_ratio: float = 0.06) -> Image.Image:
    """Вырезает одиночную лошадь по маске yolo11m-seg на нейтральном сером фоне (для dual-view)."""
    img_rgb = np.array(rgb_pil)
    h, w, _ = img_rgb.shape

    res = seg_model(img_rgb, classes=[17], device=SEG_DEVICE, verbose=False)[0]
    if res.masks is None or len(res.boxes) == 0:
        return rgb_pil

    boxes = res.boxes.xyxy.cpu().numpy()
    best = int(((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).argmax())
    mask = (cv2.resize(res.masks.data[best].cpu().numpy(), (w, h), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)

    k = max(3, int(min(h, w) * 0.008))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.dilate(mask, kernel, iterations=1) > 0

    clean = np.full_like(img_rgb, 128)
    clean[mask] = img_rgb[mask]

    x1, y1, x2, y2 = boxes[best]
    dx, dy = (x2 - x1) * pad_ratio, (y2 - y1) * pad_ratio
    x1, y1 = int(max(0, x1 - dx)), int(max(0, y1 - dy))
    x2, y2 = int(min(w, x2 + dx)), int(min(h, y2 + dy))
    return Image.fromarray(clean[y1:y2, x1:x2]) if (x2 > x1 and y2 > y1) else rgb_pil