"""Общие утилиты для HSV Picker, Canny Viewer и инструментов cv+."""
from pathlib import Path
import sys

import cv2
import numpy as np


MAX_PANEL_W = 420

if getattr(sys, 'frozen', False):
    _LOG_DIR = Path(sys.executable).parent
else:
    _LOG_DIR = Path(__file__).resolve().parent
_LOG_PATH = _LOG_DIR / 'hsv_picker.log'

_VALID_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}


def safe_print(*args, **kwargs):
    """print, но при отсутствии stdout пишет в лог-файл рядом."""
    try:
        print(*args, **kwargs)
    except (AttributeError, OSError):
        try:
            with open(_LOG_PATH, 'a', encoding='utf-8') as f:
                f.write(' '.join(str(a) for a in args) + '\n')
        except OSError:
            pass


def load_image(p):
    """Читает файл, корректно обрабатывая кириллицу в пути."""
    try:
        buf = np.fromfile(str(p), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    except (OSError, ValueError):
        return None


def prepare(im, max_w=MAX_PANEL_W):
    """Приводит картинку к BGR и уменьшает до max_w."""
    if im is None:
        return None
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    elif im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
    h, w = im.shape[:2]
    if w > max_w > 0:
        s = max_w / w
        im = cv2.resize(
            im,
            (max(1, int(round(w * s))), max(1, int(round(h * s)))),
            interpolation=cv2.INTER_AREA,
        )
    return im


def add_title(image, text):
    """Рисует чёрную плашку с текстом в левом верхнем углу.
    Работает и с grayscale, и с BGR."""
    if image.ndim == 2:
        out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        out = image.copy()
    bar_h = min(24, out.shape[0])
    cv2.rectangle(out, (0, 0), (out.shape[1], bar_h), (0, 0, 0), -1)
    if bar_h >= 12:
        cv2.putText(out, text, (8, min(17, bar_h - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 255), 1, cv2.LINE_AA)
    return out


def save_image(path, arr):
    """Сохраняет картинку с обходом проблем кириллицы. True при успехе."""
    if arr is None or arr.size == 0:
        return False
    ext = Path(str(path)).suffix.lower()
    if ext not in _VALID_EXTS:
        ext = '.png'
    try:
        ok, buf = cv2.imencode(ext, arr)
        if ok:
            buf.tofile(str(path))
            return True
    except (cv2.error, OSError):
        return False
    return False
