"""Общий мини-фреймворк TunerBase, графики и I/O-хелперы для утилит extra/."""
from __future__ import annotations

import csv
import math
import struct
import sys
import tkinter as tk
import wave
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

_EXTRA_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _EXTRA_DIR.parent
for _p in (str(_ROOT_DIR), str(_EXTRA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Гарантируем единый синглтон модуля при любом способе импорта
sys.modules.setdefault('_tuner', sys.modules[__name__])
sys.modules.setdefault('extra._tuner', sys.modules[__name__])

try:
    from _common import (
        MAX_PANEL_W,
        add_title as _cv_add_title,
        load_image,
        prepare,
        safe_print,
        save_image,
    )
except ImportError:  # резерв на случай автономного запуска папки extra/
    MAX_PANEL_W = 420

    def safe_print(*args, **kwargs):
        try:
            print(*args, **kwargs)
        except (AttributeError, OSError):
            pass

    def load_image(p):
        try:
            buf = np.fromfile(p, dtype=np.uint8)
            return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
        except OSError:
            return None

    def prepare(im, max_w=MAX_PANEL_W):
        if im is None:
            return None
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        elif im.shape[2] == 4:
            im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
        h, w = im.shape[:2]
        if w > max_w:
            s = max_w / w
            im = cv2.resize(im, (int(w * s), int(h * s)),
                            interpolation=cv2.INTER_AREA)
        return im

    def _cv_add_title(image, text):
        out = (cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
               if image.ndim == 2 else image.copy())
        cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(out, text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 1, cv2.LINE_AA)
        return out

    def save_image(path, arr):
        if arr is None or arr.size == 0:
            return False
        ext = Path(str(path)).suffix.lower()
        if ext not in {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}:
            ext = '.png'
        try:
            ok, buf = cv2.imencode(ext, arr)
            if ok:
                buf.tofile(str(path))
                return True
        except (cv2.error, OSError):
            return False
        return False


# ----------------------------------------------------------------------
# Шрифты с поддержкой кириллицы (кешируются)
# ----------------------------------------------------------------------
_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_FONT_CANDIDATES = (
    '/usr/share/fonts/TTF/DejaVuSans.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/TTF/Rubik[wght].ttf',
    'C:/Windows/Fonts/segoeui.ttf',
    'C:/Windows/Fonts/arial.ttf',
    '/System/Library/Fonts/Supplemental/Arial Unicode.ttf',
)


def get_font(size: int = 13):
    """Возвращает TrueType-шрифт с поддержкой кириллицы."""
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    font = None
    for cand in _FONT_CANDIDATES:
        if Path(cand).is_file():
            try:
                font = ImageFont.truetype(cand, size=size)
                break
            except OSError:
                continue
    if font is None:
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:
            font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def add_title(image: np.ndarray, text: str) -> np.ndarray:
    """Чёрная плашка 24px с жёлтым заголовком (с полной поддержкой кириллицы)."""
    if image.ndim == 2:
        out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        out = image.copy()
    bar_h = min(24, out.shape[0])
    cv2.rectangle(out, (0, 0), (out.shape[1], bar_h), (0, 0, 0), -1)
    if bar_h < 10:
        return out
    try:
        pil = Image.fromarray(cv2.cvtColor(out[:bar_h], cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        draw.text((8, max(0, (bar_h - 16) // 2)), text,
                  fill=(255, 255, 0), font=get_font(min(13, bar_h - 2)))
        out[:bar_h] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        return out
    except Exception:
        return _cv_add_title(image, text)


def bgr_to_tk(arr: np.ndarray, master=None) -> ImageTk.PhotoImage:
    """Конвертирует BGR/Gray numpy-массив в ImageTk.PhotoImage."""
    if arr.ndim == 2:
        rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb), master=master)


def ensure_odd(n: int, minimum: int = 1) -> int:
    """Приводит целое число к нечётному >= minimum."""
    n = max(int(round(n)), minimum)
    return n if n % 2 == 1 else n + 1


def default_image_path() -> Path | None:
    """Возвращает тестовое изображение road.jpg (включая сборку PyInstaller)."""
    candidates = [_ROOT_DIR / 'road.jpg']
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        candidates.insert(0, Path(meipass) / 'road.jpg')
    if getattr(sys, 'frozen', False):
        candidates.append(Path(sys.executable).resolve().parent / 'road.jpg')
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


# ----------------------------------------------------------------------
# Базовый каркас TunerBase
# ----------------------------------------------------------------------
class TunerBase:
    """Базовый каркас: панель ползунков + панели превью + update() + on_close().

    Подклассы могут задавать декларативно:
      title: str
      panels: int (число превью-панелей справа)
      panel_width: int (макс. ширина панели)
      filetypes: список фильтров для диалога открытия
      choices: [(key, label, [options...], default), ...]
      sliders: [(key, label, from_, to, default[, step]), ...]
      checks:  [(key, label, default_bool), ...]
    и переопределять process(img) / update() / code_lines() / load_file().
    """

    title: str = 'Tuner'
    panels: int = 2
    panel_width: int = MAX_PANEL_W
    filetypes = [('Изображения', '*.png *.jpg *.jpeg *.bmp *.webp')]
    load_button_text: str | None = '📂 Загрузить'
    save_button_text: str | None = '💾 Сохранить'

    choices: list[tuple] = []
    sliders: list[tuple] = []
    checks: list[tuple] = []

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(self.title)

        self.img: np.ndarray | None = None
        self.raw_img: np.ndarray | None = None
        self.gray: np.ndarray | None = None
        self.result: np.ndarray | None = None
        self.path: str | None = None

        self.values: dict[str, tk.Variable] = {}
        self.display_vars: dict[str, tk.StringVar] = {}
        self._slider_specs: dict[str, tuple[float, float, float, bool]] = {}
        self.choice_vars: dict[str, tk.StringVar] = {}
        self.check_vars: dict[str, tk.BooleanVar] = {}
        self.panel_labels: list[ttk.Label] = []

        self._init_vars()
        self._build_ui()
        self.root.protocol('WM_DELETE_WINDOW', self.on_close)

    def _init_vars(self):
        for key, _lbl, opts, default in self.choices:
            var = tk.StringVar(
                master=self.root,
                value=default if default in opts else opts[0],
            )
            self.choice_vars[key] = var

        for spec in self.sliders:
            key, _lbl, frm, to, default = spec[:5]
            step = spec[5] if len(spec) > 5 else (
                0.01 if any(isinstance(x, float) for x in (frm, to, default))
                else 1
            )
            is_float = any(isinstance(x, float)
                           for x in (frm, to, default, step))
            self._slider_specs[key] = (float(frm), float(to),
                                       float(step), is_float)
            var = tk.DoubleVar(master=self.root, value=float(default))
            self.values[key] = var
            self.display_vars[key] = tk.StringVar(
                master=self.root, value=self._fmt_slider(key, default))

        for key, _lbl, default in self.checks:
            self.check_vars[key] = tk.BooleanVar(
                master=self.root, value=bool(default))

    def _fmt_slider(self, key: str, val: float) -> str:
        frm, to, step, is_float = self._slider_specs[key]
        snapped = self._snap_value(key, val)
        if not is_float:
            return str(int(snapped))
        if step >= 0.1 - 1e-9:
            return f'{snapped:.1f}'
        if step >= 0.01 - 1e-9:
            return f'{snapped:.2f}'
        return f'{snapped:.3f}'

    def _snap_value(self, key: str, raw: float) -> int | float:
        frm, to, step, is_float = self._slider_specs[key]
        val = max(frm, min(to, float(raw)))
        if step > 0:
            steps = round((val - frm) / step)
            val = max(frm, min(to, frm + steps * step))
        return round(val, 6) if is_float else int(round(val))

    def get(self, key: str):
        """Универсальное чтение значения ползунка, списка или чекбокса."""
        if key in self._slider_specs:
            return self._snap_value(key, self.values[key].get())
        if key in self.choice_vars:
            return self.choice_vars[key].get()
        if key in self.check_vars:
            return bool(self.check_vars[key].get())
        raise KeyError(f'Unknown control: {key}')

    def set_val(self, key: str, value, trigger: bool = False):
        if key in self._slider_specs:
            snapped = self._snap_value(key, value)
            self.values[key].set(snapped)
            self.display_vars[key].set(self._fmt_slider(key, snapped))
        elif key in self.choice_vars:
            self.choice_vars[key].set(str(value))
        elif key in self.check_vars:
            self.check_vars[key].set(bool(value))
        if trigger:
            self.update()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        self.left_frame = ttk.Frame(self.root, padding=8)
        self.left_frame.grid(row=0, column=0, sticky='ns')

        row = 0
        if self.load_button_text:
            ttk.Button(self.left_frame, text=self.load_button_text,
                       command=self.load_file).grid(
                row=row, column=0, columnspan=3, sticky='ew', pady=(0, 5))
            row += 1
        if self.save_button_text:
            ttk.Button(self.left_frame, text=self.save_button_text,
                       command=self.save_result).grid(
                row=row, column=0, columnspan=3, sticky='ew', pady=(0, 6))
            row += 1

        row = self._build_extra_buttons(self.left_frame, row)

        for key, label, opts, _default in self.choices:
            ttk.Label(self.left_frame, text=label, anchor='w').grid(
                row=row, column=0, sticky='w', pady=2)
            cb = ttk.Combobox(
                self.left_frame, textvariable=self.choice_vars[key],
                values=opts, state='readonly', width=20)
            cb.grid(row=row, column=1, columnspan=2, sticky='ew',
                    padx=(4, 0), pady=2)
            cb.bind('<<ComboboxSelected>>',
                    lambda _e=None: self._on_control_change())
            row += 1

        for spec in self.sliders:
            key, label, frm, to = spec[:4]
            ttk.Label(self.left_frame, text=label, width=14, anchor='w').grid(
                row=row, column=0, sticky='w', pady=2)
            ttk.Scale(
                self.left_frame, from_=frm, to=to,
                orient='horizontal', length=185,
                variable=self.values[key],
                command=lambda _v=None, k=key: self._on_slider(k),
            ).grid(row=row, column=1, sticky='ew', padx=4, pady=2)
            ttk.Label(self.left_frame, textvariable=self.display_vars[key],
                      width=6, anchor='e').grid(
                row=row, column=2, sticky='e', pady=2)
            row += 1

        for key, label, _default in self.checks:
            ttk.Checkbutton(
                self.left_frame, text=label,
                variable=self.check_vars[key],
                command=self._on_control_change,
            ).grid(row=row, column=0, columnspan=3, sticky='w', pady=2)
            row += 1

        row = self._build_extra_controls(self.left_frame, row)

        self.right_frame = ttk.Frame(self.root, padding=8)
        self.right_frame.grid(row=0, column=1, sticky='nsew')
        self._setup_panels(self.right_frame)

        self.info = ttk.Label(
            self.root,
            text=self._initial_info_text(),
            font=('TkDefaultFont', 9))
        self.info.grid(row=1, column=0, columnspan=2, sticky='w',
                       padx=8, pady=4)

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        return row

    def _build_extra_controls(self, left: ttk.Frame, row: int) -> int:
        return row

    def _setup_panels(self, right: ttk.Frame):
        self.panel_labels = []
        for idx in range(self.panels):
            lbl = ttk.Label(right)
            lbl.grid(row=0, column=idx, padx=3)
            self.panel_labels.append(lbl)

    def _initial_info_text(self) -> str:
        return 'Загрузите файл кнопкой «📂 Загрузить»'

    def _on_slider(self, key: str):
        snapped = self._snap_value(key, self.values[key].get())
        self.display_vars[key].set(self._fmt_slider(key, snapped))
        self._on_control_change()

    def _on_control_change(self):
        self.update()

    # ------------------------------------------------------------------
    # Операции с данными и рендеринг
    # ------------------------------------------------------------------
    def render_panels(self, images: list[np.ndarray]):
        for lbl, arr in zip(self.panel_labels, images):
            if arr is None:
                continue
            tkimg = bgr_to_tk(arr, master=self.root)
            lbl.configure(image=tkimg)
            lbl.image = tkimg

    def load_file(self):
        p = filedialog.askopenfilename(
            title='Выберите файл', filetypes=self.filetypes)
        if p:
            self.load_path(p)

    def load_path(self, p: str) -> bool:
        im = load_image(p)
        if im is None:
            messagebox.showerror('Ошибка', f'Не удалось прочитать файл:\n{p}')
            return False
        self.raw_img = im
        self.img = prepare(im, max_w=self.panel_width)
        self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        self.path = str(p)
        self.root.title(f'{self.title} — {Path(p).name}')
        self.on_image_loaded()
        self.update()
        return True

    def on_image_loaded(self):
        """Хук после загрузки нового изображения."""

    def process(self, img: np.ndarray):
        """Переопределяется в наследниках. Возвращает (panels_list, info_str)."""
        return [add_title(img, 'Оригинал')], ''

    def update(self):
        if self.img is None:
            return
        out = self.process(self.img)
        if isinstance(out, tuple) and len(out) == 2:
            panels, info_text = out
        else:
            panels, info_text = out, ''
        self.render_panels(panels)
        if info_text:
            self.info.configure(text=info_text)

    def save_result(self):
        if self.result is None:
            messagebox.showwarning('Нет данных',
                                   'Сначала загрузите или обработайте данные.')
            return
        p = filedialog.asksaveasfilename(
            title='Сохранить результат',
            defaultextension='.png',
            filetypes=[('PNG', '*.png'), ('JPEG', '*.jpg'),
                       ('BMP', '*.bmp'), ('WebP', '*.webp')])
        if not p:
            return
        if save_image(p, self.result):
            messagebox.showinfo('Сохранено', p)
        else:
            messagebox.showerror('Ошибка', f'Не удалось сохранить:\n{p}')

    def has_data(self) -> bool:
        return self.img is not None

    def code_lines(self) -> list[str]:
        lines = ['Значения при выходе:', '-' * 52]
        for key, lbl, *_ in self.choices:
            lines.append(f'  {lbl} = {self.get(key)!r}')
        for spec in self.sliders:
            key, lbl = spec[0], spec[1]
            lines.append(f'  {lbl} = {self.get(key)}')
        for key, lbl, _ in self.checks:
            lines.append(f'  {lbl} = {self.get(key)}')
        return lines

    def cleanup(self):
        """Освобождение таймеров / камеры перед закрытием."""

    def on_close(self):
        self.cleanup()
        if self.has_data():
            body = self.code_lines()
            lines = ['=' * 56, *body, '=' * 56]
            safe_print('\n'.join(lines))
        self.root.destroy()


# ----------------------------------------------------------------------
# Рисование быстрых научных графиков в BGR numpy-панель
# ----------------------------------------------------------------------
PALETTE_BGR = [
    (255, 190, 60),   # голубой / cyan-blue
    (80, 220, 100),   # зелёный
    (90, 110, 255),   # кораллово-красный
    (60, 215, 255),   # золотисто-жёлтый
    (235, 130, 215),  # сиреневый
    (180, 235, 90),   # мятный
    (70, 155, 255),   # оранжевый
    (220, 220, 220),  # светло-серый
]


class PlotCanvas:
    """Компактный антиалиасный 2D-холст для графиков, диаграмм и матриц."""

    def __init__(self, width: int = MAX_PANEL_W, height: int = 320,
                 pad: tuple[int, int, int, int] = (48, 36, 16, 36)):
        self.w = width
        self.h = height
        self.pad_l, self.pad_t, self.pad_r, self.pad_b = pad
        self.img = np.full((height, width, 3), (26, 29, 36), dtype=np.uint8)
        self.x0 = self.pad_l
        self.y0 = self.pad_t
        self.x1 = width - self.pad_r
        self.y1 = height - self.pad_b
        self.pw = max(1, self.x1 - self.x0)
        self.ph = max(1, self.y1 - self.y0)
        self._xmin = 0.0
        self._xmax = 1.0
        self._ymin = 0.0
        self._ymax = 1.0
        self._texts: list[tuple[int, int, str, tuple[int, int, int], int]] = []

    def set_limits(self, xmin: float, xmax: float, ymin: float, ymax: float):
        if abs(xmax - xmin) < 1e-12:
            xmin -= 0.5
            xmax += 0.5
        if abs(ymax - ymin) < 1e-12:
            ymin -= 0.5
            ymax += 0.5
        self._xmin, self._xmax = float(xmin), float(xmax)
        self._ymin, self._ymax = float(ymin), float(ymax)

    def to_px(self, x: np.ndarray | float, y: np.ndarray | float):
        tx = (np.asarray(x, dtype=np.float64) - self._xmin) / (
            self._xmax - self._xmin)
        ty = (np.asarray(y, dtype=np.float64) - self._ymin) / (
            self._ymax - self._ymin)
        px = np.round(self.x0 + tx * self.pw).astype(np.int32)
        py = np.round(self.y1 - ty * self.ph).astype(np.int32)
        return px, py

    def draw_axes(self, xlabel: str = '', ylabel: str = '',
                  nx: int = 5, ny: int = 5):
        cv2.rectangle(self.img, (self.x0, self.y0), (self.x1, self.y1),
                      (34, 38, 48), -1)
        for i in range(nx + 1):
            t = i / max(1, nx)
            px = int(round(self.x0 + t * self.pw))
            cv2.line(self.img, (px, self.y0), (px, self.y1), (48, 53, 66), 1)
            val = self._xmin + t * (self._xmax - self._xmin)
            self._texts.append((px - 14, self.y1 + 4, _fmt_num(val),
                                (175, 182, 195), 10))
        for j in range(ny + 1):
            t = j / max(1, ny)
            py = int(round(self.y1 - t * self.ph))
            cv2.line(self.img, (self.x0, py), (self.x1, py), (48, 53, 66), 1)
            val = self._ymin + t * (self._ymax - self._ymin)
            self._texts.append((4, py - 6, _fmt_num(val),
                                (175, 182, 195), 10))
        cv2.rectangle(self.img, (self.x0, self.y0), (self.x1, self.y1),
                      (95, 105, 125), 1)
        if xlabel:
            self._texts.append((self.x0 + self.pw // 2 - len(xlabel) * 3,
                                self.h - 16, xlabel, (215, 220, 232), 11))
        if ylabel:
            self._texts.append((6, self.y0 - 13, ylabel, (215, 220, 232), 10))

    def plot_line(self, x, y, color=(255, 190, 60), thickness: int = 2,
                  dashed: bool = False, label: str | None = None):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 2:
            return
        x, y = x[mask], y[mask]
        if len(x) > self.pw * 3:
            idx = np.linspace(0, len(x) - 1, self.pw * 2).astype(int)
            x, y = x[idx], y[idx]
        px, py = self.to_px(x, y)
        px = np.clip(px, self.x0, self.x1)
        py = np.clip(py, self.y0, self.y1)
        pts = np.column_stack([px, py]).reshape(-1, 1, 2)
        if dashed:
            for k in range(0, len(px) - 1, 2):
                cv2.line(self.img, (int(px[k]), int(py[k])),
                         (int(px[k + 1]), int(py[k + 1])),
                         color, thickness, cv2.LINE_AA)
        else:
            cv2.polylines(self.img, [pts], False, color,
                          thickness, cv2.LINE_AA)
        if label:
            self._add_legend_item(label, color)

    def scatter(self, x, y, color=(80, 220, 100), radius: int = 3,
                outline: bool = True, label: str | None = None):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        mask = np.isfinite(x) & np.isfinite(y)
        px, py = self.to_px(x[mask], y[mask])
        inside = ((px >= self.x0) & (px <= self.x1)
                  & (py >= self.y0) & (py <= self.y1))
        for xi, yi in zip(px[inside], py[inside]):
            cv2.circle(self.img, (int(xi), int(yi)), radius,
                       color, -1, cv2.LINE_AA)
            if outline and radius >= 3:
                cv2.circle(self.img, (int(xi), int(yi)), radius,
                           (20, 22, 28), 1, cv2.LINE_AA)
        if label:
            self._add_legend_item(label, color)

    def hline(self, yval: float, color=(120, 130, 150), thickness: int = 1):
        _, py = self.to_px(self._xmin, yval)
        py_i = int(np.clip(py, self.y0, self.y1))
        cv2.line(self.img, (self.x0, py_i), (self.x1, py_i),
                 color, thickness, cv2.LINE_AA)

    def vline(self, xval: float, color=(80, 220, 255), thickness: int = 1):
        px, _ = self.to_px(xval, self._ymin)
        px_i = int(np.clip(px, self.x0, self.x1))
        cv2.line(self.img, (px_i, self.y0), (px_i, self.y1),
                 color, thickness, cv2.LINE_AA)

    def text(self, x_px: int, y_px: int, s: str,
             rgb: tuple[int, int, int] = (230, 235, 245), size: int = 11):
        self._texts.append((x_px, y_px, s, rgb, size))

    def _add_legend_item(self, label: str, bgr: tuple[int, int, int]):
        if not hasattr(self, '_legend'):
            self._legend: list[tuple[str, tuple[int, int, int]]] = []
        self._legend.append((label, bgr))

    def finish(self, title: str | None = None) -> np.ndarray:
        if hasattr(self, '_legend') and self._legend:
            lx = self.x1 - 145
            ly = self.y0 + 6
            h_box = 16 * len(self._legend) + 6
            cv2.rectangle(self.img, (max(self.x0 + 2, lx - 6), ly - 3),
                          (self.x1 - 4, ly + h_box - 3), (22, 25, 32), -1)
            cv2.rectangle(self.img, (max(self.x0 + 2, lx - 6), ly - 3),
                          (self.x1 - 4, ly + h_box - 3), (75, 85, 105), 1)
            for idx, (lbl, bgr) in enumerate(self._legend):
                yy = ly + idx * 16
                cv2.line(self.img, (lx, yy + 7), (lx + 14, yy + 7),
                         bgr, 2, cv2.LINE_AA)
                rgb = (bgr[2], bgr[1], bgr[0])
                self._texts.append((lx + 19, yy, lbl[:18], rgb, 10))

        if self._texts:
            pil = Image.fromarray(cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil)
            for tx, ty, s, rgb, sz in self._texts:
                draw.text((tx, ty), s, fill=rgb, font=get_font(sz))
            self.img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

        if title:
            return add_title(self.img, title)
        return self.img


def _fmt_num(v: float) -> str:
    av = abs(v)
    if av == 0:
        return '0'
    if av >= 1000 or (0 < av < 0.01):
        return f'{v:.1e}'
    if av >= 100:
        return f'{v:.0f}'
    if av >= 10:
        return f'{v:.1f}'
    return f'{v:.2f}'


# ----------------------------------------------------------------------
# Аудио и CSV хелперы (без внешних зависимостей, с поддержкой soundfile)
# ----------------------------------------------------------------------
def load_audio_wav(path: str) -> tuple[np.ndarray, int] | tuple[None, None]:
    """Читает WAV/аудиофайл -> (mono float64 [-1..1], sample_rate)."""
    try:
        import soundfile as sf  # type: ignore
        data, sr = sf.read(path, dtype='float64', always_2d=True)
        return data.mean(axis=1), int(sr)
    except Exception:
        pass

    try:
        with wave.open(str(path), 'rb') as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
        if sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
                   - 128.0) / 128.0
        elif sw == 2:
            arr = (np.frombuffer(raw, dtype='<i2').astype(np.float64)
                   / 32768.0)
        elif sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            signed = (b[:, 0].astype(np.int32)
                      | (b[:, 1].astype(np.int32) << 8)
                      | (b[:, 2].astype(np.int32) << 16))
            signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
            arr = signed.astype(np.float64) / 8388608.0
        elif sw == 4:
            arr = (np.frombuffer(raw, dtype='<i4').astype(np.float64)
                   / 2147483648.0)
        else:
            return None, None
        if nch > 1:
            arr = arr.reshape(-1, nch).mean(axis=1)
        return np.clip(arr, -1.0, 1.0), int(sr)
    except Exception:
        return None, None


def save_audio_wav(path: str, samples: np.ndarray, sr: int) -> bool:
    """Сохраняет mono float массив [-1..1] в 16-bit PCM WAV."""
    try:
        clipped = np.clip(np.asarray(samples, dtype=np.float64), -1.0, 1.0)
        pcm = np.round(clipped * 32767.0).astype('<i2')
        with wave.open(str(path), 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm.tobytes())
        return True
    except Exception:
        return False


def make_demo_audio(sr: int = 16000, duration: float = 2.0) -> tuple[np.ndarray, int]:
    """Генерирует тестовый аудиосигнал: бас + аккорд + ЛЧМ-чирп + мягкий шум."""
    rng = np.random.default_rng(42)
    t = np.arange(int(sr * duration), dtype=np.float64) / sr
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 2.5 * t) ** 2
    bass = 0.35 * np.sin(2 * np.pi * 140.0 * t)
    mid = 0.25 * np.sin(2 * np.pi * 660.0 * t) * env
    high = 0.18 * np.sin(2 * np.pi * 2600.0 * t)
    chirp = 0.20 * np.sin(2 * np.pi * (200.0 * t + 1400.0 * t * t / duration))
    noise = 0.06 * rng.standard_normal(t.shape)
    sig = bass + mid + high + chirp + noise
    sig /= max(1e-9, np.max(np.abs(sig))) * 1.05
    return sig, sr


def load_csv_numeric(path: str) -> tuple[np.ndarray, list[str]] | tuple[None, None]:
    """Загружает числовую таблицу из CSV/TSV с автоопределением разделителя."""
    text = None
    for enc in ('utf-8-sig', 'utf-8', 'cp1251', 'latin-1'):
        try:
            text = Path(path).read_text(encoding=enc)
            break
        except Exception:
            continue
    if not text:
        return None, None

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None, None

    delim = ','
    for cand in (';', '\t', ','):
        if lines[0].count(cand) > 0:
            delim = cand
            break

    reader = list(csv.reader(lines, delimiter=delim))
    headers: list[str] = []
    rows: list[list[float]] = []
    for idx, row in enumerate(reader):
        if not row:
            continue
        try:
            vals = [float(cell.strip().replace(',', '.'))
                    if delim != ',' else float(cell.strip())
                    for cell in row if cell.strip() != '']
            if vals:
                rows.append(vals)
        except ValueError:
            if idx == 0:
                headers = [c.strip() for c in row if c.strip() != '']
            continue

    if not rows:
        return None, None
    min_cols = min(len(r) for r in rows)
    arr = np.array([r[:min_cols] for r in rows], dtype=np.float64)
    if len(headers) < min_cols:
        headers = [f'col_{i}' for i in range(min_cols)]
    return arr, headers[:min_cols]
