"""Шпаргалка и калькулятор HSV-порогов по названию цвета, HEX или RGB.

Поддерживает как вызов из консоли (`python3 шпора.py`), так и GUI-окно
(`ColorCheatSheet(root)`), открываемое из единого лаунчера `main.py`.
"""
import ast
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from _common import safe_print


# Расширенный словарь цветов с RGB значениями
COLOR_RGB = {
    'красный': (255, 0, 0),
    'red': (255, 0, 0),
    'зеленый': (0, 255, 0),
    'green': (0, 255, 0),
    'синий': (0, 0, 255),
    'blue': (0, 0, 255),
    'желтый': (255, 255, 0),
    'yellow': (255, 255, 0),
    'оранжевый': (255, 165, 0),
    'orange': (255, 165, 0),
    'фиолетовый': (128, 0, 128),
    'purple': (128, 0, 128),
    'белый': (255, 255, 255),
    'white': (255, 255, 255),
    'черный': (0, 0, 0),
    'black': (0, 0, 0),
    'розовый': (255, 192, 203),
    'pink': (255, 192, 203),
    'голубой': (0, 255, 255),
    'cyan': (0, 255, 255),
    'бирюзовый': (64, 224, 208),
    'turquoise': (64, 224, 208),
    'коричневый': (165, 42, 42),
    'brown': (165, 42, 42),
    'бежевый': (245, 245, 220),
    'beige': (245, 245, 220),
    'серый': (128, 128, 128),
    'gray': (128, 128, 128),
    'золотой': (255, 215, 0),
    'gold': (255, 215, 0),
    'малиновый': (220, 20, 60),
    'crimson': (220, 20, 60),
    'лиловый': (147, 112, 219),
    'plum': (147, 112, 219),
    'персиковый': (255, 218, 185),
    'peach': (255, 218, 185),
    'лавандовый': (230, 230, 250),
    'lavender': (230, 230, 250),
    'изумрудный': (80, 200, 120),
    'emerald': (80, 200, 120),
    'салатовый': (127, 255, 0),
    'lime': (127, 255, 0),
    'индиго': (75, 0, 130),
    'indigo': (75, 0, 130),
    'коралловый': (255, 127, 80),
    'coral': (255, 127, 80),
    'темно-красный': (139, 0, 0),
    'darkred': (139, 0, 0),
    'темно-зеленый': (0, 100, 0),
    'darkgreen': (0, 100, 0),
    'темно-синий': (0, 0, 139),
    'darkblue': (0, 0, 139),
    'светло-красный': (255, 102, 102),
    'lightred': (255, 102, 102),
    'светло-зеленый': (102, 255, 102),
    'lightgreen': (102, 255, 102),
    'светло-синий': (102, 178, 255),
    'lightblue': (102, 178, 255),
    'оливковый': (128, 128, 0),
    'olive': (128, 128, 0),
    'морская волна': (0, 128, 128),
    'teal': (0, 128, 128),
    'сиреневый': (238, 130, 238),
    'violet': (238, 130, 238),
    'маджента': (255, 0, 255),
    'magenta': (255, 0, 255),
    'пшеничный': (245, 222, 179),
    'wheat': (245, 222, 179),
}


def rgb_to_hsv(r: int, g: int, b: int) -> tuple[int, int, int]:
    """Конвертирует RGB (0..255) в OpenCV HSV (H: 0..179, S: 0..255, V: 0..255).
    Возвращает обычные Python int во избежание переполнения uint8."""
    rc = max(0, min(255, int(r)))
    gc = max(0, min(255, int(g)))
    bc = max(0, min(255, int(b)))
    rgb = np.uint8([[[rc, gc, bc]]])
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0, 0]
    return int(hsv[0]), int(hsv[1]), int(hsv[2])


def hex_to_rgb(hex_color: str) -> tuple[int, int, int] | None:
    """Безопасно конвертирует HEX (#RGB или #RRGGBB) в кортеж (R, G, B)."""
    raw = hex_color.strip().lstrip('#')
    if len(raw) == 3:
        raw = ''.join(ch * 2 for ch in raw)
    if len(raw) != 6:
        return None
    try:
        return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))
    except ValueError:
        return None


def parse_color_input(color_input: str) -> tuple[tuple[int, int, int], str] | tuple[None, None]:
    """Разбирает название цвета, HEX (#FF0000) или RGB-кортеж '(255, 0, 0)' без eval()."""
    s = str(color_input).strip()
    low = s.lower().replace('ё', 'е')
    if low in COLOR_RGB:
        return COLOR_RGB[low], low

    if low.startswith('#'):
        rgb = hex_to_rgb(low)
        return (rgb, s.upper()) if rgb is not None else (None, None)

    if low.startswith('(') and low.endswith(')'):
        try:
            parsed = ast.literal_eval(low)
        except (ValueError, SyntaxError):
            return None, None
        if (isinstance(parsed, (tuple, list)) and len(parsed) == 3
                and all(isinstance(v, (int, float)) for v in parsed)):
            rgb = tuple(max(0, min(255, int(round(v)))) for v in parsed)
            return rgb, f'RGB{rgb}'
    return None, None


def get_hsv_ranges(color_input: str, tolerance: int = 15, quiet: bool = False):
    """Возвращает (lower, upper) uint8 HSV пороги для указанного цвета."""
    rgb, color_name = parse_color_input(color_input)
    if rgb is None:
        if not quiet:
            safe_print(f"\nЦвет '{color_input}' не найден.")
            safe_print('Используйте:')
            safe_print('- Название: красный, зеленый, синий, малиновый, бирюзовый и т.д.')
            safe_print('- HEX: #FF0000 или #F00')
            safe_print('- RGB: (255, 0, 0)')
        return None, None

    tol = max(0, int(tolerance))
    h, s, v = rgb_to_hsv(*rgb)

    h_lower = max(0, h - tol)
    h_upper = min(179, h + tol)
    s_lower = max(0, s - tol)
    s_upper = min(255, s + tol)
    v_lower = max(0, v - tol)
    v_upper = min(255, v + tol)

    lower = np.array([h_lower, s_lower, v_lower], dtype=np.uint8)
    upper = np.array([h_upper, s_upper, v_upper], dtype=np.uint8)

    if not quiet:
        safe_print(f'\nЦвет: {color_name}')
        safe_print(f'RGB: {rgb}')
        safe_print(f'HSV: [{h}, {s}, {v}]')
        safe_print(f'lower = np.array([{h_lower}, {s_lower}, {v_lower}], dtype=np.uint8)')
        safe_print(f'upper = np.array([{h_upper}, {s_upper}, {v_upper}], dtype=np.uint8)')

    return lower, upper


class ColorCheatSheet:
    """GUI-обёртка над шпаргалкой HSV-цветов для запуска из main.py или отдельно."""

    def __init__(self, root):
        self.root = root
        self.root.title('HSV Шпаргалка по цветам')

        self.query_var = tk.StringVar(master=self.root, value='красный')
        self.tol_var = tk.IntVar(master=self.root, value=15)
        self.tol_lbl = tk.StringVar(master=self.root, value='15')
        self.last_code: list[str] = []

        self._build_ui()
        self.root.protocol('WM_DELETE_WINDOW', self.on_close)
        self.update()

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=10)
        main.grid(row=0, column=0, sticky='nsew')

        ttk.Label(main, text='Цвет (имя / #HEX / (R,G,B)):').grid(
            row=0, column=0, sticky='w', pady=2)
        ru_colors = [k for k in COLOR_RGB if not k.isascii()]
        cb = ttk.Combobox(main, textvariable=self.query_var,
                          values=ru_colors, width=24)
        cb.grid(row=0, column=1, columnspan=2, sticky='ew', padx=4, pady=2)
        cb.bind('<<ComboboxSelected>>', lambda _e: self.update())
        cb.bind('<KeyRelease>', lambda _e: self.update())

        ttk.Label(main, text='Допуск (±tol):').grid(
            row=1, column=0, sticky='w', pady=4)
        ttk.Scale(
            main, from_=1, to=60, orient='horizontal', length=190,
            variable=self.tol_var, command=self._on_tol,
        ).grid(row=1, column=1, sticky='ew', padx=4, pady=4)
        ttk.Label(main, textvariable=self.tol_lbl, width=4).grid(
            row=1, column=2, sticky='e')

        self.swatch = tk.Canvas(main, width=340, height=70,
                                highlightthickness=1, highlightbackground='#555')
        self.swatch.grid(row=2, column=0, columnspan=3, sticky='ew', pady=8)

        self.code_box = tk.Text(main, width=48, height=7, font=('monospace', 10))
        self.code_box.grid(row=3, column=0, columnspan=3, sticky='ew')

    def _on_tol(self, _v=None):
        val = int(round(float(self.tol_var.get())))
        self.tol_var.set(val)
        self.tol_lbl.set(str(val))
        self.update()

    def update(self):
        q = self.query_var.get()
        tol = int(round(float(self.tol_var.get())))
        rgb, cname = parse_color_input(q)
        self.code_box.delete('1.0', 'end')
        if rgb is None:
            self.code_box.insert('1.0', 'Введите имя цвета (красный, бирюзовый...),\n'
                                        'HEX (#FF5500) или RGB ((255, 85, 0)).')
            return
        lo, hi = get_hsv_ranges(q, tolerance=tol, quiet=True)
        h, s, v = rgb_to_hsv(*rgb)
        hex_col = f'#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}'
        self.swatch.configure(bg=hex_col)

        lines = [
            f'# Цвет: {cname}  |  RGB={rgb}  |  HSV=[{h}, {s}, {v}]',
            f'lower = np.array([{int(lo[0])}, {int(lo[1])}, {int(lo[2])}], dtype=np.uint8)',
            f'upper = np.array([{int(hi[0])}, {int(hi[1])}, {int(hi[2])}], dtype=np.uint8)',
            'mask = cv2.inRange(hsv, lower, upper)',
        ]
        self.last_code = lines
        self.code_box.insert('1.0', '\n'.join(lines))

    def on_close(self):
        if self.last_code:
            safe_print('\n'.join(['=' * 52, *self.last_code, '=' * 52]))
        self.root.destroy()


if __name__ == '__main__':
    import sys
    if '--gui' in sys.argv:
        r = tk.Tk()
        ColorCheatSheet(r)
        r.mainloop()
    else:
        color = input('Введите название цвета (красный, зеленый, синий и т.д.): ')
        get_hsv_ranges(color)
