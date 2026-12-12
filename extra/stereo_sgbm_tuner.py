"""Stereo SGBM Tuner — визуальная настройка карты глубины (диспаритета) StereoSGBM."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

try:
    from _tuner import TunerBase, add_title, ensure_odd, load_image, prepare
except ImportError:
    from extra._tuner import TunerBase, add_title, ensure_odd, load_image, prepare


def _make_demo_stereo(w: int = 420, h: int = 280) -> tuple[np.ndarray, np.ndarray]:
    """Строит текстурированную синтетическую стереопару с объектами разной глубины."""
    rng = np.random.default_rng(123)
    tex = rng.integers(55, 130, size=(h, w + 64, 3), dtype=np.uint8)
    tex = cv2.GaussianBlur(tex, (5, 5), 1.1)
    # Фоновый градиент с диспаритетом 6 пикс.
    left = tex[:, 48:48 + w].copy()
    right = tex[:, 48 - 6:48 - 6 + w].copy()

    shapes = [
        # (kind, cx, cy, r_or_w, disp, color)
        ('rect', int(w * 0.28), int(h * 0.52), 54, 18, (180, 120, 70)),
        ('circle', int(w * 0.68), int(h * 0.45), 46, 30, (80, 185, 130)),
        ('circle', int(w * 0.48), int(h * 0.72), 34, 42, (95, 125, 225)),
    ]
    obj_tex = rng.integers(-35, 36, size=(h, w, 3), dtype=np.int16)
    obj_tex = cv2.GaussianBlur(obj_tex.astype(np.float32), (3, 3), 0.7)

    for kind, cx, cy, sz, disp, col in shapes:
        for side, shift in ((left, 0), (right, -disp)):
            mask = np.zeros((h, w), dtype=np.uint8)
            if kind == 'circle':
                cv2.circle(mask, (cx + shift, cy), sz, 255, -1)
            else:
                cv2.rectangle(mask, (cx - sz + shift, cy - sz),
                              (cx + sz + shift, cy + sz), 255, -1)
            ys, xs = np.where(mask > 0)
            tx = np.clip(xs - shift, 0, w - 1)
            base_col = np.array(col, dtype=np.float32)
            shaded = np.clip(base_col + obj_tex[ys, tx], 15, 245).astype(np.uint8)
            side[ys, xs] = shaded
    return left, right


class StereoSgbmTuner(TunerBase):
    title = 'Stereo SGBM Tuner'
    panels = 2
    load_button_text = '📂 Левый кадр'

    sliders = [
        ('minDisp', 'minDisparity', -16, 48, 0, 1),
        ('numDisp', 'numDisparities', 16, 160, 64, 16),
        ('blockSize', 'blockSize', 3, 21, 5, 2),
        ('p1_mult', 'P1 множитель', 1, 32, 8, 1),
        ('p2_mult', 'P2 множитель', 4, 96, 32, 2),
        ('disp12MaxDiff', 'disp12MaxDiff', -1, 100, 1, 1),
        ('uniqueness', 'uniquenessRatio', 0, 30, 10, 1),
        ('speckleWin', 'speckleWindow', 0, 200, 100, 10),
        ('speckleRange', 'speckleRange', 1, 64, 32, 1),
    ]

    def __init__(self, root):
        self.right_img: np.ndarray | None = None
        super().__init__(root)
        self.load_demo()

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='📂 Правый кадр',
                   command=self.load_right).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 4))
        row += 1
        ttk.Button(left, text='📂 Стереопара (L|R в 1 файле)',
                   command=self.load_side_by_side).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 4))
        row += 1
        ttk.Button(left, text='🧪 Демо-стереопара',
                   command=self.load_demo).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        return row + 1

    def load_demo(self):
        left, right = _make_demo_stereo(self.panel_width, 280)
        self.img = left
        self.gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        self.right_img = right
        self.root.title(f'{self.title} — Демо-стереопара')
        self.update()

    def on_image_loaded(self):
        # Если правый кадр не загружен или другого размера — синтезируем сдвиг
        h, w = self.img.shape[:2]
        if self.right_img is None or self.right_img.shape[:2] != (h, w):
            yy, xx = np.meshgrid(
                np.linspace(0.0, 1.0, h, dtype=np.float32),
                np.arange(w, dtype=np.float32),
                indexing='ij',
            )
            shift = 4.0 + 20.0 * yy  # ближний низ кадра имеет больший диспаритет
            map_x = np.clip(xx + shift, 0, w - 1)
            map_y = np.broadcast_to(
                np.arange(h, dtype=np.float32)[:, None], (h, w)).copy()
            self.right_img = cv2.remap(self.img, map_x, map_y, cv2.INTER_LINEAR)

    def load_right(self):
        if self.img is None:
            messagebox.showwarning('Сначала левый', 'Сначала загрузите левый кадр.')
            return
        p = filedialog.askopenfilename(
            title='Выберите правый кадр', filetypes=self.filetypes)
        if not p:
            return
        im = load_image(p)
        if im is None:
            messagebox.showerror('Ошибка', f'Не удалось прочитать:\n{p}')
            return
        self.right_img = cv2.resize(im, (self.img.shape[1], self.img.shape[0]))
        self.update()

    def load_side_by_side(self):
        p = filedialog.askopenfilename(
            title='Выберите стереопару L|R', filetypes=self.filetypes)
        if not p:
            return
        im = load_image(p)
        if im is None or im.shape[1] < 32:
            messagebox.showerror('Ошибка', f'Не удалось прочитать:\n{p}')
            return
        mid = im.shape[1] // 2
        left = prepare(im[:, :mid], max_w=self.panel_width)
        right = cv2.resize(im[:, mid:], (left.shape[1], left.shape[0]))
        self.img = left
        self.gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        self.right_img = right
        self.root.title(f'{self.title} — {Path(p).name}')
        self.update()

    def _sgbm_params(self):
        min_d = self.get('minDisp')
        num_d = max(16, (self.get('numDisp') // 16) * 16)
        bs = ensure_odd(self.get('blockSize'), 3)
        cn = 3
        p1 = self.get('p1_mult') * cn * bs * bs
        p2 = max(p1 + 1, self.get('p2_mult') * cn * bs * bs)
        d12 = self.get('disp12MaxDiff')
        uniq = self.get('uniqueness')
        sw = self.get('speckleWin')
        sr = self.get('speckleRange')
        return min_d, num_d, bs, p1, p2, d12, uniq, sw, sr

    def process(self, img):
        if self.right_img is None or self.right_img.shape[:2] != img.shape[:2]:
            self.on_image_loaded()
        assert self.right_img is not None

        min_d, num_d, bs, p1, p2, d12, uniq, sw, sr = self._sgbm_params()
        stereo = cv2.StereoSGBM_create(
            minDisparity=min_d,
            numDisparities=num_d,
            blockSize=bs,
            P1=p1,
            P2=p2,
            disp12MaxDiff=d12,
            uniquenessRatio=uniq,
            speckleWindowSize=sw,
            speckleRange=sr,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        # Защита от переполнения буфера в C++ StereoSGBM на слишком узких/малых картинках
        orig_h, orig_w = img.shape[:2]
        need_h = max(orig_h, bs + 8)
        need_w = max(orig_w, abs(min_d) + num_d + bs + 8)
        if need_h > orig_h or need_w > orig_w:
            pad_b = need_h - orig_h
            pad_l = need_w - orig_w
            work_l = cv2.copyMakeBorder(img, 0, pad_b, pad_l, 0, cv2.BORDER_REPLICATE)
            work_r = cv2.copyMakeBorder(self.right_img, 0, pad_b, pad_l, 0, cv2.BORDER_REPLICATE)
            disp_full = stereo.compute(work_l, work_r).astype(np.float32) / 16.0
            disp = disp_full[:orig_h, pad_l:pad_l + orig_w]
        else:
            disp = stereo.compute(img, self.right_img).astype(np.float32) / 16.0
        valid = disp > (min_d - 0.5)
        norm = np.zeros_like(disp, dtype=np.uint8)
        if valid.any():
            d_clamped = np.clip((disp - min_d) / max(1.0, float(num_d)), 0.0, 1.0)
            norm = (d_clamped * 255.0).astype(np.uint8)
            norm[~valid] = 0
        disp_color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        disp_color[~valid] = (18, 18, 24)
        self.result = disp_color

        # Красно-голубой анаглиф для оценки совмещения стереопары
        anaglyph = np.zeros_like(img)
        anaglyph[:, :, 2] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        r_gray = cv2.cvtColor(self.right_img, cv2.COLOR_BGR2GRAY)
        anaglyph[:, :, 0] = r_gray
        anaglyph[:, :, 1] = r_gray

        valid_pct = 100.0 * valid.mean()
        info = (f'numDisp={num_d}, block={bs}, P1={p1}, P2={p2}, '
                f'd12={d12}, uniq={uniq}  |  валидных: {valid_pct:.1f}%')
        return [
            add_title(anaglyph, 'Стереопара (анаглиф L=красн, R=циан)'),
            add_title(disp_color, f'Диспаритет SGBM ({valid_pct:.0f}% вал.)'),
        ], info

    def code_lines(self):
        min_d, num_d, bs, p1, p2, d12, uniq, sw, sr = self._sgbm_params()
        return [
            'Значения при выходе (Stereo SGBM Tuner):',
            '-' * 56,
            f'  minDisparity      = {min_d}',
            f'  numDisparities    = {num_d}',
            f'  blockSize         = {bs}',
            f'  P1, P2            = {p1}, {p2}',
            f'  disp12MaxDiff     = {d12}',
            f'  uniquenessRatio   = {uniq}',
            f'  speckleWindowSize = {sw}',
            f'  speckleRange      = {sr}',
            '-' * 56,
            'Готовый код:',
            '  stereo = cv2.StereoSGBM_create(',
            f'      minDisparity={min_d}, numDisparities={num_d}, blockSize={bs},',
            f'      P1={p1}, P2={p2}, disp12MaxDiff={d12},',
            f'      uniquenessRatio={uniq}, speckleWindowSize={sw}, speckleRange={sr},',
            '      mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,',
            '  )',
            '  disparity = stereo.compute(img_left, img_right).astype(np.float32) / 16.0',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    StereoSgbmTuner(root)
    root.mainloop()
