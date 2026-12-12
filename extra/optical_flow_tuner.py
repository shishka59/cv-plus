"""Optical Flow Tuner — плотный оптический поток Farneback на двух кадрах или видео."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

try:
    from _tuner import TunerBase, add_title, ensure_odd, load_image, prepare
except ImportError:
    from extra._tuner import TunerBase, add_title, ensure_odd, load_image, prepare


class OpticalFlowTuner(TunerBase):
    title = 'Optical Flow Tuner (Farneback)'
    panels = 2
    load_button_text = '📂 Кадр 1'

    sliders = [
        ('pyr_scale', 'pyr_scale', 0.10, 0.90, 0.50, 0.05),
        ('levels', 'levels', 1, 8, 3, 1),
        ('winsize', 'winsize', 3, 51, 15, 2),
        ('iterations', 'iterations', 1, 15, 3, 1),
        ('poly_n', 'poly_n (5/7)', 5, 7, 5, 2),
        ('poly_sigma', 'poly_sigma', 1.0, 2.0, 1.2, 0.1),
        ('grid_step', 'Шаг стрелок', 8, 32, 16, 2),
        ('synth_shift', 'Тест-сдвиг', 1, 16, 6, 1),
    ]

    def __init__(self, root):
        self.img2: np.ndarray | None = None
        self._has_explicit_img2 = False
        self.cap: cv2.VideoCapture | None = None
        self._playing = False
        self._after_id = None
        super().__init__(root)

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='📂 Кадр 2',
                   command=self.load_second_frame).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 4))
        row += 1
        btn_row = ttk.Frame(left)
        btn_row.grid(row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        for col in range(3):
            btn_row.columnconfigure(col, weight=1)
        ttk.Button(btn_row, text='📂 Видео',
                   command=self.open_video).grid(row=0, column=0, sticky='ew', padx=1)
        ttk.Button(btn_row, text='📷 Камера',
                   command=self.open_camera).grid(row=0, column=1, sticky='ew', padx=1)
        ttk.Button(btn_row, text='⏯ Пауза',
                   command=self.toggle_play).grid(row=0, column=2, sticky='ew', padx=1)
        return row + 1

    def _stop_stream(self):
        self._playing = False
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def load_path(self, p: str) -> bool:
        self._stop_stream()
        self._has_explicit_img2 = False
        self.img2 = None
        return super().load_path(p)

    def load_second_frame(self):
        if self.img is None:
            messagebox.showwarning('Сначала Кадр 1', 'Сначала загрузите Кадр 1.')
            return
        p = filedialog.askopenfilename(
            title='Выберите Кадр 2', filetypes=self.filetypes)
        if not p:
            return
        im = load_image(p)
        if im is None:
            messagebox.showerror('Ошибка', f'Не удалось прочитать:\n{p}')
            return
        self._stop_stream()
        self.img2 = cv2.resize(im, (self.img.shape[1], self.img.shape[0]))
        self._has_explicit_img2 = True
        self.update()

    def open_video(self):
        p = filedialog.askopenfilename(
            title='Выберите видео',
            filetypes=[('Видео', '*.mp4 *.avi *.mkv *.mov *.webm'),
                       ('Все файлы', '*.*')])
        if p:
            self._start_capture(p, Path(p).name)

    def open_camera(self):
        self._start_capture(0, 'Камера #0')

    def _start_capture(self, src, label: str):
        self._stop_stream()
        cap = cv2.VideoCapture(src)
        ok1, f1 = cap.read()
        ok2, f2 = cap.read()
        if not cap.isOpened() or not ok1 or f1 is None:
            cap.release()
            messagebox.showwarning('Недоступно',
                                   f'Не удалось открыть источник ({label}).')
            return
        self.cap = cap
        self.img = prepare(f1, max_w=self.panel_width)
        self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        f2_use = f2 if (ok2 and f2 is not None) else f1
        self.img2 = cv2.resize(f2_use, (self.img.shape[1], self.img.shape[0]))
        self._has_explicit_img2 = True
        self.root.title(f'{self.title} — {label}')
        self._playing = True
        self._tick()

    def toggle_play(self):
        if self.cap is None:
            return
        self._playing = not self._playing
        if self._playing:
            self._tick()

    def _tick(self):
        if not self._playing or self.cap is None:
            return
        ok, nxt = self.cap.read()
        if not ok or nxt is None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, nxt = self.cap.read()
        if ok and nxt is not None and self.img2 is not None:
            self.img = self.img2
            self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
            self.img2 = cv2.resize(nxt, (self.img.shape[1], self.img.shape[0]))
            self.update()
        self._after_id = self.root.after(40, self._tick)

    def _get_second_gray(self, img: np.ndarray) -> np.ndarray:
        if self._has_explicit_img2 and self.img2 is not None:
            if self.img2.shape[:2] != img.shape[:2]:
                self.img2 = cv2.resize(self.img2, (img.shape[1], img.shape[0]))
            return cv2.cvtColor(self.img2, cv2.COLOR_BGR2GRAY)
        # Синтетический второй кадр с лёгким сдвигом и поворотом
        h, w = img.shape[:2]
        sh = float(self.get('synth_shift'))
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 1.4, 1.0)
        mat[0, 2] += sh
        mat[1, 2] += sh * 0.5
        warped = cv2.warpAffine(img, mat, (w, h),
                                borderMode=cv2.BORDER_REFLECT_101)
        return cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    def process(self, img):
        pyr = self.get('pyr_scale')
        lvls = self.get('levels')
        win = ensure_odd(self.get('winsize'), 3)
        iters = self.get('iterations')
        pn = 7 if self.get('poly_n') >= 6 else 5
        ps = self.get('poly_sigma')
        step = self.get('grid_step')

        gray2 = self._get_second_gray(img)
        flow = cv2.calcOpticalFlowFarneback(
            self.gray, gray2, None,
            pyr_scale=pyr, levels=lvls, winsize=win,
            iterations=iters, poly_n=pn, poly_sigma=ps, flags=0)

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv = np.zeros_like(img)
        hsv[..., 0] = (ang * 180.0 / np.pi / 2.0).astype(np.uint8)
        hsv[..., 1] = 255
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        flow_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        arrows = (img // 2 + 32).astype(np.uint8)
        h, w = img.shape[:2]
        for y in range(max(28, step // 2), h, step):
            for x in range(step // 2, w, step):
                dx, dy = float(flow[y, x, 0]), float(flow[y, x, 1])
                x2 = int(round(x + dx * 2.0))
                y2 = int(round(y + dy * 2.0))
                cv2.arrowedLine(arrows, (x, y), (x2, y2),
                                (50, 240, 90), 1, cv2.LINE_AA, tipLength=0.3)

        self.result = flow_bgr
        mean_spd = float(mag.mean())
        max_spd = float(mag.max())
        info = (f'Farneback pyr={pyr:.2f}, lvls={lvls}, win={win}, '
                f'iter={iters}, poly=({pn}, {ps:.1f})  |  '
                f'скорость: avg={mean_spd:.2f}, max={max_spd:.1f} px')
        return [
            add_title(arrows, f'Векторы потока (avg={mean_spd:.2f} px)'),
            add_title(flow_bgr, 'HSV-карта оптического потока'),
        ], info

    def cleanup(self):
        self._stop_stream()

    def code_lines(self):
        pyr = self.get('pyr_scale')
        lvls = self.get('levels')
        win = ensure_odd(self.get('winsize'), 3)
        iters = self.get('iterations')
        pn = 7 if self.get('poly_n') >= 6 else 5
        ps = self.get('poly_sigma')
        return [
            'Значения при выходе (Optical Flow Tuner):',
            '-' * 56,
            f'  pyr_scale  = {pyr}',
            f'  levels     = {lvls}',
            f'  winsize    = {win}',
            f'  iterations = {iters}',
            f'  poly_n     = {pn}',
            f'  poly_sigma = {ps}',
            '-' * 56,
            'Готовый код:',
            '  flow = cv2.calcOpticalFlowFarneback(',
            f'      prev_gray, next_gray, None, pyr_scale={pyr}, levels={lvls},',
            f'      winsize={win}, iterations={iters}, poly_n={pn}, poly_sigma={ps}, flags=0,',
            '  )',
            '  mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    OpticalFlowTuner(root)
    root.mainloop()
