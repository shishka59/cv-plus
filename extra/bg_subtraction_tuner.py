"""Background Subtraction Tuner — MOG2 / KNN на видео, камере или картинке (вирт. фон)."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

try:
    from _tuner import TunerBase, add_title, ensure_odd, prepare
except ImportError:
    from extra._tuner import TunerBase, add_title, ensure_odd, prepare


class BgSubtractionTuner(TunerBase):
    title = 'Background Subtraction Tuner'
    panels = 3
    panel_width = 360
    load_button_text = '🖼 Картинка (вирт. фон)'

    choices = [
        ('algo', 'Алгоритм', ['MOG2', 'KNN'], 'MOG2'),
    ]
    sliders = [
        ('history', 'history', 20, 1000, 300, 10),
        ('varThreshold', 'varThreshold', 4, 200, 24, 2),
        ('learningRate', 'learningRate', -0.01, 0.30, -0.01, 0.01),
        ('virt_blur', 'Размытие фона', 9, 99, 51, 2),
    ]
    checks = [
        ('detectShadows', 'detectShadows (тени серым=127)', True),
    ]

    def __init__(self, root):
        self.cap: cv2.VideoCapture | None = None
        self.back_sub = None
        self._sub_sig = None
        self._playing = False
        self._after_id = None
        self._mode = 'image'  # 'image' | 'stream'
        super().__init__(root)

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='📂 Открыть видео',
                   command=self.open_video).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 4))
        row += 1
        ttk.Button(left, text='📷 Веб-камера (0)',
                   command=self.open_camera).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 4))
        row += 1
        btn_row = ttk.Frame(left)
        btn_row.grid(row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        btn_row.columnconfigure(0, weight=1)
        btn_row.columnconfigure(1, weight=1)
        ttk.Button(btn_row, text='⏯ Пауза/Пуск',
                   command=self.toggle_play).grid(row=0, column=0, sticky='ew', padx=(0, 2))
        ttk.Button(btn_row, text='🔄 Сброс фона',
                   command=self.reset_subtractor).grid(row=0, column=1, sticky='ew', padx=(2, 0))
        return row + 1

    def _make_subtractor(self):
        algo = self.get('algo')
        hist = self.get('history')
        vt = self.get('varThreshold')
        sh = self.get('detectShadows')
        sig = (algo, hist, vt, sh)
        self._sub_sig = sig
        if algo == 'MOG2':
            self.back_sub = cv2.createBackgroundSubtractorMOG2(
                history=hist, varThreshold=float(vt), detectShadows=sh)
        else:
            self.back_sub = cv2.createBackgroundSubtractorKNN(
                history=hist, dist2Threshold=float(vt * 15.0), detectShadows=sh)

    def reset_subtractor(self):
        self._make_subtractor()
        self.update()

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
        self._mode = 'image'
        self._sub_sig = None
        return super().load_path(p)

    def open_video(self):
        p = filedialog.askopenfilename(
            title='Выберите видеофайл',
            filetypes=[('Видео', '*.mp4 *.avi *.mkv *.mov *.webm'),
                       ('Все файлы', '*.*')])
        if not p:
            return
        self._start_capture(p, f'Видео: {Path(p).name}')

    def open_camera(self):
        self._start_capture(0, 'Камера #0')

    def _start_capture(self, src, label: str):
        self._stop_stream()
        cap = cv2.VideoCapture(src)
        ok, frame = cap.read()
        if not cap.isOpened() or not ok or frame is None:
            cap.release()
            messagebox.showwarning(
                'Источник недоступен',
                f'Не удалось открыть источник ({label}).\n'
                'Используйте картинку или видеофайл.')
            return
        self.cap = cap
        self._mode = 'stream'
        self._make_subtractor()
        self.img = prepare(frame, max_w=self.panel_width)
        self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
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
        ok, frame = self.cap.read()
        if not ok or frame is None:
            # Перемотка видеофайла в начало
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if ok and frame is not None:
            self.img = prepare(frame, max_w=self.panel_width)
            self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
            self.update()
        self._after_id = self.root.after(33, self._tick)

    def process(self, img):
        algo = self.get('algo')
        hist = self.get('history')
        vt = self.get('varThreshold')
        sh = self.get('detectShadows')
        lr_raw = self.get('learningRate')
        lr = -1.0 if lr_raw < 0 else float(lr_raw)
        sig = (algo, hist, vt, sh)

        if self._mode == 'image':
            # Виртуальный фон: обучаем вычитатель на размытых сдвинутых копиях сцены
            self._make_subtractor()
            k = ensure_odd(self.get('virt_blur'), 5)
            bg_base = cv2.GaussianBlur(img, (k, k), 0)
            rng = np.random.default_rng(7)
            for _ in range(14):
                noisy_bg = np.clip(
                    bg_base.astype(np.int16)
                    + rng.integers(-4, 5, size=bg_base.shape, dtype=np.int16),
                    0, 255).astype(np.uint8)
                self.back_sub.apply(noisy_bg, learningRate=0.25)
            fgmask = self.back_sub.apply(img, learningRate=0.0)
            mode_tag = f'Вирт. фон blur={k}'
        else:
            if self.back_sub is None or self._sub_sig != sig:
                self._make_subtractor()
            fgmask = self.back_sub.apply(img, learningRate=lr)
            mode_tag = f'Поток lr={lr:.2f}'

        fg_clean = np.where(fgmask == 255, 255, 0).astype(np.uint8)
        roi = cv2.bitwise_and(img, img, mask=fg_clean)
        self.result = fgmask

        fg_pct = 100.0 * (fgmask == 255).mean()
        sh_pct = 100.0 * (fgmask == 127).mean()
        info = (f'{algo} ({mode_tag})  |  history={hist}, thresh={vt}, '
                f'shadows={sh}  |  FG={fg_pct:.1f}%, тени={sh_pct:.1f}%')
        return [
            add_title(img, 'Текущий кадр'),
            add_title(fgmask, f'fgmask ({algo}, FG={fg_pct:.1f}%)'),
            add_title(roi, 'Передний план (без теней)'),
        ], info

    def cleanup(self):
        self._stop_stream()

    def code_lines(self):
        algo = self.get('algo')
        hist = self.get('history')
        vt = self.get('varThreshold')
        sh = self.get('detectShadows')
        lr_raw = self.get('learningRate')
        lr = -1 if lr_raw < 0 else round(lr_raw, 2)
        if algo == 'MOG2':
            init = (f'back_sub = cv2.createBackgroundSubtractorMOG2('
                    f'history={hist}, varThreshold={vt}, detectShadows={sh})')
        else:
            init = (f'back_sub = cv2.createBackgroundSubtractorKNN('
                    f'history={hist}, dist2Threshold={vt * 15.0}, detectShadows={sh})')
        return [
            'Значения при выходе (Background Subtraction Tuner):',
            '-' * 56,
            f'  algorithm     = {algo!r}',
            f'  history       = {hist}',
            f'  threshold     = {vt}',
            f'  detectShadows = {sh}',
            f'  learningRate  = {lr}',
            '-' * 56,
            'Готовый код:',
            f'  {init}',
            f'  fgmask = back_sub.apply(frame, learningRate={lr})',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    BgSubtractionTuner(root)
    root.mainloop()
