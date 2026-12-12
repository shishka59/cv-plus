"""Camera Exposure Tuner — настройка CAP_PROP_EXPOSURE / GAIN / BRIGHTNESS / CONTRAST."""
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np

try:
    from _tuner import (
        PlotCanvas,
        TunerBase,
        add_title,
        default_image_path,
        load_image,
        prepare,
    )
except ImportError:
    from extra._tuner import (
        PlotCanvas,
        TunerBase,
        add_title,
        default_image_path,
        load_image,
        prepare,
    )


def _make_color_chart(w: int = 420, h: int = 280) -> np.ndarray:
    """Тестовая таблица экспозиции на случай отсутствия физической камеры."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cols = [
        (40, 40, 210), (50, 190, 60), (215, 130, 40),
        (50, 215, 235), (200, 70, 195), (215, 215, 65),
    ]
    cw = w // len(cols)
    for i, c in enumerate(cols):
        img[:h // 2, i * cw:(i + 1) * cw] = c
    grad = np.linspace(0, 255, w, dtype=np.uint8)
    img[h // 2:, :] = np.broadcast_to(grad[None, :, None], (h - h // 2, w, 3))
    return img


class CameraExposureTuner(TunerBase):
    title = 'Camera Exposure Tuner'
    panels = 2
    load_button_text = '🖼 Загрузить кадр-стенд'
    save_button_text = '💾 Сохранить кадр'

    sliders = [
        ('cam_idx', 'Индекс камеры', 0, 4, 0, 1),
        ('exposure', 'EXPOSURE', -13, 0, -6, 1),
        ('gain', 'GAIN', 0, 255, 32, 1),
        ('brightness', 'BRIGHTNESS', -64, 255, 128, 1),
        ('contrast', 'CONTRAST', 0, 255, 128, 1),
        ('saturation', 'SATURATION', 0, 255, 128, 1),
    ]
    checks = [
        ('auto_exp', 'CAP_PROP_AUTO_EXPOSURE (авто)', False),
        ('zebra', 'Зебра пересветов (> 250)', True),
    ]

    def __init__(self, root):
        self.cap: cv2.VideoCapture | None = None
        self._after_id = None
        self._live = False
        self._hw_values: dict[str, float] = {}
        super().__init__(root)
        demo = default_image_path()
        if demo is not None:
            im = load_image(str(demo))
            self.img = prepare(im, max_w=self.panel_width) if im is not None else _make_color_chart()
        else:
            self.img = _make_color_chart(self.panel_width, 280)
        self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        self.update()

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        btn_row = ttk.Frame(left)
        btn_row.grid(row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        btn_row.columnconfigure(0, weight=1)
        btn_row.columnconfigure(1, weight=1)
        ttk.Button(btn_row, text='📷 Открыть камеру',
                   command=self.open_camera).grid(
            row=0, column=0, sticky='ew', padx=(0, 2))
        ttk.Button(btn_row, text='⏹ Стоп камеры',
                   command=self.stop_camera).grid(
            row=0, column=1, sticky='ew', padx=(2, 0))
        return row + 1

    def open_camera(self):
        self.stop_camera()
        idx = self.get('cam_idx')
        cap = cv2.VideoCapture(idx)
        ok, frame = cap.read()
        if not cap.isOpened() or not ok or frame is None:
            cap.release()
            messagebox.showwarning(
                'Камера недоступна',
                f'Камера #{idx} не открылась.\n'
                'Работает режим программного стенда экспозиции.')
            return
        self.cap = cap
        self._live = True
        self._apply_camera_props()
        self.root.title(f'{self.title} — Камера #{idx}')
        self._tick()

    def stop_camera(self):
        self._live = False
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._hw_values = {}
        if self.img is not None:
            self.update()

    def _apply_camera_props(self):
        if self.cap is None:
            return
        auto_val = 3.0 if self.get('auto_exp') else 1.0  # V4L2: 1=manual, 3=auto
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, auto_val)
        if not self.get('auto_exp'):
            self.cap.set(cv2.CAP_PROP_EXPOSURE, float(self.get('exposure')))
        self.cap.set(cv2.CAP_PROP_GAIN, float(self.get('gain')))
        self.cap.set(cv2.CAP_PROP_BRIGHTNESS, float(self.get('brightness')))
        self.cap.set(cv2.CAP_PROP_CONTRAST, float(self.get('contrast')))
        self.cap.set(cv2.CAP_PROP_SATURATION, float(self.get('saturation')))
        self._hw_values = {
            'EXPOSURE': self.cap.get(cv2.CAP_PROP_EXPOSURE),
            'GAIN': self.cap.get(cv2.CAP_PROP_GAIN),
            'BRIGHTNESS': self.cap.get(cv2.CAP_PROP_BRIGHTNESS),
            'CONTRAST': self.cap.get(cv2.CAP_PROP_CONTRAST),
            'SATURATION': self.cap.get(cv2.CAP_PROP_SATURATION),
        }

    def _on_control_change(self):
        if self._live and self.cap is not None:
            self._apply_camera_props()
        self.update()

    def _tick(self):
        if not self._live or self.cap is None:
            return
        ok, frame = self.cap.read()
        if ok and frame is not None:
            self.img = prepare(frame, max_w=self.panel_width)
            self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
            self.update()
        self._after_id = self.root.after(35, self._tick)

    def _simulate_on_stand(self, img: np.ndarray) -> np.ndarray:
        """Правдоподобная эмуляция экспозиции/усиления/контраста, когда нет камеры."""
        if self.get('auto_exp'):
            ev_mult = 128.0 / max(10.0, float(img.mean()))
        else:
            ev_mult = 2.0 ** ((self.get('exposure') + 6.0) * 0.35)
        gain_mult = 1.0 + self.get('gain') / 160.0
        contrast_mult = max(0.1, self.get('contrast') / 128.0)
        bright_shift = (self.get('brightness') - 128.0) * 0.8

        f = img.astype(np.float32) * ev_mult * gain_mult
        f = (f - 128.0) * contrast_mult + 128.0 + bright_shift
        f = np.clip(f, 0, 255).astype(np.uint8)

        sat_mult = self.get('saturation') / 128.0
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_mult, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    def process(self, img):
        frame = img.copy() if self._live else self._simulate_on_stand(img)
        self.result = frame.copy()

        luma = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        over_mask = luma >= 250
        over_pct = 100.0 * over_mask.mean()
        under_pct = 100.0 * (luma <= 4).mean()

        vis = frame.copy()
        if self.get('zebra') and over_mask.any():
            yy, xx = np.indices(luma.shape)
            stripes = ((xx + yy) // 4) % 2 == 0
            vis[over_mask & stripes] = (0, 0, 255)

        hist = cv2.calcHist([luma], [0], None, [64], [0, 256]).ravel()
        canvas = PlotCanvas(width=self.panel_width, height=max(260, frame.shape[0]))
        canvas.set_limits(0, 255, 0, max(10.0, float(hist.max()) * 1.12))
        canvas.draw_axes(xlabel='Яркость Y (0..255)', ylabel='Пиксели')
        xs = np.linspace(2, 254, 64)
        canvas.plot_line(xs, hist, color=(80, 225, 120), thickness=2,
                         label='Яркость Y')
        canvas.vline(250, color=(80, 90, 255), thickness=1)

        if self._live and self._hw_values:
            y_txt = canvas.y0 + 10
            for k, v in self._hw_values.items():
                canvas.text(canvas.x0 + 10, y_txt,
                            f'cap.get({k}) = {v:.2f}', (225, 230, 240), 11)
                y_txt += 16
            src_tag = f'Камера #{self.get("cam_idx")}'
        else:
            canvas.text(canvas.x0 + 10, canvas.y0 + 10,
                        'Режим стенда (камера не открыта)',
                        (255, 210, 90), 11)
            src_tag = 'Стенд экспозиции'

        chart = canvas.finish(
            f'Гистограмма | пересвет={over_pct:.1f}%, тени={under_pct:.1f}%')
        info = (f'{src_tag}  |  EXP={self.get("exposure")}, '
                f'GAIN={self.get("gain")}, BRIGHT={self.get("brightness")}, '
                f'CONTR={self.get("contrast")}  |  пересвет: {over_pct:.1f}%')
        return [
            add_title(vis, f'{src_tag} (mean Y={luma.mean():.1f})'),
            chart,
        ], info

    def cleanup(self):
        self.stop_camera()

    def code_lines(self):
        idx = self.get('cam_idx')
        auto_e = 3 if self.get('auto_exp') else 1
        return [
            'Значения при выходе (Camera Exposure Tuner):',
            '-' * 56,
            f'  camera_index  = {idx}',
            f'  AUTO_EXPOSURE = {auto_e}',
            f'  EXPOSURE      = {self.get("exposure")}',
            f'  GAIN          = {self.get("gain")}',
            f'  BRIGHTNESS    = {self.get("brightness")}',
            f'  CONTRAST      = {self.get("contrast")}',
            f'  SATURATION    = {self.get("saturation")}',
            '-' * 56,
            'Готовый код:',
            f'  cap = cv2.VideoCapture({idx})',
            f'  cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, {auto_e})',
            f'  cap.set(cv2.CAP_PROP_EXPOSURE, {self.get("exposure")})',
            f'  cap.set(cv2.CAP_PROP_GAIN, {self.get("gain")})',
            f'  cap.set(cv2.CAP_PROP_BRIGHTNESS, {self.get("brightness")})',
            f'  cap.set(cv2.CAP_PROP_CONTRAST, {self.get("contrast")})',
            f'  cap.set(cv2.CAP_PROP_SATURATION, {self.get("saturation")})',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    CameraExposureTuner(root)
    root.mainloop()
