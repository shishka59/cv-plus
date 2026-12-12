"""Frame Rate / Resolution Picker — проверка реального FPS и разрешения против cap.get()."""
from collections import deque
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

try:
    from _tuner import PlotCanvas, TunerBase, add_title, prepare
except ImportError:
    from extra._tuner import PlotCanvas, TunerBase, add_title, prepare


_PRESETS = {
    '320x240 (QVGA)': (320, 240),
    '640x480 (VGA)': (640, 480),
    '800x600 (SVGA)': (800, 600),
    '1280x720 (HD)': (1280, 720),
    '1920x1080 (FullHD)': (1920, 1080),
}


class FrameRateResolutionPicker(TunerBase):
    title = 'Frame Rate / Resolution Picker'
    panels = 2
    load_button_text = None
    save_button_text = '💾 Сохранить отчёт PNG'

    choices = [
        ('preset', 'Разрешение', list(_PRESETS.keys()), '640x480 (VGA)'),
    ]
    sliders = [
        ('cam_idx', 'Индекс камеры', 0, 4, 0, 1),
        ('req_fps', 'Целевой FPS', 5, 120, 30, 5),
    ]

    def __init__(self, root):
        self.cap: cv2.VideoCapture | None = None
        self._after_id = None
        self._running = False
        self._synthetic = True
        self._last_ts = time.perf_counter()
        self._fps_hist: deque[float] = deque(maxlen=80)
        self._reported_fps = 30.0
        self._actual_wh = (640, 480)
        self._frame_counter = 0
        super().__init__(root)
        self.start_synthetic()

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='📷 Подключить камеру',
                   command=self.open_camera).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 4))
        row += 1
        ttk.Button(left, text='📂 Открыть видеофайл',
                   command=self.open_video).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 4))
        row += 1
        ttk.Button(left, text='🧪 Тест-генератор кадров',
                   command=self.start_synthetic).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        return row + 1

    def _stop_loop(self):
        self._running = False
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def open_camera(self):
        self._stop_loop()
        idx = self.get('cam_idx')
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            messagebox.showwarning(
                'Камера не найдена',
                f'Камера #{idx} недоступна. Остаёмся на тест-генераторе.')
            self.start_synthetic()
            return
        self.cap = cap
        self._synthetic = False
        self._apply_mode()
        self._fps_hist.clear()
        self._last_ts = time.perf_counter()
        self._running = True
        self._tick()

    def open_video(self):
        p = filedialog.askopenfilename(
            title='Выберите видео',
            filetypes=[('Видео', '*.mp4 *.avi *.mkv *.mov *.webm'),
                       ('Все файлы', '*.*')])
        if not p:
            return
        self._stop_loop()
        cap = cv2.VideoCapture(p)
        if not cap.isOpened():
            cap.release()
            messagebox.showerror('Ошибка', f'Не удалось открыть видео:\n{p}')
            return
        self.cap = cap
        self._synthetic = False
        self._reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._actual_wh = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self._fps_hist.clear()
        self._last_ts = time.perf_counter()
        self._running = True
        self._tick()

    def start_synthetic(self):
        self._stop_loop()
        self._synthetic = True
        req_w, req_h = _PRESETS[self.get('preset')]
        self._actual_wh = (req_w, req_h)
        # Эмулируем типичную ситуацию: драйвер репортит 30.0, а реальный FPS другой
        self._reported_fps = 30.0
        self._fps_hist.clear()
        self._last_ts = time.perf_counter()
        self._running = True
        self._tick()

    def _apply_mode(self):
        req_w, req_h = _PRESETS[self.get('preset')]
        req_fps = self.get('req_fps')
        if self.cap is not None and not self._synthetic:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(req_w))
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(req_h))
            self.cap.set(cv2.CAP_PROP_FPS, float(req_fps))
            self._actual_wh = (
                int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
            self._reported_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        else:
            self._actual_wh = (req_w, req_h)

    def _on_control_change(self):
        self._apply_mode()
        if not self._running:
            self.update()

    def _make_synth_frame(self) -> np.ndarray:
        w, h = self._actual_wh
        self._frame_counter += 1
        canvas = np.full((min(h, 540), min(w, 960), 3), (32, 36, 46), dtype=np.uint8)
        ch, cw = canvas.shape[:2]
        ang = (self._frame_counter * 7) % 360
        rad = np.deg2rad(ang)
        cx, cy = cw // 2, ch // 2
        r = min(cw, ch) // 3
        px = int(cx + r * np.cos(rad))
        py = int(cy + r * np.sin(rad))
        cv2.circle(canvas, (cx, cy), r, (80, 90, 115), 2, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy), (px, py), (80, 230, 110), 3, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 10, (60, 210, 255), -1, cv2.LINE_AA)
        cv2.putText(canvas, f'{w}x{h}  frame #{self._frame_counter}',
                    (16, ch - 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (220, 225, 235), 1, cv2.LINE_AA)
        return canvas

    def _tick(self):
        if not self._running:
            return
        if self._synthetic:
            frame = self._make_synth_frame()
        else:
            assert self.cap is not None
            ok, frame = self.cap.read()
            if not ok or frame is None:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if not ok or frame is None:
                frame = self._make_synth_frame()
            else:
                self._actual_wh = (frame.shape[1], frame.shape[0])

        now = time.perf_counter()
        dt = max(1e-4, now - self._last_ts)
        self._last_ts = now
        inst_fps = 1.0 / dt
        if self._fps_hist:
            smooth_fps = 0.8 * self._fps_hist[-1] + 0.2 * inst_fps
        else:
            smooth_fps = inst_fps
        self._fps_hist.append(min(240.0, smooth_fps))

        self.img = prepare(frame, max_w=self.panel_width)
        self.update()

        req_fps = max(5, self.get('req_fps'))
        delay_ms = max(8, int(round(1000.0 / req_fps)))
        self._after_id = self.root.after(delay_ms, self._tick)

    def process(self, img):
        req_w, req_h = _PRESETS[self.get('preset')]
        req_fps = float(self.get('req_fps'))
        act_w, act_h = self._actual_wh
        meas_fps = float(self._fps_hist[-1]) if self._fps_hist else 0.0

        ymax = max(40.0, req_fps * 1.25, self._reported_fps * 1.25,
                   max(self._fps_hist, default=30.0) * 1.15)
        canvas = PlotCanvas(width=self.panel_width, height=max(260, img.shape[0]))
        canvas.set_limits(0, max(10, len(self._fps_hist)), 0, ymax)
        canvas.draw_axes(xlabel='Последние кадры', ylabel='FPS')
        if len(self._fps_hist) >= 2:
            xs = np.arange(len(self._fps_hist), dtype=np.float64)
            ys = np.array(self._fps_hist, dtype=np.float64)
            canvas.plot_line(xs, ys, color=(80, 235, 110), thickness=2,
                             label=f'Реальный: {meas_fps:.1f}')
        canvas.hline(self._reported_fps, color=(80, 120, 255), thickness=2)
        canvas.hline(req_fps, color=(60, 215, 255), thickness=1)
        canvas.text(canvas.x0 + 10, canvas.y0 + 10,
                    f'Запрошено: {req_w}x{req_h} @ {req_fps:.0f} FPS',
                    (255, 220, 90), 11)
        canvas.text(canvas.x0 + 10, canvas.y0 + 27,
                    f'cap.get(FPS): {self._reported_fps:.1f}  |  Факт: {act_w}x{act_h}',
                    (255, 130, 110), 11)
        canvas.text(canvas.x0 + 10, canvas.y0 + 44,
                    f'Измеренный FPS: {meas_fps:.1f}',
                    (110, 240, 130), 11)

        chart = canvas.finish('Реальный FPS vs cap.get(CAP_PROP_FPS)')
        self.result = chart

        src = 'Тест-генератор' if self._synthetic else f'Камера #{self.get("cam_idx")}'
        info = (f'{src}  |  Запрошено: {req_w}x{req_h}@{req_fps:.0f}  |  '
                f'Факт: {act_w}x{act_h}, cap.get={self._reported_fps:.1f}, '
                f'реальный={meas_fps:.1f} FPS')
        return [
            add_title(img, f'{src}: факт {act_w}x{act_h}'),
            chart,
        ], info

    def cleanup(self):
        self._stop_loop()

    def code_lines(self):
        req_w, req_h = _PRESETS[self.get('preset')]
        req_fps = self.get('req_fps')
        act_w, act_h = self._actual_wh
        meas_fps = float(self._fps_hist[-1]) if self._fps_hist else 0.0
        idx = self.get('cam_idx')
        return [
            'Значения при выходе (Frame Rate / Resolution Picker):',
            '-' * 56,
            f'  requested = {req_w}x{req_h} @ {req_fps} FPS',
            f'  actual    = {act_w}x{act_h}',
            f'  cap.get() = {self._reported_fps:.2f} FPS',
            f'  measured  = {meas_fps:.2f} FPS',
            '-' * 56,
            'Готовый код:',
            f'  cap = cv2.VideoCapture({idx})',
            f'  cap.set(cv2.CAP_PROP_FRAME_WIDTH, {req_w})',
            f'  cap.set(cv2.CAP_PROP_FRAME_HEIGHT, {req_h})',
            f'  cap.set(cv2.CAP_PROP_FPS, {req_fps})',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    FrameRateResolutionPicker(root)
    root.mainloop()
