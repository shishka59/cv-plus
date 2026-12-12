"""Perspective Warp Picker — интерактивный выбор 4 углов мышью и getPerspectiveTransform."""
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

try:
    from _tuner import TunerBase, add_title
except ImportError:
    from extra._tuner import TunerBase, add_title


class PerspectiveWarpPicker(TunerBase):
    title = 'Perspective Warp Picker'
    panels = 2

    sliders = [
        ('out_w', 'Ширина вых.', 120, 640, 360, 10),
        ('out_h', 'Высота вых.', 120, 640, 260, 10),
    ]
    checks = [
        ('auto_size', 'Авто-размер по сторонам', False),
        ('show_grid', 'Проверочная сетка на выходе', True),
    ]

    def __init__(self, root):
        self.pts: np.ndarray | None = None  # shape (4, 2) в координатах self.img
        self._drag_idx: int | None = None
        self.last_M: np.ndarray | None = None
        self.last_raw_src: np.ndarray | None = None
        self.last_dst: np.ndarray | None = None
        super().__init__(root)

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='🔄 Сбросить 4 угла',
                   command=self.reset_corners).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        return row + 1

    def _setup_panels(self, right: ttk.Frame):
        super()._setup_panels(right)
        lbl0 = self.panel_labels[0]
        lbl0.bind('<Button-1>', self._on_mouse_down)
        lbl0.bind('<B1-Motion>', self._on_mouse_drag)
        lbl0.bind('<ButtonRelease-1>', self._on_mouse_up)

    def _initial_info_text(self) -> str:
        return ('Загрузите изображение и перетаскивайте 4 угла '
                '(1:TL, 2:TR, 3:BR, 4:BL) мышью')

    def on_image_loaded(self):
        self.reset_corners(trigger=False)

    def reset_corners(self, trigger: bool = True):
        if self.img is None:
            return
        h, w = self.img.shape[:2]
        top_y = max(min(26.0, h * 0.20), h * 0.22)
        bot_y = max(top_y + 1.0, h * 0.86)
        self.pts = np.array([
            [w * 0.22, top_y],
            [w * 0.78, top_y],
            [w * 0.90, min(h - 1.0, bot_y)],
            [w * 0.10, min(h - 1.0, bot_y)],
        ], dtype=np.float32)
        if trigger:
            self.update()

    def _clamp_pt(self, x: float, y: float) -> tuple[float, float]:
        assert self.img is not None
        h, w = self.img.shape[:2]
        min_y = min(25, h // 4)
        return (float(max(0, min(w - 1, x))),
                float(max(min_y, min(h - 1, y))))

    def _on_mouse_down(self, event):
        if self.img is None or self.pts is None:
            return
        click = np.array([event.x, event.y], dtype=np.float32)
        dists = np.linalg.norm(self.pts - click, axis=1)
        idx = int(np.argmin(dists))
        self._drag_idx = idx
        self.pts[idx] = self._clamp_pt(event.x, event.y)
        self.update()

    def _on_mouse_drag(self, event):
        if self.img is None or self.pts is None or self._drag_idx is None:
            return
        self.pts[self._drag_idx] = self._clamp_pt(event.x, event.y)
        self.update()

    def _on_mouse_up(self, _event):
        self._drag_idx = None

    def process(self, img):
        if self.pts is None:
            self.reset_corners(trigger=False)
        assert self.pts is not None

        if self.get('auto_size'):
            w_top = np.linalg.norm(self.pts[1] - self.pts[0])
            w_bot = np.linalg.norm(self.pts[2] - self.pts[3])
            h_left = np.linalg.norm(self.pts[3] - self.pts[0])
            h_right = np.linalg.norm(self.pts[2] - self.pts[1])
            out_w = max(80, min(640, int(round(max(w_top, w_bot)))))
            out_h = max(80, min(640, int(round(max(h_left, h_right)))))
        else:
            out_w = self.get('out_w')
            out_h = self.get('out_h')

        dst = np.array([
            [0, 0],
            [out_w - 1, 0],
            [out_w - 1, out_h - 1],
            [0, out_h - 1],
        ], dtype=np.float32)

        m_preview = cv2.getPerspectiveTransform(self.pts, dst)
        warped = cv2.warpPerspective(img, m_preview, (out_w, out_h))
        self.result = warped.copy()

        # Пересчёт в координаты оригинального файла полного разрешения
        if self.raw_img is not None:
            sx = self.raw_img.shape[1] / img.shape[1]
            sy = self.raw_img.shape[0] / img.shape[0]
            raw_src = self.pts * np.array([sx, sy], dtype=np.float32)
        else:
            raw_src = self.pts.copy()
        self.last_raw_src = raw_src
        self.last_dst = dst
        self.last_M = cv2.getPerspectiveTransform(raw_src, dst)

        if self.get('show_grid'):
            step_x = max(20, out_w // 6)
            step_y = max(20, out_h // 6)
            for gx in range(step_x, out_w, step_x):
                cv2.line(warped, (gx, 0), (gx, out_h), (80, 220, 255), 1)
            for gy in range(step_y, out_h, step_y):
                cv2.line(warped, (0, gy), (out_w, gy), (80, 220, 255), 1)

        src_vis = add_title(img, 'Перетащите 4 угла (TL, TR, BR, BL)')
        poly = self.pts.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(src_vis, [poly], True, (0, 230, 255), 2, cv2.LINE_AA)
        labels = ('1:TL', '2:TR', '3:BR', '4:BL')
        colors = ((60, 230, 80), (255, 190, 50),
                  (80, 120, 255), (230, 110, 230))
        for idx, (pt, tag, col) in enumerate(zip(self.pts, labels, colors)):
            cx, cy = int(round(pt[0])), int(round(pt[1]))
            r = 8 if idx == self._drag_idx else 6
            cv2.circle(src_vis, (cx, cy), r, col, -1, cv2.LINE_AA)
            cv2.circle(src_vis, (cx, cy), r, (15, 15, 15), 1, cv2.LINE_AA)
            cv2.putText(src_vis, tag, (cx + 8, max(36, cy - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        coords_txt = '  '.join(
            f'{t}=({int(p[0])},{int(p[1])})'
            for t, p in zip(('TL', 'TR', 'BR', 'BL'), raw_src)
        )
        info = f'Выход {out_w}x{out_h}  |  Углы (исх. пикс.): {coords_txt}'
        return [
            src_vis,
            add_title(warped, f'warpPerspective ({out_w}x{out_h})'),
        ], info

    def code_lines(self):
        if self.last_raw_src is None or self.last_dst is None:
            return super().code_lines()
        pts_str = ', '.join(
            f'[{p[0]:.1f}, {p[1]:.1f}]' for p in self.last_raw_src)
        w = int(self.last_dst[2, 0]) + 1
        h = int(self.last_dst[2, 1]) + 1
        m_rows = ',\n      '.join(
            '[' + ', '.join(f'{v:.6f}' for v in row) + ']'
            for row in self.last_M
        )
        return [
            'Значения при выходе (Perspective Warp Picker):',
            '-' * 56,
            f'  out_size = ({w}, {h})',
            f'  M =\n      [{m_rows}]',
            '-' * 56,
            'Готовый код:',
            f'  src_pts = np.float32([{pts_str}])',
            f'  dst_pts = np.float32([[0, 0], [{w - 1}, 0], [{w - 1}, {h - 1}], [0, {h - 1}]])',
            '  M = cv2.getPerspectiveTransform(src_pts, dst_pts)',
            f'  warped = cv2.warpPerspective(img, M, ({w}, {h}))',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    PerspectiveWarpPicker(root)
    root.mainloop()
