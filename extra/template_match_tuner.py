"""Template Match Tuner — поиск по шаблону с картой отклика и выделением шаблона мышью."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

try:
    from _tuner import TunerBase, add_title, load_image, prepare
except ImportError:
    from extra._tuner import TunerBase, add_title, load_image, prepare


_METHODS = {
    'TM_CCOEFF_NORMED': cv2.TM_CCOEFF_NORMED,
    'TM_CCORR_NORMED': cv2.TM_CCORR_NORMED,
    'TM_SQDIFF_NORMED': cv2.TM_SQDIFF_NORMED,
    'TM_CCOEFF': cv2.TM_CCOEFF,
    'TM_CCORR': cv2.TM_CCORR,
    'TM_SQDIFF': cv2.TM_SQDIFF,
}


class TemplateMatchTuner(TunerBase):
    title = 'Template Match Tuner'
    panels = 2
    load_button_text = '📂 Загрузить сцену'

    choices = [
        ('method', 'Метод', list(_METHODS.keys()), 'TM_CCOEFF_NORMED'),
    ]
    sliders = [
        ('threshold', 'threshold', 0.10, 0.99, 0.80, 0.01),
        ('nms_dist', 'Мин. дист.', 5, 150, 24, 1),
        ('max_hits', 'Макс. шт.', 1, 100, 15, 1),
    ]

    def __init__(self, root):
        self.template: np.ndarray | None = None
        self._drag_start: tuple[int, int] | None = None
        super().__init__(root)

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='🧩 Загрузить шаблон',
                   command=self.load_template).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        return row + 1

    def _setup_panels(self, right: ttk.Frame):
        super()._setup_panels(right)
        lbl0 = self.panel_labels[0]
        lbl0.bind('<Button-1>', self._on_press)
        lbl0.bind('<ButtonRelease-1>', self._on_release)

    def _initial_info_text(self) -> str:
        return ('Загрузите сцену; шаблон можно загрузить кнопкой или '
                'выделить рамкой мышью прямо на сцене')

    def on_image_loaded(self):
        h, w = self.img.shape[:2]
        tw = max(1, min(max(1, w - 1), max(4, w // 6)))
        th = max(1, min(max(1, h - 1), max(4, h // 6)))
        x0 = max(0, (w - tw) // 2)
        top_min = min(26, max(0, h - th))
        y0 = min(max(0, h - th), max(top_min, (h - th) // 2))
        self.template = self.img[y0:y0 + th, x0:x0 + tw].copy()

    def load_template(self):
        if self.img is None:
            messagebox.showwarning('Сначала сцена',
                                   'Сначала загрузите основное изображение.')
            return
        p = filedialog.askopenfilename(
            title='Выберите изображение шаблона', filetypes=self.filetypes)
        if not p:
            return
        im = load_image(p)
        if im is None:
            messagebox.showerror('Ошибка', f'Не удалось прочитать:\n{p}')
            return
        max_tw = max(16, self.img.shape[1] - 8)
        tpl = prepare(im, max_w=max_tw)
        if tpl.shape[0] >= self.img.shape[0]:
            tpl = cv2.resize(tpl, (min(tpl.shape[1], self.img.shape[1] // 2),
                                   self.img.shape[0] // 2))
        self.template = tpl
        self.info.configure(text=f'Загружен шаблон: {Path(p).name}')
        self.update()

    def _on_press(self, event):
        if self.img is None:
            return
        self._drag_start = (event.x, max(24, event.y))

    def _on_release(self, event):
        if self.img is None or self._drag_start is None:
            return
        x0, y0 = self._drag_start
        self._drag_start = None
        x1, y1 = event.x, max(24, event.y)
        xa, xb = sorted((max(0, x0), min(self.img.shape[1], x1)))
        ya, yb = sorted((max(24, y0), min(self.img.shape[0], y1)))
        if xb - xa >= 10 and yb - ya >= 10:
            self.template = self.img[ya:yb, xa:xb].copy()
            self.update()

    def process(self, img):
        if self.template is None:
            self.on_image_loaded()
        tpl = self.template
        assert tpl is not None
        th_h, tw_w = tpl.shape[:2]
        if th_h >= img.shape[0] or tw_w >= img.shape[1] or th_h < 1 or tw_w < 1:
            lim_w = max(1, img.shape[1] - 1)
            lim_h = max(1, img.shape[0] - 1)
            tpl = cv2.resize(tpl, (max(1, min(lim_w, max(2, img.shape[1] // 3))),
                                   max(1, min(lim_h, max(2, img.shape[0] // 3)))))
            th_h, tw_w = tpl.shape[:2]

        m_name = self.get('method')
        m_code = _METHODS[m_name]
        thresh = self.get('threshold')
        nms_d = self.get('nms_dist')
        max_hits = self.get('max_hits')

        res = cv2.matchTemplate(img, tpl, m_code)
        is_sqdiff = 'SQDIFF' in m_name
        if 'NORMED' in m_name:
            score_map = 1.0 - np.clip(res, 0.0, 1.0) if is_sqdiff else np.clip(res, 0.0, 1.0)
        else:
            rmin, rmax = float(res.min()), float(res.max())
            span = max(1e-9, rmax - rmin)
            norm01 = (res - rmin) / span
            score_map = 1.0 - norm01 if is_sqdiff else norm01

        ys, xs = np.where(score_map >= thresh)
        scores = score_map[ys, xs]
        order = np.argsort(-scores)

        picked: list[tuple[int, int, float]] = []
        for idx in order:
            x_c, y_c, sc = int(xs[idx]), int(ys[idx]), float(scores[idx])
            if all(abs(x_c - px) > nms_d or abs(y_c - py) > nms_d
                   for px, py, _ in picked):
                picked.append((x_c, y_c, sc))
                if len(picked) >= max_hits:
                    break

        vis = img.copy()
        for idx, (x_c, y_c, sc) in enumerate(picked):
            col = (40, 240, 70) if idx == 0 else (50, 200, 255)
            cv2.rectangle(vis, (x_c, y_c), (x_c + tw_w, y_c + th_h), col, 2)
            cv2.putText(vis, f'{sc:.2f}', (x_c, max(34, y_c - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        heat_u8 = np.clip(score_map * 255.0, 0, 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
        heat_resized = cv2.resize(heat_bgr, (img.shape[1], img.shape[0]))
        # Вставка мини-превью шаблона в правый нижний угол карты отклика
        ins_w = min(96, tw_w)
        ins_h = max(12, int(round(th_h * (ins_w / max(1, tw_w)))))
        ins_h = min(96, ins_h)
        tpl_thumb = cv2.resize(tpl, (ins_w, ins_h))
        y_ins = heat_resized.shape[0] - ins_h - 6
        x_ins = heat_resized.shape[1] - ins_w - 6
        if y_ins > 26 and x_ins > 4:
            cv2.rectangle(heat_resized, (x_ins - 2, y_ins - 2),
                          (x_ins + ins_w + 2, y_ins + ins_h + 2),
                          (255, 255, 255), 2)
            heat_resized[y_ins:y_ins + ins_h, x_ins:x_ins + ins_w] = tpl_thumb

        self.result = vis
        best = float(score_map.max()) if score_map.size else 0.0
        info = (f'{m_name}  |  шаблон {tw_w}x{th_h}  |  '
                f'совпадений: {len(picked)} (max score={best:.3f}, порог={thresh:.2f})')
        return [
            add_title(vis, f'Совпадения: {len(picked)} (выделите мышью шаблон)'),
            add_title(heat_resized, f'Карта отклика ({m_name})'),
        ], info

    def code_lines(self):
        m_name = self.get('method')
        th = self.get('threshold')
        cond = (f'res <= {1.0 - th:.2f}' if 'SQDIFF' in m_name
                else f'res >= {th:.2f}')
        return [
            'Значения при выходе (Template Match Tuner):',
            '-' * 56,
            f'  method    = cv2.{m_name}',
            f'  threshold = {th:.2f}',
            '-' * 56,
            'Готовый код:',
            '  h, w = template.shape[:2]',
            f'  res = cv2.matchTemplate(img, template, cv2.{m_name})',
            f'  ys, xs = np.where({cond})',
            '  for x, y in zip(xs, ys):',
            '      cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    TemplateMatchTuner(root)
    root.mainloop()
