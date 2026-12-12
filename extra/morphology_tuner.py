"""Morphology Tuner — настройка морфологических операций и формы ядра."""
import tkinter as tk

import cv2
import numpy as np

try:
    from _tuner import TunerBase, add_title, ensure_odd
except ImportError:
    from extra._tuner import TunerBase, add_title, ensure_odd


_OPS = {
    'erode': ('cv2.MORPH_ERODE', cv2.MORPH_ERODE),
    'dilate': ('cv2.MORPH_DILATE', cv2.MORPH_DILATE),
    'open': ('cv2.MORPH_OPEN', cv2.MORPH_OPEN),
    'close': ('cv2.MORPH_CLOSE', cv2.MORPH_CLOSE),
    'gradient': ('cv2.MORPH_GRADIENT', cv2.MORPH_GRADIENT),
    'tophat': ('cv2.MORPH_TOPHAT', cv2.MORPH_TOPHAT),
    'blackhat': ('cv2.MORPH_BLACKHAT', cv2.MORPH_BLACKHAT),
}

_SHAPES = {
    'rect': ('cv2.MORPH_RECT', cv2.MORPH_RECT),
    'ellipse': ('cv2.MORPH_ELLIPSE', cv2.MORPH_ELLIPSE),
    'cross': ('cv2.MORPH_CROSS', cv2.MORPH_CROSS),
}


class MorphologyTuner(TunerBase):
    title = 'Morphology Tuner'
    panels = 3
    panel_width = 360

    choices = [
        ('op', 'Операция', list(_OPS.keys()), 'open'),
        ('shape', 'Форма ядра', list(_SHAPES.keys()), 'ellipse'),
        ('input_mode', 'Вход', [
            'Порог (бинаризация)',
            'Otsu (авто-маска)',
            'Как есть (серый)',
        ], 'Otsu (авто-маска)'),
    ]
    sliders = [
        ('ksize', 'ksize', 1, 31, 5, 2),
        ('iterations', 'iterations', 1, 15, 1, 1),
        ('pre_thresh', 'Порог входа', 0, 255, 127, 1),
    ]

    def process(self, img):
        op_key = self.get('op')
        sh_key = self.get('shape')
        in_mode = self.get('input_mode')
        k = ensure_odd(self.get('ksize'), 1)
        iters = self.get('iterations')
        pth = self.get('pre_thresh')

        if in_mode == 'Порог (бинаризация)':
            _, src = cv2.threshold(self.gray, pth, 255, cv2.THRESH_BINARY)
        elif in_mode == 'Otsu (авто-маска)':
            _, src = cv2.threshold(
                self.gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        else:
            src = self.gray.copy()

        kernel = cv2.getStructuringElement(_SHAPES[sh_key][1], (k, k))
        out = cv2.morphologyEx(src, _OPS[op_key][1], kernel, iterations=iters)
        self.result = out

        diff_vis = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
        added = (out > 127) & (src <= 127)
        removed = (src > 127) & (out <= 127)
        diff_vis[added] = (60, 220, 60)
        diff_vis[removed] = (60, 60, 235)

        info = (f'{op_key}  |  kernel={sh_key} ({k}x{k}), iter={iters}  '
                f'|  +{int(added.sum())} / -{int(removed.sum())} пикс.')
        return [
            add_title(src, 'Вход (маска / серый)'),
            add_title(out, f'{op_key} ({sh_key} {k}x{k} x{iters})'),
            add_title(diff_vis, 'Разница (зел=+, красн=-)'),
        ], info

    def code_lines(self):
        op_key = self.get('op')
        sh_key = self.get('shape')
        k = ensure_odd(self.get('ksize'), 1)
        iters = self.get('iterations')
        op_cv = _OPS[op_key][0]
        sh_cv = _SHAPES[sh_key][0]

        if op_key == 'erode':
            call = f'clean = cv2.erode(mask, kernel, iterations={iters})'
        elif op_key == 'dilate':
            call = f'clean = cv2.dilate(mask, kernel, iterations={iters})'
        else:
            call = (f'clean = cv2.morphologyEx(mask, {op_cv}, kernel, '
                    f'iterations={iters})')

        return [
            'Значения при выходе (Morphology Tuner):',
            '-' * 56,
            f'  operation  = {op_key!r} ({op_cv})',
            f'  shape      = {sh_key!r} ({sh_cv})',
            f'  ksize      = ({k}, {k})',
            f'  iterations = {iters}',
            '-' * 56,
            'Готовый код:',
            f'  kernel = cv2.getStructuringElement({sh_cv}, ({k}, {k}))',
            f'  {call}',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    MorphologyTuner(root)
    root.mainloop()
