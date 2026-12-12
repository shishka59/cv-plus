"""Blur Tuner — подбор параметров сглаживания (Gaussian / Median / Bilateral / Box)."""
import tkinter as tk

import cv2
import numpy as np

try:
    from _tuner import TunerBase, add_title, ensure_odd
except ImportError:
    from extra._tuner import TunerBase, add_title, ensure_odd


class BlurTuner(TunerBase):
    title = 'Blur Tuner'
    panels = 3
    panel_width = 360

    choices = [
        ('kind', 'Фильтр', ['Gaussian', 'Median', 'Bilateral', 'Box'],
         'Gaussian'),
    ]
    sliders = [
        ('ksize', 'ksize', 1, 51, 5, 2),
        ('sigma', 'sigma', 0.0, 25.0, 1.5, 0.1),
        ('d', 'd (bilat.)', 1, 25, 9, 1),
        ('sigmaColor', 'sigmaColor', 1, 200, 75, 1),
        ('sigmaSpace', 'sigmaSpace', 1, 200, 75, 1),
    ]

    def process(self, img):
        kind = self.get('kind')
        k = ensure_odd(self.get('ksize'), 1)
        sigma = self.get('sigma')
        d = self.get('d')
        sc = self.get('sigmaColor')
        ss = self.get('sigmaSpace')

        if kind == 'Gaussian':
            blurred = cv2.GaussianBlur(img, (k, k), sigmaX=sigma)
            desc = f'Gaussian k={k}, σ={sigma:.1f}'
        elif kind == 'Median':
            blurred = cv2.medianBlur(img, k)
            desc = f'Median k={k}'
        elif kind == 'Bilateral':
            blurred = cv2.bilateralFilter(img, d=d, sigmaColor=sc,
                                          sigmaSpace=ss)
            desc = f'Bilateral d={d}, σC={sc}, σS={ss}'
        else:
            blurred = cv2.blur(img, (k, k))
            desc = f'Box k={k}'

        self.result = blurred
        diff = np.clip(cv2.absdiff(img, blurred).astype(np.int16) * 4,
                       0, 255).astype(np.uint8)
        mae = float(np.abs(img.astype(np.float32)
                           - blurred.astype(np.float32)).mean())

        return [
            add_title(img, 'Оригинал'),
            add_title(blurred, desc),
            add_title(diff, f'Разница x4 (MAE={mae:.1f})'),
        ], f'{desc}  |  среднее отклонение MAE = {mae:.2f}'

    def code_lines(self):
        kind = self.get('kind')
        k = ensure_odd(self.get('ksize'), 1)
        sigma = self.get('sigma')
        d = self.get('d')
        sc = self.get('sigmaColor')
        ss = self.get('sigmaSpace')

        if kind == 'Gaussian':
            call = f'blurred = cv2.GaussianBlur(img, ({k}, {k}), sigmaX={sigma})'
        elif kind == 'Median':
            call = f'blurred = cv2.medianBlur(img, {k})'
        elif kind == 'Bilateral':
            call = (f'blurred = cv2.bilateralFilter(img, d={d}, '
                    f'sigmaColor={sc}, sigmaSpace={ss})')
        else:
            call = f'blurred = cv2.blur(img, ({k}, {k}))'

        return [
            'Значения при выходе (Blur Tuner):',
            '-' * 56,
            f'  Фильтр     = {kind}',
            f'  ksize      = {k}',
            f'  sigma      = {sigma}',
            f'  d          = {d}',
            f'  sigmaColor = {sc}',
            f'  sigmaSpace = {ss}',
            '-' * 56,
            'Готовый вызов:',
            f'  {call}',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    BlurTuner(root)
    root.mainloop()
