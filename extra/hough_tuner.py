"""Hough Lines/Circles Tuner — интерактивный подбор параметров Хафа."""
import tkinter as tk

import cv2
import numpy as np

try:
    from _tuner import TunerBase, add_title, ensure_odd
except ImportError:
    from extra._tuner import TunerBase, add_title, ensure_odd


class HoughTuner(TunerBase):
    title = 'Hough Lines / Circles Tuner'
    panels = 2

    choices = [
        ('mode', 'Режим', ['Lines (HoughLinesP)', 'Circles (HoughCircles)'],
         'Lines (HoughLinesP)'),
    ]
    sliders = [
        ('blur_k', 'Blur ksize', 1, 15, 5, 2),
        ('canny_lo', 'Canny min', 0, 255, 60, 1),
        ('canny_hi', 'Canny max', 1, 255, 160, 1),
        ('threshold', 'threshold (L)', 10, 300, 75, 1),
        ('minLineLen', 'minLineLen (L)', 5, 300, 40, 1),
        ('maxLineGap', 'maxLineGap (L)', 1, 100, 10, 1),
        ('dp', 'dp (C)', 1.0, 3.0, 1.2, 0.1),
        ('minDist', 'minDist (C)', 5, 200, 30, 1),
        ('param1', 'param1 (C)', 10, 300, 120, 1),
        ('param2', 'param2 (C)', 5, 150, 35, 1),
        ('minRadius', 'minRadius (C)', 0, 200, 5, 1),
        ('maxRadius', 'maxRadius (C)', 0, 250, 80, 1),
    ]

    def process(self, img):
        mode = self.get('mode')
        bk = ensure_odd(self.get('blur_k'), 1)
        clo = self.get('canny_lo')
        chi = self.get('canny_hi')
        if clo > chi:
            clo, chi = chi, clo

        smooth = (cv2.GaussianBlur(self.gray, (bk, bk), 0)
                  if bk > 1 else self.gray)
        edges = cv2.Canny(smooth, clo, chi)
        overlay = img.copy()

        if mode.startswith('Lines'):
            th = self.get('threshold')
            mll = self.get('minLineLen')
            mlg = self.get('maxLineGap')
            lines = cv2.HoughLinesP(
                edges, rho=1, theta=np.pi / 180.0,
                threshold=th, minLineLength=mll, maxLineGap=mlg)
            pts_lines = None if lines is None else np.asarray(lines).reshape(-1, 4)
            count = 0 if pts_lines is None else len(pts_lines)
            if pts_lines is not None:
                for x1, y1, x2, y2 in pts_lines[:400]:
                    cv2.line(overlay, (int(x1), int(y1)), (int(x2), int(y2)),
                             (0, 230, 60), 2, cv2.LINE_AA)
            info = (f'HoughLinesP: найдено линий = {count}  |  '
                    f'thresh={th}, minLen={mll}, maxGap={mlg}')
            title2 = f'Линии Хафа ({count} шт.)'
        else:
            dp = self.get('dp')
            md = self.get('minDist')
            p1 = self.get('param1')
            p2 = self.get('param2')
            rmin = self.get('minRadius')
            rmax = self.get('maxRadius')
            if rmax > 0 and rmin > rmax:
                rmin, rmax = rmax, rmin
            circles = cv2.HoughCircles(
                smooth, cv2.HOUGH_GRADIENT, dp=dp, minDist=md,
                param1=p1, param2=p2, minRadius=rmin, maxRadius=rmax)
            pts_circ = (None if circles is None or np.asarray(circles).size == 0
                        else np.asarray(circles).reshape(-1, 3))
            count = 0 if pts_circ is None else len(pts_circ)
            if pts_circ is not None:
                for c in np.round(pts_circ[:200]).astype(int):
                    cx, cy, r = int(c[0]), int(c[1]), int(c[2])
                    cv2.circle(overlay, (cx, cy), r,
                               (40, 230, 80), 2, cv2.LINE_AA)
                    cv2.circle(overlay, (cx, cy), 2,
                               (0, 80, 255), -1, cv2.LINE_AA)
            info = (f'HoughCircles: найдено окружностей = {count}  |  '
                    f'dp={dp:.1f}, minDist={md}, p1={p1}, p2={p2}, '
                    f'R=[{rmin},{rmax}]')
            title2 = f'Окружности Хафа ({count} шт.)'

        self.result = overlay
        return [
            add_title(edges, f'Canny ({clo}..{chi}, blur={bk})'),
            add_title(overlay, title2),
        ], info

    def code_lines(self):
        mode = self.get('mode')
        bk = ensure_odd(self.get('blur_k'), 1)
        clo, chi = sorted((self.get('canny_lo'), self.get('canny_hi')))

        if mode.startswith('Lines'):
            th = self.get('threshold')
            mll = self.get('minLineLen')
            mlg = self.get('maxLineGap')
            return [
                'Значения при выходе (HoughLinesP):',
                '-' * 56,
                f'  blur_ksize    = {bk}',
                f'  canny         = ({clo}, {chi})',
                f'  threshold     = {th}',
                f'  minLineLength = {mll}',
                f'  maxLineGap    = {mlg}',
                '-' * 56,
                'Готовый код:',
                f'  smooth = cv2.GaussianBlur(gray, ({bk}, {bk}), 0)',
                f'  edges = cv2.Canny(smooth, {clo}, {chi})',
                ('  lines = cv2.HoughLinesP(edges, 1, np.pi / 180, '
                 f'threshold={th}, minLineLength={mll}, maxLineGap={mlg})'),
            ]

        dp = self.get('dp')
        md = self.get('minDist')
        p1 = self.get('param1')
        p2 = self.get('param2')
        rmin = self.get('minRadius')
        rmax = self.get('maxRadius')
        if rmax > 0 and rmin > rmax:
            rmin, rmax = rmax, rmin
        return [
            'Значения при выходе (HoughCircles):',
            '-' * 56,
            f'  blur_ksize = {bk}',
            f'  dp         = {dp}',
            f'  minDist    = {md}',
            f'  param1     = {p1}',
            f'  param2     = {p2}',
            f'  minRadius  = {rmin}',
            f'  maxRadius  = {rmax}',
            '-' * 56,
            'Готовый код:',
            f'  smooth = cv2.GaussianBlur(gray, ({bk}, {bk}), 0)',
            ('  circles = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT, '
             f'dp={dp}, minDist={md}, param1={p1}, param2={p2}, '
             f'minRadius={rmin}, maxRadius={rmax})'),
        ]


if __name__ == '__main__':
    root = tk.Tk()
    HoughTuner(root)
    root.mainloop()
