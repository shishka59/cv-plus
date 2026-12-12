"""CLAHE Tuner — локальное адаптивное выравнивание гистограммы."""
import tkinter as tk

import cv2

try:
    from _tuner import TunerBase, add_title
except ImportError:
    from extra._tuner import TunerBase, add_title


class ClaheTuner(TunerBase):
    title = 'CLAHE Tuner'
    panels = 2

    choices = [
        ('mode', 'Применение', [
            'LAB (цветной, L-канал)',
            'HSV (цветной, V-канал)',
            'Grayscale',
        ], 'LAB (цветной, L-канал)'),
    ]
    sliders = [
        ('clipLimit', 'clipLimit', 0.2, 20.0, 2.5, 0.2),
        ('tileX', 'tileGrid X', 2, 32, 8, 1),
        ('tileY', 'tileGrid Y', 2, 32, 8, 1),
    ]

    def process(self, img):
        mode = self.get('mode')
        clip = self.get('clipLimit')
        tx = self.get('tileX')
        ty = self.get('tileY')

        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tx, ty))
        if mode.startswith('LAB'):
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_eq = clahe.apply(l_ch)
            out = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]),
                               cv2.COLOR_LAB2BGR)
        elif mode.startswith('HSV'):
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            h_ch, s_ch, v_ch = cv2.split(hsv)
            v_eq = clahe.apply(v_ch)
            out = cv2.cvtColor(cv2.merge([h_ch, s_ch, v_eq]),
                               cv2.COLOR_HSV2BGR)
        else:
            out = clahe.apply(self.gray)

        self.result = out
        std_before = float(self.gray.std())
        out_gray = (out if out.ndim == 2
                    else cv2.cvtColor(out, cv2.COLOR_BGR2GRAY))
        std_after = float(out_gray.std())

        info = (f'CLAHE clipLimit={clip:.1f}, tileGridSize=({tx}, {ty})  |  '
                f'контраст σ: {std_before:.1f} → {std_after:.1f}')
        return [
            add_title(img if out.ndim == 3 else self.gray, 'Оригинал'),
            add_title(out, f'CLAHE (clip={clip:.1f}, grid={tx}x{ty})'),
        ], info

    def code_lines(self):
        mode = self.get('mode')
        clip = self.get('clipLimit')
        tx, ty = self.get('tileX'), self.get('tileY')
        lines = [
            'Значения при выходе (CLAHE Tuner):',
            '-' * 56,
            f'  mode         = {mode!r}',
            f'  clipLimit    = {clip}',
            f'  tileGridSize = ({tx}, {ty})',
            '-' * 56,
            'Готовый код:',
            f'  clahe = cv2.createCLAHE(clipLimit={clip}, tileGridSize=({tx}, {ty}))',
        ]
        if mode.startswith('LAB'):
            lines += [
                '  lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)',
                '  l, a, b = cv2.split(lab)',
                '  result = cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)',
            ]
        elif mode.startswith('HSV'):
            lines += [
                '  hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)',
                '  h, s, v = cv2.split(hsv)',
                '  result = cv2.cvtColor(cv2.merge([h, s, clahe.apply(v)]), cv2.COLOR_HSV2BGR)',
            ]
        else:
            lines.append('  result = clahe.apply(gray)')
        return lines


if __name__ == '__main__':
    root = tk.Tk()
    ClaheTuner(root)
    root.mainloop()
