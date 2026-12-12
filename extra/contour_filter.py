"""Contour Filter — наглядная фильтрация контуров по площади, периметру и округлости."""
import math
import tkinter as tk

import cv2

try:
    from _tuner import TunerBase, add_title
except ImportError:
    from extra._tuner import TunerBase, add_title


_RETR = {
    'RETR_EXTERNAL': cv2.RETR_EXTERNAL,
    'RETR_LIST': cv2.RETR_LIST,
    'RETR_TREE': cv2.RETR_TREE,
    'RETR_CCOMP': cv2.RETR_CCOMP,
}

_CHAIN = {
    'CHAIN_APPROX_SIMPLE': cv2.CHAIN_APPROX_SIMPLE,
    'CHAIN_APPROX_NONE': cv2.CHAIN_APPROX_NONE,
}


class ContourFilter(TunerBase):
    title = 'Contour Filter'
    panels = 2

    choices = [
        ('retr', 'Режим RETR', list(_RETR.keys()), 'RETR_EXTERNAL'),
        ('chain', 'Метод CHAIN', list(_CHAIN.keys()), 'CHAIN_APPROX_SIMPLE'),
    ]
    sliders = [
        ('thresh', 'Порог маски', 0, 255, 127, 1),
        ('min_area', 'min_area', 0, 25000, 80, 10),
        ('max_area', 'max_area', 100, 180000, 120000, 100),
        ('min_perim', 'min_perim', 0, 1500, 20, 5),
        ('circularity', 'circularity', 0.0, 1.0, 0.0, 0.01),
    ]
    checks = [
        ('invert', 'Инвертировать бинаризацию', False),
        ('use_canny', 'Использовать Canny вместо порога', False),
    ]

    def process(self, img):
        retr_k = self.get('retr')
        chain_k = self.get('chain')
        th = self.get('thresh')
        min_a = self.get('min_area')
        max_a = self.get('max_area')
        if min_a > max_a:
            min_a, max_a = max_a, min_a
        min_p = self.get('min_perim')
        min_c = self.get('circularity')

        if self.get('use_canny'):
            mask = cv2.Canny(self.gray, max(1, th // 2), max(2, th))
        else:
            ttype = (cv2.THRESH_BINARY_INV if self.get('invert')
                     else cv2.THRESH_BINARY)
            _, mask = cv2.threshold(self.gray, th, 255, ttype)

        contours, _ = cv2.findContours(
            mask, _RETR[retr_k], _CHAIN[chain_k])

        vis = img.copy()
        passed = []
        rejected = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            perim = cv2.arcLength(cnt, True)
            circ = (4.0 * math.pi * area / (perim * perim)
                    if perim > 1e-6 else 0.0)
            if (min_a <= area <= max_a
                    and perim >= min_p
                    and circ >= min_c):
                passed.append(cnt)
            else:
                rejected.append(cnt)

        if rejected:
            cv2.drawContours(vis, rejected, -1, (60, 60, 210), 1, cv2.LINE_AA)
        if passed:
            cv2.drawContours(vis, passed, -1, (40, 235, 70), 2, cv2.LINE_AA)

        self.result = vis
        info = (f'Прошло: {len(passed)} из {len(contours)} контуров  |  '
                f'area=[{min_a}..{max_a}], perim>={min_p}, circ>={min_c:.2f}')
        return [
            add_title(mask, f'Маска (всего {len(contours)} конт.)'),
            add_title(vis, f'Прошло: {len(passed)} (зел), отсеяно: {len(rejected)}'),
        ], info

    def code_lines(self):
        retr_k = self.get('retr')
        chain_k = self.get('chain')
        min_a, max_a = sorted((self.get('min_area'), self.get('max_area')))
        min_p = self.get('min_perim')
        min_c = self.get('circularity')
        return [
            'Значения при выходе (Contour Filter):',
            '-' * 56,
            f'  mode          = cv2.{retr_k}',
            f'  method        = cv2.{chain_k}',
            f'  area          = [{min_a}, {max_a}]',
            f'  min_perimeter = {min_p}',
            f'  circularity   = {min_c}',
            '-' * 56,
            'Готовый код:',
            f'  contours, _ = cv2.findContours(mask, cv2.{retr_k}, cv2.{chain_k})',
            '  filtered = []',
            '  for c in contours:',
            '      area = cv2.contourArea(c)',
            '      perim = cv2.arcLength(c, True)',
            '      circ = 4 * np.pi * area / (perim ** 2) if perim > 0 else 0',
            (f'      if {min_a} <= area <= {max_a} and perim >= {min_p} '
             f'and circ >= {min_c}:'),
            '          filtered.append(c)',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    ContourFilter(root)
    root.mainloop()
