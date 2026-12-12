"""Color Space Explorer — исследование каналов BGR / RGB / HSV / LAB / YCrCb / HLS / XYZ."""
import tkinter as tk

import cv2

try:
    from _tuner import TunerBase, add_title
except ImportError:
    from extra._tuner import TunerBase, add_title


_SPACES = {
    'BGR': (None, ('B (синий)', 'G (зелёный)', 'R (красный)')),
    'RGB': ('COLOR_BGR2RGB', ('R (красный)', 'G (зелёный)', 'B (синий)')),
    'HSV': ('COLOR_BGR2HSV', ('H (оттенок)', 'S (насыщенность)', 'V (яркость)')),
    'LAB': ('COLOR_BGR2LAB', ('L (светлота)', 'a (зел-пурп)', 'b (син-жёлт)')),
    'YCrCb': ('COLOR_BGR2YCrCb', ('Y (яркость)', 'Cr (красн. разн.)', 'Cb (син. разн.)')),
    'HLS': ('COLOR_BGR2HLS', ('H (оттенок)', 'L (светлота)', 'S (насыщенность)')),
    'XYZ': ('COLOR_BGR2XYZ', ('X', 'Y', 'Z')),
}

_CMAPS = {
    'Grayscale': None,
    'TURBO': cv2.COLORMAP_TURBO,
    'VIRIDIS': cv2.COLORMAP_VIRIDIS,
    'JET': cv2.COLORMAP_JET,
}


class ColorSpaceExplorer(TunerBase):
    title = 'Color Space Explorer'
    panels = 3
    panel_width = 360

    choices = [
        ('space', 'Пространство', list(_SPACES.keys()), 'HSV'),
        ('cmap', 'Палитра', list(_CMAPS.keys()), 'Grayscale'),
    ]
    sliders = [
        ('channel', 'Канал (0..2)', 0, 2, 0, 1),
    ]

    def process(self, img):
        space = self.get('space')
        ch_idx = self.get('channel')
        cmap_name = self.get('cmap')

        code_attr, ch_names = _SPACES[space]
        converted = (img if code_attr is None
                     else cv2.cvtColor(img, getattr(cv2, code_attr)))
        ch = converted[:, :, ch_idx]
        norm = cv2.normalize(ch, None, 0, 255, cv2.NORM_MINMAX)

        cmap = _CMAPS[cmap_name]
        raw_vis = (cv2.applyColorMap(ch, cmap) if cmap is not None else ch)
        norm_vis = (cv2.applyColorMap(norm, cmap) if cmap is not None else norm)
        self.result = norm_vis

        ch_label = ch_names[ch_idx]
        info = (f'{space} [{ch_idx}: {ch_label}]  |  '
                f'min={int(ch.min())}, max={int(ch.max())}, '
                f'mean={float(ch.mean()):.1f}')
        return [
            add_title(img, 'Оригинал'),
            add_title(raw_vis, f'{space}[{ch_idx}]: {ch_label}'),
            add_title(norm_vis, 'После normalize (0..255)'),
        ], info

    def code_lines(self):
        space = self.get('space')
        ch_idx = self.get('channel')
        code_attr, ch_names = _SPACES[space]
        lines = [
            'Значения при выходе (Color Space Explorer):',
            '-' * 56,
            f'  space   = {space!r}',
            f'  channel = {ch_idx} ({ch_names[ch_idx]})',
            '-' * 56,
            'Готовый код:',
        ]
        if code_attr is None:
            lines.append(f'  ch = img[:, :, {ch_idx}]')
        else:
            lines.append(f'  conv = cv2.cvtColor(img, cv2.{code_attr})')
            lines.append(f'  ch = conv[:, :, {ch_idx}]')
        lines.append('  ch_norm = cv2.normalize(ch, None, 0, 255, cv2.NORM_MINMAX)')
        return lines


if __name__ == '__main__':
    root = tk.Tk()
    ColorSpaceExplorer(root)
    root.mainloop()
