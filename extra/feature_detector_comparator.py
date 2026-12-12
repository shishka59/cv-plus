"""Feature Detector Comparator — сравнение ORB / SIFT / AKAZE / BRISK на живом превью."""
import time
import tkinter as tk

import cv2

try:
    from _tuner import TunerBase, add_title
except ImportError:
    from extra._tuner import TunerBase, add_title


def _make_detector(name: str, nfeatures: int, thresh: int):
    """Создаёт детектор с совместимостью OpenCV 4.x и 5.x."""
    if name == 'ORB':
        return cv2.ORB_create(nfeatures=nfeatures, fastThreshold=max(1, thresh))
    if name == 'SIFT':
        ct = max(0.002, min(0.20, thresh / 1000.0))
        return cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=ct)
    if name == 'AKAZE':
        fn = (getattr(cv2, 'AKAZE_create', None)
              or getattr(getattr(cv2, 'xfeatures2d', None), 'AKAZE_create', None))
        if fn is not None:
            return fn(threshold=max(1e-5, thresh / 25000.0))
    if name == 'BRISK':
        fn = (getattr(cv2, 'BRISK_create', None)
              or getattr(getattr(cv2, 'xfeatures2d', None), 'BRISK_create', None))
        if fn is not None:
            return fn(thresh=max(5, thresh))
    return cv2.FastFeatureDetector_create(threshold=max(1, thresh))


class FeatureDetectorComparator(TunerBase):
    title = 'Feature Detector Comparator'
    panels = 2

    choices = [
        ('det_a', 'Детектор A', ['ORB', 'SIFT', 'AKAZE', 'BRISK'], 'ORB'),
        ('det_b', 'Детектор B',
         ['(Оригинал)', 'SIFT', 'ORB', 'AKAZE', 'BRISK'], 'SIFT'),
    ]
    sliders = [
        ('nfeatures', 'nfeatures', 20, 2000, 300, 20),
        ('threshold', 'threshold', 2, 120, 25, 1),
    ]
    checks = [
        ('rich', 'DRAW_RICH_KEYPOINTS (размер/угол)', True),
    ]

    def _detect_and_draw(self, img, name: str, nf: int, th: int,
                         color: tuple[int, int, int]):
        t0 = time.perf_counter()
        det = _make_detector(name, nf, th)
        kps = det.detect(self.gray, None)
        if len(kps) > nf:
            kps = sorted(kps, key=lambda k: k.response, reverse=True)[:nf]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        flags = (cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
                 if self.get('rich') else 0)
        vis = cv2.drawKeypoints(img, kps, None, color=color, flags=flags)
        return vis, len(kps), dt_ms

    def process(self, img):
        det_a = self.get('det_a')
        det_b = self.get('det_b')
        nf = self.get('nfeatures')
        th = self.get('threshold')

        vis_a, cnt_a, ms_a = self._detect_and_draw(
            img, det_a, nf, th, (40, 235, 70))

        if det_b == '(Оригинал)':
            left_panel = add_title(img, 'Оригинал')
            info_b = ''
        else:
            vis_b, cnt_b, ms_b = self._detect_and_draw(
                img, det_b, nf, th, (255, 190, 50))
            left_panel = add_title(
                vis_b, f'{det_b}: {cnt_b} точек ({ms_b:.1f} мс)')
            info_b = f'  |  {det_b}: {cnt_b} тчк ({ms_b:.1f} мс)'

        self.result = vis_a
        right_panel = add_title(
            vis_a, f'{det_a}: {cnt_a} точек ({ms_a:.1f} мс)')
        info = (f'{det_a}: {cnt_a} тчк ({ms_a:.1f} мс){info_b}  |  '
                f'nfeatures={nf}, thresh={th}')
        return [left_panel, right_panel], info

    def code_lines(self):
        det = self.get('det_a')
        nf = self.get('nfeatures')
        th = self.get('threshold')
        if det == 'ORB':
            init = f'detector = cv2.ORB_create(nfeatures={nf}, fastThreshold={th})'
        elif det == 'SIFT':
            init = (f'detector = cv2.SIFT_create(nfeatures={nf}, '
                    f'contrastThreshold={max(0.002, th / 1000.0):.4f})')
        elif det == 'AKAZE':
            init = (f'akaze = getattr(cv2, "AKAZE_create", None) or cv2.xfeatures2d.AKAZE_create\n'
                    f'  detector = akaze(threshold={max(1e-5, th / 25000.0):.6f})')
        else:
            init = (f'brisk = getattr(cv2, "BRISK_create", None) or cv2.xfeatures2d.BRISK_create\n'
                    f'  detector = brisk(thresh={max(5, th)})')
        return [
            'Значения при выходе (Feature Detector Comparator):',
            '-' * 56,
            f'  detector  = {det!r}',
            f'  nfeatures = {nf}',
            f'  threshold = {th}',
            '-' * 56,
            'Готовый код:',
            f'  {init}',
            '  keypoints, descriptors = detector.detectAndCompute(gray, None)',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    FeatureDetectorComparator(root)
    root.mainloop()
