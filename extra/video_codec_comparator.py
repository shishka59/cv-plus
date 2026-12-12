"""Video Codec Comparator — запись 5-секундного клипа кодеками MJPG / XVID / mp4v / H264."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

try:
    from _tuner import (
        TunerBase,
        add_title,
        default_image_path,
        load_image,
        prepare,
    )
except ImportError:
    from extra._tuner import (
        TunerBase,
        add_title,
        default_image_path,
        load_image,
        prepare,
    )


_CODECS = [
    ('MJPG', '.avi', 'mjpeg'),
    ('XVID', '.avi', 'mpeg4'),
    ('mp4v', '.mp4', 'mpeg4'),
    ('H264', '.mp4', 'libx264'),
]


def _encode_decode_clip(frames: list[np.ndarray], out_path: Path,
                        fourcc_name: str, ff_vcodec: str,
                        fps: int, bitrate_kbps: int) -> list[np.ndarray]:
    """Кодирует и декодирует клип: через ffmpeg (с точным bitrate) либо cv2.VideoWriter."""
    h, w = frames[0].shape[:2]
    ff_bin = shutil.which('ffmpeg')

    if ff_bin:
        raw_in = np.asarray(frames, dtype=np.uint8).tobytes()
        cmd_enc = [
            ff_bin, '-y', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24',
            '-s', f'{w}x{h}', '-r', str(fps), '-i', 'pipe:0',
            '-c:v', ff_vcodec, '-b:v', f'{bitrate_kbps}k',
        ]
        if ff_vcodec == 'libx264':
            cmd_enc += ['-pix_fmt', 'yuv420p', '-preset', 'ultrafast']
        elif ff_vcodec == 'mjpeg':
            # Для MJPEG дополнительно задаём q:v пропорционально битрейту
            q_val = max(2, min(31, int(round(32 - bitrate_kbps / 130.0))))
            cmd_enc += ['-pix_fmt', 'yuvj420p', '-q:v', str(q_val)]
        cmd_enc.append(str(out_path))

        res_enc = subprocess.run(cmd_enc, input=raw_in, capture_output=True)
        if res_enc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
            res_dec = subprocess.run(
                [ff_bin, '-loglevel', 'error', '-i', str(out_path),
                 '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1'],
                capture_output=True,
            )
            frame_bytes = h * w * 3
            n_dec = len(res_dec.stdout) // frame_bytes
            if res_dec.returncode == 0 and n_dec > 0:
                arr = np.frombuffer(
                    res_dec.stdout[:n_dec * frame_bytes], dtype=np.uint8
                ).reshape(n_dec, h, w, 3)
                return [arr[i].copy() for i in range(n_dec)]

    # Резервный путь через cv2.VideoWriter / VideoCapture (без спама логов)
    prev_lvl = None
    if hasattr(cv2, 'utils') and hasattr(cv2.utils, 'logging'):
        try:
            prev_lvl = cv2.utils.logging.getLogLevel()
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
        except Exception:
            prev_lvl = None

    decoded: list[np.ndarray] = []
    try:
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
        if writer.isOpened():
            for fr in frames:
                writer.write(fr)
            writer.release()
            if out_path.exists() and out_path.stat().st_size > 0:
                cap = cv2.VideoCapture(str(out_path))
                while len(decoded) < len(frames):
                    ok, dfr = cap.read()
                    if not ok or dfr is None:
                        break
                    if dfr.shape[:2] != (h, w):
                        dfr = cv2.resize(dfr, (w, h))
                    decoded.append(dfr)
                cap.release()
        else:
            writer.release()
    finally:
        if prev_lvl is not None:
            try:
                cv2.utils.logging.setLogLevel(prev_lvl)
            except Exception:
                pass
    return decoded


class VideoCodecComparator(TunerBase):
    title = 'Video Codec Comparator'
    panels = 2
    load_button_text = '🖼 Базовый кадр сцены'
    save_button_text = '💾 Сохранить сравнение PNG'

    choices = [
        ('inspect_codec', 'Детали кодека', [c[0] for c in _CODECS], 'H264'),
    ]
    sliders = [
        ('bitrate', 'bitrate (kbps)', 150, 4000, 600, 50),
        ('duration', 'Длит. (сек)', 1, 5, 5, 1),
        ('fps', 'FPS', 10, 30, 15, 5),
        ('frame_pos', 'Кадр (%)', 0, 100, 50, 5),
    ]

    def __init__(self, root):
        self._tmpdir = Path(tempfile.mkdtemp(prefix='cv_plus_codecs_'))
        self.codec_stats: dict[str, dict] = {}
        self.ref_frames: list[np.ndarray] = []
        self._last_enc_sig = None
        super().__init__(root)
        demo = default_image_path()
        if demo is not None:
            im = load_image(str(demo))
            self.img = prepare(im, max_w=360) if im is not None else self._synth_base()
        else:
            self.img = self._synth_base()
        self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        self.run_benchmark()

    @staticmethod
    def _synth_base(w: int = 360, h: int = 220) -> np.ndarray:
        yy, xx = np.meshgrid(np.linspace(0, 255, h), np.linspace(0, 255, w),
                             indexing='ij')
        base = np.stack([
            xx.astype(np.uint8),
            yy.astype(np.uint8),
            ((xx + yy) * 0.5).astype(np.uint8),
        ], axis=-1)
        cv2.circle(base, (w // 2, h // 2), 55, (40, 60, 230), -1, cv2.LINE_AA)
        cv2.putText(base, 'CODEC TEST', (30, h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return base

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='🎬 Перекодировать всеми FourCC',
                   command=self.run_benchmark).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 4))
        row += 1
        ttk.Button(left, text='📁 Экспорт 5-сек клипов в папку',
                   command=self.export_clips).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        return row + 1

    def on_image_loaded(self):
        self.img = prepare(self.raw_img, max_w=360)
        self.run_benchmark()

    def _make_clip_frames(self, base: np.ndarray, n_frames: int) -> list[np.ndarray]:
        h, w = base.shape[:2]
        w2, h2 = (w // 2) * 2, (h // 2) * 2
        base_even = cv2.resize(base, (w2, h2))
        frames = []
        for i in range(n_frames):
            t = i / max(1, n_frames - 1)
            f = base_even.copy()
            cx = int(30 + (w2 - 60) * t)
            cy = int(h2 * 0.5 + 35 * np.sin(2 * np.pi * 2 * t))
            cv2.circle(f, (cx, cy), 18, (40, 240, 255), -1, cv2.LINE_AA)
            cv2.putText(f, f'f={i:03d}', (10, h2 - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            frames.append(f)
        return frames

    def run_benchmark(self):
        if self.img is None:
            return
        dur = self.get('duration')
        fps = self.get('fps')
        br = self.get('bitrate')
        self._last_enc_sig = (dur, fps, br)

        n_frames = max(5, min(150, dur * fps))
        self.ref_frames = self._make_clip_frames(self.img, n_frames)

        self.codec_stats.clear()
        for fourcc_name, ext, ff_vcodec in _CODECS:
            out_path = self._tmpdir / f'clip_{fourcc_name}{ext}'
            if out_path.exists():
                out_path.unlink()

            decoded = _encode_decode_clip(
                self.ref_frames, out_path, fourcc_name, ff_vcodec, fps, br)

            if not decoded or not out_path.exists():
                self.codec_stats[fourcc_name] = {'ok': False}
                continue

            size_kb = out_path.stat().st_size / 1024.0
            kbps = (out_path.stat().st_size * 8.0 / 1000.0) / max(
                0.1, n_frames / float(fps))
            psnrs = [
                cv2.PSNR(self.ref_frames[i], decoded[i])
                for i in range(min(len(self.ref_frames), len(decoded)))
            ]
            self.codec_stats[fourcc_name] = {
                'ok': True,
                'path': out_path,
                'size_kb': size_kb,
                'kbps': kbps,
                'psnr': float(np.mean(psnrs)),
                'frames': decoded,
            }
        self.update()

    def export_clips(self):
        folder = filedialog.askdirectory(title='Папка для сохранения клипов')
        if not folder:
            return
        saved = []
        for _name, st in self.codec_stats.items():
            if st.get('ok') and Path(st['path']).is_file():
                dst = Path(folder) / Path(st['path']).name
                shutil.copy2(st['path'], dst)
                saved.append(str(dst))
        if saved:
            messagebox.showinfo('Экспортировано', '\n'.join(saved))
        else:
            messagebox.showwarning('Нет клипов', 'Сначала запустите кодирование.')

    def process(self, img):
        if not self.ref_frames:
            return [add_title(img, 'Оригинал'), add_title(img, 'Нет клипов')], ''

        pos_pct = self.get('frame_pos')
        n_ref = len(self.ref_frames)
        f_idx = min(n_ref - 1, int(round((n_ref - 1) * pos_pct / 100.0)))
        ref = self.ref_frames[f_idx]

        tw = self.panel_width // 2
        th = max(120, int(ref.shape[0] * tw / ref.shape[1]))
        tiles = []
        summary_parts = []
        for fourcc_name, _, _ in _CODECS:
            st = self.codec_stats.get(fourcc_name, {'ok': False})
            if st.get('ok'):
                d_frames = st['frames']
                d_fr = d_frames[min(len(d_frames) - 1, f_idx)]
                tile = cv2.resize(d_fr, (tw, th))
                hdr = f"{fourcc_name}: {st['size_kb']:.0f}KB | {st['psnr']:.1f}dB"
                summary_parts.append(
                    f"{fourcc_name}={st['size_kb']:.0f}КБ ({st['kbps']:.0f}kbps, {st['psnr']:.1f}dB)")
            else:
                tile = np.full((th, tw, 3), 28, dtype=np.uint8)
                hdr = f'{fourcc_name}: не поддерж.'
                summary_parts.append(f'{fourcc_name}=N/A')
            tiles.append(add_title(tile, hdr))

        grid_2x2 = np.vstack([
            np.hstack([tiles[0], tiles[1]]),
            np.hstack([tiles[2], tiles[3]]),
        ])

        sel = self.get('inspect_codec')
        st_sel = self.codec_stats.get(sel, {'ok': False})
        if st_sel.get('ok'):
            d_sel = st_sel['frames'][min(len(st_sel['frames']) - 1, f_idx)]
            err = np.clip(cv2.absdiff(ref, d_sel).astype(np.int16) * 8,
                          0, 255).astype(np.uint8)
            err_vis = cv2.resize(err, (grid_2x2.shape[1], grid_2x2.shape[0]))
            right_panel = add_title(
                err_vis,
                f"Артефакты {sel} x8 ({st_sel['kbps']:.0f} кбит/с, PSNR={st_sel['psnr']:.1f} дБ)")
        else:
            blank = np.full_like(grid_2x2, 24)
            right_panel = add_title(blank, f'Кодек {sel} недоступен')

        self.result = grid_2x2
        need_reenc = (self.get('duration'), self.get('fps'),
                      self.get('bitrate')) != self._last_enc_sig
        hint = '  [нажмите «🎬 Перекодировать»]' if need_reenc else ''
        return [grid_2x2, right_panel], '  |  '.join(summary_parts) + hint

    def cleanup(self):
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def code_lines(self):
        sel = self.get('inspect_codec')
        ext = {c[0]: c[1] for c in _CODECS}.get(sel, '.mp4')
        fps = self.get('fps')
        br = self.get('bitrate')
        lines = [
            'Значения при выходе (Video Codec Comparator):',
            '-' * 56,
            f'  target_bitrate = {br} kbps, duration = {self.get("duration")} s, fps = {fps}',
        ]
        for name, st in self.codec_stats.items():
            if st.get('ok'):
                lines.append(
                    f"  {name:4s}: {st['size_kb']:7.1f} КБ  |  "
                    f"{st['kbps']:7.0f} кбит/с  |  PSNR = {st['psnr']:.2f} дБ")
            else:
                lines.append(f'  {name:4s}: недоступен')
        lines += [
            '-' * 56,
            f'Готовый код ({sel}):',
            f"  fourcc = cv2.VideoWriter_fourcc(*'{sel}')",
            f"  writer = cv2.VideoWriter('output{ext}', fourcc, {fps}, (width, height))",
        ]
        return lines


if __name__ == '__main__':
    root = tk.Tk()
    VideoCodecComparator(root)
    root.mainloop()
