from pathlib import Path

import cv2
import numpy as np


def fit(image, size, crop):
    height, width = size
    h, w = image.shape[:2]
    if (h, w) == (height, width):
        return image
    if crop:
        ch, cw = min(h, round(w * height / width)), min(w, round(h * width / height))
        top, left = (h - ch) // 2, (w - cw) // 2
        image = image[top : top + ch, left : left + cw]
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def read_image(path, size=(704, 1280), crop=False):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return cv2.cvtColor(fit(image, size, crop), cv2.COLOR_BGR2RGB)


def read_video(path, max_frames=None, size=(704, 1280), crop=False, fps=24.0):
    capture = cv2.VideoCapture(str(path))
    step = (capture.get(cv2.CAP_PROP_FPS) or 24.0) / fps
    frames, index = [], 0

    def wanted():
        return max_frames is None or len(frames) < max_frames

    while wanted():
        ok, frame = capture.read()
        if not ok:
            break
        while wanted() and round(len(frames) * step) == index:
            frames.append(cv2.cvtColor(fit(frame, size, crop), cv2.COLOR_BGR2RGB))
        index += 1
    capture.release()
    if not frames:
        raise FileNotFoundError(f"cannot read video {path}")
    return np.stack(frames)


class VideoWriter:
    def __init__(self, path, fps=24.0, crf=16):
        self.path, self.fps, self.crf = Path(path), fps, crf
        self._writer = None

    def write(self, frames):
        import imageio_ffmpeg

        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = imageio_ffmpeg.write_frames(
                str(self.path),
                (frames.shape[2], frames.shape[1]),
                fps=self.fps,
                codec="libx264",
                quality=None,
                macro_block_size=1,
                output_params=["-crf", str(self.crf), "-movflags", "+faststart"],
            )
            self._writer.send(None)
        for frame in frames:
            self._writer.send(np.ascontiguousarray(frame))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self._writer is not None:
            self._writer.close()
