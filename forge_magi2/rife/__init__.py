"""Smooth to 25 fps: RIFE draws a frame between every two frames, except across a cut."""

import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from ..contracts import Magi2Error

FILE = "rife_v4.25.safetensors"
URL = f"https://huggingface.co/Comfy-Org/Frame-Interpolation/resolve/main/frame_interpolation/{FILE}"
SHA256 = "1505884b9bdae956795430d2a70f7e2317b2abd8f130f8cfdb35a5759f909481"
# How much of the drawing (edges) of a frame is found again in the next one once the motion is undone, from 0 to 1. In
# 2,552 pairs of frames of 14 MAGI-2 videos, cuts stay below 0.37 and motion stays above 0.41, but for one very fast one.
CUT = 0.40
# MAGI-2 often joins two scenes with a few frames that are a mix of both. How far such a frame is from the exact mix,
# as a part of the difference between the scenes: in 19 videos, every case up to 0.29 was a mix, and motion starts at 0.30
MIX = 0.25
LONGEST_MIX = 6


def _edges(gray: np.ndarray) -> np.ndarray:
    import cv2

    gray = gray.astype(np.float32)
    found = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    return found - found.mean()


def _small(frame: np.ndarray, gray: bool = True) -> np.ndarray:
    import cv2

    height, width = frame.shape[:2]
    scale = 160 / max(height, width)
    size = max(16, round(width * scale)), max(16, round(height * scale))
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if gray else small


def likeness(a: np.ndarray, b: np.ndarray) -> float:
    """a, b: small gray frames. Low across a cut, where a frame in between would be a mix of two scenes."""
    import cv2

    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a, b, None)
    y, x = np.mgrid[:a.shape[0], :a.shape[1]].astype(np.float32)
    undone = cv2.remap(b, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    first, second = _edges(a), _edges(undone)
    return float((first * second).sum() / max(np.sqrt((first**2).sum() * (second**2).sum()), 1e-6))


def cuts(frames: np.ndarray) -> list[int]:
    """The frames that start a new scene."""
    small = [_small(f) for f in frames]
    return [i + 1 for i in range(len(small) - 1) if likeness(small[i], small[i + 1]) < CUT]


def mixes(frames: np.ndarray) -> dict[int, int]:
    """Frames that only join two scenes -> the clean frame of the nearer scene."""
    color = [_small(f, gray=False).astype(np.float32) for f in frames]
    gray = [_small(f) for f in frames]
    found: dict[int, int] = {}
    for span in range(LONGEST_MIX + 1, 1, -1):  # the longest first: a part of a mix is also a mix
        for start in range(len(color) - span):
            between = range(start + 1, start + span)
            if any(j in found for j in range(start, start + span + 1)):
                continue
            change = color[start + span] - color[start]
            size = float((change**2).sum())
            if size < 20 * change.size:
                continue
            parts = [float(((color[j] - color[start]) * change).sum()) / size for j in between]
            if not 0.08 < min(parts) <= max(parts) < 0.92 or parts != sorted(parts):
                continue
            away = max(float((((color[j] - color[start]) - part * change) ** 2).sum()) / size for j, part in zip(between, parts))
            if away < MIX**2 and likeness(gray[start], gray[start + span]) < CUT:
                found.update({j: start if part < 0.5 else start + span for j, part in zip(between, parts)})
    return found


def clean_cuts(frames: np.ndarray) -> tuple[np.ndarray, int]:
    """The frames with a clean cut in the place of every mix, and how many were replaced."""
    joined = mixes(frames)
    if joined:
        frames = frames.copy()
        for mixed, clean in joined.items():
            frames[mixed] = frames[clean]
    return frames, len(joined)


def weights(folder: Path) -> Path:
    """The file of the network (23 MB), downloaded the first time."""
    path = Path(folder) / FILE
    if path.is_file():
        return path
    part = path.with_suffix(".part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[MAGI-2] downloading {FILE} (23 MB) for Smooth to 25 fps")
        torch.hub.download_url_to_file(URL, str(part), progress=False)
        if hashlib.sha256(part.read_bytes()).hexdigest() != SHA256:
            raise OSError("the download is damaged")
        os.replace(part, path)
    except OSError as error:  # no internet included
        part.unlink(missing_ok=True)
        raise Magi2Error(f"Smooth to 25 fps needs {FILE}, and it could not be downloaded ({error}). Put it in {path.parent}, "
                         f"from {URL}, or turn the option off.") from error
    return path


def load(path: Path, device: torch.device):
    from safetensors.torch import load_file

    from .net import RIFE

    model = RIFE()
    model.load_state_dict(load_file(str(path)))
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def smooth(frames: np.ndarray, model, device: torch.device, check=lambda: None) -> np.ndarray:
    """[T, H, W, 3] uint8 -> twice the frames. The last one is repeated, so the video keeps its length and its sound."""
    count, height, width = frames.shape[:3]
    frames, joined = clean_cuts(frames)
    pad = -width % 128, -height % 128
    scenes = set(cuts(frames))
    out = np.repeat(frames, 2, axis=0)  # every frame twice: what a cut and the end keep

    def tensor(frame):
        image = torch.from_numpy(frame.copy()).to(device).permute(2, 0, 1)[None].float() / 255
        return torch.nn.functional.pad(image, (0, pad[0], 0, pad[1]))

    after = tensor(frames[0])
    for i in range(count - 1):
        check()
        before, after = after, tensor(frames[i + 1])
        if i + 1 in scenes or np.array_equal(frames[i], frames[i + 1]):
            continue
        middle = model(before, after)[0, :, :height, :width].clamp(0, 1)
        out[2 * i + 1] = middle.mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    print(f"[MAGI-2] smooth: {count} -> {len(out)} frames, {len(scenes)} cuts left as they are"
          + (f" (frames {', '.join(map(str, sorted(scenes)))})" if scenes else "")
          + (f", {joined} mixed frames between scenes replaced" if joined else ""))
    return out
