"""The reference images and videos as Qwen3.5-27B reads them, on Forge Neo's own Qwen3.5 vision model.

The numbers are those of the released processor (preprocessor_config.json and video_preprocessor_config.json of
Qwen/Qwen3.5-27B). A picture becomes patches of 16 x 16 pixels, and 2 x 2 patches one token. A video is read at 2 frames
per second, two frames to a step, and every step is announced by its time: "<1.5 seconds>". The whole video has a start
and an end of its own around the ones of its steps, as transformers 5.17 writes it for MAGI-2.
"""

from __future__ import annotations

import math
import types

import torch

PATCH, MERGE, FRAMES = 16, 2, 2
UNIT = PATCH * MERGE
IMAGE_PIXELS = 65536, 16777216
VIDEO_PIXELS = 4096, 25165824
MAX_VIDEO_FRAMES = 768
VISION = dict(hidden_size=1152, num_heads=16, intermediate_size=4304, depth=27, patch_size=PATCH, temporal_patch_size=FRAMES, in_channels=3,
              spatial_merge_size=MERGE, num_position_embeddings=2304, out_hidden_size=5120)
START, END, IMAGE, VIDEO = "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"

# what the engine's own frame reader asks of the released processor
PROCESSOR = types.SimpleNamespace(video_processor=types.SimpleNamespace(
    max_frames=MAX_VIDEO_FRAMES, temporal_patch_size=FRAMES, patch_size=PATCH, merge_size=MERGE,
    size={"shortest_edge": VIDEO_PIXELS[0], "longest_edge": VIDEO_PIXELS[1]}))


def fitted(height: int, width: int) -> tuple[int, int]:
    """The size a picture is read at: whole tokens, within the released limits."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"a reference image of {width}x{height} is too long and narrow")
    low, high = IMAGE_PIXELS
    h, w = round(height / UNIT) * UNIT, round(width / UNIT) * UNIT
    if h * w > high:
        beta = math.sqrt(height * width / high)
        h, w = (max(UNIT, math.floor(n / beta / UNIT) * UNIT) for n in (height, width))
    elif h * w < low:
        beta = math.sqrt(low / (height * width))
        h, w = (math.ceil(n * beta / UNIT) * UNIT for n in (height, width))
    return h, w


def patches(frames: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """[T, 3, H, W] of 0..255 to [T/2 * H/16 * W/16, 1536], the four patches of a token together."""
    if len(frames) % FRAMES:
        frames = torch.cat([frames, frames[-1:]])
    frames = frames.float() / 127.5 - 1
    count, channels, height, width = frames.shape
    t, h, w = count // FRAMES, height // PATCH, width // PATCH
    x = frames.view(t, FRAMES, channels, h // MERGE, MERGE, PATCH, w // MERGE, MERGE, PATCH)
    return x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(t * h * w, -1), (t, h, w)


def to_tensor(image) -> torch.Tensor:
    import numpy as np

    return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)


def read_image(path) -> tuple[torch.Tensor, tuple[int, int, int], str]:
    """The patches, their grid, and what stands in the message in their place."""
    from torchvision.transforms.v2 import functional

    from .engine.native.references import load_image

    picture = to_tensor(load_image(path))
    size = fitted(*picture.shape[1:])
    if size != tuple(picture.shape[1:]):
        picture = functional.resize(picture, list(size), interpolation=functional.InterpolationMode.BICUBIC, antialias=True)
    pixels, grid = patches(picture[None].expand(FRAMES, -1, -1, -1))
    return pixels, grid, START + IMAGE * tokens(grid) + END


def read_video(path) -> tuple[torch.Tensor, tuple[int, int, int], str]:
    from .engine.native.text_encoder import _qwen_video_frames

    frames, fps = _qwen_video_frames(str(path), PROCESSOR)
    pixels, grid = patches(torch.stack([to_tensor(f) for f in frames]))
    times = [i / fps for i in range(len(frames))]
    times += times[-1:] * (len(times) % FRAMES)
    step = tokens((1, *grid[1:]))
    steps = [f"<{(times[i] + times[i + FRAMES - 1]) / 2:.1f} seconds>{START}{VIDEO * step}{END}" for i in range(0, len(times), FRAMES)]
    return pixels, grid, START + "".join(steps) + END


def tokens(grid) -> int:
    t, h, w = grid
    return t * h * w // MERGE**2


def positions(ids: list[int], pads: tuple[int, int], grids: list[tuple[int, int, int]]) -> torch.Tensor:
    """[3, L]: time, row and column of every token. Text counts on all three together; the tokens of a picture, or of one
    step of a video, share a moment, and the text goes on after its longer side."""
    steps = [(h // MERGE, w // MERGE) for t, h, w in grids for _ in range(t)]
    out, now, i = [], 0, 0
    while i < len(ids):
        if ids[i] in pads:
            h, w = steps.pop(0)
            grid = torch.stack(torch.meshgrid(torch.zeros(1, dtype=torch.long), torch.arange(h), torch.arange(w), indexing="ij")).flatten(1)
            out.append(grid + now)
            now, i = now + max(h, w), i + h * w
        else:
            end = next((j for j in range(i, len(ids)) if ids[j] in pads), len(ids))
            out.append(torch.arange(now, now + end - i).expand(3, -1))
            now, i = now + end - i, end
    if steps:
        raise ValueError("the message does not hold every reference")
    return torch.cat(out, dim=1)


def build_model(config: dict | None = None):
    """Forge Neo's vision model without weights."""
    from backend.nn.llm.qwen35 import Qwen35VisionModel
    from backend.operations import using_forge_operations

    with using_forge_operations(device=torch.device("meta"), dtype=torch.bfloat16):
        return Qwen35VisionModel(config or VISION).eval().requires_grad_(False)
