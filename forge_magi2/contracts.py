"""What a MAGI-2 generation can be, independent of Forge and of the model."""

import math
import re
from dataclasses import dataclass

# the video VAE makes 4n + 1 frames, and sizes are multiples of 16
FRAME_STEP = 4
MIN_FRAMES = 5
DEFAULT_FRAMES = 125
SIZE_STEP = 16
MIN_SIZE = 64
# the two frame rates MAGI-2 was made for
FPS = (12.5, 25.0)
DEFAULT_FPS = 12.5
MAX_SECONDS = 30
STEPS = 16
WIDTH, HEIGHT = 640, 352

# Forge's sampler names -> the engine's. Without ComfyUI the engine runs any other name as Euler, without a word
SAMPLERS = {"Euler": "euler", "Heun": "heun", "DPM++ 2M": "dpmpp_2m", "LCM": "lcm"}
SCHEDULE = "MAGI-2"  # its own schedule, one for the video and one for the sound: Forge's do not apply


class Magi2Error(RuntimeError):
    """A setting or a file that the user can correct."""


def align_frames(value) -> int:
    """The nearest length the VAE can make, at or above value."""
    return max(MIN_FRAMES, math.ceil((int(value) - 1) / FRAME_STEP) * FRAME_STEP + 1)


def max_frames(fps) -> int:
    return align_frames(MAX_SECONDS * float(fps))


def align_size(value) -> int:
    return max(MIN_SIZE, round(int(value) / SIZE_STEP) * SIZE_STEP)


def duration_text(frames, fps) -> str:
    return f"{int(frames)} frames / {float(fps):g} FPS = {int(frames) / float(fps):.1f} seconds"


@dataclass
class Request:
    """One video. Frames and size are moved to what the model can make; the rest is checked."""

    width: int = WIDTH
    height: int = HEIGHT
    frames: int = DEFAULT_FRAMES
    fps: float = DEFAULT_FPS
    sound: bool = True
    sampler: str = "Euler"
    steps: int = STEPS
    smooth: bool = False
    refine: bool = False

    def __post_init__(self):
        self.width, self.height = align_size(self.width), align_size(self.height)
        self.fps = float(self.fps)
        if self.fps not in FPS:
            raise Magi2Error(f"MAGI-2 makes videos at {' or '.join(f'{f:g}' for f in FPS)} FPS, not {self.fps:g}.")
        if int(self.frames) < MIN_FRAMES:
            raise Magi2Error(f"MAGI-2 needs at least {MIN_FRAMES} frames. Frames (batch_size in the API) sets the video length.")
        self.frames = align_frames(self.frames)
        if self.frames > max_frames(self.fps):
            raise Magi2Error(f"MAGI-2 makes up to {MAX_SECONDS} seconds: {max_frames(self.fps)} frames at {self.fps:g} FPS, "
                             f"and Frames is {self.frames}.")
        # both make 25 FPS out of 12.5, and at 25 FPS there is nothing to add
        self.refine = bool(self.refine) and self.fps == DEFAULT_FPS
        self.smooth = bool(self.smooth) and self.fps == DEFAULT_FPS and not self.refine
        if self.sampler not in SAMPLERS:
            raise Magi2Error(f"MAGI-2 does not have the sampler {self.sampler}. Choose {', '.join(SAMPLERS)}.")

    @property
    def seconds(self) -> float:
        return self.frames / self.fps

    @property
    def video_fps(self) -> float:
        """The frame rate of the MP4: smoothing and refining double the frames, and the length stays."""
        return self.fps * 2 if self.smooth or self.refine else self.fps

    @property
    def evaluations(self) -> int:
        """How many times the model runs: Heun runs it twice in every step but the last."""
        return 2 * self.steps - 1 if self.sampler == "Heun" else self.steps


_SECONDS = re.compile(r"(?<![\d.])(\d{1,2}(?:\.\d+)?)[ -]?(?:s|secs?|seconds?)\b", re.IGNORECASE)


def prompt_seconds(prompt: str) -> float:
    """The latest moment a prompt with a timeline speaks of ("Shot 2, 4 to 7 seconds"), 0 without one. Above twice the
    longest video it is something else, like an 80s car."""
    return max((s for s in map(float, _SECONDS.findall(prompt)) if s < 2 * MAX_SECONDS), default=0.0)
