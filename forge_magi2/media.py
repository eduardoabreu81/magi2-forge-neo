"""Writes the MP4. The frames go to FFmpeg as raw RGB through its standard input."""

import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from .contracts import Magi2Error


def find_ffmpeg(configured="") -> str:
    if configured:
        if Path(configured).expanduser().is_file():
            return str(Path(configured).expanduser().resolve())
        raise Magi2Error("The FFmpeg executable in Settings > MAGI-2 does not exist.")
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        raise Magi2Error("FFmpeg is missing. Restart Forge Neo to let the extension install imageio-ffmpeg, or set the FFmpeg "
                         "executable in Settings > MAGI-2.") from None


def _write_wave(path: Path, sound: np.ndarray, samples: int, rate: int) -> None:
    """sound: [channels, samples], cut or filled with silence to the length of the video."""
    aligned = np.zeros((sound.shape[0], samples), dtype=np.float32)
    count = min(samples, sound.shape[1])
    aligned[:, :count] = np.nan_to_num(sound[:, :count])
    pcm = (np.clip(aligned, -1, 1).T * 32767).astype("<i2")
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(pcm.shape[1])
        writer.setsampwidth(2)
        writer.setframerate(int(rate))
        writer.writeframes(pcm.tobytes())


def export_video(frames: np.ndarray, sound: np.ndarray | None, output, *, fps: float, rate: int = 44100, ffmpeg="", infotext="",
                 cancelled=lambda: False) -> str:
    """frames: [T, H, W, 3] uint8 with even H and W. The file appears under its name only when it is complete."""
    count, height, width = frames.shape[:3]
    target = Path(output).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    executable = find_ffmpeg(ffmpeg)
    with tempfile.TemporaryDirectory(prefix=".magi2-export-", dir=target.parent) as scratch:
        scratch = Path(scratch)
        encoded, errors = scratch / "result.mp4", scratch / "ffmpeg.log"
        # a prompt can be longer than a command line may be on Windows, so the metadata goes in a file
        escaped = "".join("\\" + c if c in "=;#\\\n" else c for c in infotext)
        (scratch / "info.txt").write_text(f";FFMETADATA1\ncomment={escaped}\n", encoding="utf-8", newline="\n")
        command = [executable, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{width}x{height}", "-framerate", f"{fps:g}", "-i", "pipe:0",
                   "-f", "ffmetadata", "-i", str(scratch / "info.txt")]
        if sound is not None:
            _write_wave(scratch / "sound.wav", sound, round(count / fps * rate), rate)
            command += ["-i", str(scratch / "sound.wav"), "-map", "0:v:0", "-map", "2:a:0", "-c:a", "aac", "-b:a", "192k"]
        else:
            command += ["-map", "0:v:0"]
        command += ["-map_metadata", "1", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(encoded)]
        try:
            with open(errors, "wb") as log:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                try:
                    for frame in frames:
                        if cancelled():
                            raise Magi2Error("The video was not written: the generation was interrupted.")
                        process.stdin.write(np.ascontiguousarray(frame).tobytes())
                    process.stdin.close()
                    process.wait(timeout=600)
                except BaseException:
                    process.kill()
                    process.wait()
                    try:
                        process.stdin.close()
                    except OSError:
                        pass
                    raise
        except (BrokenPipeError, OSError) as error:
            # FFmpeg stopped reading (its own words are in the log), or did not start
            if not errors.is_file() or not errors.stat().st_size:
                raise Magi2Error(f"FFmpeg could not write the video: {error}") from error
        except subprocess.TimeoutExpired as error:
            raise Magi2Error(f"FFmpeg could not write the video: {error}") from error
        if process.returncode or not encoded.is_file():
            raise Magi2Error("FFmpeg could not write the video: " + errors.read_text(encoding="utf-8", errors="replace")[-2000:])
        os.replace(encoded, target)
    return str(target)
