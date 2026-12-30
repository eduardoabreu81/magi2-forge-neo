"""Run by Forge at startup. Installs only what is missing: an FFmpeg to write the videos, and Triton, which makes every
step faster on NVIDIA cards (on Linux, PyTorch brings it)."""

import importlib.metadata
import os
import shutil

import launch


def install(package: str, version: str, purpose: str) -> None:
    try:
        launch.run_pip(f"install {package}=={version} --only-binary :all:", f"{purpose} for MAGI-2 ({package})")
    except RuntimeError as error:
        # no internet, a read-only environment: Forge still starts, and MAGI-2 says what is missing when it matters
        print(f"[MAGI-2] could not install {package}: {error}")


def cuda_torch() -> bool:
    try:
        return "+cu" in importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return False


if not shutil.which("ffmpeg") and not launch.is_installed("imageio-ffmpeg"):
    install("imageio-ffmpeg", "0.6.0", "FFmpeg")
if os.name == "nt" and cuda_torch() and not launch.is_installed("triton"):
    install("triton-windows", "3.8.0.post29", "Triton")
