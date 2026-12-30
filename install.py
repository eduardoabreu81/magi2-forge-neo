"""Run by Forge at startup. Installs only what is missing: an FFmpeg to write the videos, Triton, which makes every step
faster on NVIDIA cards (on Linux, PyTorch brings it), and what unpacks EntroPack files, when there is one."""

import importlib.metadata
import os
import shutil
from pathlib import Path

import launch


def install(package: str, version: str, purpose: str, options: str = "") -> None:
    try:
        launch.run_pip(f"install {package}=={version} --only-binary :all:{options}", f"{purpose} for MAGI-2 ({package})")
    except RuntimeError as error:
        # no internet, a read-only environment: Forge still starts, and MAGI-2 says what is missing when it matters
        print(f"[MAGI-2] could not install {package}: {error}")


def torch_cuda() -> int:
    """12 or 13 for a PyTorch made for that CUDA, 0 for the others."""
    try:
        build = importlib.metadata.version("torch").partition("+")[2]
    except importlib.metadata.PackageNotFoundError:
        return 0
    return int(build[2:4]) if build.startswith("cu") and build[2:4].isdigit() else 0


def has_entropack_file() -> bool:
    try:
        from modules import launch_utils, paths_internal

        folders = [Path(paths_internal.models_path) / "Stable-diffusion", *map(Path, getattr(launch_utils.args, "ckpt_dirs", None) or ())]
        return any("entropack" in name.lower() for folder in folders for _, _, files in os.walk(folder, followlinks=True) for name in files)
    except (ImportError, OSError):
        return False


if not shutil.which("ffmpeg") and not launch.is_installed("imageio-ffmpeg"):
    install("imageio-ffmpeg", "0.6.0", "FFmpeg")
if os.name == "nt" and torch_cuda() and not launch.is_installed("triton"):
    install("triton-windows", "3.8.0.post29", "Triton")
if torch_cuda() in (12, 13) and has_entropack_file():
    if not launch.is_installed("cupy"):
        install(*{12: ("cupy-cuda12x", "13.6.0"), 13: ("cupy-cuda13x", "14.3.0")}[torch_cuda()], "EntroPack")
    if not launch.is_installed("dahuffman"):
        install("dahuffman", "0.4.2", "EntroPack")
    if not launch.is_installed("entropack"):
        install("entropack", "0.1.10", "EntroPack", " --no-deps")  # it asks for a PyTorch of its own
