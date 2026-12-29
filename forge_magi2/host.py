"""What the engine needs from the program it runs in: memory, folders, FFmpeg and the Interrupt button.

The engine (forge_magi2/engine) comes from a set of ComfyUI nodes. tools/sync_engine.py points the few places where it
asked ComfyUI for something at this module, which answers with Forge Neo's own functions. Outside of Forge Neo (the CPU
tests) it falls back to plain PyTorch.
"""

import os
import shutil
import tempfile

import torch


class Interrupted(Exception):
    """The user pressed Interrupt or Skip."""


class _Memory:
    """The functions of ComfyUI's model_management that the engine calls, on Forge Neo's memory_management."""

    def __init__(self, backend):
        self.backend = backend

    def get_torch_device(self) -> torch.device:
        return self.backend.get_torch_device()

    def unload_all_models(self) -> None:
        self.backend.unload_all_models()

    def soft_empty_cache(self) -> None:
        self.backend.soft_empty_cache()

    def get_free_memory(self, device: torch.device) -> int:
        return self.backend.get_free_memory(device)

    @staticmethod
    def throw_exception_if_processing_interrupted() -> None:
        from modules import shared

        state = getattr(shared, "state", None)  # None while Forge Neo is still starting
        if state is None:
            return
        if state.interrupted or state.skipped or getattr(state, "stopping_generation", False):
            raise Interrupted("MAGI-2 was interrupted")


def memory_management() -> "_Memory | None":
    try:
        from backend import memory_management as backend
    except ImportError:
        return None
    return _Memory(backend)


class _FolderPaths:
    """The part of ComfyUI's folder_paths that the engine uses, on Forge Neo's model folders. MAGI-2 files may also sit
    together in models/magi2, as in the ComfyUI nodes."""

    supported_pt_extensions = {".safetensors", ".pt", ".pth", ".ckpt"}
    # ComfyUI's category -> the subfolder of models, the launch option that adds folders
    CATEGORIES = {
        "diffusion_models": ("Stable-diffusion", "ckpt_dirs"),
        "checkpoints": ("Stable-diffusion", "ckpt_dirs"),
        "text_encoders": ("text_encoder", "text_encoder_dirs"),
        "clip": ("text_encoder", "text_encoder_dirs"),
        "vae": ("VAE", "vae_dirs"),
        "vae_approx": ("VAE-approx", None),
        "loras": ("Lora", "lora_dirs"),
        "magi2": ("magi2", None),
    }

    @property
    def models_dir(self) -> str:
        from modules import paths

        return paths.models_path

    @property
    def folder_names_and_paths(self) -> dict:
        return {name: (self.get_folder_paths(name), self.supported_pt_extensions) for name in self.CATEGORIES}

    def get_folder_paths(self, category: str) -> list[str]:
        from modules import shared

        subfolder, option = self.CATEGORIES[category]
        extra = getattr(shared.cmd_opts, option, None) if option else None
        return [os.path.join(self.models_dir, subfolder), *(str(p) for p in extra or ())]

    def get_filename_list(self, category: str) -> list[str]:
        names = []
        for root in self.get_folder_paths(category):
            for folder, _, files in os.walk(root):
                names += [os.path.relpath(os.path.join(folder, f), root) for f in files
                          if os.path.splitext(f)[1].lower() in self.supported_pt_extensions]
        return sorted(dict.fromkeys(names), key=str.casefold)

    def get_full_path(self, category: str, name: str) -> str | None:
        for root in self.get_folder_paths(category):
            path = os.path.join(root, name)
            if os.path.isfile(path):
                return path
        return None

    @staticmethod
    def get_temp_directory() -> str:
        return tempfile.gettempdir()

    @staticmethod
    def get_output_directory() -> str:
        from modules import paths

        return os.path.join(paths.data_path, "output")


folder_paths = _FolderPaths()


def ffmpeg() -> str:
    """The FFmpeg on the PATH, or the one that imageio-ffmpeg brings. Its bare name if there is neither: only the
    reference videos and sounds need it, so the error belongs to the moment it is run."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return "ffmpeg"
