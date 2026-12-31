"""MAGI-2 as Forge Neo's loaded model.

The checkpoint has more than 100 GB and is read from the disk piece by piece while a video is made, so there is nothing
to load: Forge gets a model that only knows where its files are. integration.py runs the engine in place of Forge's
sampling, and the parts Forge expects of a model (UNet, text encoder, VAE) are empty stand-ins.
"""

import contextlib
import functools
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects

from . import files
from .contracts import Magi2Error

# what kind of model is loaded, for the rest of Forge: none of these
FLAGS = ("kontext", "edit", "qwen21", "nunchaku", "klein", "wan", "pid", "anima", "krea2", "moss")
NEEDS_PANEL = "MAGI-2 makes videos only through its own panel in txt2img and img2img, and this script or extension calls the model directly."


class _Predictor:
    """Forge's Zero Terminal SNR option rewrites the sigmas of any model."""

    def __init__(self):
        self.sigmas = torch.linspace(0.001, 1.0, 1000)

    def set_sigmas(self, sigmas):
        self.sigmas = sigmas


class Magi2Engine(ForgeDiffusionEngine):
    def __init__(self, path):
        config = SimpleNamespace(latent_format=None, inpaint_model=lambda: False, model_type=SimpleNamespace(name="FLOW"), ztsnr=False,
                                 huggingface_repo="MAGI-2", unet_config={})
        vae = SimpleNamespace(latent_channels=48, upscale_ratio=16, first_stage_model=None)
        super().__init__(config, {"vae": vae})
        unet = SimpleNamespace(model=SimpleNamespace(predictor=_Predictor(), diffusion_model=torch.nn.Identity()))
        # Forge encodes the prompts of several jobs together, unless something patches the text encoder. The engine reads
        # each prompt by itself, so this stand-in says that it is patched
        clip = SimpleNamespace(patcher=SimpleNamespace(object_patches={"magi2": True}, weight_wrapper_patches={}))
        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()
        self.is_magi2 = True
        self.path = Path(path)
        # the last prompt and its features: a new seed does not read the text encoder again
        self.prompt: tuple | None = None
        self.plain_prompt: list | None = None  # the same prompt as the refiner reads it
        self.references: tuple | None = None  # the last references, as the model sees them
        self._tokenizer = None

    def get_learned_conditioning(self, prompt):
        raise Magi2Error(NEEDS_PANEL)

    def encode_first_stage(self, x, **kwargs):
        raise Magi2Error(NEEDS_PANEL)

    def decode_first_stage(self, x):
        raise Magi2Error(NEEDS_PANEL)

    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        from .text_encoder import MAX_PROMPT_TOKENS

        if self._tokenizer is None:
            from . import tokenizer

            self._tokenizer = tokenizer.build()
        return len(self._tokenizer.encode(prompt, add_special_tokens=False).ids), MAX_PROMPT_TOKENS


def _skip_hash(path) -> None:
    """Forge reads the whole file once for its hash: minutes of a fast SSD for this one, and nothing here needs it."""
    from modules import sd_models

    info = sd_models.model_data.forge_loading_parameters.get("checkpoint_info")
    if info is not None and os.path.abspath(info.filename) == os.path.abspath(path):
        info.calculate_shorthash = lambda: info.shorthash


def load(path) -> Magi2Engine:
    files.check_experts(path)
    dynamic_args.reset()
    for flag in FLAGS:
        setattr(dynamic_args, flag, False)
    _skip_hash(path)
    source = files.source(path)
    print(f"[MAGI-2] {source.name}: read from the disk while a video is made")
    return Magi2Engine(source)


def one_entry_per_model() -> None:
    """Forge lists every file. Of a MAGI-2 in several parts only the first stays, under the name of its folder where Forge
    shows a short one. The other parts can still be found by name, and mean the same model."""
    from modules import sd_models

    seen = set()
    with getattr(sd_models, "checkpoints_lock", None) or contextlib.nullcontext():
        for title, info in sorted(sd_models.checkpoints_list.items(), key=lambda entry: entry[1].filename):
            if not files.weight_map(info.filename) or not files.is_magi2(info.filename):
                continue
            folder = files.source(info.filename)
            if folder in seen:
                del sd_models.checkpoints_list[title]
                continue
            seen.add(folder)
            info.name_for_extra = info.short_title = folder.name
            sd_models.checkpoint_aliases.setdefault(folder.name, info)


_applied = False


def apply() -> None:
    """Forge's loader hands MAGI-2 checkpoints over and does everything else as before."""
    global _applied
    if _applied:
        return
    from backend import loader
    from modules import sd_models

    original = sd_models.forge_loader

    @functools.wraps(original)
    def forge_loader(sd, additional_state_dicts=None):
        if files.is_magi2(sd):
            return load(sd)
        return original(sd, additional_state_dicts=additional_state_dicts)

    list_models = sd_models.list_models

    @functools.wraps(list_models)
    def list_checkpoints():
        list_models()
        one_entry_per_model()

    sd_models.forge_loader = loader.forge_loader = forge_loader
    sd_models.list_models = list_checkpoints
    one_entry_per_model()  # Forge made its first list before it loaded the extensions
    _applied = True
