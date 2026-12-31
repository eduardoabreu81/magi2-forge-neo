"""Recognizes a MAGI-2 checkpoint by its header and finds the files that go with it."""

import functools
import importlib.util
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .contracts import Magi2Error
from .engine import paths

MARKERS = ("pre_adapter.video_embedder.weight", "pre_adapter.audio_embedder.weight", "block.layers.0.attention.q_norm.weight")
ENTROPACK = ".ep_slab_"
ENTROPACK_PACKAGES = ("entropack", "dahuffman", "cupy")  # installed by install.py
EXPERTS = ".mlp.moe_mlp.W_down"
PART = re.compile(r"-\d{5}-of-\d{5}\.safetensors$", re.IGNORECASE)
INDEX = "model.safetensors.index.json"

TEXT_ENCODER = "qwen3.5_27b_w4a8_int.safetensors"
VIDEO_DECODER = "turbo_vae"
SOUND_DECODER = "ear_vae"
IMAGE_ENCODER = "Wan2.2_VAE.pth"
SOUND_STATS = "audio_latent_stats.safetensors"
REFINER = "magi2_refiner"
REFINER_LORA = "refiner_w1t7_1step_r128/adapters.pt"


@functools.lru_cache(maxsize=512)
def _names(path: str, size: int, mtime: float) -> frozenset:
    with open(path, "rb") as file:
        length = int.from_bytes(file.read(8), "little")
        if not 2 < length < min(size, 100_000_000):
            return frozenset()
        return frozenset(json.loads(file.read(length)))


@functools.lru_cache(maxsize=32)
def _weight_map(index: str, size: int, mtime: float) -> dict[str, str]:
    found = json.loads(Path(index).read_text(encoding="utf-8")).get("weight_map")
    return found if isinstance(found, dict) else {}


def weight_map(path) -> dict[str, str]:
    """Tensor -> file, when the path is one part of a model in several files. Else empty."""
    path = Path(path)
    if not PART.search(path.name):
        return {}
    index = path.parent / INDEX
    try:
        stat = os.stat(index)
        found = _weight_map(str(index), stat.st_size, stat.st_mtime)
    except (OSError, ValueError, AttributeError):
        return {}
    return found if path.name in found.values() else {}


def tensor_names(path) -> frozenset | dict:
    """Of the whole model, also when the path is only one part of it. Reads only the header."""
    found = weight_map(path)
    if found:
        return found
    stat = os.stat(path)
    return _names(str(path), stat.st_size, stat.st_mtime)


def is_magi2(path) -> bool:
    """Reads only the header: the file has more than 100 GB."""
    path = str(path)
    if not path.lower().endswith(".safetensors"):
        return False
    try:
        names = tensor_names(path)
    except (OSError, ValueError):
        return False
    # a part without its list is recognized too, for check_experts to say what is missing
    enough = any if PART.search(path) and not weight_map(path) else all
    return enough(marker in names for marker in MARKERS)


def source(path) -> Path:
    """What the engine opens: the folder of a model in several files, else the file."""
    return Path(path).parent if weight_map(path) else Path(path)


def check_parts(path) -> None:
    path = Path(path)
    if not PART.search(path.name):
        return
    found = weight_map(path)
    if not found:
        raise Magi2Error(f"{path.name} is one part of a model. Put {INDEX} from the same download into the folder {path.parent.name}.")
    parts = sorted(set(found.values()))
    missing = [name for name in parts if not (path.parent / name).is_file()]
    if missing:
        more = f" and {len(missing) - 3} more" if len(missing) > 3 else ""
        raise Magi2Error(f"{len(missing)} of the {len(parts)} parts are missing in the folder {path.parent.name}: {', '.join(missing[:3])}{more}.")


def check_experts(path) -> None:
    check_parts(path)
    names = tensor_names(path)
    if any(ENTROPACK in name for name in names):
        if weight_map(path):
            raise Magi2Error("EntroPack checkpoints in several parts are not supported. Use a file with unified in its name, such as "
                             "entropack_2b_unified.safetensors.")
        check_entropack(Path(path).name)
        return
    if not any(EXPERTS in name for name in names):
        raise Magi2Error(f"{Path(path).name} has no experts inside: they come in separate files, which this extension does not read. "
                         "Use magi2_qtip_2bit, magi2_qtip_15_mix or magi2_w4a8_int.")


def check_entropack(name: str) -> None:
    import torch

    if not torch.version.cuda:
        raise Magi2Error(f"{name} is an EntroPack file, which only an NVIDIA card can unpack. "
                         "Use magi2_qtip_2bit, magi2_qtip_15_mix or magi2_w4a8_int.")
    missing = [p for p in ENTROPACK_PACKAGES if importlib.util.find_spec(p) is None]
    if missing:
        raise Magi2Error(f"{name} is an EntroPack file and needs the Python packages {', '.join(missing)}. Restart Forge Neo: "
                         "they are installed at startup when a file with entropack in its name is in the checkpoint folder.")


@dataclass(frozen=True)
class Components:
    text_encoder: Path | None
    video_decoder: Path | None
    sound_decoder: Path | None
    sound_stats: Path | None
    image_encoder: Path | None

    LABELS = {
        "text_encoder": ("Text encoder", TEXT_ENCODER),
        "video_decoder": ("Video decoder", f"{VIDEO_DECODER}/ (config.json and model.safetensors)"),
        "sound_decoder": ("Sound decoder", f"{SOUND_DECODER}/pretrained_weight/ear_vae_44k.pyt"),
        "sound_stats": ("Sound statistics", SOUND_STATS),
        "image_encoder": ("Image encoder, for img2img and references", IMAGE_ENCODER),
    }

    def missing(self, first_frame: bool) -> list[str]:
        needed = [n for n in self.LABELS if first_frame or n != "image_encoder"]
        return [self.LABELS[n][1] for n in needed if getattr(self, n) is None]

    def require(self, first_frame: bool) -> "Components":
        missing = self.missing(first_frame)
        if missing:
            raise Magi2Error(f"MAGI-2 needs these files in models/magi2: {', '.join(missing)}.")
        return self


def _is_turbo(folder: Path) -> bool:
    # other decoders also come as a folder with these two files
    try:
        return "decoder_is_dw_conv" in json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False


def _preferred(found: dict[str, Path], name: str) -> Path | None:
    return found.get(name) or next(iter(found.values()), None)


def find_components(checkpoint, selected=()) -> Components:
    """selected: the files of VAE / Text Encoder. A Qwen3.5-27B there is used; the rest is found by name."""
    text = next((Path(p) for p in selected if "qwen" in Path(p).name.lower() and "27b" in Path(p).name.lower()), None)
    if text is None:
        try:
            text = paths.resolve_asset("text_encoder", "auto")
        except FileNotFoundError:
            pass
    if text is not None and not text.is_file():
        text = None  # the unquantized encoder, in parts, needs a newer transformers than Forge Neo has
    turbo = {n: p for n, p in paths.discover_models("video_decoder").items() if _is_turbo(p)}
    ear = {n: p for n, p in paths.discover_models("audio_decoder").items() if p.is_dir()}
    wan = {n: p for n, p in paths.discover_models("vae").items() if "wan2.2" in n.lower()}
    try:
        stats = paths.find_audio_stats(Path(checkpoint), paths.find_magi2_code_dir())
    except FileNotFoundError:
        stats = None
    return Components(text, _preferred(turbo, VIDEO_DECODER), _preferred(ear, SOUND_DECODER), stats, _preferred(wan, IMAGE_ENCODER))


def find_refiner() -> tuple[Path | None, Path | None]:
    """The refiner of MAGI-2 Preview and the LoRA that lets it work in one step, by the names they were published with."""
    from .engine import refiner

    found = refiner._found()
    model = next((p for n, p in found.items() if not refiner._is_adapter(n) and p.name == REFINER), None)
    lora = next((p for n, p in found.items() if n.endswith(REFINER_LORA)), None)
    return model, lora


def require_refiner() -> tuple[Path, Path]:
    model, lora = find_refiner()
    if model is None or lora is None:
        missing = [n for n, p in ((f"{REFINER}/", model), (REFINER_LORA, lora)) if p is None]
        raise Magi2Error(f"The refiner needs these files in models/magi2: {', '.join(missing)}. Download them or turn Refine off.")
    return model, lora


def lora_path(name: str) -> Path:
    """The file of <lora:name:1>, from Forge's own list, else from the LoRA folders and models/magi2/loras."""
    import sys

    networks = sys.modules.get("networks")
    for table in ("available_networks", "available_network_aliases"):
        found = getattr(networks, table, {}).get(name)
        if found is not None:
            return Path(found.filename)
    for file, path in paths.discover_models("lora").items():
        if Path(file).stem == name:
            return path
    from .host import folder_paths

    for file in folder_paths.get_filename_list("loras"):
        if Path(file).stem == name:
            return Path(folder_paths.get_full_path("loras", file))
    raise Magi2Error(f"The LoRA {name} was not found. Refresh the Lora tab.")
