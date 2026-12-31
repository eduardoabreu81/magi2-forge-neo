"""Copies the engine from a checkout of MAGI-2-ComfyUI (alisson-anjos) and points it at Forge Neo.

    python tools/sync_engine.py <checkout>

The files are kept as they are in the nodes, except for the replacements below: the places that ask ComfyUI for memory,
folders or an FFmpeg ask forge_magi2/host.py, and the prompt goes to forge_magi2/text_encoder.py. A replacement that no
longer matches stops the script before anything is written, so an update never loses one silently.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "forge_magi2" / "engine"
SOURCE_URL = "https://github.com/alisson-anjos/MAGI-2-ComfyUI"
NOTE = "# Modified for magi2-forge-neo by tools/sync_engine.py: runs in Forge Neo instead of ComfyUI.\n"

FILES = ("__init__", "attention", "card_memory", "clips", "entropack_kernels", "entropack_ops", "entropack_telemetry",
         "expert_kernels", "gate_budget", "head_stream", "int8_experts", "kept_ram", "kitchen", "local_attention",
         "long_video", "lora", "paths", "pipeline", "pread_safetensors", "progressive_experts", "prompt_format",
         "qwen_w4a8", "refiner", "samplers", "similar_attention", "slab_plan", "small_start", "stream_kernels", "w4a8_ops")
LICENSES = ("LICENSE", "NOTICE")

FOLDERS = ("import folder_paths  # type: ignore", "from ..host import folder_paths")
# file -> (old, new, how many times old must be there)
REPLACEMENTS = {
    "paths.py": [(*FOLDERS, 5)],
    "pipeline.py": [
        (*FOLDERS, 2),
        ("from .qwen_w4a8 import W4A8JointTextEncoder\n", "from ..text_encoder import Magi2TextEncoder\n", 1),
        ("    try:\n        import comfy.model_management as mm  # type: ignore\n\n        return mm\n"
         "    except ImportError:\n        return None\n",
         "    from .. import host\n\n    return host.memory_management()\n", 1),
        ("        tok_dir = find_tokenizer_dir(text_encoder_path, code_dir, tokenizer_override)\n"
         "        encoder = W4A8JointTextEncoder(\n"
         "            qwen_w4a8_path=text_encoder_path,\n"
         "            tokenizer_dir=tok_dir,\n"
         "            device=device,\n"
         "            stream_layers=True,\n"
         "        )\n",
         "        encoder = Magi2TextEncoder(text_encoder_path, device=device)\n", 2),
        ("    encoder = W4A8JointTextEncoder(\n"
         "        qwen_w4a8_path=text_encoder_path, tokenizer_dir=find_tokenizer_dir(text_encoder_path, code_dir, \"\"),\n"
         "        device=device, stream_layers=True,\n"
         "    )\n",
         "    encoder = Magi2TextEncoder(text_encoder_path, device=device)\n", 1),
        ("from .paths import find_audio_stats, find_tokenizer_dir\n", "from .paths import find_audio_stats\n", 1),
        ("        model = Magi2Transformer(cfg.arch_config)\n    model.reset_buffers()\n",
         "        model = Magi2Transformer(cfg.arch_config)\n    experts.fit(model, model_path)\n    model.reset_buffers()\n", 1),
        ("    from .native.config import load_config\n    from .native.transformer import Magi2Transformer\n",
         "    from .. import experts\n    from .native.config import load_config\n    from .native.transformer import Magi2Transformer\n", 1),
    ],
    # these two take the number of experts of one layer for all of them, and a checkpoint may have fewer in some
    "w4a8_ops.py": [
        ("        first = next((i for i, layer in enumerate(self.model.block.layers) if hasattr(layer.mlp, \"moe_mlp\")), None)\n"
         "        if first is None:\n"
         "            return 0\n"
         "        return sum(torch.Size(shape).numel() * torch.empty(0, dtype=dtype).element_size() for _, shape, dtype in self._describe_head((first, 0)))\n",
         "        layers = [i for i, layer in enumerate(self.model.block.layers) if hasattr(layer.mlp, \"moe_mlp\")]\n"
         "        if not layers:\n"
         "            return 0\n"
         "        largest = max(layers, key=lambda i: self.model.block.layers[i].mlp.moe_mlp.num_experts)\n"
         "        return sum(torch.Size(shape).numel() * torch.empty(0, dtype=dtype).element_size() for _, shape, dtype in self._describe_head((largest, 0)))\n", 1),
        ("        self._next_head0_idx = next_idx\n        self._next_head0_range = (0, num_experts)\n",
         "        num_experts = self.model.block.layers[next_idx].mlp.moe_mlp.num_experts\n"
         "        self._next_head0_idx = next_idx\n        self._next_head0_range = (0, num_experts)\n", 1),
    ],
    "native/references.py": [
        ("import imageio_ffmpeg\nimport numpy as np\nfrom PIL import Image, ImageOps\n\n"
         "FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()\n",
         "import numpy as np\nfrom PIL import Image, ImageOps\n\nfrom ...host import ffmpeg\n\nFFMPEG = ffmpeg()\n", 1),
    ],
}
LOG = ("[MAGI2-W4A8]", "[MAGI-2]")


def with_note(text: str) -> str:
    """The note goes after the copyright lines of the file, or on top."""
    lines = text.splitlines(keepends=True)
    at = 0
    while at < len(lines) and lines[at].startswith("#"):
        at += 1
    return "".join([*lines[:at], *(["#\n"] if at else []), NOTE, *([] if at else ["\n"]), *lines[at:]])


def convert(name: str, text: str) -> str:
    before = text
    for old, new, times in REPLACEMENTS.get(name, ()):
        found = text.count(old)
        if found != times:
            sys.exit(f"{name}: expected {times} of this, found {found}. Nothing was written.\n---\n{old}")
        text = text.replace(old, new)
    text = text.replace(*LOG)
    return with_note(text) if text != before else text


def main() -> None:
    checkout = Path(sys.argv[1]).resolve()
    backend = checkout / "backend"
    commit = subprocess.run(["git", "-C", str(checkout), "log", "-1", "--format=%H %cs"], capture_output=True, text=True,
                            check=True).stdout.strip()
    result = {}
    for path in [*(backend / f"{n}.py" for n in FILES), *sorted((backend / "native").glob("*.py"))]:
        name = path.relative_to(backend).as_posix()
        result[name] = convert(name, path.read_text(encoding="utf-8"))
    missing = [n for n in REPLACEMENTS if n not in result]
    if missing:
        sys.exit(f"not in the checkout: {', '.join(missing)}. Nothing was written.")
    for path in [backend / "native" / "magi2.json", *sorted((backend / "native" / "licenses").iterdir())]:
        result[path.relative_to(backend).as_posix()] = path.read_text(encoding="utf-8")
    result["UPSTREAM.md"] = (f"This folder is `backend/` of [MAGI-2-ComfyUI]({SOURCE_URL}) at `{commit.split()[0]}` "
                             f"({commit.split()[1]}), copied by `tools/sync_engine.py`.\n"
                             "Do not edit it by hand: change the replacements in that script and run it again.\n")
    for old in TARGET.rglob("*"):
        if old.is_file() and "__pycache__" not in old.parts and old.relative_to(TARGET).as_posix() not in result:
            old.unlink()
    for name, text in result.items():
        path = TARGET / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    for name in LICENSES:
        (ROOT / name).write_text((checkout / name).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    print(f"{len(result)} files from {commit}")


if __name__ == "__main__":
    main()
