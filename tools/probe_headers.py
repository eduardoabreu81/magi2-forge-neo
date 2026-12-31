"""Saves the headers of the published files (names, types and shapes, no weights) for tests/test_files.py."""

import gzip
import json
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HUB = "https://huggingface.co/"
REPO = "Alissonerdx/MAGI-2-ComfyUI/resolve/main/"
FILES = ("magi2_qtip_2bit.safetensors", "magi2_qtip_15_mix.safetensors", "magi2_w4a8_int.safetensors",
         "entropack_2b_unified.safetensors", "qwen3.5_27b_w4a8_int.safetensors", "audio_latent_stats.safetensors")
PARTS = "JonathanColetti/MAGI-2-ComfyUI-Turbo/resolve/main/diffusion_models/magi2_lite25/"
FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def fetch(path: str, start: int | None = None, end: int | None = None) -> bytes:
    request = urllib.request.Request(HUB + path, headers={} if start is None else {"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request) as answer:
        return answer.read()


def header(path: str) -> dict:
    size = struct.unpack("<Q", fetch(path, 0, 7))[0]
    data = json.loads(fetch(path, 8, 7 + size))
    metadata = data.pop("__metadata__", {})
    return {"metadata": metadata, "tensors": {k: [v["dtype"], v["shape"]] for k, v in data.items()}}


def save(name: str, result: dict) -> None:
    FIXTURES.mkdir(exist_ok=True)
    target = FIXTURES / name
    target.write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(name, {k: len(v["tensors"]) for k, v in result.items()}, target.stat().st_size, "bytes")


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        save("headers.json.gz", dict(zip(FILES, pool.map(header, [REPO + n for n in FILES]))))
        parts = sorted(set(json.loads(fetch(PARTS + "model.safetensors.index.json"))["weight_map"].values()))
        save("headers_lite25.json.gz", dict(zip(parts, pool.map(header, [PARTS + n for n in parts]))))
