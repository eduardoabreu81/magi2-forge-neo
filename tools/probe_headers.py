"""Saves the headers of the published files (names, types and shapes, no weights) for tests/test_files.py."""

import gzip
import json
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/"
FILES = ("magi2_qtip_2bit.safetensors", "magi2_qtip_15_mix.safetensors", "magi2_w4a8_int.safetensors",
         "qwen3.5_27b_w4a8_int.safetensors", "audio_latent_stats.safetensors")
TARGET = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "headers.json.gz"


def header(name: str) -> dict:
    def read(start, end):
        request = urllib.request.Request(REPO + name, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request) as answer:
            return answer.read()

    size = struct.unpack("<Q", read(0, 7))[0]
    data = json.loads(read(8, 7 + size))
    metadata = data.pop("__metadata__", {})
    return {"metadata": metadata, "tensors": {k: [v["dtype"], v["shape"]] for k, v in data.items()}}


if __name__ == "__main__":
    with ThreadPoolExecutor(len(FILES)) as pool:
        result = dict(zip(FILES, pool.map(header, FILES)))
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print({k: len(v["tensors"]) for k, v in result.items()}, TARGET.stat().st_size, "bytes")
