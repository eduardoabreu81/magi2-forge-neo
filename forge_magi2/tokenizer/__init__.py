"""The Qwen3.5-27B tokenizer, rebuilt from what Forge Neo already ships.

Its vocabulary and merges are the ones Forge Neo keeps for MOSS-Image. qwen35_skeleton.json is the tokenizer.json of
Qwen/Qwen3.5-27B (Apache License 2.0, Copyright 2026 Alibaba Cloud) without those two parts: a few KB instead of 13 MB.
"""

import json
import os

SKELETON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen35_skeleton.json")
VOCABULARY = ("OpenMOSS-Team", "MOSS-Image-SFT", "tokenizer")


def forge_vocabulary_dir() -> str:
    from backend import loader

    return os.path.join(loader.HF, *VOCABULARY)


def build(vocabulary_dir: str | None = None):
    """A tokenizers.Tokenizer equal to the released one."""
    from tokenizers import Tokenizer

    vocabulary_dir = vocabulary_dir or forge_vocabulary_dir()
    with open(SKELETON, encoding="utf-8") as f:
        data = json.load(f)
    with open(os.path.join(vocabulary_dir, "vocab.json"), encoding="utf-8") as f:
        data["model"]["vocab"] = json.load(f)
    with open(os.path.join(vocabulary_dir, "merges.txt"), encoding="utf-8") as f:
        data["model"]["merges"] = [line.split(" ") for line in f.read().split("\n") if line and not line.startswith("#version")]
    return Tokenizer.from_str(json.dumps(data))
