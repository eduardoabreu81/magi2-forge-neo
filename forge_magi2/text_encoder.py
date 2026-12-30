"""The MAGI-2 prompt encoder: Qwen3.5-27B on Forge Neo's own Qwen3.5 code, one layer at a time on the card.

The ComfyUI nodes run Qwen3.5-27B through transformers 5.17 or newer, and Forge Neo ships an older version. Forge Neo
has the Qwen3.5 architecture itself (the 9B, for PAN 2 and others), so only the sizes change here. The weights are read
by the engine's own reader: qwen3.5_27b_w4a8_int.safetensors, about 250 MB on the card per layer.

MAGI-2 reads the prompt in one user turn, after a fixed text about the references, and is conditioned on
hidden_states[-3] of the prompt's tokens. That is the output of layer 61: the last two of the 64 layers and the final
norm have no effect on it and are not run.
"""

from __future__ import annotations

import gc
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .engine.native.text_encoder import (
    FEATURE_DIM,
    FEATURE_LAYER,
    MAX_PROMPT_TOKENS,
    RULES,
    USER_PROMPT_LABEL,
)
from .engine.pread_safetensors import PreadSafetensors
from .engine.qwen_w4a8 import W4A8JointTextEncoder

PREFIX = f"<|im_start|>user\n{RULES}{USER_PROMPT_LABEL}"
SUFFIX = "<|im_end|>\n"
NUM_LAYERS = FEATURE_LAYER + 1
KEYS = "model.language_model."


CJK = re.compile("([\u1100-\u11ff\u2e80-\ua4cf\ua840-\ud7af\uf900-\ufaff\ufe30-\ufe4f\uff65-\uffdc\U00020000-\U0002ffff])")


def config_27b(num_layers: int = NUM_LAYERS):
    """Forge Neo's Qwen3.5 settings with the sizes of the 27B."""
    from backend.nn.llm import llama

    @dataclass
    class Qwen35_27BConfig(llama.Qwen35_9BConfig):
        hidden_size: int = FEATURE_DIM
        intermediate_size: int = 17408
        num_hidden_layers: int = num_layers
        num_attention_heads: int = 24
        linear_num_value_heads: int = 48
        layer_types: list = field(default_factory=lambda: llama._qwen35_layer_types(num_layers))
        final_norm: bool = False

    return Qwen35_27BConfig()


def build_model(config=None):
    """Forge Neo's Qwen3.5 text model without weights: every layer reads its own when it runs."""
    from backend.nn.llm import llama
    from backend.operations import using_forge_operations

    with using_forge_operations(device=torch.device("meta"), dtype=torch.bfloat16):
        return llama.Qwen35Transformer(config or config_27b()).eval().requires_grad_(False)


def prompt_ids(tokenizer, prompt: str) -> tuple[list[int], int]:
    """The ids of the whole message and the index of the first prompt token. The line break before the prompt and the
    prompt itself are tokenized apart, as MAGI-2 expects."""
    def ids(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False).ids

    head = ids(PREFIX) + ids("\n")
    body = ids(prompt)
    if len(body) > MAX_PROMPT_TOKENS:
        raise ValueError(f"MAGI-2 reads at most {MAX_PROMPT_TOKENS} prompt tokens, and this prompt has {len(body)}")
    return head + body + ids(SUFFIX), len(head)


def plain_ids(tokenizer, prompt: str) -> list[int]:
    """The prompt alone, as the refiner reads it: no chat message around it, and every CJK character apart."""
    return [i for part in CJK.split(prompt) if part for i in tokenizer.encode(part, add_special_tokens=False).ids]


class Magi2TextEncoder(W4A8JointTextEncoder):
    """Takes the place of the nodes' W4A8JointTextEncoder in the engine: the same reading and unpacking of the weights,
    on Forge Neo's model."""

    def __init__(self, path: str | Path, device: torch.device | str, tokenizer=None, config=None) -> None:
        from . import tokenizer as qwen_tokenizer

        self.device = torch.device(device)
        self.tokenizer = tokenizer or qwen_tokenizer.build()
        self.reader = PreadSafetensors(path)
        self.model = build_model(config)

        self._saved_forwards: dict = {}
        self._hooks: list = []
        self._markers: dict[str, dict] = {}
        keys: dict[int, list[str]] = {i: [] for i in range(len(self.model.layers))}
        for key in self.reader.keys():
            if not key.startswith(f"{KEYS}layers."):
                continue
            index = int(key.split(".")[3])
            if index not in keys:
                continue
            keys[index].append(key)
            if key.endswith(".comfy_quant"):
                prefix = key.removesuffix(".comfy_quant")
                self._markers[prefix] = self.reader.read_quant_marker(prefix) or {}
        missing = [i for i, found in keys.items() if not found]
        embedding = f"{KEYS}embed_tokens.weight"
        if missing or embedding not in self.reader or self.reader.tensor_info(embedding)["shape"][1] != self.model.config.hidden_size:
            self.reader.close()
            raise ValueError(f"{Path(path).name} is not the Qwen3.5-27B text encoder that MAGI-2 needs")

        # the embedding table (1.3 GB) stays in RAM: a prompt needs a few rows of it
        self._emb_w = self.reader.read_tensor(embedding, "cpu")
        self._emb_s = self.reader.read_tensor(f"{embedding}_scale", "cpu") if f"{embedding}_scale" in self.reader else None
        for index, layer in enumerate(self.model.layers):
            self._stream(layer, index, keys[index])

    def _stream(self, layer: torch.nn.Module, index: int, keys: list[str]) -> None:
        def load(module, args, kwargs):
            self._saved_forwards[index] = self._load_submodule_keys(module, f"{KEYS}layers.{index}.", keys, index)

        def unload(module, args, output):
            self._restore_and_clear(module, self._saved_forwards.pop(index, {}))

        self._hooks += [layer.register_forward_pre_hook(load, with_kwargs=True), layer.register_forward_hook(unload)]

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        rows = self._emb_w[ids].float()
        if self._emb_s is not None:
            rows = rows * self._emb_s[ids].float()
        return rows.to(device=self.device, dtype=torch.bfloat16)

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._saved_forwards.clear()
        self._emb_w = self._emb_s = None
        self.reader.close()
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def encode(self, prompt: str, groups: list[dict]) -> torch.Tensor:
        """[L, 5120] bf16 features of the prompt's tokens, on the CPU."""
        if groups:
            raise NotImplementedError("MAGI-2 references are not supported yet")
        return self._features(*prompt_ids(self.tokenizer, prompt))

    @torch.inference_mode()
    def encode_plain(self, prompt: str) -> torch.Tensor:
        """The same features, for the refiner."""
        ids = plain_ids(self.tokenizer, prompt)
        if not ids:
            raise ValueError("the prompt is empty")
        return self._features(ids, 0)

    def _features(self, ids: list[int], start: int) -> torch.Tensor:
        embeds = self._embed(torch.tensor([ids], dtype=torch.long))
        hidden, _ = self.model(None, embeds=embeds)
        feature = hidden[0, start:].to(device="cpu", dtype=torch.bfloat16)
        if not torch.isfinite(feature).all():
            raise ValueError("the text encoder returned values that are not finite")
        return feature
