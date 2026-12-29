"""Very long or large videos: the state of the model (24,576 numbers per token) waits in RAM, not on the card.

A 20 s video at 1280x720 has 227,000 tokens and a state of 10.4 GB. Its calculations already run in small parts, so
each part can visit the card for a moment. The attention does the same with its own large copies."""

from __future__ import annotations

import torch
from torch import Tensor

PART = 4096  # rows on the card at a time
GB_PER_1000_TOKENS = 0.08  # on the card, with 2.5 more; measured: 19.1 GiB for 233,000 tokens


def segments(sizes, part: int = PART):
    """(first row, last row, sizes of this part) in modality order, never across two modalities."""
    start = 0
    for m, size in enumerate(sizes):
        for lo in range(0, size, part):
            hi = min(lo + part, size)
            yield start + lo, start + hi, [hi - lo if k == m else 0 for k in range(len(sizes))]
        start += size


def attention_forward(self, x: Tensor, rope: Tensor, ctx) -> Tensor:
    """``Attention.forward`` without full-length FP32 copies. ``x`` is written over: nobody needs it afterwards."""
    from .native import transformer as T

    rows, H, G, D = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
    gate = x.new_empty(rows, H, dtype=torch.float32)
    q = x.new_empty(rows, H, D)
    k, v = x.new_empty(rows, G, D), x.new_empty(rows, G, D)
    for lo, hi, sizes in segments(ctx.sizes):
        part = self.pre_norm(x[lo:hi], sizes)
        gate[lo:hi] = torch.sigmoid(self.linear_g(part.float(), sizes)).float()
        pq, pk, pv = self.linear_qkv(part, sizes).split([self.q_size, self.kv_size, self.kv_size], dim=1)
        at = ctx.perm[lo:hi]  # the place of these rows in the sequence
        q[at] = T.apply_rope(self.q_norm(pq.reshape(-1, H, D), sizes), rope[at]).to(q.dtype)
        k[at] = T.apply_rope(self.k_norm(pk.reshape(-1, G, D), sizes), rope[at]).to(k.dtype)
        v[at] = pv.reshape(-1, G, D).to(v.dtype)
    out = T.attention_with_sinks(q, k, v, self.sinks, ctx.valid)
    del q, k, v
    for lo, hi, sizes in segments(ctx.sizes):
        part = (out[ctx.perm[lo:hi]].float() * gate[lo:hi, :, None]).flatten(1).bfloat16()
        x[lo:hi] = self.linear_proj(part, sizes)
    return x


def norm_forward(self, x: Tensor, sizes) -> Tensor:
    """``RMSNorm.forward`` in parts: the FP32 copies of a whole long video do not fit."""
    from .native.transformer import rms_norm

    out = torch.empty_like(x, dtype=self.out_dtype or x.dtype)
    for lo, hi, part in segments(sizes):
        out[lo:hi] = rms_norm(x[lo:hi], self.weight, part, self.eps, out.dtype)
    return out


def route(self, x: Tensor) -> tuple[Tensor, Tensor]:
    """``MultiHeadMoE._route`` in parts."""
    from .native.transformer import MultiHeadMoE

    parts = [MultiHeadMoE._route(self, x[lo:lo + PART]) for lo in range(0, x.shape[0], PART)]
    return torch.cat([p for p, _ in parts], dim=1), torch.cat([i for _, i in parts], dim=1)


@torch.no_grad()
def model_forward(self, buffer, x, text, coords, modality, time_features, valid) -> Tensor:
    """``Magi2Transformer.forward`` with the state in ``buffer(rows, width)``, a tensor in RAM."""
    from .native.transformer import TEXT, ForwardContext

    rope = self.pre_adapter.rope(coords)
    ctx = ForwardContext(modality, valid)
    state = buffer(x.shape[0], self.pre_adapter.width)
    is_text = modality == TEXT
    text_row = is_text.long().cumsum(0) - 1
    for lo, hi, _ in segments(ctx.sizes):
        at = ctx.perm[lo:hi]
        part = self.pre_adapter(x[at], text[text_row[at][is_text[at]]], modality[at])
        part[:, : time_features.shape[-1]] = time_features[at].to(part.dtype)
        state[lo:hi].copy_(part)
    for layer in self.block.layers:
        state = layer(state, rope, ctx)
    out = None
    for lo, hi, _ in segments(ctx.sizes):
        at = ctx.perm[lo:hi]
        part = self.post_adapter(state[lo:hi].to(x.device), modality[at])
        out = part.new_zeros(x.shape[0], part.shape[1]) if out is None else out
        out[at] = part
    return out


def enable(model):
    """Give the attention of ``model`` the function above and return the forward to use."""
    import types

    from .pread_safetensors import alloc_exact_pinned

    kept: dict = {}

    def buffer(rows: int, width: int) -> Tensor:
        if kept.get("shape") != (rows, width):
            kept.clear()
            kept.update(shape=(rows, width), state=alloc_exact_pinned((rows, width), torch.bfloat16))
        return kept["state"]

    for layer in model.block.layers:
        layer.attention.forward = types.MethodType(attention_forward, layer.attention)
        layer.mlp.pre_norm.forward = types.MethodType(norm_forward, layer.mlp.pre_norm)
        if hasattr(layer.mlp, "moe_mlp"):
            layer.mlp.moe_mlp._route = types.MethodType(route, layer.mlp.moe_mlp)
    return lambda *a, **k: model_forward(model, buffer, *a, **k)
