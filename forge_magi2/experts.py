"""Checkpoints with fewer experts than MAGI-2 was made with, and not as many in every layer.

Video Model Compressor (github.com/JonathanColetti/Video-Model-Compressor) removes the experts that are used least. The
engine asks every layer how many it has, so the empty model only has to be built with the numbers of the file.
"""

import torch

from .contracts import Magi2Error


def fit(model, path) -> None:
    """Gives every layer of the empty model as many experts per head as the checkpoint has. Reads only headers."""
    from .engine.pread_safetensors import PreadSafetensors

    with PreadSafetensors(path, direct_io=False) as reader:
        for i, layer in enumerate(model.block.layers):
            moe = getattr(layer.mlp, "moe_mlp", None)
            name = f"block.layers.{i}.mlp.moe_mlp.router.expert_bias"
            if moe is None or name not in reader:
                continue
            total = reader.tensor_info(name)["shape"][0]
            count, rest = divmod(total, moe.padded_heads)
            if rest or not count:
                raise Magi2Error(f"Layer {i} of this checkpoint has {total} experts, which do not split into {moe.padded_heads} heads.")
            if count != moe.num_experts:
                _resize(moe, count)


def _resize(moe, count: int) -> None:
    for owner, name in ((moe.router, "weight"), (moe.router, "expert_bias"), (moe, "W_gate_up"), (moe, "W_down")):
        old = getattr(owner, name)
        new = old.new_empty((old.shape[0] // moe.num_experts * count, *old.shape[1:]))
        setattr(owner, name, torch.nn.Parameter(new) if isinstance(old, torch.nn.Parameter) else new)
    moe.num_experts = count
