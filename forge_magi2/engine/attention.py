# Modified for magi2-forge by tools/sync_engine.py: runs in Forge Neo instead of ComfyUI.

"""Optional MAGI-2 attention kernels with per-head softmax sinks."""
from contextvars import ContextVar
from functools import wraps
from importlib.util import find_spec

import torch

backend = ContextVar("magi2_attention", default="Default")
# (target video rows, reference rows): the sequence is video, audio, text, references
layout = ContextVar("magi2_attention_layout", default=None)

BLOCK = 64
# part of the key blocks every Spark query block reads exactly
spark_keep = ContextVar("magi2_spark_keep", default=0.2)
# whether the running layer is the last one, where Spark's error is highest
last_layer = ContextVar("magi2_last_layer", default=False)


def dispatch(original):
    @wraps(original)
    def attention(q, k, v, sinks, valid, *args, **kwargs):
        mode = backend.get()
        if mode == "Default" or not valid:
            return original(q, k, v, sinks, valid, *args, **kwargs)
        if mode == "Spark" and last_layer.get():
            mode = "SageAttention" if find_spec("sageattention") else "Flash H8"
        return grouped(q, k, v, sinks, valid, mode)
    return attention


def _sol_attn_available(ck, device: torch.device, dim: int) -> bool:
    avail_fn = getattr(ck, "sol_attn_is_available", None)
    if avail_fn is None:
        return False
    try:
        return bool(avail_fn(device, dim))
    except TypeError:
        return bool(avail_fn(device))


def _spark_order(valid, device):
    """Row order for Spark: audio and text first (kept exact), then the video and the references.
    Returns the source rows and the size of the exact part, counting the sink row in front of it."""
    known = layout.get()
    video, refs = known if known is not None else (valid, 0)
    end = valid - refs
    if not 0 < video <= end:
        video, end = valid, valid
    rows = torch.cat([torch.arange(video, end, device=device), torch.arange(video, device=device),
                      torch.arange(end, valid, device=device)])
    exact = -(-(1 + end - video) // BLOCK) * BLOCK
    return rows, exact


_TOLD = set()


def _tell_once(text: str) -> None:
    if text not in _TOLD:
        _TOLD.add(text)
        print(f"[MAGI-2] {text}", flush=True)


def _efficient(x, keys, values, bias):
    """PyTorch's memory-efficient attention for [H, S, D] heads. The learned sink is one more key without a value: 8 extra
    columns, 1 in every query and a share of the sink logit in that key, give exactly this logit."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    heads, rows, dim = x.shape
    extra, scale = 8, dim**-0.5
    q = x.new_ones(1, heads, rows, dim + extra)
    q[0, ..., :dim] = x
    k = x.new_zeros(1, heads, rows + 1, dim + extra)
    k[0, :, :rows, :dim] = keys
    rest = bias.double() / scale
    for e in range(extra):  # shares, so that BF16 does not round the logit
        share = (rest / (extra - e)).to(x.dtype)
        k[0, :, rows, dim + e] = share
        rest = rest - share.double()
    v = x.new_zeros(1, heads, rows + 1, dim + extra)
    v[0, :, :rows, :dim] = values
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)[0, ..., :dim]


def _by_hand(x, keys, values, bias, rows_at_once=512):
    """The same with plain matrix products, a few rows at a time."""
    out = torch.empty_like(x)
    k, v, sink = keys.float().transpose(-1, -2), values.float(), bias.float()[:, None, None]
    for lo in range(0, x.shape[1], rows_at_once):
        logits = torch.bmm(x[:, lo:lo + rows_at_once].float(), k).mul_(x.shape[-1] ** -0.5)
        top = torch.maximum(logits.amax(-1, keepdim=True), sink)
        weights = logits.sub_(top).exp_()
        total = weights.sum(-1, keepdim=True) + torch.exp(sink - top)
        out[:, lo:lo + rows_at_once] = (torch.bmm(weights, v) / total).to(x.dtype)
    return out


def without_flash(q, k, v, sinks, valid):
    """Exact attention for a PyTorch without FlashAttention, 8 heads at a time, so that it needs little memory."""
    heads = q.shape[1]
    repeat = heads // k.shape[1]
    out = torch.zeros_like(q)
    for lo in range(0, heads, 8):
        hi = min(lo + 8, heads)
        owner = torch.arange(lo, hi, device=q.device) // repeat
        part = (q[:valid, lo:hi].transpose(0, 1), k[:valid, owner].transpose(0, 1), v[:valid, owner].transpose(0, 1), sinks[lo:hi])
        y = None
        if q.is_cuda and "by hand" not in _TOLD:
            try:
                y = _efficient(*part)
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError:
                _TOLD.add("by hand")
        out[:valid, lo:hi] = (_by_hand(*part) if y is None else y).transpose(0, 1)
    if q.is_cuda:
        _tell_once("This PyTorch has no FlashAttention, which is normal on Windows. Using "
                   + ("plain" if "by hand" in _TOLD else "memory-efficient") + " attention: the same result, but slower")
    return out


def grouped(q, k, v, sinks, valid, mode, tau=-4.0):
    """Expand only a small group of KV heads at once. Padding never enters attention."""
    _, heads, dim = q.shape
    repeat = heads // k.shape[1]
    if heads % k.shape[1] or not 0 < valid <= len(q):
        raise ValueError("Invalid MAGI-2 GQA dimensions or valid length")
    if not q.is_cuda:
        raise RuntimeError(f"attention_backend='{mode}' requires CUDA; switch back to Default on CPU.")
    order = None
    if mode in ("Sol Sparse", "Spark"):
        import inspect

        import comfy_kitchen as ck
        if not _sol_attn_available(ck, q.device, dim):
            raise RuntimeError(f"{mode} requires a compatible Comfy Kitchen GPU kernel; switch back to Default or Flash H8.")
        if mode == "Spark":
            if "key_order_from" not in inspect.signature(ck.sol_attn).parameters:
                raise RuntimeError("Spark needs a newer comfy-kitchen (0.2.44 or later); update it or pick another attention_backend.")
            order, exact = _spark_order(valid, q.device)
            if exact + 4 * BLOCK >= valid:  # nothing left to make sparse
                mode = "Flash H8"
    elif mode == "SageAttention":
        try:
            from sageattention import sageattn
        except ImportError as exc:
            raise RuntimeError(
                "SageAttention requires the 'sageattention' package; switch attention_backend back to Default or Flash H8."
            ) from exc

    out = torch.empty_like(q)
    out[valid:].zero_()
    for lo in range(0, heads, 8):
        hi = min(lo + 8, heads)
        x = q[:valid, lo:hi].transpose(0, 1).contiguous()
        def expand(t):
            if repeat == 8:
                head = t[:valid, lo // 8].unsqueeze(0)
                return head if mode == "SageAttention" else head.expand(hi - lo, -1, -1)
            start, stop = lo // repeat, (hi + repeat - 1) // repeat
            block = t[:valid, start:stop].transpose(0, 1).repeat_interleave(repeat, 0)
            offset = lo - start * repeat
            return block[offset:offset + hi - lo]
        keys, values = expand(k), expand(v)
        bias = sinks[lo:hi].float()
        if mode == "Sol Sparse":
            # Each head is a batch item, with one extra zero key/value. Its
            # logit is the learned sink. Always route its entire block exactly.
            logits = x.new_zeros((hi - lo, valid + 1), dtype=torch.float32)
            logits[:, -1] = bias
            def append_sink(t):
                return torch.nn.functional.pad(t, (0, 0, 0, 1)).unsqueeze(2)
            y = ck.sol_attn(x.unsqueeze(2), append_sink(keys), append_sink(values),
                            tau=tau, key_bias=logits, sink_blocks=[valid // 64, valid // 64 + 1])
            y = y.squeeze(2)
        elif mode == "Spark":
            # Spark takes no key bias. One zero key (logit 0, no value) stands for the learned sink, whose logit is
            # close to 0 in every MAGI-2 layer and tiny against the sum over thousands of keys.
            def arrange(t):
                return torch.nn.functional.pad(t.index_select(1, order), (0, 0, 1, 0)).transpose(0, 1)[None].contiguous()
            blocks = [0, exact // BLOCK]
            y = ck.sol_attn(arrange(x), arrange(keys), arrange(values), topk_ratio=spark_keep.get(),
                            sink_blocks=blocks, sink_q=blocks, key_order_from=exact)
            out[order, lo:hi] = y[0, 1:]
            continue
        else:
            args = (x[None], keys[None], values[None])
            if mode == "SageAttention":
                y, lse = sageattn(*(t.contiguous() for t in args), tensor_layout="HND", return_lse=True)
            elif mode == "Flash H8":
                try:
                    y, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(*args, 0., False, False)
                except torch.cuda.OutOfMemoryError:
                    raise
                except RuntimeError:
                    return without_flash(q, k, v, sinks, valid)
            else:
                raise ValueError(f"Unknown attention mode {mode}")
            weight = torch.sigmoid(lse[0].float() - bias[:, None])
            y = y[0].float() * weight[..., None]
        out[:valid, lo:hi].copy_(y.transpose(0, 1))
    return out
