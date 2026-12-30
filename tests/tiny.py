"""Tiny MAGI-2 models with random weights, in the formats of the published files, and one run through every stage.

The same code runs on the original nodes (tools/make_reference.py) and on this extension (test_engine.py): only the
package it is given changes. The weights come from seeded generators, so both sides build the same files.
"""

import contextlib
import functools
import importlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

HIDDEN, STREAMS, TEXT_DIM = 256, 4, 256
ARCH = {
    "num_layers": 4, "hidden_size": HIDDEN, "head_dim": 64, "num_heads_q": 4, "num_heads_kv": 2, "video_in_channels": 48,
    "audio_in_channels": 64, "text_in_channels": TEXT_DIM, "intermediate_size": 512, "mm_layers": [0, 3],
    "use_multimodal_rope": True, "mhc_config": {"num_stream": STREAMS},
    "moe_config": {"num_experts": 8, "top_k": 2, "route_scale": 5.16, "num_heads": 2, "moe_layers": [1, 2],
                   "expert_intermediate_size": 256, "shared_expert_intermediate_size": 256,
                   "modality_specific_expert_intermediate_size": 256, "split_merge_intermediate_size": 512},
}
W4A8 = {"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256}
QTIP = {"format": "qtip_tcq_2bit", "group_size": 64, "convrot_groupsize": 256}
WIDTH, HEIGHT, SECONDS, FPS, STEPS = 64, 48, 0.72, 12.5, 3
QWEN = {"hidden_size": 256, "intermediate_size": 512, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 256,
        "linear_num_key_heads": 2, "linear_num_value_heads": 6, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "vocab_size": 997}
QWEN_LAYERS = 8  # the file has two more layers than the encoder needs, like the real one
PROMPT = "A potter lifts a wet bowl off the wheel. Rain ticks on the tin roof."
TURBO = {"decoder_block_out_channels": [16, 16, 32, 32], "decoder_causal": False, "latent_channels": 48,
         "decoder_layers_per_block": [1, 1, 1, 1, 1], "out_channels": 3, "patch_size": 2, "patch_size_t": 1,
         "resnet_norm_eps": 1e-06, "decoder_spatio_temporal_scaling": [False, True, True, True],
         "decoder_spatio_only": [False, True, False, False], "decoder_is_dw_conv": [False] * 5, "decoder_dw_kernel_size": 5,
         "spatial_compression_ratio": 16, "temporal_compression_ratio": 4, "first_chunk_size": 7, "step_size": 7,
         "use_unpatchify": True}


def _marker(value: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(value).encode()), dtype=torch.uint8)


def w4a8(prefix: str, rows: int, columns: int, gen: torch.Generator) -> dict:
    return {
        f"{prefix}.weight": torch.randint(-128, 128, (rows, columns // 2), dtype=torch.int8, generator=gen),
        f"{prefix}.weight_s_rel": (0.5 + torch.rand(rows, columns // 16, generator=gen)).to(torch.float8_e4m3fn),
        f"{prefix}.weight_s_channel": (0.5 + torch.rand(rows, generator=gen)) / columns**0.5,
        f"{prefix}.weight_codebook": torch.randn(16, generator=gen).sort().values,
        f"{prefix}.comfy_quant": _marker(W4A8),
    }


def qtip(prefix: str, experts: int, rows: int, columns: int, gen: torch.Generator) -> dict:
    return {
        f"{prefix}.weight": torch.randint(0, 256, (experts, rows, columns // 4), dtype=torch.uint8, generator=gen),
        f"{prefix}.weight_s_rel": (0.5 + torch.rand(experts, rows, columns // 64, generator=gen)).to(torch.float8_e4m3fn),
        f"{prefix}.weight_s_channel": (0.5 + torch.rand(experts, rows, generator=gen)) / columns**0.5,
        f"{prefix}.weight_codebook_qtip": torch.randn(1024, 2, generator=gen),
        f"{prefix}.comfy_quant": _marker(QTIP),
    }


def _random_like(state: dict, gen: torch.Generator, scale: float = 0.05) -> dict:
    return {k: (torch.randn(v.shape, generator=gen) * scale + (1.0 if v.ndim == 1 and k.endswith("weight") else 0.0)).to(v.dtype)
            for k, v in state.items()}


def transformer_file(package: str, path: Path) -> None:
    config = importlib.import_module(f"{package}.native.config")
    transformer = importlib.import_module(f"{package}.native.transformer")
    with torch.device("meta"):
        model = transformer.Magi2Transformer(config.ModelConfig(**ARCH))
    gen = torch.Generator().manual_seed(1)
    tensors = {}
    for name, value in model.state_dict().items():
        prefix = name.removesuffix(".weight")
        if name.endswith(("W_gate_up", "W_down")):
            tensors |= qtip(name, *value.shape, gen)
        elif value.dtype == torch.bfloat16 and value.ndim == 2:
            tensors |= w4a8(prefix, *value.shape, gen)
        elif name.endswith("sinks"):  # large enough to matter next to 79 tokens
            tensors[name] = 4 + torch.randn(value.shape, generator=gen)
        else:
            tensors |= _random_like({name: value}, gen)
    save_file(tensors, str(path))


def fake_ids(text: str) -> list[int]:
    return [ord(c) % QWEN["vocab_size"] for c in text]


def qwen_file(path: Path) -> None:
    """A small Qwen3.5 text model with the key names of the published encoder."""
    gen = torch.Generator().manual_seed(2)
    q, h = QWEN, QWEN["hidden_size"]
    key_dim = q["linear_num_key_heads"] * q["linear_key_head_dim"]
    value_dim = q["linear_num_value_heads"] * q["linear_value_head_dim"]
    inner = q["num_attention_heads"] * q["head_dim"]
    kv = q["num_key_value_heads"] * q["head_dim"]
    root = "model.language_model"

    def plain(shape, scale, dtype=torch.bfloat16, mean=0.0):
        return (torch.randn(shape, generator=gen) * scale + mean).to(dtype)

    tensors = {
        f"{root}.embed_tokens.weight": torch.randint(-127, 128, (q["vocab_size"], h), dtype=torch.int8, generator=gen),
        f"{root}.embed_tokens.weight_scale": 0.01 + 0.01 * torch.rand(q["vocab_size"], 1, generator=gen),
        f"{root}.embed_tokens.comfy_quant": _marker({"format": "int8_tensorwise", "convrot": False}),
        f"{root}.norm.weight": plain(h, 0.05, mean=1.0),
    }
    for i in range(QWEN_LAYERS):
        layer = f"{root}.layers.{i}"
        tensors |= {f"{layer}.{n}.weight": plain(h, 0.05, mean=1.0) for n in ("input_layernorm", "post_attention_layernorm")}
        tensors |= w4a8(f"{layer}.mlp.gate_proj", q["intermediate_size"], h, gen)
        tensors |= w4a8(f"{layer}.mlp.up_proj", q["intermediate_size"], h, gen)
        tensors |= w4a8(f"{layer}.mlp.down_proj", h, q["intermediate_size"], gen)
        if (i + 1) % 4 == 0:
            attn = f"{layer}.self_attn"
            tensors |= w4a8(f"{attn}.q_proj", inner * 2, h, gen)
            tensors |= w4a8(f"{attn}.k_proj", kv, h, gen)
            tensors |= w4a8(f"{attn}.v_proj", kv, h, gen)
            tensors |= w4a8(f"{attn}.o_proj", h, inner, gen)
            tensors |= {f"{attn}.{n}.weight": plain(q["head_dim"], 0.05, mean=1.0) for n in ("q_norm", "k_norm")}
        else:
            attn = f"{layer}.linear_attn"
            tensors |= w4a8(f"{attn}.in_proj_qkv", 2 * key_dim + value_dim, h, gen)
            tensors |= w4a8(f"{attn}.in_proj_z", value_dim, h, gen)
            tensors |= w4a8(f"{attn}.out_proj", h, value_dim, gen)
            tensors |= {f"{attn}.in_proj_{n}.weight": plain((q["linear_num_value_heads"], h), 0.06) for n in "ab"}
            tensors |= {
                f"{attn}.conv1d.weight": plain((2 * key_dim + value_dim, 1, 4), 0.5),
                f"{attn}.norm.weight": plain(q["linear_value_head_dim"], 0.05, torch.float32, 1.0),
                f"{attn}.dt_bias": plain(q["linear_num_value_heads"], 0.5),
                f"{attn}.A_log": torch.rand(q["linear_num_value_heads"], generator=gen) * 2,
            }
    save_file(tensors, str(path))


def vae_files(package: str, folder: Path) -> None:
    turbo = importlib.import_module(f"{package}.native.turbo_vaed")
    ear = importlib.import_module(f"{package}.native.ear_vae")
    wan = importlib.import_module(f"{package}.native.vae2_2")
    # PyTorch's own initialization: with smaller weights the signal dies out and the output no longer depends on the input
    torch.manual_seed(3)

    (folder / "turbo_vae").mkdir()
    (folder / "turbo_vae" / "config.json").write_text(json.dumps(TURBO), encoding="utf-8")
    save_file(turbo.TurboVAED.from_config(TURBO).state_dict(), str(folder / "turbo_vae" / "model.safetensors"))

    (folder / "ear_vae" / "pretrained_weight").mkdir(parents=True)
    torch.save(ear.EAR_VAE(channels=8).state_dict(), folder / "ear_vae" / "pretrained_weight" / "ear_vae_44k.pyt")
    save_file({"mean": torch.randn(64) * 0.1, "std": 1 + torch.rand(64)},
              str(folder / "audio_latent_stats.safetensors"))

    model = wan.WanVAE_(dim=16, dec_dim=16, z_dim=48, dim_mult=[1, 2, 4, 4], temporal_downsample=[False, True, True])
    torch.save(model.state_dict(), folder / "Wan2.2_VAE.pth")


@contextlib.contextmanager
def installed(package: str, folder: Path):
    """The tiny files in ``folder``, and the engine set to their sizes."""
    pipeline = importlib.import_module(f"{package}.pipeline")
    pipeline.ensure_magi2_imports()
    ear = importlib.import_module(f"{package}.native.ear_vae")
    wan = importlib.import_module(f"{package}.native.vae2_2")

    transformer_file(package, folder / "magi2_tiny.safetensors")
    vae_files(package, folder)
    config = json.loads(pipeline.NATIVE_CONFIG.read_text(encoding="utf-8"))
    (folder / "magi2.json").write_text(json.dumps(config | {"arch_config": ARCH}), encoding="utf-8")

    saved = pipeline.NATIVE_CONFIG, ear.EAR_VAE, wan._video_vae, wan.Wan2_2_VAE
    pipeline.NATIVE_CONFIG = folder / "magi2.json"
    ear.EAR_VAE = functools.partial(ear.EAR_VAE, channels=8)
    wan._video_vae = lambda pretrained_path, dim, **kwargs: saved[2](pretrained_path, dim=16, dec_dim=16, **kwargs)
    wan.Wan2_2_VAE = functools.partial(saved[3], device="cpu")  # its default is cuda
    try:
        yield pipeline
    finally:
        pipeline.NATIVE_CONFIG, ear.EAR_VAE, wan._video_vae, wan.Wan2_2_VAE = saved


def run(package: str, folder: Path) -> dict[str, torch.Tensor]:
    """Text to video, image to video and the decoding, on the tiny models."""
    paths = importlib.import_module(f"{package}.paths")
    with installed(package, folder) as pipeline:
        code = paths.find_magi2_code_dir()
        bundle = {"model_path": folder / "magi2_tiny.safetensors", "code_dir": code,
                  "swap": pipeline.SwapConfig(vram_preset="Manual", experts_per_batch=8, token_chunk=256)}
        gen = torch.Generator().manual_seed(4)
        cond = {"text": torch.randn(11, TEXT_DIM, generator=gen).bfloat16(), "prompt": ""}
        image = torch.rand(1, HEIGHT, WIDTH, 3, generator=gen)
        first = pipeline.encode_first_frame(folder / "Wan2.2_VAE.pth", image, WIDTH, HEIGHT, code)
        out = {"first_frame": first}
        settings = dict(width=WIDTH, height=HEIGHT, seconds=SECONDS, fps=FPS, steps=STEPS, seed=7)
        # With all 8 experts the result is continuous, and other builds of PyTorch give nearly the same. With 2 of 8, a
        # rounding error can choose another expert: "routed" is compared row by row, after a single step.
        cases = {"t2v": {"top_k": 8}, "i2v": {"top_k": 8, "first_frame": first}, "lcm": {"top_k": 8, "sampler_name": "lcm"},
                 "routed": {"top_k": 2, "steps": 1}}
        for name, extra in cases.items():
            samples = pipeline.sample_latents(bundle, cond, **settings | extra)
            out[f"{name}_video"], out[f"{name}_audio"] = samples["video_lat"], samples["audio_lat"]
            if name == "t2v":
                samples |= {k: torch.randn(samples[k].shape, generator=gen) for k in ("video_lat", "audio_lat")}
                samples |= {"video_lats": None, "audio_lats": None}
                frames, audio, _ = pipeline.decode_samples(samples, folder / "turbo_vae", folder / "ear_vae", tile_size=0)
                out["frames"], out["waveform"] = frames, audio["waveform"]
    return {k: v.detach().cpu().contiguous().clone() for k, v in out.items()}
