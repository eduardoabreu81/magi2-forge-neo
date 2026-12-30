"""Runs the tiny models of tests/tiny.py through the original ComfyUI nodes and saves what comes out.

    python tools/make_reference.py <checkout of MAGI-2-ComfyUI> [folder with more packages]

Needs an environment with torch, transformers 5.17 or newer, comfy-kitchen, diffusers, einops and pydantic; ComfyUI
itself is not needed. The optional folder is searched after that environment's own packages.
"""

import json
import sys
import tempfile
import types
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
sys.path[:0] = [str(Path(sys.argv[1]).resolve()), str(ROOT / "tests")]
sys.path += sys.argv[2:]
try:
    import imageio_ffmpeg  # noqa: F401
except ImportError:  # only the references use it
    sys.modules["imageio_ffmpeg"] = types.SimpleNamespace(get_ffmpeg_exe=lambda: "ffmpeg")

import tiny
import torch
from safetensors.torch import load_file, save_file

QWEN_REPO = "https://huggingface.co/Qwen/Qwen3.5-27B/resolve/main/"
PROMPTS = [
    "A kite maker tests a paper dragon on a windy beach.",
    "  Two spaces first,\nthen a line break, and a trailing space ",
    '# global_layer\n\ncontext:"Night market"\n<subject 1> says: "Vamos! \u00c7a va? \u4f60\u597d\uff0c\u4e16\u754c" \U0001f3a5',
    "",
]


def text_features(folder: Path) -> dict[str, torch.Tensor]:
    """hidden_states[-3] of the prompt's tokens from transformers' own Qwen3.5, with the node's weight unpacking: inside
    the message the model reads, and alone as the refiner reads it. Alone, these random weights turn the rounding of bf16
    into 10%, so that one is computed in float32."""
    from backend.native.text_encoder import RULES, USER_PROMPT_LABEL
    from backend.w4a8_ops import dequant_w4a8
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    tiny.qwen_file(folder / "qwen_tiny.safetensors")
    file = load_file(folder / "qwen_tiny.safetensors")
    root = "model.language_model."
    state = {}
    for key, value in file.items():
        if key.endswith(".weight") and f"{key}_codebook" in file:
            value = dequant_w4a8(value, file[f"{key}_s_rel"], file[f"{key}_s_channel"], file[f"{key}_codebook"])
        elif key.endswith("embed_tokens.weight"):
            value = value.float() * file[f"{key}_scale"]
        elif "weight_" in key or key.endswith("comfy_quant"):
            continue
        state[key.removeprefix(root)] = value
    config = Qwen3_5TextConfig(**tiny.QWEN, num_hidden_layers=tiny.QWEN_LAYERS,
                               layer_types=["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(tiny.QWEN_LAYERS)])
    config._attn_implementation = "sdpa"
    model = Qwen3_5TextModel(config).eval()
    result = model.load_state_dict(state, strict=False)
    assert not result.missing_keys and not result.unexpected_keys, result
    head = tiny.fake_ids(f"<|im_start|>user\n{RULES}{USER_PROMPT_LABEL}") + tiny.fake_ids("\n")
    found = {}
    for name, start, ids, dtype in (("plain_feature", 0, tiny.fake_ids(tiny.PROMPT), torch.float32),
                                    ("text_feature", len(head), head + tiny.fake_ids(tiny.PROMPT) + tiny.fake_ids("<|im_end|>\n"), torch.bfloat16)):
        with torch.inference_mode():
            hidden = model.to(dtype)(input_ids=torch.tensor([ids]), use_cache=False, output_hidden_states=True).hidden_states
        assert len(hidden) == tiny.QWEN_LAYERS + 1
        found[name] = hidden[-3][0, start:].clone()
    return found


def plain_ids(ids, prompt: str) -> list[int]:
    """What the node gives its model for the refiner's prompt."""
    from backend.qwen_w4a8 import W4A8JointTextEncoder

    seen = []

    class Stop(Exception):
        pass

    def embed(tokens):
        seen.extend(tokens[0].tolist())
        raise Stop

    node = types.SimpleNamespace(device="cpu", processor=types.SimpleNamespace(tokenizer=lambda text, add_special_tokens: {"input_ids": ids(text)}),
                                 model=types.SimpleNamespace(language_model=types.SimpleNamespace(embed_tokens=embed)))
    try:
        W4A8JointTextEncoder.encode_plain(node, prompt)
    except (Stop, ValueError):  # ValueError: an empty prompt
        pass
    return seen


def token_ids() -> list[dict]:
    """The ids the node gives the encoder: the released chat template and tokenizer, then its own cut (_inputs)."""
    from backend.native.text_encoder import RULES, USER_PROMPT_LABEL, USER_PROMPT_MARKER
    from jinja2 import Environment
    from tokenizers import Tokenizer

    def read(name):
        with urllib.request.urlopen(QWEN_REPO + name) as answer:
            return answer.read().decode("utf-8")

    tokenizer = Tokenizer.from_str(read("tokenizer.json"))
    env = Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    template = env.from_string(read("chat_template.jinja"))

    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    cases = []
    for prompt in PROMPTS:
        content = [{"type": "text", "text": RULES}, {"type": "text", "text": USER_PROMPT_MARKER + prompt}]
        whole = ids(template.render(messages=[{"role": "user", "content": content}], add_generation_prompt=False))
        label = ids(USER_PROMPT_LABEL)
        start = next(i for i in range(len(whole)) if whole[i:i + len(label)] == label) + len(label)
        end = max(i for i in range(start, len(whole)) if whole[i] == tokenizer.token_to_id("<|im_end|>"))
        cases.append({"prompt": prompt, "ids": whole[:start] + ids("\n") + ids(prompt) + whole[end:], "start": start + len(ids("\n")),
                      "plain": plain_ids(ids, prompt)})
    return cases


def main() -> None:
    FIXTURES.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        out = tiny.run("backend", Path(folder))
        out |= text_features(Path(folder))
    save_file(out, str(FIXTURES / "reference.safetensors"))
    (FIXTURES / "token_ids.json").write_text(json.dumps(token_ids()) + "\n", encoding="utf-8", newline="\n")
    for name, value in out.items():
        print(f"{name:14} {tuple(value.shape)} {value.dtype} std={value.float().std():.4f} finite={bool(value.isfinite().all())}")


if __name__ == "__main__":
    main()
