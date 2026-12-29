"""The published files fit the models, going by their headers."""

import gzip
import json
import re
import unittest

import forge_env
import torch

SIDE = re.compile(r"\.(comfy_quant|weight_s_rel|weight_s_channel|weight_scale|weight_codebook\w*)$")


def problems(module, tensors: dict, skip=()) -> list[str]:
    """What is missing, unexpected or of another size. A quantized weight keeps all sizes but the last."""
    marked = {k.removesuffix(".comfy_quant") for k in tensors if k.endswith(".comfy_quant")}
    quantized = {k if k.rsplit(".", 1)[-1].startswith("W_") else f"{k}.weight" for k in marked}
    # the experts are parameters called W_down in the model and W_down.weight in the files
    files = {k.removesuffix(".weight") if k.removesuffix(".weight") in quantized else k: shape
             for k, (_, shape) in tensors.items() if not SIDE.search(k) and not k.startswith(tuple(skip) or "\0")}
    mine = {k: list(v.shape) for k, v in module.state_dict().items()}
    found = [f"missing {k}" for k in mine.keys() - files.keys()] + [f"unexpected {k}" for k in files.keys() - mine.keys()]
    for name in mine.keys() & files.keys():
        cut = -1 if name in quantized else None
        if mine[name][:cut] != files[name][:cut]:
            found.append(f"{name}: {mine[name]} in the model, {files[name]} in the file")
    return sorted(found)


@unittest.skipUnless(forge_env.FORGE, "needs a Forge Neo checkout")
class PublishedFilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(forge_env.FIXTURES / "headers.json.gz", "rt", encoding="utf-8") as f:
            cls.headers = json.load(f)

    def test_transformers(self):
        from forge_magi2.engine import pipeline
        from forge_magi2.engine.native.config import load_config
        from forge_magi2.engine.native.transformer import Magi2Transformer

        with torch.device("meta"):
            model = Magi2Transformer(load_config(str(pipeline.NATIVE_CONFIG)).arch_config)
        for name in ("magi2_qtip_2bit.safetensors", "magi2_qtip_15_mix.safetensors", "magi2_w4a8_int.safetensors"):
            with self.subTest(name):
                self.assertEqual(problems(model, self.headers[name]["tensors"]), [])

    def test_text_encoder(self):
        from forge_magi2 import text_encoder

        model = text_encoder.build_model()
        root = text_encoder.KEYS
        tensors = {k.removeprefix(root): v for k, v in self.headers["qwen3.5_27b_w4a8_int.safetensors"]["tensors"].items()
                   if k.startswith(root)}
        # MAGI-2 reads the output of layer 61: the last two layers and the norm are not built
        self.assertEqual(problems(model, tensors, skip=("layers.62.", "layers.63.", "norm.")), [])


if __name__ == "__main__":
    unittest.main()
