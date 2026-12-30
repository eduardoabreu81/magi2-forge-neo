"""The prompt encoder on Forge Neo's Qwen3.5 against transformers' (tools/make_reference.py)."""

import json
import tempfile
import types
import unittest
from pathlib import Path

import forge_env
import torch
from safetensors.torch import load_file


@unittest.skipUnless(forge_env.FORGE, "needs a Forge Neo checkout")
class TextEncoderTest(unittest.TestCase):
    def test_token_ids(self):
        from forge_magi2 import text_encoder, tokenizer

        qwen = tokenizer.build()
        for case in json.loads((forge_env.FIXTURES / "token_ids.json").read_text(encoding="utf-8")):
            with self.subTest(case["prompt"]):
                self.assertEqual(text_encoder.prompt_ids(qwen, case["prompt"]), (case["ids"], case["start"]))
                self.assertEqual(text_encoder.plain_ids(qwen, case["prompt"]), case["plain"])

    def test_features(self):
        import tiny

        from forge_magi2 import text_encoder

        config = text_encoder.config_27b(tiny.QWEN_LAYERS - 2)
        for name, value in tiny.QWEN.items():
            setattr(config, name, value)
        fake = types.SimpleNamespace(encode=lambda text, add_special_tokens: types.SimpleNamespace(ids=tiny.fake_ids(text)))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            tiny.qwen_file(Path(folder) / "qwen.safetensors")
            encoder = text_encoder.Magi2TextEncoder(Path(folder) / "qwen.safetensors", "cpu", tokenizer=fake, config=config)
            try:
                found = encoder.encode(tiny.PROMPT, [])
                again = encoder.encode(tiny.PROMPT, [])
                plain = encoder.encode_plain(tiny.PROMPT)
                self.assertTrue(all(p.is_meta for p in encoder.model.layers.parameters()), "a layer stayed in memory")
            finally:
                encoder.close()
        self.assertTrue(torch.equal(found, again))
        reference = load_file(forge_env.FIXTURES / "reference.safetensors")
        # the second one is without the rounding of bf16, which moves the nodes' own result by 10%
        for name, feature, tolerance in (("text_feature", found, 0.02), ("plain_feature", plain, 0.1)):
            with self.subTest(name):
                expected = reference[name].float()
                self.assertEqual(expected.shape, feature.shape)
                self.assertLess(float((feature.float() - expected).norm() / expected.norm()), tolerance)

    def test_other_files_are_refused(self):
        import tiny

        from forge_magi2 import text_encoder

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            tiny.qwen_file(Path(folder) / "small.safetensors")
            with self.assertRaisesRegex(ValueError, "small.safetensors is not the Qwen3.5-27B"):
                text_encoder.Magi2TextEncoder(Path(folder) / "small.safetensors", "cpu", tokenizer=object())


if __name__ == "__main__":
    unittest.main()
