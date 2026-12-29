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
                self.assertTrue(all(p.is_meta for p in encoder.model.layers.parameters()), "a layer stayed in memory")
            finally:
                encoder.close()
        expected = load_file(forge_env.FIXTURES / "reference.safetensors")["text_feature"].float()
        self.assertTrue(torch.equal(found, again))
        self.assertEqual(expected.shape, found.shape)
        error = float((found.float() - expected).norm() / expected.norm())
        self.assertLess(error, 0.02)

    def test_other_files_are_refused(self):
        import tiny

        from forge_magi2 import text_encoder

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            tiny.qwen_file(Path(folder) / "small.safetensors")
            with self.assertRaisesRegex(ValueError, "small.safetensors is not the Qwen3.5-27B"):
                text_encoder.Magi2TextEncoder(Path(folder) / "small.safetensors", "cpu", tokenizer=object())


if __name__ == "__main__":
    unittest.main()
