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

    def test_references(self):
        """A message with an image, a video and a sound: the same ids, places and patches, and the same features."""
        import tiny

        from forge_magi2 import text_encoder, tokenizer, vision

        reference = load_file(forge_env.FIXTURES / "reference.safetensors")
        qwen = tokenizer.build()
        text, seen = text_encoder.reference_text(tiny.REFERENCES)
        ids, start = text_encoder.prompt_ids(qwen, tiny.REFERENCE_PROMPT, text)
        pads = [qwen.token_to_id(t) for t in (vision.IMAGE, vision.VIDEO)]
        self.assertEqual((ids, start), (reference["message_ids"].tolist(), int(reference["message_start"])))
        self.assertEqual([grid for _, grid in seen], [tuple(reference[f"{k}_grid"][0].tolist()) for k in ("image", "video")])
        self.assertTrue(torch.equal(vision.positions(ids, pads, [grid for _, grid in seen]), reference["message_positions"]))
        for found, name in ((seen[0][0][::5, ::7], "image"), (seen[1][0][:, ::7], "video")):
            with self.subTest(name):
                self.assertLess(float((found - reference[f"{name}_patches"]).abs().max()), 0.02)

        config = text_encoder.config_27b(tiny.QWEN_LAYERS - 2)
        for name, value in tiny.QWEN.items():
            setattr(config, name, value)
        # one attention layer of a small model hardly feels the places, so what they turn into is compared by itself
        from backend.nn.llm.llama import precompute_freqs_cis

        cos, *sin = precompute_freqs_cis(64, reference["message_positions"], config.rope_theta, None, config.mrope_section, interleaved_mrope=True)
        turn = torch.cat([cos[0], sin[0][0], -sin[1][0]], dim=-1)
        self.assertLess(float((turn - reference["message_turn"]).abs().max()), 1e-3)
        small = types.SimpleNamespace(encode=lambda text, add_special_tokens: types.SimpleNamespace(ids=tiny.small_ids(qwen.encode(text, add_special_tokens=False).ids, *pads)),
                                      token_to_id=lambda token: tiny.IMAGE_PAD if token == vision.IMAGE else tiny.VIDEO_PAD)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            tiny.qwen_file(Path(folder) / "qwen.safetensors")
            encoder = text_encoder.Magi2TextEncoder(Path(folder) / "qwen.safetensors", "cpu", tokenizer=small, config=config, vision_config=tiny.VISION)
            try:
                features = encoder._see(seen)
                found = encoder.encode(tiny.REFERENCE_PROMPT, tiny.REFERENCES)
            finally:
                encoder.close()
        # without the picture, or with the features in another order, the second one is wrong by 10% and more
        for name, value in (("seen", features), ("reference_feature", found)):
            with self.subTest(name):
                expected = reference[name]
                self.assertEqual(expected.shape, value.shape)
                self.assertLess(float((value.float() - expected).norm() / expected.norm()), 0.02)

    def test_picture_sizes(self):
        from forge_magi2 import vision

        self.assertEqual([vision.fitted(*s) for s in ((200, 300), (1080, 1920), (6000, 8000))], [(224, 320), (1088, 1920), (3520, 4704)])
        with self.assertRaisesRegex(ValueError, "too long"):
            vision.fitted(10, 4000)

    def test_other_files_are_refused(self):
        import tiny

        from forge_magi2 import text_encoder

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            tiny.qwen_file(Path(folder) / "small.safetensors")
            with self.assertRaisesRegex(ValueError, "small.safetensors is not the Qwen3.5-27B"):
                text_encoder.Magi2TextEncoder(Path(folder) / "small.safetensors", "cpu", tokenizer=object())


if __name__ == "__main__":
    unittest.main()
