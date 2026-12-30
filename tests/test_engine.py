"""The engine in Forge Neo gives what the original nodes give (tools/make_reference.py).

On the same build of PyTorch the two are equal bit by bit. The reference comes from another build, where rounding moves
the latents by up to 3%; a wrong expert, route or audio time moves them by more than 15%.
"""

import tempfile
import unittest
from pathlib import Path

import forge_env
import torch
from safetensors.torch import load_file


@unittest.skipUnless(forge_env.FORGE, "needs a Forge Neo checkout")
class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tiny

        cls.expected = load_file(forge_env.FIXTURES / "reference.safetensors")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            cls.found = tiny.run("forge_magi2.engine", Path(folder))

    def check(self, *names, tolerance):
        for name in names:
            with self.subTest(name):
                expected, found = self.expected[name], self.found[name]
                self.assertEqual(expected.shape, found.shape)
                error = float((found - expected).norm() / expected.norm())
                self.assertLess(error, tolerance)

    def test_first_frame(self):
        self.check("first_frame", tolerance=1e-4)

    def test_latents(self):
        self.check("t2v_video", "t2v_audio", "i2v_video", "i2v_audio", "lcm_video", "lcm_audio", tolerance=0.06)

    def test_references(self):
        self.check("reference_images0", "reference_videos0", "reference_audios0", "reference_audios1", tolerance=0.01)
        self.check("r2v_video", "r2v_audio", tolerance=0.06)

    def test_routing(self):
        """Nearly every row picks the same 2 of 8 experts; a rounding error may change a few."""
        for name in ("routed_video", "routed_audio"):
            with self.subTest(name):
                expected, found = self.expected[name], self.found[name]
                if expected.ndim == 4:
                    expected, found = (x.permute(1, 2, 3, 0).flatten(0, 2) for x in (expected, found))
                error = (found - expected).norm(dim=1) / expected.norm(dim=1)
                self.assertGreater(float((error < 0.05).float().mean()), 0.9)

    def test_decoded(self):
        self.check("waveform", tolerance=1e-4)
        self.check("frames", tolerance=7e-3)  # decoded in bf16: its rounding depends on the CPU

    def test_first_frame_is_kept(self):
        self.assertTrue(torch.equal(self.found["i2v_video"][:, :1], self.found["first_frame"]))


if __name__ == "__main__":
    unittest.main()
