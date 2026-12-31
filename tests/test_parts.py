"""A MAGI-2 in several files, with some of its experts removed (Video Model Compressor's magi2_lite25)."""

import collections
import gzip
import importlib
import json
import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import forge_env
import torch
from safetensors.torch import load_file, save_file

from forge_magi2.contracts import Magi2Error

INDEX = "model.safetensors.index.json"


def write_index(folder: Path, weight_map: dict) -> None:
    (folder / INDEX).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")


@unittest.skipUnless(forge_env.FORGE, "needs a Forge Neo checkout")
class PublishedPartsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from modules import shared_init
        from test_flow import header_only

        shared_init.initialize()
        importlib.import_module("modules.processing")  # Forge's sd_models cannot be imported before it

        with gzip.open(forge_env.FIXTURES / "headers_lite25.json.gz", "rt", encoding="utf-8") as f:
            cls.headers = json.load(f)
        cls.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(cls.temp.cleanup)
        cls.header_only = staticmethod(header_only)
        cls.folder = Path(cls.temp.name) / "magi2_lite25"
        cls.folder.mkdir()
        cls.parts = [Path(header_only(cls.folder / name, part["tensors"])) for name, part in cls.headers.items()]
        write_index(cls.folder, {tensor: name for name, part in cls.headers.items() for tensor in part["tensors"]})

    def test_every_part_means_the_whole_model(self):
        from forge_magi2 import files, model

        self.assertEqual(len(self.parts), 41)
        for part in self.parts:
            with self.subTest(part.name):
                self.assertTrue(files.is_magi2(part))
                self.assertEqual(files.source(part), self.folder)
                files.check_experts(part)
        self.assertEqual(model.load(self.parts[4]).path, self.folder)
        single = self.folder / "magi2_qtip_2bit.safetensors"
        self.assertEqual(files.source(single), single)

    def test_the_model_takes_the_size_of_the_file(self):
        from test_files import problems

        from forge_magi2 import experts
        from forge_magi2.engine import pipeline
        from forge_magi2.engine.native.config import load_config
        from forge_magi2.engine.native.transformer import Magi2Transformer

        tensors = {name: entry for part in self.headers.values() for name, entry in part["tensors"].items()}
        with torch.device("meta"):
            model = Magi2Transformer(load_config(str(pipeline.NATIVE_CONFIG)).arch_config)
        self.assertEqual(len(problems(model, tensors)), 36 * 4)
        experts.fit(model, self.folder)
        self.assertEqual(problems(model, tensors), [])
        counts = [layer.mlp.moe_mlp.num_experts for layer in model.block.layers if hasattr(layer.mlp, "moe_mlp")]
        self.assertEqual((counts[0], min(counts), max(counts), 16 * sum(counts)), (171, 146, 237, 147456 - 36880))

    def test_what_is_missing(self):
        from forge_magi2 import files, integration

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "half"
            folder.mkdir()
            names = list(self.headers)
            part = Path(self.header_only(folder / names[0], self.headers[names[0]]["tensors"]))
            self.assertTrue(files.is_magi2(part))
            with self.assertRaisesRegex(Magi2Error, "Put model.safetensors.index.json .* into the folder half"):
                files.check_experts(part)
            (folder / INDEX).write_text("{broken", encoding="utf-8")
            with self.assertRaisesRegex(Magi2Error, "Put model.safetensors.index.json"):
                files.check_experts(part)
            write_index(folder, {t: name for name, p in self.headers.items() for t in p["tensors"]})
            with self.assertRaisesRegex(Magi2Error, "40 of the 41 parts are missing .*model-00002-of-00041.* and 37 more"):
                files.check_experts(part)

            p = types.SimpleNamespace()
            with mock.patch.object(integration, "select", lambda p: types.SimpleNamespace(filename=str(part))):
                integration.before_process(p)
            with self.assertRaisesRegex(Magi2Error, "40 of the 41 parts"):  # said before any work
                p.init()

            other = Path(self.header_only(folder / "wan-00001-of-00002.safetensors", {"blocks.0.weight": ["F32", [1]]}))
            self.assertFalse(files.is_magi2(other))  # it is not in the list of this folder

    def test_entropack_in_parts(self):
        from forge_magi2 import files

        with tempfile.TemporaryDirectory() as temp:
            path = Path(self.header_only(Path(temp) / "model-00001-of-00001.safetensors", {}))
            write_index(Path(temp), dict.fromkeys([*files.MARKERS, "block.layers.2.mlp.moe_mlp.W_down.ep_slab_0"], path.name))
            with self.assertRaisesRegex(Magi2Error, "EntroPack checkpoints in several parts"):
                files.check_experts(path)

    def test_one_entry_in_the_list(self):
        from modules import shared_init

        shared_init.initialize()
        from modules import (  # noqa: F401, sd_models cannot be the first one imported
            processing,
            sd_models,
        )

        from forge_magi2 import model

        other = Path(self.temp.name) / "sdxl.safetensors"
        self.header_only(other, {"x": ["F32", [1]]})
        infos = [types.SimpleNamespace(filename=str(p), title=p.name, name_for_extra=p.stem, short_title=p.stem) for p in [*self.parts[::-1], other]]
        listed = collections.OrderedDict((i.title, i) for i in infos)
        aliases = {i.title: i for i in infos}
        with mock.patch.object(sd_models, "checkpoints_list", listed), mock.patch.object(sd_models, "checkpoint_aliases", aliases):
            for _ in range(2):  # Forge's refresh runs it again
                model.one_entry_per_model()
                self.assertEqual([i.name_for_extra for i in listed.values()], ["magi2_lite25", "sdxl"])
                self.assertEqual(next(iter(listed)), self.parts[0].name)
            self.assertIs(aliases["magi2_lite25"], listed[self.parts[0].name])  # the name in the settings of a video
            self.assertIn(self.parts[7].name, aliases)


@unittest.skipUnless(forge_env.FORGE, "needs a Forge Neo checkout")
class FewerExpertsTest(unittest.TestCase):
    """The tiny model with experts that are never chosen, against the same model without them, in three files."""

    KEPT = {1: [[0, 2, 3, 5, 7], [1, 2, 4, 6, 7]], 2: [[1, 4, 6], [0, 5, 7]]}  # layer: experts of each of the 2 heads, out of 8

    @classmethod
    def setUpClass(cls):
        import tiny

        cls.tiny = tiny
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(temp.cleanup)
        folder = Path(temp.name)
        cls.pipeline = cls.enterClassContext(tiny.installed("forge_magi2.engine", folder)) if hasattr(cls, "enterClassContext") else cls.enter(
            tiny.installed("forge_magi2.engine", folder))
        cls.full, cls.small = folder / "full.safetensors", folder / "small"
        tensors = {k: v.clone() for k, v in load_file(folder / "magi2_tiny.safetensors").items()}
        rows = {layer: [8 * head + e for head, kept in enumerate(heads) for e in kept] for layer, heads in cls.KEPT.items()}
        for layer, kept in rows.items():
            bias = tensors[f"block.layers.{layer}.mlp.moe_mlp.router.expert_bias"]
            removed = torch.ones(len(bias), dtype=torch.bool)
            removed[kept] = False
            bias[removed] = -1000
        save_file(tensors, str(cls.full))

        def cut(name, value):
            if ".moe_mlp." not in name or name.endswith((".comfy_quant", ".weight_codebook_qtip")):
                return value
            return value[rows[int(name.split(".")[2])]].clone()

        cls.small.mkdir()
        parts = [{}, {}, {}]
        for name, value in tensors.items():
            layer = int(name.split(".")[2]) if name.startswith("block.") else 0
            parts[min(layer, 2)][name] = cut(name, value)
        weight_map = {}
        for i, part in enumerate(parts, 1):
            file = f"model-{i:05d}-of-00003.safetensors"
            save_file(part, str(cls.small / file))
            weight_map |= dict.fromkeys(part, file)
        write_index(cls.small, weight_map)

    @classmethod
    def enter(cls, context):  # Python 3.10
        value = context.__enter__()
        cls.addClassCleanup(context.__exit__, None, None, None)
        return value

    def video(self, path, **extra):
        t = self.tiny
        # without a card, direct reading puts the next head over the one in use: both models would be compared with wrong weights
        swap = self.pipeline.SwapConfig(vram_preset="Manual", experts_per_batch=8, token_chunk=256, direct_io=False, **extra)
        cond = {"text": torch.randn(11, t.TEXT_DIM, generator=torch.Generator().manual_seed(4)).bfloat16(), "prompt": ""}
        samples = self.pipeline.sample_latents({"model_path": path, "code_dir": path.parent, "swap": swap}, cond, t.WIDTH, t.HEIGHT, t.SECONDS, t.FPS,
                                               2, 2, 7)
        return samples["video_lat"], samples["audio_lat"]

    def test_same_video_without_the_experts_that_do_nothing(self):
        from forge_magi2 import experts

        expected = self.video(self.full)
        whole = self.video(self.full.parent / "magi2_tiny.safetensors")
        self.assertFalse(torch.equal(expected[0], whole[0]))  # the removed experts would have been chosen
        for extra in ({}, {"ram_cache_gb": 1.0}):
            with self.subTest(extra):
                for a, b in zip(self.video(self.small, **extra), expected, strict=True):
                    self.assertTrue(torch.equal(a, b))
        with mock.patch.object(experts, "fit", lambda *a: None), self.assertRaises(RuntimeError):
            self.video(self.small)

    def test_reading_ahead(self):
        """What only runs with a card: room for the largest head, and the next layer read with its own number of experts."""
        from forge_magi2 import experts
        from forge_magi2.engine.native.config import load_config
        from forge_magi2.engine.native.transformer import Magi2Transformer
        from forge_magi2.engine.w4a8_ops import StreamingMagi2Wrapper

        with torch.device("meta"):
            model = Magi2Transformer(load_config(str(self.pipeline.NATIVE_CONFIG)).arch_config)
        experts.fit(model, self.small)
        wrapper = StreamingMagi2Wrapper(model, self.small, device=torch.device("cpu"))
        try:
            def head(layer):
                return sum(torch.Size(s).numel() * torch.empty(0, dtype=t).element_size() for _, s, t in wrapper._describe_head((layer, 0)))

            self.assertEqual(wrapper._head_bytes(), head(1))
            self.assertGreater(head(1), head(2))
            with ThreadPoolExecutor(1) as wrapper._io_pool:
                wrapper._prefetch_next_head0(2, 5)
                self.assertEqual(wrapper._next_head0_range, (0, 3))
                self.assertEqual({len(t) for t in wrapper._next_head0_fut.result().values()}, {3})
            wrapper._io_pool = None
        finally:
            wrapper.close()


if __name__ == "__main__":
    unittest.main()
