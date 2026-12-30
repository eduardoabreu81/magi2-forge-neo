"""From Forge's processing object to the MP4, on the tiny models."""

import gzip
import json
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import forge_env
import numpy as np
import torch
from PIL import Image

from forge_magi2 import contracts, media
from forge_magi2.contracts import Magi2Error, Request, prompt_seconds


class RequestTest(unittest.TestCase):
    def test_moves_to_what_the_model_makes(self):
        request = Request(width=641, height=360, frames=123)
        self.assertEqual((request.width, request.height, request.frames), (640, 352, 125))
        self.assertEqual(request.seconds, 10)

    def test_limits(self):
        self.assertEqual((contracts.max_frames(12.5), contracts.max_frames(25)), (377, 753))
        for wrong in ({"frames": 1}, {"frames": 378}, {"fps": 24}, {"sampler": "Euler a"}):
            with self.subTest(wrong), self.assertRaises(Magi2Error):
                Request(**wrong)

    def test_smooth(self):
        self.assertEqual([Request(fps=f, smooth=s).video_fps for f, s in ((12.5, False), (12.5, True), (25, True))], [12.5, 25, 25])
        both, late = Request(smooth=True, refine=True), Request(fps=25, refine=True)
        self.assertEqual((both.refine, both.smooth, both.video_fps, late.refine), (True, False, 25, False))

    def test_prompt_seconds(self):
        self.assertEqual(prompt_seconds("Shot 1, 0 to 4 seconds: he runs. Shot 2, 4 to 7.5 seconds: a 1990s car and an 80s song, 30 meters away."), 7.5)
        self.assertEqual(prompt_seconds("A cat sleeps on 3 sofas."), 0)


class MediaTest(unittest.TestCase):
    def test_video_with_sound(self):
        import subprocess

        frames = np.random.default_rng(0).integers(0, 255, (9, 48, 64, 3), np.uint8)
        sound = np.sin(np.arange(44100) * 0.05)[None].repeat(2, 0) * 0.5
        info = "a prompt; with = signs # and\nlines, 'quotes' and ação" * 900  # longer than a command line may be
        with tempfile.TemporaryDirectory() as folder:
            path = media.export_video(frames, sound, Path(folder) / "clip.mp4", fps=12.5, infotext=info)
            text = subprocess.run([media.find_ffmpeg(), "-hide_banner", "-i", path, "-f", "ffmetadata", "-"], capture_output=True, check=True).stdout.decode("utf-8")
            shown = subprocess.run([media.find_ffmpeg(), "-hide_banner", "-i", path, "-f", "null", "-"], capture_output=True, check=True).stderr.decode("utf-8")
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["clip.mp4"])
        self.assertIn("12.50 fps", shown)
        self.assertIn("Audio: aac", shown)
        self.assertIn("stereo", shown)
        self.assertIn("frame=    9", shown)
        self.assertIn("ação", text)

    def test_errors_reach_the_user(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(Magi2Error, "FFmpeg could not write"):
            media.export_video(np.zeros((2, 47, 63, 3), np.uint8), None, Path(folder) / "odd.mp4", fps=12.5)


class ReferencesTest(unittest.TestCase):
    def test_names(self):
        from forge_magi2 import references

        self.assertEqual(references.names(["C:/a/x.PNG", "b.mp4", "c.jpg", "d.wav", "e.txt"]),
                         [("@Image1", "x.PNG"), ("@Video1", "b.mp4"), ("@Image2", "c.jpg"), ("@Audio1", "d.wav"), ("", "e.txt")])
        self.assertEqual(references.names(None), [])


class SmoothTest(unittest.TestCase):
    @staticmethod
    def scene(seed: int, count: int) -> np.ndarray:
        """A textured picture that slides 3 pixels per frame."""
        noise = np.random.default_rng(seed).integers(0, 255, (24, 48, 3), np.uint8)
        wide = np.asarray(Image.fromarray(noise).resize((384, 128), Image.Resampling.BICUBIC))
        return np.stack([wide[:, 3 * i:3 * i + 192] for i in range(count)])

    def test_a_frame_between_every_two_but_not_across_a_cut(self):
        from forge_magi2 import rife

        frames = np.concatenate([self.scene(1, 5), self.scene(2, 4)])
        self.assertEqual(rife.cuts(frames), [5])
        out = rife.smooth(frames, lambda a, b: (a + b) / 2, torch.device("cpu"))
        self.assertEqual(out.shape, (18, 128, 192, 3))
        np.testing.assert_array_equal(out[::2], frames)
        for i in range(8):
            middle = (frames[i].astype(int) + frames[i + 1]) / 2
            with self.subTest(i):
                if i == 4:
                    np.testing.assert_array_equal(out[9], frames[4])  # the cut keeps the frame before it
                else:
                    self.assertLessEqual(np.abs(out[2 * i + 1] - middle).max(), 1)
        np.testing.assert_array_equal(out[17], frames[8])

    def test_mixed_frames_between_scenes_become_a_cut(self):
        from forge_magi2 import rife

        a, b = self.scene(1, 5), self.scene(2, 5)
        for shares in ((0.4,), (0.3, 0.7), (0.2, 0.4, 0.6, 0.8)):
            with self.subTest(shares):
                mixed = [(a[-1] * (1 - s) + b[0] * s).astype(np.uint8) for s in shares]
                frames = np.concatenate([a, np.stack(mixed), b])
                self.assertEqual(rife.mixes(frames), {5 + i: 4 if s < 0.5 else 5 + len(shares) for i, s in enumerate(shares)})
                out = rife.smooth(frames, lambda x, y: (x + y) / 2, torch.device("cpu"))
                cleaned, count = rife.clean_cuts(frames)
                self.assertEqual((count, rife.mixes(cleaned), len(cleaned)), (len(shares), {}, len(frames)))
                for frame in out[9:10 + 2 * len(shares)]:
                    self.assertTrue(np.array_equal(frame, a[-1]) or np.array_equal(frame, b[0]))
        self.assertEqual(rife.mixes(np.concatenate([a, b])), {})  # a clean cut
        fade = np.stack([(a[0] * s).astype(np.uint8) for s in np.linspace(1, 0.4, 9)])
        self.assertEqual(rife.mixes(fade), {})  # the light going down in one scene

    def test_network_takes_any_video_size(self):
        from forge_magi2 import rife
        from forge_magi2.rife.net import RIFE

        torch.manual_seed(0)
        model = RIFE().eval()
        self.assertEqual(len(model.state_dict()), 158)  # as in the published file
        frames = self.scene(3, 3)[:, :112, :176]
        out = rife.smooth(frames, model, torch.device("cpu"))
        self.assertEqual(out.shape, (6, 112, 176, 3))
        self.assertFalse(np.array_equal(out[1], frames[0]))

    def test_failed_download_says_what_to_do(self):
        from forge_magi2 import rife

        def damaged(url, path, progress):
            Path(path).write_bytes(b"not the network")

        def offline(url, path, progress):
            raise OSError("no internet")

        for download, words in ((damaged, "damaged"), (offline, "no internet")):
            with self.subTest(words), tempfile.TemporaryDirectory() as folder, mock.patch("torch.hub.download_url_to_file", download):
                with self.assertRaisesRegex(Magi2Error, f"{words}.*turn the option off"):
                    rife.weights(Path(folder))
                self.assertEqual(list(Path(folder).iterdir()), [])


def header_only(path: Path, tensors: dict) -> str:
    data = json.dumps({k: {"dtype": d, "shape": s, "data_offsets": [0, 0]} for k, (d, s) in tensors.items()}).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data)
    return str(path)


@unittest.skipUnless(forge_env.FORGE, "needs a Forge Neo checkout")
class FilesTest(unittest.TestCase):
    def test_recognizes_the_published_files(self):
        from forge_magi2 import files

        with gzip.open(forge_env.FIXTURES / "headers.json.gz", "rt", encoding="utf-8") as f:
            headers = json.load(f)
        with tempfile.TemporaryDirectory() as folder:
            for name, entry in headers.items():
                with self.subTest(name):
                    path = header_only(Path(folder) / name, entry["tensors"])
                    self.assertEqual(files.is_magi2(path), name.startswith(("magi2", "entropack")))
            bare = {k: v for k, v in headers["magi2_qtip_2bit.safetensors"]["tensors"].items() if ".moe_mlp." not in k}
            path = header_only(Path(folder) / "magi2_lf_non_moe.safetensors", bare)
            with self.assertRaisesRegex(Magi2Error, "no experts inside"):
                files.check_experts(path)
            files.check_experts(Path(folder) / "magi2_qtip_2bit.safetensors")

            packed = Path(folder) / "entropack_2b_unified.safetensors"
            for cuda, found, words in ((None, True, "only an NVIDIA card"), ("13.4", None, "needs the Python packages entropack, dahuffman, cupy")):
                with self.subTest(words), mock.patch("torch.version.cuda", cuda), \
                        mock.patch("importlib.util.find_spec", lambda name, found=found: found), self.assertRaisesRegex(Magi2Error, words):
                    files.check_experts(packed)
            with mock.patch("torch.version.cuda", "13.4"), mock.patch("importlib.util.find_spec", lambda name: True):
                files.check_experts(packed)

    def test_finds_the_refiner(self):
        from forge_magi2 import files, host

        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(type(host.folder_paths), "get_folder_paths", lambda self, category: [str(Path(folder) / category)]):
            with self.assertRaisesRegex(Magi2Error, "magi2_refiner/, refiner_w1t7_1step_r128/adapters.pt"):
                files.require_refiner()
            model, lora = Path(folder) / "magi2" / files.REFINER, Path(folder) / "magi2" / files.REFINER_LORA
            for file in (model / "model-00001-of-00003.safetensors", lora):
                file.parent.mkdir(parents=True)
                file.write_bytes(b"")
            self.assertEqual(files.require_refiner(), (model, lora))


@unittest.skipUnless(forge_env.FORGE, "needs a Forge Neo checkout")
class PanelTest(unittest.TestCase):
    def test_frames(self):
        from forge_magi2 import ui

        self.assertEqual([ui.frames_view(n, 12.5)["value"] for n in (None, 5, 16, 125, 753)], [125, 5, 17, 125, 377])
        self.assertEqual(ui.frames_view(753, 25)["value"], 753)
        self.assertEqual([ui.on_grid(n, 12.5) for n in (None, 1, 5, 16, 125, 381)], [False, False, True, False, True, False])

    def test_batch_size_comes_back(self):
        from forge_magi2 import ui

        image, video = ui.batch_view(0, 125), ui.batch_view(16, 81)
        self.assertEqual((image["label"], image["maximum"], image["value"]), ("Batch Size", 8, 8))
        self.assertEqual((video["label"], video["maximum"], video["step"], video["value"]), ("Frames", 241, 16, 81))


@unittest.skipUnless(forge_env.FORGE, "needs a Forge Neo checkout")
class FlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tiny
        from modules import shared, shared_init

        shared_init.initialize()  # Forge's options, which its other modules read while they are imported
        from modules import processing

        from forge_magi2 import files, integration, model

        cls.tiny, cls.integration, cls.shared = tiny, integration, shared
        cls.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.folder = Path(cls.temp.name)
        cls.context = tiny.installed("forge_magi2.engine", cls.folder)
        cls.pipeline = cls.context.__enter__()
        cls.engine = model.Magi2Engine(cls.folder / "magi2_tiny.safetensors")
        cls.components = files.Components(cls.folder / "qwen.safetensors", cls.folder / "turbo_vae", cls.folder / "ear_vae",
                                          cls.folder / "audio_latent_stats.safetensors", cls.folder / "Wan2.2_VAE.pth")
        cls.Txt2Img, cls.Img2Img = processing.StableDiffusionProcessingTxt2Img, processing.StableDiffusionProcessingImg2Img

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)
        cls.temp.cleanup()

    def setUp(self):
        self.state = types.SimpleNamespace(interrupted=False, skipped=False, stopping_generation=False, current_image=None, textinfo=None,
                                           sampling_step=0, sampling_steps=0, seen=[])
        self.state.assign_current_image = lambda image: (self.state.seen.append(image), setattr(self.state, "current_image", image))
        opts = types.SimpleNamespace(live_previews_enable=True, img2img_background_color="#ffffff", outdir_samples="", outdir_videos=str(self.folder / "out"), sd_model_checkpoint="tiny",
                                     magi2_keep_in_ram=False, magi2_save_json=False,
                                     forge_additional_modules=[], magi2_ffmpeg_path="")
        self.encoded, self.plain, self.engine.prompt, self.engine.references = [], [], None, None

        def encode_plain(path, prompts, code):
            self.plain += prompts
            return [torch.zeros(5, self.tiny.TEXT_DIM)]

        def encode_text(path, prompt, code, reference_groups=None):
            self.encoded.append(prompt)
            self.seen_groups = reference_groups
            generator = torch.Generator().manual_seed(len(prompt))
            return {"text": torch.randn(11, self.tiny.TEXT_DIM, generator=generator).bfloat16(), "prompt": prompt}

        info = types.SimpleNamespace(filename=str(self.engine.path))
        for patch in (mock.patch.object(self.shared, "state", self.state), mock.patch.object(self.shared, "opts", opts),
                      mock.patch.object(self.pipeline, "encode_text", encode_text), mock.patch.object(self.pipeline, "encode_plain", encode_plain),
                      mock.patch.object(self.integration, "select", lambda p: info),
                      mock.patch.object(self.integration.files, "find_components", lambda *a: self.components),
                      mock.patch.object(self.integration, "is_img2img", lambda p: hasattr(p, "init_images"))):
            patch.start()
            self.addCleanup(patch.stop)

    def processing(self, **extra):
        values = dict(width=64, height=64, batch_size=9, n_iter=1, sampler_name="Euler", steps=2, sd_model=self.engine, prompts=["a red kite"],
                      seeds=[7], all_seeds=[7], extra_network_data={}, extra_generation_params={},
                      cfg_scale=7.0, scheduler="Simple", script_args=())
        return types.SimpleNamespace(**values | extra)

    def generate(self, p, fps=12.5, sound=True, smooth=False, refine=False, references=None, video_sound=False):
        self.integration.before_process(p, fps, sound, smooth, refine, references, video_sound)
        self.integration.process(p)
        with torch.inference_mode():  # as Forge calls them
            p.init([], [], [])
            p.setup_conds()
            images = p.sample(conditioning=None, unconditional_conditioning=None)
        processed = types.SimpleNamespace(infotexts=["a red kite\nSteps: 2"], info="", comments="", video_path=None)
        self.integration.postprocess(p, processed)
        return images, processed

    def test_text_to_video(self):
        for fps in (12.5, 25):
            with self.subTest(fps):
                p = self.processing()
                images, processed = self.generate(p, fps)
                self.assertTrue(images.already_decoded)
                self.assertEqual(tuple(images[0].shape), (3, 64, 64))
                self.assertGreaterEqual(float(images[0].min()), -1)
                self.assertTrue(Path(processed.video_path).is_file(), processed.comments)
                self.assertEqual(p.extra_generation_params, {"MAGI-2 Frames": 9, "MAGI-2 FPS": f"{fps:g}", "MAGI-2 Sound": True})
                self.assertEqual((p.batch_size, p.cfg_scale), (9, 1.0))
        self.assertEqual(self.encoded.count("a red kite"), 1)  # the same prompt is read once
        self.assertEqual(self.state.sampling_steps, 2 * 4)
        self.assertEqual(len(self.state.seen), 4)

    def test_settings_next_to_the_video(self):
        self.shared.opts.magi2_save_json = True
        p = self.processing(prompt="um balão à noite <lora:x:1>", prompts=["um balão à noite "])
        _, processed = self.generate(p, sound=False)
        file = Path(processed.video_path).with_suffix(".json")
        text = file.read_text(encoding="utf-8")
        self.assertIn("um balão à noite <lora:x:1>", text)
        self.assertEqual(json.loads(text), {
            "prompt": "um balão à noite <lora:x:1>", "negative_prompt": "", "seed": 7, "width": 64, "height": 64, "frames": 9, "fps": 12.5,
            "video_fps": 12.5, "steps": 2, "sampler": "Euler", "scheduler": "MAGI-2", "cfg": 1.0, "sound": False, "smooth": False, "refine": False,
            "references": [], "reference_video_sound": False, "infotext": "a red kite\nSteps: 2"})

        self.shared.opts.magi2_save_json = False
        _, processed = self.generate(self.processing())
        self.assertTrue(Path(processed.video_path).is_file())
        self.assertFalse(Path(processed.video_path).with_suffix(".json").exists())

        self.shared.opts.magi2_save_json = True
        write_text = Path.write_text

        def full(path, *args, **kwargs):  # FFmpeg is given a text file too: only this one fails
            if path.suffix == ".json":
                raise OSError("disk full")
            return write_text(path, *args, **kwargs)

        with mock.patch.object(Path, "write_text", full), mock.patch("builtins.print") as said:
            _, processed = self.generate(self.processing())
        self.assertTrue(Path(processed.video_path).is_file(), processed.comments)
        self.assertTrue(any("disk full" in str(c.args[0]) for c in said.call_args_list if c.args))

    def test_every_sampler(self):
        clips = {}
        for name in contracts.SAMPLERS:
            with self.subTest(name):
                p = self.processing(sampler_name=name, steps=3)
                images, processed = self.generate(p)
                self.assertTrue(Path(processed.video_path).is_file())
                self.assertEqual(self.state.sampling_steps, p.magi2_request.evaluations * 4)
                self.assertEqual(self.state.sampling_step, self.state.sampling_steps - 1)
                clips[name] = images[0]
        for name in ("Heun", "DPM++ 2M", "LCM"):
            self.assertFalse(torch.equal(clips[name], clips["Euler"]), f"{name} ran as Euler")

    def test_first_frame(self):
        image = Image.new("RGB", (200, 100), "red")
        p = self.processing(init_images=[image], resize_mode=1)
        with mock.patch.object(self.pipeline, "sample_latents", wraps=self.pipeline.sample_latents) as spy:
            _, processed = self.generate(p)
        self.assertEqual(p.magi2_image.size, (64, 64))
        self.assertEqual(tuple(spy.call_args.kwargs["first_frame"].shape), (48, 1, 4, 4))
        self.assertTrue(Path(processed.video_path).is_file())

    def test_smooth(self):
        """The smoothing itself is replaced here: twice the frames, the same length, and no video lost when it fails."""
        def broken(*args, **kwargs):
            raise RuntimeError("out of memory")

        def twice(frames, *args, **kwargs):
            return np.repeat(frames, 2, axis=0)

        for run, fps, words in ((twice, 25, "Video saved"), (broken, 12.5, "not smoothed: out of memory")):
            with self.subTest(words), mock.patch.dict("sys.modules"):
                fake = types.SimpleNamespace(weights=lambda folder: Path("x"), load=lambda *a: None, smooth=run)
                sys.modules["forge_magi2.rife"] = fake
                with mock.patch.object(sys.modules["forge_magi2"], "rife", fake, create=True), \
                        mock.patch.object(self.integration.media, "export_video", return_value="clip.mp4") as spy:
                    p = self.processing()
                    _, processed = self.generate(p, smooth=True)
                self.assertEqual(spy.call_args.kwargs["fps"], fps)
                self.assertEqual(len(spy.call_args.args[0]) / fps, 9 / 12.5)
                self.assertEqual("MAGI-2 Smooth" in p.extra_generation_params, fps == 25)
                self.assertIn(words, processed.comments)

    def test_refine(self):
        """The network is replaced here: it changes nothing. The size, the frames, the sound and a failure are the real ones."""
        from forge_magi2 import rife
        from forge_magi2.engine import refiner

        def broken(*args, **kwargs):
            raise RuntimeError("out of memory")

        for predict, size, count, fps, words in ((lambda x, *a, **k: torch.zeros_like(x), 128, 17, 25, "Video saved"),
                                                 (broken, 64, 9, 12.5, "not refined: out of memory")):
            with self.subTest(words), mock.patch.object(self.integration.files, "require_refiner", lambda: (Path("a"), Path("b"))), \
                    mock.patch.object(refiner, "load", lambda *a: ([{}] * refiner.LAYERS, {})), mock.patch.object(refiner, "predict", predict), \
                    mock.patch.object(self.pipeline, "decode_samples", wraps=self.pipeline.decode_samples) as decode, \
                    mock.patch("forge_magi2.rife.clean_cuts", wraps=rife.clean_cuts) as clean, \
                    mock.patch.object(self.integration.media, "export_video", return_value="clip.mp4") as spy:
                p = self.processing()
                images, processed = self.generate(p, smooth=True, refine=True)
                self.assertEqual(clean.call_count, fps == 25)
                self.assertEqual(spy.call_args.args[0].shape, (count, size, size, 3))
                tile = decode.call_args.args[0]["recommended_tile_size"]
                self.assertTrue(tile and tile <= 512 or fps == 12.5, tile)
                self.assertEqual(tuple(images[0].shape), (3, size, size))
                self.assertEqual(spy.call_args.kwargs["fps"], fps)
                self.assertAlmostEqual(spy.call_args.args[1].shape[-1] / 44100, 9 / 12.5, delta=0.05)
                self.assertEqual("MAGI-2 Refine" in p.extra_generation_params, fps == 25)
                self.assertIn(words, processed.comments)
        self.assertEqual(self.plain, ["a red kite"])  # read once for both

    def test_refiner_files_are_checked_before_the_work(self):
        p = self.processing()
        with mock.patch.object(self.integration.files, "require_refiner", side_effect=Magi2Error("The refiner needs these files")):
            self.integration.before_process(p, 12.5, True, False, True)
        with self.assertRaisesRegex(Magi2Error, "The refiner needs"):
            p.init([], [], [])

    def test_references(self):
        """An image, a video with its sound and a sound, from the panel to the engine, together with a first frame."""
        from forge_magi2.engine.native import references as reader

        paths = [next(iter(g.values())) for g in self.tiny.REFERENCES[:2]]
        p = self.processing(prompt="@Image1 dances as in @Video1 <lora:x:1>", prompts=["@Image1 dances as in @Video1 "],
                            init_images=[Image.new("RGB", (64, 64), "red")], resize_mode=1)
        with mock.patch.object(reader, "IMAGE_BUCKETS", ((64, 64), (96, 64))), \
                mock.patch.object(self.pipeline, "encode_references", wraps=self.pipeline.encode_references) as read, \
                mock.patch.object(self.pipeline, "sample_latents", wraps=self.pipeline.sample_latents) as spy:
            _, processed = self.generate(p, references=paths, video_sound=True)
            groups = self.seen_groups
            again = self.processing(prompt="@Image1 waves", prompts=["@Image1 waves"])
            self.generate(again, references=paths, video_sound=True)
            quiet = self.processing(prompt="@Video1", prompts=["@Video1"])
            _, silent = self.generate(quiet, references=paths)
        self.assertTrue(Path(processed.video_path).is_file(), processed.comments)
        self.assertIn("2 steps often gives a metallic voice", processed.comments)
        self.assertNotIn("metallic", silent.comments)
        self.assertEqual(groups, [{"image_path": paths[0]}, {"video_path": paths[1], "audio_path": paths[1]}])
        self.assertEqual(p.extra_generation_params["MAGI-2 References"], "1 image, 1 video, sound of the videos")
        self.assertEqual(self.seen_groups, [{"image_path": paths[0]}, {"video_path": paths[1]}])  # the picture alone, unless asked
        self.assertEqual(quiet.extra_generation_params["MAGI-2 References"], "1 image, 1 video")
        self.assertEqual(spy.call_args_list[2].kwargs["ref_latents"]["ref_audios"], [])
        given = spy.call_args_list[0].kwargs
        self.assertEqual([len(given["ref_latents"][k]) for k in ("ref_images", "ref_videos", "ref_audios", "audio_parents")], [1, 1, 1, 1])
        self.assertIsNotNone(given["first_frame"])
        self.assertEqual(read.call_count, 2)  # the same files are read once

    def test_wrong_references(self):
        picture = next(iter(self.tiny.REFERENCES[0].values()))
        for files, prompt, words in (([], "@Image1 sings", "names @Image1, and References does not have it"), ([picture], "@Image2 sings", "names @Image2"),
                                     ([str(self.folder / "notes.txt")], "", "notes.txt is not an image"), ([str(self.folder / "gone.png")], "", "gone.png was not found")):
            with self.subTest(words):
                p = self.processing(prompt=prompt)
                self.integration.before_process(p, 12.5, True, False, False, files)
                with self.assertRaisesRegex(Magi2Error, words):
                    p.init([], [], [])

    def test_caption_as_json(self):
        """Regional Boxes' caption reaches the model as the text it was trained with, also when its braces were taken away."""
        caption = {"global_layer": {"context": "Night market"}, "dynamic_layer": {"timeline_segments": [
            {"segment_basic_info": {"timestamp_range": "00:00.0-00:09.0", "segment_description": "Rain."}}]}}
        written = json.dumps(caption) + " <lora:dmd2:1>, film grain"
        texts = []
        for made in (json.dumps(caption) + " , film grain", json.dumps(caption).replace("{", "").replace("}", "") + " , film grain"):
            _, processed = self.generate(self.processing(prompt=written, prompts=[made]))
            texts.append(self.encoded[-1])
            self.assertIn("speaks of 9 seconds and the video has 0.7", processed.comments)
        self.assertEqual(texts[0], texts[1])
        self.assertTrue(texts[0].startswith("# global_layer\n\ncontext:Night market"), texts[0])
        self.assertIn("timestamp_range:00:00.0-00:09.0", texts[0])
        self.assertTrue(texts[0].endswith("film grain\n") and "lora" not in texts[0], texts[0])

    def test_model_stays_in_ram_until_another_one_works(self):
        from forge_magi2.engine import kept_ram

        for keep in (True, False):
            self.shared.opts.magi2_keep_in_ram = keep
            with self.subTest(keep), mock.patch.object(self.pipeline, "sample_latents", wraps=self.pipeline.sample_latents) as spy:
                self.generate(self.processing())
                self.assertEqual((spy.call_args.args[0]["swap"].keep_in_ram, kept_ram.KEEP), (keep, keep))
        kept_ram._packs["model", 2] = {"gu_q": torch.zeros(8)}
        with mock.patch.object(self.integration, "select", lambda p: None):
            self.integration.before_process(self.processing())
        self.assertEqual(kept_ram.held(), 0)

    def test_interrupt(self):
        p = self.processing()
        assign = self.state.assign_current_image
        self.state.assign_current_image = lambda image: (assign(image), setattr(self.state, "interrupted", True))
        images, processed = self.generate(p)
        self.assertEqual(tuple(images[0].shape), (3, 64, 64))
        self.assertIsNone(processed.video_path)
        self.assertIn("interrupted", processed.comments)

    def test_wrong_settings_stop_the_generation(self):
        for extra, words in (({"n_iter": 2}, "Batch Count"), ({"enable_hr": True}, "Hires"), ({"sampler_name": "Euler a"}, "sampler"),
                             ({"batch_size": 1}, "at least 5 frames"), ({"init_images": [None]}, "input image")):
            with self.subTest(words):
                p = self.processing(**extra)
                self.integration.before_process(p, 12.5, True)
                with self.assertRaisesRegex(Magi2Error, words):
                    p.init([], [], [])

    def test_loras(self):
        params = types.SimpleNamespace(positional=["dmd2_v3", "0.8"], named={})
        p = self.processing(extra_network_data={"lora": [params]})
        with mock.patch.object(self.integration.files, "lora_path", lambda name: Path(f"{name}.safetensors")):
            self.assertEqual(self.integration.loras(p), [{"path": Path("dmd2_v3.safetensors"), "strength": 0.8, "skip_layers": "auto"}])

    def test_the_space_of_a_lora_is_not_part_of_the_prompt(self):
        self.generate(self.processing(prompts=["a red kite "]))
        self.assertEqual(self.encoded, ["a red kite"])

    def test_ram_cache(self):
        from forge_magi2.engine import w4a8_ops

        for free, cache in ((None, 0), (16, 0), (30, 10), (175, 136.5)):
            with self.subTest(free), mock.patch.object(w4a8_ops, "_mem_available_bytes", lambda free=free: free and free * 2**30):
                self.assertAlmostEqual(self.integration.ram_cache_gb(), cache)
                self.assertAlmostEqual(self.integration.ram_cache_gb(14), max(0, cache - 14))

    def test_room_for_the_finished_video(self):
        long = Request(width=896, height=512, frames=189, refine=True)
        self.assertAlmostEqual(self.integration.video_gb(long), 2 * 1920 * 1088 * 378 * 12 / 2**30)
        self.assertLess(self.integration.video_gb(Request()), 1)
        frames = torch.rand(3, 8, 8, 3) * 1.2 - 0.1
        np.testing.assert_array_equal(self.integration.to_pixels(frames), frames.clamp(0, 1).mul(255).round().to(torch.uint8).numpy())

    def test_long_timeline_is_noticed(self):
        _, processed = self.generate(self.processing(prompts=["Shot 1, 0 to 9 seconds: rain"]))
        self.assertIn("speaks of 9 seconds and the video has 0.7", processed.comments)

    def test_prompts_are_not_read_in_groups(self):
        """img2img's Batch tab prepares the prompts of the next images together in newer versions of Forge Neo."""
        try:
            from modules.conditioning_batch import ConditioningBatch
        except ImportError:
            self.skipTest("this Forge Neo does not group prompts")
        p = self.processing(refiner_checkpoint_info=None)
        self.integration.before_process(p, 12.5, True)
        future = mock.Mock()
        opts = types.SimpleNamespace(**dict.fromkeys(("CLIP_stop_at_last_layers", "emphasis"), 1))
        with mock.patch.object(self.shared, "opts", opts):
            ConditioningBatch([(future, 0)]).setup_conds(p)
        self.assertIsNone(p.c)
        future.setup_conds.assert_not_called()

    def test_direct_calls_explain_themselves(self):
        for call in (self.engine.get_learned_conditioning, self.engine.encode_first_stage, self.engine.decode_first_stage):
            with self.assertRaisesRegex(Magi2Error, "own panel"):
                call(None)
        self.assertGreater(self.engine.get_prompt_lengths_on_ui("a red kite")[0], 2)


if __name__ == "__main__":
    unittest.main()
