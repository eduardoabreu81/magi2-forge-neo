"""MAGI-2 behind Forge's own Generate, in txt2img and img2img.

Forge calls init, setup_conds and sample of the processing object for the input image, the prompt and the sampling. For
a MAGI-2 checkpoint these three are replaced on that one object, and the engine does the work. Forge then handles the
first frame as its image, and the MP4 goes to its folder for videos.
"""

import functools
import json
import sys
import uuid
from pathlib import Path

import numpy as np
import torch

from . import files, host, media, references
from . import prompt as prompts
from .contracts import SAMPLERS, SCHEDULE, Magi2Error, Request, prompt_seconds

REPLACED = ("init", "setup_conds", "sample")
JSON_SETTING = "magi2_save_json"
LATENT_UPSCALE = 3  # img2img's resize mode that works on Forge's own latents


def select(p):
    """The checkpoint of this generation when it is MAGI-2."""
    from modules import sd_models, shared

    name = getattr(p, "override_settings", {}).get("sd_model_checkpoint", shared.opts.sd_model_checkpoint)
    info = sd_models.get_closet_checkpoint_match(name)
    return info if info is not None and files.is_magi2(info.filename) else None


def is_img2img(p) -> bool:
    from modules import processing

    return isinstance(p, processing.StableDiffusionProcessingImg2Img)


def validate(p) -> None:
    if getattr(p, "n_iter", 1) != 1:
        raise Magi2Error("MAGI-2 makes one video at a time: set Batch Count to 1. Frames sets the video length.")
    if getattr(p, "enable_hr", False) or getattr(p, "txt2img_upscale", False):
        raise Magi2Error("Turn off Hires. fix for MAGI-2.")
    if getattr(p, "script_args", ()) and p.script_args[0] not in (0, None, "None"):
        raise Magi2Error("Select Script: None for MAGI-2.")
    if is_img2img(p):
        if not getattr(p, "init_images", None) or p.init_images[0] is None:
            raise Magi2Error("Add an input image: in img2img it is the first frame of the video.")
        if getattr(p, "image_mask", None) is not None:
            raise Magi2Error("MAGI-2 does not inpaint. Use the img2img tab: the image is the first frame of the video.")
        if getattr(p, "resize_mode", 0) == LATENT_UPSCALE:
            raise Magi2Error("MAGI-2 does not have the latent upscale resize mode. Choose another one.")


def before_process(p, fps=None, sound=True, smooth=False, refine=False, reference_files=None, video_sound=False) -> None:
    """Before Forge loads the model. Forge logs and swallows what a script raises, so an error waits for init, which
    Forge calls itself."""
    for name in REPLACED:
        p.__dict__.pop(name, None)  # img2img's Batch tab uses the same object again
    p.magi2_request = p.magi2_result = None
    p.magi2_note = ""
    info = select(p)
    if info is None:
        release()
        return
    try:
        prepare(p, info, fps, sound, smooth, refine, reference_files, video_sound)
    except Magi2Error as error:
        print(f"[MAGI-2] {error}")

        def stop(*args, error=error, **kwargs):
            raise error

        p.init = stop


def release() -> None:
    """Another model is going to work: the experts kept in RAM make room for it."""
    kept = sys.modules.get(f"{__package__}.engine.kept_ram")
    if kept is not None and kept.held():
        kept.drop()


def written_prompt(p) -> str:
    prompt = getattr(p, "prompt", "")
    return prompt if isinstance(prompt, str) else str(next(iter(prompt or []), ""))


def prepare(p, info, fps, sound, smooth, refine, reference_files, video_sound) -> None:
    from modules import shared

    from .contracts import DEFAULT_FPS

    validate(p)
    files.check_parts(info.filename)
    first_frame = is_img2img(p)
    asked = p.width, p.height, p.batch_size
    request = Request(width=p.width, height=p.height, frames=p.batch_size, fps=fps or DEFAULT_FPS, sound=bool(sound),
                      sampler=p.sampler_name or "Euler", steps=p.steps, smooth=smooth, refine=refine)
    selected = getattr(p, "override_settings", {}).get("forge_additional_modules", shared.opts.forge_additional_modules) or []
    ffmpeg = media.find_ffmpeg(getattr(shared.opts, "magi2_ffmpeg_path", ""))
    if reference_files:
        from .engine.native import references as reader
        from .engine.native import text_encoder

        reader.FFMPEG = text_encoder.FFMPEG = ffmpeg
    p.magi2_written = written_prompt(p)
    p.magi2_references = references.groups(reference_files, p.magi2_written, bool(video_sound))
    components = files.find_components(info.filename, selected).require(first_frame or references.needs_images(p.magi2_references))
    if request.smooth:
        smoother_file()  # downloaded now, and not after minutes of work
    if request.refine:
        files.require_refiner()

    p.width, p.height, p.batch_size, p.sampler_name = request.width, request.height, 1, request.sampler
    if asked != (request.width, request.height, request.frames):
        print(f"[MAGI-2] {asked[0]}x{asked[1]} with {asked[2]} frames -> {request.width}x{request.height} with {request.frames} "
              "(sizes are multiples of 16, and frames 4n + 1)")
    p.magi2_request, p.magi2_components, p.magi2_image = request, components, None
    p.disable_extra_networks = True  # Forge would apply the LoRAs to its own UNet; the engine applies them here
    p.init = functools.partial(init, p)
    p.setup_conds = functools.partial(setup_conds, p)
    p.sample = functools.partial(sample, p)


def process(p) -> None:
    """After Forge corrected the sampler and scheduler names."""
    request = getattr(p, "magi2_request", None)
    if request is None:
        return
    p.cfg_scale, p.scheduler = 1.0, SCHEDULE
    p.extra_generation_params.update({"MAGI-2 Frames": request.frames, "MAGI-2 FPS": f"{request.fps:g}", "MAGI-2 Sound": request.sound})
    if request.smooth:
        p.extra_generation_params["MAGI-2 Smooth"] = True
    if request.refine:
        p.extra_generation_params["MAGI-2 Refine"] = True
    if p.magi2_references:
        p.extra_generation_params["MAGI-2 References"] = references.describe(p.magi2_references)


def init(p, *args) -> None:
    """The input image at the size of the video, with Forge's resize modes."""
    if not getattr(p.sd_model, "is_magi2", False):
        raise Magi2Error("Forge Neo did not load the MAGI-2 checkpoint. See the console.")
    if not is_img2img(p):
        return
    from modules import images, shared

    image = images.flatten(p.init_images[0], shared.opts.img2img_background_color)
    p.magi2_image = images.resize_image(p.resize_mode, image, p.width, p.height).convert("RGB")


def setup_conds(p) -> None:
    p.c = p.uc = None  # the engine reads the prompt itself, brackets and JSON included


def loras(p) -> list[dict]:
    found = []
    for params in (getattr(p, "extra_network_data", None) or {}).get("lora", []):
        name, *weights = params.positional
        try:
            strength = float(params.named.get("unet", weights[1] if len(weights) > 1 else weights[0] if weights else 1.0))
        except ValueError:
            raise Magi2Error(f"The weight of the LoRA {name} is not a number.") from None
        found.append({"path": files.lora_path(name), "strength": strength, "skip_layers": "auto"})
    return found


REFINER_GB = 14
FEW_STEPS = 12
REFINED_TILE = 512


def ram_cache_gb(reserved: float = 0.0) -> float:
    """RAM for the experts that were already read. Of what is free now, 20 GB or 22% stay free for everything else. The
    engine's own reading knows the limit of a container, where the system shows the memory of the whole server, and counts
    the experts kept from the last video as free."""
    from .engine.w4a8_ops import _mem_available_bytes

    free = (_mem_available_bytes() or 0) / 2**30
    return max(0.0, free - max(20.0, 0.22 * free) - reserved)


def video_gb(request: Request) -> float:
    """RAM for the finished frames, before they are uint8: with the experts kept in RAM, nothing else makes room for them."""
    from .engine import refiner

    width, height, frames = request.width, request.height, request.frames
    if request.refine:
        (width, height), frames = refiner.trained_size(width, height), 2 * frames
    # twice: the engine makes them once more when it moves them from the card
    return 2 * width * height * frames * 3 * 4 / 2**30


def sample(p, *args, **kwargs):
    """The whole generation. Returns the first frame as Forge's decoded image; the video waits in p.magi2_result."""
    from modules import processing, shared

    request = p.magi2_request
    try:
        first = generate(p, request)
    except host.Interrupted:
        print("[MAGI-2] interrupted")
        preview = shared.state.current_image
        first = torch.zeros(3, request.height, request.width)
        if preview is not None:
            pixels = np.asarray(preview.convert("RGB").resize((request.width, request.height)), dtype=np.float32) / 255
            first = torch.from_numpy(pixels).permute(2, 0, 1)
    return processing.DecodedSamples([first * 2 - 1])


def generate(p, request: Request) -> torch.Tensor:
    from modules import shared

    from .engine import pipeline

    engine, components, state = p.sd_model, p.magi2_components, shared.state
    code = files.paths.find_magi2_code_dir()
    adapters = loras(p)

    state.textinfo = "MAGI-2: reading the prompt"
    prompt = prompts.text_for_model(p.prompts[0], p.magi2_written)
    groups = p.magi2_references
    key = prompt, str(components.text_encoder), references.key(groups)
    if engine.prompt is None or engine.prompt[0] != key:
        engine.prompt, engine.plain_prompt = (key, pipeline.encode_text(components.text_encoder, prompt, code, reference_groups=groups or None)), None
    if request.refine and engine.plain_prompt is None:
        engine.plain_prompt = pipeline.encode_plain(components.text_encoder, [engine.prompt[1]["prompt"]], code)
    pipeline.check_interrupted()

    seen = None
    if groups:
        if engine.references is None or engine.references[0] != key[2]:
            state.textinfo = "MAGI-2: reading the references"
            engine.references = key[2], pipeline.encode_references({"groups": groups}, components.image_encoder, components.sound_decoder, code)
        seen = engine.references[1]
        pipeline.check_interrupted()

    first_frame = None
    if p.magi2_image is not None:
        state.textinfo = "MAGI-2: reading the first frame"
        first_frame = pipeline.encode_first_frame(components.image_encoder, p.magi2_image, request.width, request.height, code)

    state.textinfo = None
    state.sampling_step = 0

    def progress(done, total, **kwargs):
        # one tick per layer: a step can take a minute
        total = total * request.evaluations // request.steps
        state.sampling_steps, state.sampling_step = total, min(done, total - 1)

    def preview(step, clean):
        if shared.opts.live_previews_enable:
            state.assign_current_image(pipeline._latent_preview_rgb(clean[:, clean.shape[1] // 2]))

    keep = bool(getattr(shared.opts, "magi2_keep_in_ram", False))
    swap = pipeline.SwapConfig(ram_cache_gb=ram_cache_gb((REFINER_GB if request.refine else 0) + video_gb(request) if keep else 0), keep_in_ram=keep)
    bundle = {"model_path": engine.path, "code_dir": code, "swap": swap, "loras": adapters or None}
    samples = pipeline.sample_latents(bundle, engine.prompt[1], request.width, request.height, request.seconds, request.fps, request.steps, 8,
                                      int(p.seeds[0]), first_frame=first_frame, ref_latents=seen, sampler_name=SAMPLERS[request.sampler],
                                      progress_cb=progress, film_cb=preview)

    if request.refine:
        samples = refined(p, request, samples, engine.plain_prompt)

    state.textinfo = "MAGI-2: decoding the video and the sound"
    frames, audio, _ = pipeline.decode_samples(samples, components.video_decoder, components.sound_decoder, tile_size=-1)
    frames = frames[:2 * request.frames - 1 if request.refine else request.frames]  # at 25 FPS the engine repeats the last one
    first = frames[0].permute(2, 0, 1).float().cpu()
    pixels = to_pixels(frames)
    del frames
    if request.refine:  # it doubles the frames across the cuts too
        from . import rife

        pixels, mixed = rife.clean_cuts(pixels)
        if mixed:
            print(f"[MAGI-2] refiner: {mixed} mixed frames between scenes replaced")
    sound = audio["waveform"][0].float().cpu().numpy() if request.sound else None
    if request.smooth:
        state.textinfo = "MAGI-2: smoothing the motion"
        pixels = smoothed(p, request, pixels)
    p.magi2_result = pixels, sound, int(audio["sample_rate"])
    state.textinfo = None
    return first


def refined(p, request: Request, samples: dict, texts: list) -> dict:
    """About twice the size and twice the frames, redrawn in one step. The clip is ready at this point: when the refiner
    fails, it is decoded as it is."""
    from modules import shared

    from .engine import pipeline, refiner

    device, state = pipeline.get_device(), shared.state
    weights = None

    def tick(layer):
        pipeline.check_interrupted()
        state.textinfo = f"MAGI-2: refining, {layer + 1} of {refiner.LAYERS}"

    state.textinfo = "MAGI-2: loading the refiner"
    try:
        pipeline.free_memory(device, unload_models=True)
        weights = refiner.load(*map(str, files.require_refiner()), device)
        width, height = refiner.trained_size(request.width, request.height)
        larger = refiner.refine(samples, texts, weights, width, height, int(p.seeds[0]), device, tick)
        # the size of the tiles was chosen for the smaller clip: decoded whole, this one fills the card and starts again
        return {**larger, "recommended_tile_size": min(samples.get("recommended_tile_size") or REFINED_TILE, REFINED_TILE)}
    except host.Interrupted:
        raise
    except Exception as error:
        print(f"[MAGI-2] the video was not refined: {error}")
        request.refine = False
        p.extra_generation_params.pop("MAGI-2 Refine", None)
        p.magi2_note = f"MAGI-2: the video was not refined: {error}\n"
        return samples
    finally:
        del weights
        pipeline.free_memory(device, unload_models=False)


def to_pixels(frames: torch.Tensor) -> np.ndarray:
    """uint8, one frame at a time: 15 seconds in 1920x1088 are 9 GB as they are, and every copy would be another 9."""
    pixels = np.empty(tuple(frames.shape), np.uint8)
    for i, frame in enumerate(frames):
        pixels[i] = frame.clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
    return pixels


def smoother_file() -> Path:
    from . import rife

    return rife.weights(Path(host.folder_paths.models_dir) / "magi2")


def smoothed(p, request: Request, pixels: np.ndarray) -> np.ndarray:
    """Twice the frames. The video is ready at this point: when smoothing fails, it is saved as it is."""
    from . import rife
    from .engine import pipeline

    device = pipeline.get_device()
    try:
        return rife.smooth(pixels, rife.load(smoother_file(), device), device, check=pipeline.check_interrupted)
    except host.Interrupted:
        raise
    except Exception as error:
        print(f"[MAGI-2] the video was not smoothed: {error}")
        request.smooth = False
        p.extra_generation_params.pop("MAGI-2 Smooth", None)
        p.magi2_note = f"MAGI-2: the video was not smoothed: {error}\n"
        return pixels
    finally:
        pipeline.free_memory(device, unload_models=False)


def postprocess(p, processed) -> None:
    """Forge logs and swallows what a script raises, so a problem here goes to the comments under the result."""
    request, result = getattr(p, "magi2_request", None), getattr(p, "magi2_result", None)
    if request is None:
        return
    p.magi2_result = None
    p.batch_size = request.frames  # for the next image of img2img's Batch tab
    if result is None:
        processed.comments += "MAGI-2: no video, the generation was interrupted\n"
        return
    try:
        processed.video_path = write(p, processed, request, *result)
        processed.comments += f"Video saved to {processed.video_path}\n{p.magi2_note}"
    except Exception as error:
        print(f"[MAGI-2] {error}")
        processed.comments += f"MAGI-2: {error}\n"
    if request.sound and request.steps < FEW_STEPS and references.has_sound(p.magi2_references):
        processed.comments += (f"A reference sound with {request.steps} steps often gives a metallic voice. Use 16 steps without the fast LoRA "
                               "for a clean one.\n")
    end = prompts.caption_seconds(p.magi2_written) or prompt_seconds(p.prompts[0])
    if end > request.seconds + 0.5:
        processed.comments += (f"The prompt speaks of {end:g} seconds and the video has {request.seconds:.1f}. "
                               "Raise Frames or shorten the timeline.\n")


def write(p, processed, request: Request, pixels, sound, rate) -> str:
    from modules import shared

    infotext = processed.infotexts[0] if processed.infotexts else processed.info
    folder = Path(shared.opts.outdir_samples or shared.opts.outdir_videos)  # where Forge puts its own videos
    video = media.export_video(pixels, sound, folder / f"magi2-{int(p.all_seeds[0])}-{uuid.uuid4().hex[:8]}.mp4", fps=request.video_fps, rate=rate,
                               ffmpeg=getattr(shared.opts, "magi2_ffmpeg_path", ""), infotext=infotext,
                               cancelled=lambda: shared.state.interrupted)
    if getattr(shared.opts, JSON_SETTING, True):
        write_settings(p, video, request, infotext)
    return video


def write_settings(p, video, request: Request, infotext) -> None:
    """What the video was made with, in a .json file next to it. The video is saved at this point: a problem here is only
    told. fps is the one asked for, and video_fps the one of the file, which Smooth and Refine double."""
    settings = dict(prompt=p.magi2_written, negative_prompt=getattr(p, "negative_prompt", ""), seed=int(p.all_seeds[0]), width=request.width,
                    height=request.height, frames=request.frames, fps=request.fps, video_fps=request.video_fps, steps=request.steps,
                    sampler=request.sampler, scheduler=p.scheduler, cfg=p.cfg_scale, sound=request.sound, smooth=request.smooth, refine=request.refine,
                    references=[Path(next(iter(g.values()))).name for g in p.magi2_references],
                    reference_video_sound=references.has_video_sound(p.magi2_references), infotext=infotext)
    try:
        Path(video).with_suffix(".json").write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError as error:
        print(f"[MAGI-2] the settings could not be written next to the video: {error}")


def paste(infotext, params) -> None:
    """Reading a video's settings back: Frames is Forge's Batch size."""
    if "MAGI-2 Frames" in params:
        params["Batch size"] = params["MAGI-2 Frames"]
