"""The MAGI-2 panel, and what a MAGI-2 checkpoint changes in Forge's own controls: Batch Size becomes Frames, the sampler
list keeps what the engine has, and the controls without a use (schedule, CFG, Batch Count) leave the screen."""

import html

import gradio as gr

from . import files, references
from .contracts import (
    DEFAULT_FPS,
    DEFAULT_FRAMES,
    FPS,
    FRAME_STEP,
    MIN_FRAMES,
    SAMPLERS,
    STEPS,
    Magi2Error,
    align_frames,
    duration_text,
    max_frames,
)

COMPONENTS = {}
PANELS = []
NATIVE = ("batch_size", "batch_count", "sampling", "scheduler", "cfg_scale", "steps")
SETTINGS = ("setting_sd_model_checkpoint", "setting_sd_modules", "forge_ui_preset")


def start_hidden(component):
    """The Gradio 6 port of Forge turns visible=False of the constructor into something a later update cannot undo when
    the tab was never opened. Set afterwards, it can."""
    component.visible = False
    return component


def capture(component, **kwargs):
    elem_id = getattr(component, "elem_id", None)
    if not elem_id:
        return
    COMPONENTS[elem_id] = component
    if elem_id in ("txt2img_batch_size", "img2img_batch_size"):
        key = elem_id.replace("batch_size", "magi2_duration")
        if key not in COMPONENTS:
            COMPONENTS[key] = start_hidden(gr.Markdown(value="", elem_id=key))
    if elem_id in SETTINGS:
        bind_all()


def frames_view(frames, fps) -> dict:
    """The Batch Size slider as Frames, in steps of 4."""
    top = max_frames(fps)
    return {"minimum": MIN_FRAMES, "maximum": top, "step": FRAME_STEP, "label": "Frames", "visible": True,
            "value": min(top, align_frames(frames or DEFAULT_FRAMES))}


def on_grid(frames, fps) -> bool:
    return bool(frames) and int(frames) == frames and MIN_FRAMES <= frames <= max_frames(fps) and (frames - 1) % FRAME_STEP == 0


def batch_view(rate, value) -> dict:
    """What Forge makes of the slider for a preset with this frame rate (main_entry.on_preset_change)."""
    if rate > 1:
        return {"minimum": 1, "maximum": rate * 15 + 1, "step": rate, "label": "Frames", "value": min(rate * 15 + 1, int(value or 1))}
    return {"minimum": 1, "maximum": 8, "step": 1, "label": "Batch Size", "value": min(8, max(1, int(value or 1)))}


def is_active(checkpoint) -> bool:
    from modules import sd_models

    info = sd_models.get_closet_checkpoint_match(checkpoint)
    return info is not None and files.is_magi2(info.filename)


def describe(checkpoint, modules) -> tuple[str, str]:
    """(what the panel says, the list of files)."""
    from modules import sd_models
    from modules_forge import main_entry

    path = sd_models.get_closet_checkpoint_match(checkpoint).filename
    try:
        files.check_experts(path)
    except Magi2Error as error:
        return html.escape(str(error)), ""
    refiner = files.find_refiner()
    selected = [main_entry.module_list.get(m.replace("\\", "/").rsplit("/", 1)[-1], m) for m in modules or []]
    found = files.find_components(path, selected)
    lines = []
    for name, (label, wanted) in found.LABELS.items():
        value = getattr(found, name)
        lines.append(f"**{label}:** " + (html.escape(value.name) if value else f"missing, `{wanted}`"))
    absent = [f"`{n}`" for n, p in zip((f"{files.REFINER}/", files.REFINER_LORA), refiner) if p is None]
    lines.append("**Refiner, optional:** " + (f"missing, {' and '.join(absent)}" if absent else html.escape(refiner[0].name)))
    missing = found.missing(first_frame=False)
    if missing:
        return "Put these files in `models/magi2`: " + ", ".join(f"`{m}`" for m in missing), "  \n".join(lines)
    return "Video and sound are made together. In img2img, the input image is the first frame.", "  \n".join(lines)


NO_REFERENCES = ("People, things, a motion or a voice for the video to use. Each file gets a name to write in the prompt: "
                 "*@Image1 walks into the kitchen of @Image2 and speaks with the voice of @Audio1.*")


def reference_names(paths) -> str:
    lines = [f"**{name}** {html.escape(file)}" if name else f"{html.escape(file)}: not an image, a video or a sound"
             for name, file in references.names(paths)]
    return "Names for the prompt: " + "  \n".join(["", *lines]) if lines else NO_REFERENCES


class Panel:
    def __init__(self, img2img: bool):
        self.tab = "img2img" if img2img else "txt2img"
        self.bound = False
        self.saved = gr.State({"active": False})
        with gr.Accordion("MAGI-2 Video", open=True, elem_id=f"{self.tab}_magi2_panel") as self.accordion:
            start_hidden(self.accordion)
            with gr.Row():
                self.fps = gr.Radio([(f"{f:g}", f) for f in FPS], value=DEFAULT_FPS, label="FPS", elem_id=f"{self.tab}_magi2_fps")
                self.smooth = gr.Checkbox(value=False, label="Smooth to 25 FPS", elem_id=f"{self.tab}_magi2_smooth")
                self.refine = gr.Checkbox(value=False, label="Refine to 2x size and 25 FPS", elem_id=f"{self.tab}_magi2_refine")
                self.sound = gr.Checkbox(value=True, label="Include sound", elem_id=f"{self.tab}_magi2_sound")
            with gr.Accordion("References", open=False, elem_id=f"{self.tab}_magi2_references_panel"):
                self.references = gr.File(label="Images, videos and sounds", file_count="multiple", type="filepath",
                                          file_types=["image", "video", "audio"], elem_id=f"{self.tab}_magi2_references")
                self.video_sound = gr.Checkbox(value=False, label="Use the sound of the videos too", elem_id=f"{self.tab}_magi2_reference_sound")
                self.names = gr.Markdown(NO_REFERENCES, elem_id=f"{self.tab}_magi2_reference_names")
                self.references.change(reference_names, inputs=[self.references], outputs=[self.names], queue=False, show_progress=False)
            self.status = gr.Markdown("", elem_id=f"{self.tab}_magi2_status")
            with gr.Accordion("Files", open=False):
                self.files = gr.Markdown("", elem_id=f"{self.tab}_magi2_files")
        PANELS.append(self)

    @property
    def inputs(self):
        return [self.fps, self.sound, self.smooth, self.refine, self.references, self.video_sound]  # the order of integration.before_process

    @property
    def needed(self):
        return [f"{self.tab}_{n}" for n in (*NATIVE, "magi2_duration")] + list(SETTINGS)

    def bind(self) -> None:
        if self.bound or gr.context.Context.root_block is None or any(n not in COMPONENTS for n in self.needed):
            return
        frames, count, sampler, scheduler, cfg, steps = (COMPONENTS[f"{self.tab}_{n}"] for n in NATIVE)
        duration = COMPONENTS[f"{self.tab}_magi2_duration"]
        checkpoint, modules, preset = (COMPONENTS[n] for n in SETTINGS)
        all_samplers = list(sampler.choices)

        # the sampler is not an input: Gradio refuses a value outside of the shortened list, and the value a preset
        # brings on the way out of MAGI-2 is one of those
        inputs = [checkpoint, modules, preset, self.fps, self.saved, frames, cfg, steps]
        outputs = [self.accordion, self.status, self.files, self.saved, duration, frames, count, sampler, scheduler, cfg, steps]

        def update(checkpoint, modules, preset, fps, saved, frames, cfg, steps):
            active, was = is_active(checkpoint), dict(saved or {})
            if not active and not was.get("active"):
                return [gr.update(visible=False), *[gr.skip()] * (len(outputs) - 1)]
            if active:
                status, summary = describe(checkpoint, modules)
                new = was if was.get("active") else {"active": True, "preset": preset, "frames": frames, "cfg": cfg, "steps": steps}
                new = {**new, "shown": preset}
                view = frames_view(frames if was.get("active") and on_grid(frames, fps) else DEFAULT_FRAMES, fps)
                own = [gr.update(value=1, visible=False), gr.update(choices=list(SAMPLERS)), gr.update(visible=False),
                       gr.update(value=1.0, visible=False), gr.update()]
                if not was.get("active"):
                    own[1], own[4] = gr.update(choices=list(SAMPLERS), value="Euler"), gr.update(value=STEPS)
                return [gr.update(visible=True), status, summary, new,
                        gr.update(value=duration_text(view["value"], fps), visible=True), gr.update(**view), *own]

            from .presets import batch

            # Batch Size as this preset has it, or as the user had it before MAGI-2 in the same preset
            rate, size = batch(preset, self.tab)
            same = preset == was.get("preset")
            slider = gr.update(**batch_view(rate, was.get("frames") if same else size), visible=True)
            back = [gr.update(visible=True), gr.update(choices=all_samplers), gr.update(visible=True)]
            if not same:  # the new preset has already set its own CFG and steps
                native = [slider, *back, gr.update(visible=True), gr.update()]
            else:
                native = [slider, *back, gr.update(value=was.get("cfg"), visible=True), gr.update(value=was.get("steps"))]
            return [gr.update(visible=False), "", "", {"active": False}, gr.update(value="", visible=False), *native]

        def length(frames, fps, saved, checkpoint, preset):
            """After Frames. A new preset with the same checkpoint turns the slider into its own Batch Size: this undoes it.
            Otherwise the slider is left alone, since the user may be typing."""
            if not (saved or {}).get("active") or not is_active(checkpoint):
                return gr.skip(), gr.skip(), gr.skip()
            view = frames_view(frames if on_grid(frames, fps) else DEFAULT_FRAMES, fps)
            if preset != saved.get("shown"):
                return gr.update(**view), duration_text(view["value"], fps), {**saved, "shown": preset}
            return gr.skip(), duration_text(frames_view(frames, fps)["value"], fps), gr.skip()

        def limit(frames, fps, saved):
            """After FPS: Frames stays, unless the longest video at this rate is shorter."""
            if not (saved or {}).get("active"):
                return gr.skip(), gr.skip()
            view = frames_view(frames, fps)
            return gr.update(**view), duration_text(view["value"], fps)

        quiet = {"queue": False, "show_progress": False}
        for event in (checkpoint.change, modules.change):
            event(update, inputs=inputs, outputs=outputs, **quiet)
        frames.change(length, inputs=[frames, self.fps, self.saved, checkpoint, preset], outputs=[frames, duration, self.saved], **quiet)
        for control in (self.fps, self.refine):  # the refiner makes the frames in between too
            control.change(lambda fps, refine: (gr.update(visible=fps == DEFAULT_FPS and not refine), gr.update(visible=fps == DEFAULT_FPS)),
                           inputs=[self.fps, self.refine], outputs=[self.smooth, self.refine], **quiet)
        self.fps.change(limit, inputs=[frames, self.fps, self.saved], outputs=[frames, duration], **quiet)
        gr.context.Context.root_block.load(update, inputs=inputs, outputs=outputs, **quiet)
        self.bound = True


def bind_all(*args) -> list:
    for panel in PANELS:
        panel.bind()
    return []


def check_bindings(*args) -> None:
    # Forge also builds panels it never shows: a tab is fine when one of its panels is connected
    for tab in {panel.tab for panel in PANELS}:
        panels = [p for p in PANELS if p.tab == tab]
        if not any(p.bound for p in panels):
            missing = [n for n in panels[0].needed if n not in COMPONENTS]
            print(f"[MAGI-2] the panel could not connect to Forge's controls in {tab} (missing: {', '.join(missing) or 'none'})")


def reset() -> None:
    COMPONENTS.clear()
    PANELS.clear()
