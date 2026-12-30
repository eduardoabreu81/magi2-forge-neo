"""The always-on script that Forge Neo finds: the MAGI-2 panel in txt2img and img2img."""

import sys
import traceback
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules import script_callbacks, scripts, shared

ENABLED = False

try:
    from backend.nn.llm.llama import (
        Qwen35Transformer,  # noqa: F401  (the text encoder needs a Forge Neo that has it)
    )

    from forge_magi2 import integration, model, presets, ui

    model.apply()
    presets.hook()
    ENABLED = True
except Exception:
    print("[MAGI-2] this Forge Neo misses something the extension needs, so MAGI-2 is off. Update Forge Neo and restart. Details:")
    traceback.print_exc()


class Script(scripts.Script):
    sorting_priority = 10
    create_group = False

    def title(self):
        return "MAGI-2 Video"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if ENABLED else False

    def ui(self, is_img2img):
        panel = ui.Panel(is_img2img)
        self.infotext_fields = [(panel.fps, lambda d: float(d["MAGI-2 FPS"]) if "MAGI-2 FPS" in d else None), (panel.sound, "MAGI-2 Sound"),
                                (panel.smooth, lambda d: "MAGI-2 Smooth" in d if "MAGI-2 Frames" in d else None),
                                (panel.refine, lambda d: "MAGI-2 Refine" in d if "MAGI-2 Frames" in d else None)]
        return panel.inputs

    def before_process(self, p, fps=None, sound=True, smooth=False, refine=False, references=None, video_sound=False, *args):
        integration.before_process(p, fps, sound, smooth, refine, references, video_sound)

    def process(self, p, *args):
        integration.process(p)

    def postprocess(self, p, processed, *args):
        integration.postprocess(p, processed)


def settings():
    shared.opts.add_option("magi2_keep_in_ram", shared.OptionInfo(False, "Keep the model in RAM between videos", section=("magi2", "MAGI-2")).info(
        "the next video starts sooner; the RAM stays in use until you generate with another model"))
    shared.opts.add_option(integration.JSON_SETTING, shared.OptionInfo(
        True, "Save the settings in a .json file next to each video", section=("magi2", "MAGI-2")).info("they are always inside the video too"))
    shared.opts.add_option("magi2_ffmpeg_path", shared.OptionInfo("", "FFmpeg executable (empty = automatic)", section=("magi2", "MAGI-2")))


if ENABLED:
    script_callbacks.on_ui_settings(settings)
    script_callbacks.on_before_ui(ui.reset)
    script_callbacks.on_after_component(ui.capture)
    script_callbacks.on_ui_tabs(ui.bind_all)
    script_callbacks.on_app_started(ui.check_bindings)
    script_callbacks.on_infotext_pasted(integration.paste)
    script_callbacks.on_script_unloaded(ui.reset)
