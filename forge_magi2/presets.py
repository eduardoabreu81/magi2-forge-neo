"""The MAGI-2 preset, through Forge Neo's preset registry. It shows in the Preset Editor, where the user can change it."""

from modules_forge import presets

from .contracts import HEIGHT, STEPS, WIDTH

ARCH = "magi2"
NAME = "MAGI-2"


def preset() -> dict:
    """No frame rate: with one, Forge would step Frames by it, and MAGI-2 needs 4n + 1. The panel sets Frames."""
    first = {"sampler": "Euler", "scheduler": "Simple", "step": STEPS, "cfg": 1.0, "width": WIDTH, "height": HEIGHT, "batch_size": 1}
    hires = {"sampler": "Use same sampler", "scheduler": "Use same scheduler", "step": STEPS, "cfg": 1.0, "width": 0, "height": 0}
    return {"name": NAME, "arch": ARCH, "t2i": first, "hr": hires, "i2i": dict(first)}


def _register() -> None:
    try:
        if ARCH not in presets.PresetArch.choices():
            presets.register_arch(ARCH, preset())
    except Exception as error:
        print(f"[MAGI-2] could not add the UI preset: {error}")


def hook() -> None:
    """Forge forgets the registered presets, and the callbacks, at every UI build."""
    if not hasattr(presets, "register_arch"):
        print("[MAGI-2] this Forge Neo is too old for the UI preset; the checkpoint still works")
        return
    from modules import script_callbacks

    script_callbacks.on_ui_settings(_register)


def batch(name, tab: str) -> tuple[int, int]:
    """(frame rate, Batch Size) of a UI preset. A frame rate turns Batch Size into Frames; image models have 0."""
    from modules_forge import main_entry

    found = getattr(main_entry, "ALL_PRESETS", {}).get(name)
    if found is None:
        return 0, 1
    rate = found.fps or getattr(main_entry, "DEFAULTS", {}).get(found.arch, found).fps or 0
    return rate, (found.i2i if tab == "img2img" else found.t2i).batch_size or 1
