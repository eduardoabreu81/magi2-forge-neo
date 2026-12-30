"""The files of the References field: what each one is, its @name in the prompt, and what the engine is given.

MAGI-2 numbers them by kind, in their order: @Image1, @Image2, @Video1, @Audio1. A video can bring its own sound along,
but then the sound of the result takes after it, and it often came out metallic: it is left out unless asked for.
"""

import os
import re

from .contracts import Magi2Error

KINDS = {
    "image": (".png", ".jpg", ".jpeg", ".webp", ".bmp"),
    "video": (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"),
    "audio": (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac"),
}
TAG = re.compile(r"(?<![\w.@])@(image|figure|video|audio|ref)(\d+)\b", re.IGNORECASE)


def kind_of(path) -> str | None:
    extension = os.path.splitext(str(path))[1].lower()
    return next((kind for kind, extensions in KINDS.items() if extension in extensions), None)


def paths_of(files) -> list[str]:
    """Gradio gives paths, objects with a path, or None; the API a list of paths."""
    found = [f.get("path", f.get("name")) if isinstance(f, dict) else getattr(f, "name", f) for f in ([files] if isinstance(files, str) else files or [])]
    return [str(f) for f in found if f]


def names(files) -> list[tuple[str, str]]:
    """(@name, file name) of every file, in their order."""
    counts, out = dict.fromkeys(KINDS, 0), []
    for path in paths_of(files):
        kind = kind_of(path)
        if kind is None:
            out.append(("", os.path.basename(path)))
            continue
        counts[kind] += 1
        out.append((f"@{kind.capitalize()}{counts[kind]}", os.path.basename(path)))
    return out


def groups(files, prompt: str, video_sound: bool = False) -> list[dict]:
    """What the engine is given, checked before any work: the files, their number and length, and the names in the prompt."""
    paths = paths_of(files)
    for path in paths:
        if kind_of(path) is None:
            raise Magi2Error(f"{os.path.basename(path)} is not an image, a video or a sound that MAGI-2 can use as a reference.")
        if not os.path.isfile(path):
            raise Magi2Error(f"The reference {os.path.basename(path)} was not found.")
    counts = {kind: sum(kind_of(p) == kind for p in paths) for kind in KINDS}
    counts |= {"figure": counts["image"], "ref": len(paths)}
    for tag, number in TAG.findall(prompt):
        if not 0 < int(number) <= counts[tag.lower()]:
            raise Magi2Error(f"The prompt names @{tag}{number}, and References does not have it.")
    if not paths:
        return []

    from .engine.native.references import parse_groups

    keys = {"image": ("image_path",), "video": ("video_path", "audio_path") if video_sound else ("video_path",), "audio": ("audio_path",)}
    try:
        return parse_groups([dict.fromkeys(keys[kind_of(p)], p) for p in paths])  # a silent video loses its audio_path here
    except (ValueError, OSError) as error:
        raise Magi2Error(f"MAGI-2 {error}" if str(error).startswith("references") else str(error)) from None


def needs_images(found: list[dict]) -> bool:
    return any("image_path" in g or "video_path" in g for g in found)


def has_sound(found: list[dict]) -> bool:
    return any("audio_path" in g for g in found)


def key(found: list[dict]) -> tuple:
    """Changes when a file does: the same references are read once."""
    paths = [p for group in found for p in group.values()]
    return tuple((p, os.path.getsize(p), os.path.getmtime(p)) for p in paths)


def describe(found: list[dict]) -> str:
    counts = {kind: sum(next(iter(g)) == f"{kind}_path" for g in found) for kind in KINDS}
    text = ", ".join(f"{n} {kind}{'s' if n > 1 else ''}" for kind, n in counts.items() if n)
    return text + (", sound of the videos" if has_video_sound(found) else "")


def has_video_sound(found: list[dict]) -> bool:
    return any("video_path" in g and "audio_path" in g for g in found)
