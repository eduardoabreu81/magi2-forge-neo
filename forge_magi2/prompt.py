"""The prompt as the engine reads it.

MAGI-2 was trained with captions of a fixed form: global_layer and dynamic_layer, a timeline of segments. As JSON at the
start of the prompt (Regional Boxes writes it, and Sand AI's prompt enhancer), it becomes the text the model knows."""

import json
import re

from .engine.prompt_format import _is_magi2_enhancer_dict, render_magi2_markdown

NETWORK = re.compile(r"<\w+:[^<>]+>")
MOMENT = re.compile(r"\b(\d{1,2}):(\d{2}(?:\.\d+)?)\b")


def caption(text: str) -> tuple[dict, str] | None:
    """The JSON at the start of the prompt and what follows it."""
    text = text.strip()
    if not text.startswith("{"):
        return None
    try:
        data, end = json.JSONDecoder().raw_decode(text)
    except (ValueError, RecursionError):
        return None
    return (data, text[end:]) if _is_magi2_enhancer_dict(data) else None


def text_for_model(prompt: str, written: str = "") -> str:
    """prompt: as Forge made it; written: as the user left it. An extension that reads { } as choices takes the braces of
    the caption away, and then the written one is used."""
    found = caption(prompt) or caption(written)
    if found is None:
        return prompt.strip()  # Forge leaves the space before a <lora:...>, and it would be one more token
    data, rest = found
    rest = NETWORK.sub("", rest).strip()
    return render_magi2_markdown(data).rstrip("\n") + (f"\n\n{rest}" if rest else "") + "\n"


def caption_seconds(prompt: str) -> float:
    """The last moment of the caption's timeline, 0 without one."""
    found = caption(prompt)
    if found is None:
        return 0.0
    segments = (found[0].get("dynamic_layer") or {}).get("timeline_segments") or []
    ranges = [str((s.get("segment_basic_info") or {}).get("timestamp_range", "")) for s in segments if isinstance(s, dict)]
    return max((int(m) * 60 + float(s) for r in ranges for m, s in MOMENT.findall(r)), default=0.0)
