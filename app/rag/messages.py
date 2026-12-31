import base64
import unicodedata
from collections import Counter

from langchain_core.messages import HumanMessage


def human_message(text: str, image_base64: str | None = None, media_type: str = "") -> HumanMessage:
    if image_base64 is None:
        return HumanMessage(text)
    return HumanMessage(
        content=[
            {"type": "text", "text": text},
            {"type": "image", "base64": image_base64, "mime_type": media_type},
        ]
    )


def jpeg_message(text: str, jpeg: bytes) -> HumanMessage:
    return human_message(text, base64.b64encode(jpeg).decode(), "image/jpeg")


def ask_for_same_language(message: HumanMessage) -> HumanMessage:
    """Add a reminder next to the learner's words.

    A rule in the system prompt is not enough for small models: after a few English replies they
    answer Hindi in English. Naming the writing system fixes that.
    """
    scripts = Counter(
        unicodedata.name(letter, "").partition(" ")[0]
        for letter in message.text
        if letter.isalpha()
    )
    script = next(iter(scripts.most_common(1)), ("LATIN", 0))[0]
    where = "" if script == "LATIN" else f", in {script.title()} script"
    note = f"\n\n(Reply in the same language as this message{where}.)"
    if isinstance(message.content, str):
        return HumanMessage(message.content + note)
    return HumanMessage(content=[*message.content, {"type": "text", "text": note}])
