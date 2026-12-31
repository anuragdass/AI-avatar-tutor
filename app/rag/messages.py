import base64
import re
import unicodedata
from collections import Counter

from langchain_core.messages import HumanMessage

# A model fills this in, and the learner's words can influence it.
_LANGUAGE = re.compile(r"(?=.{2,40}$)[^\W\d_]+(?:[ -][^\W\d_]+){0,2}(?: \([^\W\d_]+\))?")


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


def ask_for_same_language(message: HumanMessage, language: str = "") -> HumanMessage:
    """Add a reminder next to the learner's words.

    A rule in the system prompt is not enough for small models: after a few English replies they
    answer Hindi in English. It helps to name the language, or if that is not known yet, the
    writing system.
    """
    if _LANGUAGE.fullmatch(language):
        return _add_text(message, f"\n\n(Reply in {language}.)")
    scripts = Counter(
        unicodedata.name(letter, "").partition(" ")[0]
        for letter in message.text
        if letter.isalpha()
    )
    script = next(iter(scripts.most_common(1)), ("LATIN", 0))[0]
    where = "" if script == "LATIN" else f", in {script.title()} script"
    return _add_text(message, f"\n\n(Reply in the same language as this message{where}.)")


def _add_text(message: HumanMessage, note: str) -> HumanMessage:
    if isinstance(message.content, str):
        return HumanMessage(message.content + note)
    return HumanMessage(content=[*message.content, {"type": "text", "text": note}])
