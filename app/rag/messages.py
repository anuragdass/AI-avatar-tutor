import base64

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
