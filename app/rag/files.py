"""Which uploads are supported and how each kind is handled."""

from pathlib import PurePath

from app.db.models import DocumentKind

EXTENSION_KINDS: dict[str, DocumentKind] = {
    **dict.fromkeys((".pdf", ".docx", ".pptx", ".txt", ".md"), DocumentKind.TEXT),
    **dict.fromkeys((".mp3", ".wav", ".m4a", ".ogg", ".flac"), DocumentKind.AUDIO),
    **dict.fromkeys((".mp4", ".mov", ".webm", ".mkv"), DocumentKind.VIDEO),
}


def file_extension(filename: str) -> str:
    return PurePath(filename).suffix.lower()
