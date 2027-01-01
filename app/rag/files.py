"""Which uploads are supported and how each kind is handled."""

from pathlib import PurePath

from app.db.models import DocumentKind

EXTENSION_KINDS: dict[str, DocumentKind] = {
    **dict.fromkeys((".pdf", ".docx", ".pptx", ".txt", ".md"), DocumentKind.TEXT),
    **dict.fromkeys((".mp3", ".wav", ".m4a", ".ogg", ".flac"), DocumentKind.AUDIO),
    **dict.fromkeys((".mp4", ".mov", ".webm", ".mkv"), DocumentKind.VIDEO),
}

# What a browser can show by itself. It downloads the others.
# Never a type that could run scripts, because these files come from users.
VIEWABLE_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/plain",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
}


def file_extension(filename: str) -> str:
    return PurePath(filename).suffix.lower()
