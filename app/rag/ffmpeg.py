"""Thin async wrapper around the ffmpeg command line tools."""

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path

from app.core.errors import ContentExtractionError

# Uploads are untrusted. Playlist formats can point ffmpeg at other files or
# URLs, so only plain containers and local files are allowed.
_INPUT_LIMITS = (
    "-protocol_whitelist",
    "file",
    "-format_whitelist",
    "mov,mp4,m4a,3gp,3g2,mj2,mp3,wav,flac,ogg,matroska,webm",
)
_TIMEOUT_SECONDS = 600
_SILENCE = re.compile(r"silence_(start|end): (-?[\d.]+)")


@dataclass(frozen=True)
class MediaInfo:
    duration: float
    has_audio: bool
    has_video: bool


@dataclass(frozen=True)
class Segment:
    start: float
    end: float


async def _run(*args: str, stdin: bytes | None = None) -> tuple[bytes, str]:
    process = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.DEVNULL if stdin is None else asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(_TIMEOUT_SECONDS):
            stdout, stderr = await process.communicate(stdin)
    except TimeoutError as exc:
        raise ContentExtractionError("The file took too long to process.") from exc
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    log = stderr.decode(errors="replace")
    if process.returncode != 0:
        raise ContentExtractionError("The audio or video could not be read.") from RuntimeError(
            log[-2000:]
        )
    return stdout, log


async def probe(path: Path) -> MediaInfo:
    stdout, _ = await _run(
        "ffprobe", "-v", "error", *_INPUT_LIMITS, "-show_format", "-show_streams",
        "-of", "json", str(path),
    )  # fmt: skip
    data = json.loads(stdout)
    streams = data.get("streams", [])
    try:
        duration = float(data["format"]["duration"])
    except (KeyError, ValueError) as exc:
        raise ContentExtractionError("The length of the recording is unknown.") from exc
    return MediaInfo(
        duration=duration,
        has_audio=any(s["codec_type"] == "audio" for s in streams),
        # Cover art is reported as a video stream.
        has_video=any(
            s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")
            for s in streams
        ),
    )


async def find_silences(path: Path) -> list[float]:
    """Return the midpoint of each pause, in seconds."""
    _, log = await _run(
        "ffmpeg", "-hide_banner", "-nostats", *_INPUT_LIMITS, "-i", str(path),
        "-vn", "-af", "silencedetect=noise=-35dB:d=0.4", "-f", "null", "-",
    )  # fmt: skip
    midpoints: list[float] = []
    start: float | None = None
    for kind, value in _SILENCE.findall(log):
        if kind == "start":
            start = float(value)
        elif start is not None:
            midpoints.append((start + float(value)) / 2)
            start = None
    return midpoints


def plan_segments(
    duration: float, silences: list[float], *, target: float = 60, longest: float = 90
) -> list[Segment]:
    """Split a recording near `target` seconds, at a pause when there is one."""
    segments: list[Segment] = []
    start = 0.0
    while duration - start > longest:
        pauses = [s for s in silences if start + target / 2 <= s <= start + longest]
        ideal = start + target
        end = min(pauses, key=lambda s: abs(s - ideal)) if pauses else ideal
        segments.append(Segment(start, end))
        start = end
    segments.append(Segment(start, duration))
    return segments


async def extract_audio(path: Path, segment: Segment) -> bytes:
    stdout, _ = await _run(
        "ffmpeg", "-v", "error", *_INPUT_LIMITS, "-ss", f"{segment.start:.3f}",
        "-t", f"{segment.end - segment.start:.3f}", "-i", str(path),
        "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", "-f", "mp3", "-",
    )  # fmt: skip
    return stdout


async def encode_speech(recording_wav: bytes, *, longest: int) -> bytes:
    """Turn what a browser recorded into the format of `extract_audio`."""
    stdout, _ = await _run(
        "ffmpeg", "-v", "error", "-f", "wav", "-t", str(longest), "-i", "pipe:0",
        "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", "-f", "mp3", "-",
        stdin=recording_wav,
    )  # fmt: skip
    return stdout


async def decode_samples(audio_mp3: bytes) -> bytes:
    """Turn audio made by `extract_audio` into 16 kHz mono 32-bit float samples."""
    stdout, _ = await _run(
        "ffmpeg", "-v", "error", "-f", "mp3", "-i", "pipe:0",
        "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
        stdin=audio_mp3,
    )  # fmt: skip
    return stdout


async def extract_frame(path: Path, second: float) -> bytes:
    """Return a JPEG, or no bytes when there is no frame at that time."""
    stdout, _ = await _run(
        "ffmpeg", "-v", "error", *_INPUT_LIMITS, "-ss", f"{second:.3f}", "-i", str(path),
        "-frames:v", "1", "-vf", "scale='min(1280,iw)':-2", "-f", "image2pipe",
        "-c:v", "mjpeg", "-",
    )  # fmt: skip
    return stdout
