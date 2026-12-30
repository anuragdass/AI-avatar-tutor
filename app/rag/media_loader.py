"""Turn audio and video into timestamped text."""

import asyncio
from collections.abc import Awaitable
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from app.core.errors import ContentExtractionError
from app.rag import ffmpeg
from app.rag.clients import Transcriber
from app.rag.messages import jpeg_message
from app.rag.prompts import FRAME_PROMPT, NOTHING_ON_SCREEN

_CONCURRENCY = 4
_FRAME_INTERVAL_SECONDS = 30
_MAX_FRAMES = 60


def format_timestamp(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{secs:02}" if hours else f"{minutes}:{secs:02}"


def plan_frames(duration: float) -> list[float]:
    """Pick evenly spaced times, avoiding the often blank first moment."""
    interval = max(_FRAME_INTERVAL_SECONDS, duration / _MAX_FRAMES)
    count = max(1, int(duration // interval))
    offset = min(1.0, duration / 2)
    return [offset + index * interval for index in range(count)]


class MediaLoader:
    def __init__(self, transcribe: Transcriber, vision_model: BaseChatModel) -> None:
        self._transcribe = transcribe
        self._vision_model = vision_model

    async def load(self, path: Path) -> list[Document]:
        info = await ffmpeg.probe(path)
        if not info.has_audio and not info.has_video:
            raise ContentExtractionError("The file has no audio or video.")

        limit = asyncio.Semaphore(_CONCURRENCY)

        async def timestamped(work: Awaitable[str], start: float, prefix: str) -> Document | None:
            async with limit:
                text = (await work).strip()
            if not text:
                return None
            return Document(
                page_content=prefix + text, metadata={"location": format_timestamp(start)}
            )

        silences = await ffmpeg.find_silences(path) if info.has_audio else []
        async with asyncio.TaskGroup() as group:
            tasks: list[asyncio.Task[Document | None]] = []
            if info.has_audio:
                for segment in ffmpeg.plan_segments(info.duration, silences):
                    work = self._transcribe_segment(path, segment)
                    tasks.append(group.create_task(timestamped(work, segment.start, "")))
            if info.has_video:
                for second in plan_frames(info.duration):
                    work = self._describe_frame(path, second)
                    tasks.append(group.create_task(timestamped(work, second, "On screen: ")))
        return [document for task in tasks if (document := task.result())]

    async def _transcribe_segment(self, path: Path, segment: ffmpeg.Segment) -> str:
        return await self._transcribe(await ffmpeg.extract_audio(path, segment))

    async def _describe_frame(self, path: Path, second: float) -> str:
        frame = await ffmpeg.extract_frame(path, second)
        if not frame:
            return ""
        reply = await self._vision_model.ainvoke([jpeg_message(FRAME_PROMPT, frame)])
        return "" if reply.text.strip() == NOTHING_ON_SCREEN else reply.text
