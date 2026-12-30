from itertools import pairwise

import pytest

from app.rag.ffmpeg import Segment, plan_segments
from app.rag.media_loader import format_timestamp, plan_frames


def test_short_recording_is_one_segment() -> None:
    assert plan_segments(80, []) == [Segment(0, 80)]


def test_splits_at_the_pause_nearest_the_target() -> None:
    assert plan_segments(120, [40, 63, 85]) == [Segment(0, 63), Segment(63, 120)]


def test_splits_at_the_target_without_pauses() -> None:
    assert plan_segments(130, []) == [Segment(0, 60), Segment(60, 130)]


def test_segments_cover_a_long_recording_without_gaps() -> None:
    segments = plan_segments(3600, [float(s) for s in range(0, 3600, 7)])
    assert segments[0].start == 0
    assert segments[-1].end == 3600
    assert all(a.end == b.start for a, b in pairwise(segments))
    assert all(0 < s.end - s.start <= 90 for s in segments)


@pytest.mark.parametrize(
    ("seconds", "expected"), [(0, "0:00"), (750.9, "12:30"), (3725, "1:02:05")]
)
def test_format_timestamp(seconds: float, expected: str) -> None:
    assert format_timestamp(seconds) == expected


@pytest.mark.parametrize("duration", [0.4, 5, 95, 7200])
def test_frames_stay_inside_the_video_and_under_the_cap(duration: float) -> None:
    frames = plan_frames(duration)
    assert 1 <= len(frames) <= 60
    assert all(0 <= second < duration for second in frames)
