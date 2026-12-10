"""Tests for output-video helpers in object_tracker.py."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from object_tracker import video_fps  # noqa: E402


class _FakeCapture:
    """Minimal stand-in for cv2.VideoCapture metadata."""

    def __init__(self, fps: float) -> None:
        self._fps = fps

    def get(self, _prop: int) -> float:
        return self._fps


def test_frame_rate_is_not_truncated():
    """24.67 must stay 24.67, or the annotated video plays slow."""
    assert video_fps(_FakeCapture(24.675)) == 24.675


def test_missing_frame_rate_falls_back():
    """A camera reporting 0 gets a usable rate rather than an unplayable file."""
    assert video_fps(_FakeCapture(0.0)) == 30.0
    assert video_fps(_FakeCapture(-1.0)) == 30.0
    assert video_fps(_FakeCapture(1000.0)) == 30.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all object_tracker helper tests passed")
