"""Tests for the evaluation metrics.

These use synthetic frame records rather than a video. The point is to pin down
what each metric means, so a future change that silently alters a definition is
caught here instead of showing up as a surprising number on a real clip.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics import compare, summarise  # noqa: E402
from evaluation.pipeline import FrameRecord, LiveTrack, RawDetection  # noqa: E402


def _det(x: float, y: float, w: float = 20.0, h: float = 40.0) -> RawDetection:
    """Build a detection at (x, y)."""
    return RawDetection(class_name="person", confidence=0.7, box=(x, y, w, h))


def _track(track_id: int, x: float, y: float, stale: int = 0) -> LiveTrack:
    """Build a confirmed track at (x, y), optionally coasting."""
    return LiveTrack(
        track_id=track_id,
        class_name="person",
        box=(x, y, 20.0, 40.0),
        frames_since_update=stale,
    )


def test_counts_and_coverage():
    """Track counts and empty-frame coverage are reported correctly."""
    records = [
        FrameRecord(frame=0, detections=[_det(10, 10)], tracks=[_track(1, 10, 10)]),
        FrameRecord(frame=1, detections=[], tracks=[]),
        FrameRecord(frame=2, detections=[_det(10, 10)], tracks=[_track(1, 10, 10)]),
    ]
    metrics = summarise(records)

    assert metrics.frames == 3
    assert metrics.frames_with_tracks == 2
    assert metrics.tracks == 1
    assert metrics.median_live == 1.0
    assert metrics.peak_live == 1
    assert metrics.mean_detections == 2 / 3


def test_duplicate_detections_are_counted():
    """Two heavily overlapping boxes of one class count as duplicates."""
    overlap = RawDetection(class_name="person", confidence=0.7, box=(10, 10, 20, 40))
    near_identical = RawDetection(
        class_name="person", confidence=0.6, box=(12, 11, 20, 40)
    )
    apart = RawDetection(class_name="person", confidence=0.6, box=(200, 10, 20, 40))

    records = [
        FrameRecord(frame=0, detections=[overlap, near_identical, apart], tracks=[]),
    ]
    metrics = summarise(records)

    assert metrics.duplicate_pairs == 1
    assert metrics.duplicate_frames == 1


def test_duplicate_ignores_different_classes():
    """A person and a ball in the same place are not duplicates of each other."""
    person = RawDetection(class_name="person", confidence=0.7, box=(10, 10, 20, 40))
    ball = RawDetection(class_name="sports ball", confidence=0.7, box=(10, 10, 20, 40))

    metrics = summarise([FrameRecord(frame=0, detections=[person, ball], tracks=[])])

    assert metrics.duplicate_pairs == 0


def test_reid_when_a_track_ends_next_to_its_replacement():
    """A track ending near where another begins is one player, not two."""
    records = [
        FrameRecord(frame=0, detections=[], tracks=[_track(1, 100, 100)]),
        FrameRecord(frame=1, detections=[], tracks=[_track(1, 100, 100)]),
        FrameRecord(frame=2, detections=[], tracks=[_track(2, 105, 102)]),
    ]
    metrics = summarise(records)

    assert metrics.tracks == 2
    assert metrics.reid_events == 1


def test_a_track_is_not_its_own_replacement():
    """A track's own start never counts as an ID switch for itself."""
    records = [
        FrameRecord(frame=0, detections=[], tracks=[_track(1, 100, 100)]),
        FrameRecord(frame=1, detections=[], tracks=[]),
    ]
    metrics = summarise(records)

    assert metrics.reid_events == 0


def test_no_reid_when_replacement_is_far_away():
    """Two tracks in different places are two players, not a switch."""
    records = [
        FrameRecord(frame=0, detections=[], tracks=[_track(1, 100, 100)]),
        FrameRecord(frame=1, detections=[], tracks=[_track(1, 100, 100)]),
        FrameRecord(frame=2, detections=[], tracks=[_track(2, 400, 300)]),
    ]
    metrics = summarise(records)

    assert metrics.reid_events == 0


def test_track_length_uses_span_not_frames_present():
    """A track dropped in the middle still spans its whole lifetime.

    A short clip would make the two definitions disagree: the track below is
    seen on only 2 frames but spans 41, so it is not a fragment.
    """
    records = [
        FrameRecord(
            frame=f,
            detections=[],
            tracks=[_track(1, 10, 10)] if f in (0, 40) else [],
        )
        for f in range(41)
    ]
    metrics = summarise(records)

    assert metrics.tracks == 1
    assert metrics.median_track_length == 41.0
    assert metrics.short_tracks == 0


def test_roster_breach_and_low_median_are_flagged():
    """Track counts above the roster, and far below it, produce notes."""
    too_many = [
        FrameRecord(
            frame=0,
            detections=[],
            tracks=[_track(i, i * 30, 10) for i in range(1, 13)],
        )
    ]
    metrics = summarise(too_many, roster=10)

    assert metrics.peak_live == 12
    assert metrics.roster_violation_frames == 1
    assert any("exceeds" in note for note in metrics.notes)

    too_few = [
        FrameRecord(frame=0, detections=[], tracks=[_track(1, 10, 10)])
        for _ in range(5)
    ]
    metrics_low = summarise(too_few, roster=10)
    assert any("low for" in note for note in metrics_low.notes)


def test_empty_run_is_handled():
    """An empty run reports no frames rather than raising."""
    metrics = summarise([])

    assert metrics.frames == 0
    assert metrics.notes == ["no frames processed"]


def test_compare_reports_direction():
    """Comparison marks improvements and regressions in the right direction."""
    base = summarise(
        [FrameRecord(frame=0, detections=[_det(10, 10)], tracks=[_track(1, 10, 10)])]
    )
    worse = summarise(
        [
            FrameRecord(
                frame=0,
                detections=[_det(10, 10), _det(12, 11)],
                tracks=[_track(1, 10, 10)],
            )
        ]
    )

    lines = compare(base, worse, "base", "worse")
    assert any("worse" in line and "duplicate_pairs" in line for line in lines)


def test_coasting_ratio_counts_predictions():
    """Frames where a track is unmatched count as coasting."""
    records = [
        FrameRecord(frame=0, detections=[], tracks=[_track(1, 10, 10)]),
        FrameRecord(frame=1, detections=[], tracks=[_track(1, 12, 10, stale=1)]),
        FrameRecord(
            frame=2,
            detections=[],
            tracks=[_track(2, 10, 10), _track(1, 14, 10, stale=2)],
        ),
    ]
    metrics = summarise(records)

    # 4 track-frames, 2 of them coasting.
    assert metrics.coasting_ratio == 0.5


def test_teleport_flags_a_track_handed_to_someone_else():
    """A jump larger than one player can move counts as a teleport."""
    records = [
        FrameRecord(frame=0, detections=[], tracks=[_track(1, 10, 10)]),
        FrameRecord(frame=1, detections=[], tracks=[_track(1, 12, 10)]),
        FrameRecord(frame=2, detections=[], tracks=[_track(1, 400, 300)]),
    ]
    metrics = summarise(records)

    assert metrics.teleports == 1


def test_no_teleport_across_a_gap():
    """A track missing frames is not a jump; only adjacent frames compare."""
    records = [
        FrameRecord(frame=0, detections=[], tracks=[_track(1, 10, 10)]),
        FrameRecord(frame=1, detections=[], tracks=[]),
        FrameRecord(frame=2, detections=[], tracks=[_track(1, 400, 300)]),
    ]
    metrics = summarise(records)

    assert metrics.teleports == 0


def test_iou_helper():
    """The IoU helper handles identical, disjoint and partial boxes."""
    from evaluation.metrics import _iou_tlwh

    assert _iou_tlwh((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert _iou_tlwh((0, 0, 10, 10), (50, 50, 10, 10)) == 0.0
    assert abs(_iou_tlwh((0, 0, 10, 10), (5, 0, 10, 10)) - 5 / 15) < 1e-9


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all evaluation metric tests passed")
