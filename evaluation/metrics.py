"""Metrics that say whether a tracker is behaving sensibly on a clip.

None of these need ground-truth annotations. Ultimate supplies the priors that
make unlabelled evaluation meaningful:

- A known roster size. Indoor is 5v5, outdoor 7v7, so the number of players on
  court is bounded. More simultaneous tracks than the roster means duplicates
  survived; far fewer means players are being lost.
- Players stay on court for whole points. A track that lives a few frames is a
  fragment, and a fragment that ends near where another one begins is an ID
  switch, not two players.

The metrics therefore measure plausibility and stability rather than accuracy.
They will tell you a configuration is broken or that one is better than another,
which is what a harness on unlabelled footage can honestly do.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from evaluation.pipeline import FrameRecord

# A track shorter than this is a fragment rather than a player. At 25-30 fps a
# player is on screen for tens of seconds, so anything under a second is noise.
SHORT_TRACK_FRAMES = 30
# A track longer than this persisted across most of a point.
LONG_TRACK_FRAMES = 200
# Two tracks are "the same player re-identified" when one ends and another
# begins nearby, shortly after.
REID_RADIUS_PX = 50.0
REID_GAP_FRAMES = 30
# Detections overlapping this much in one frame are duplicates of one player.
DUPLICATE_IOU = 0.5
# A track moving further than this in one frame has almost certainly been
# handed to a different player rather than followed. Players sprint a few
# body lengths per second; 200 px is well beyond that on this footage.
TELEPORT_PX = 200.0
# A coasting prediction further than this from the last sighting is guessing.
# Players are 20-60 px tall here, so 100 px is roughly two body lengths.
DRIFT_PX = 100.0


@dataclass
class Metrics:
    """Summary of one tracker run over one clip.

    Attributes:
        frames: Frames processed.
        frames_with_tracks: Frames with at least one confirmed track.
        tracks: Distinct track IDs seen.
        median_live: Median simultaneous tracks per frame, coasting included.
        peak_live: Most simultaneous tracks in any frame, coasting included.
        median_observed: Median tracks per frame matched to a detection. This is
            the player count; coasting tracks are predictions, not sightings.
        peak_observed: Most tracks observed in a single frame.
        mean_detections: Mean detections fed to the tracker per frame.
        short_tracks: Tracks shorter than SHORT_TRACK_FRAMES.
        long_tracks: Tracks longer than LONG_TRACK_FRAMES.
        median_track_length: Median track length in frames.
        reid_events: Probable ID switches.
        duplicate_frames: Frames holding at least one overlapping duplicate.
        duplicate_pairs: Total overlapping detection pairs.
        roster_violation_frames: Frames with more tracks than the roster allows.
        mean_confidence: Mean detection confidence.
        coasting_ratio: Share of track-frames spent coasting on a prediction
            rather than matched to a detection.
        teleports: Consecutive-frame jumps too large for one player, meaning a
            track was handed to someone else.
        max_drift: Furthest a coasting prediction travelled from its last
            sighting. A constant-velocity model keeps extrapolating, so this
            grows with every frame a player stays lost.
        drift_frames: Coastings further than DRIFT_PX from the last sighting.
        roster: Roster size used for the violation check, 0 if unchecked. The
            check uses observed tracks, so a coasting ghost cannot inflate it.
    """

    frames: int = 0
    frames_with_tracks: int = 0
    tracks: int = 0
    median_live: float = 0.0
    peak_live: int = 0
    median_observed: float = 0.0
    peak_observed: int = 0
    mean_detections: float = 0.0
    short_tracks: int = 0
    long_tracks: int = 0
    median_track_length: float = 0.0
    reid_events: int = 0
    duplicate_frames: int = 0
    duplicate_pairs: int = 0
    roster_violation_frames: int = 0
    mean_confidence: float = 0.0
    coasting_ratio: float = 0.0
    teleports: int = 0
    max_drift: float = 0.0
    drift_frames: int = 0
    roster: int = 0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Return the metrics as plain JSON-serialisable data."""
        return asdict(self)

    def headline(self) -> str:
        """Return a one-line summary suitable for a table."""
        roster_txt = f" roster={self.roster}" if self.roster else ""
        return (
            f"tracks={self.tracks} median/frame={self.median_live:.0f} "
            f"peak={self.peak_live} short={self.short_tracks} "
            f"re-ID={self.reid_events} dupes={self.duplicate_pairs}{roster_txt}"
        )


def _iou_tlwh(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Intersection over union of two tlwh boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2, bx2, by2 = ax + aw, ay + ah, bx + bw, by + bh
    ix = max(0.0, min(ax2, bx2) - max(ax, bx))
    iy = max(0.0, min(ay2, by2) - max(ay, by))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    return inter / (aw * ah + bw * bh - inter)


def _duplicate_pairs_in(rec: FrameRecord) -> int:
    """Count overlapping detection pairs in one frame.

    Two boxes covering the same player means the same person was detected
    twice, which is what produces duplicate tracks.

    Args:
        rec: The frame to inspect.

    Returns:
        Number of overlapping same-class pairs.
    """
    dets = rec.detections
    pairs = 0
    for i in range(len(dets)):
        for j in range(i + 1, len(dets)):
            if dets[i].class_name != dets[j].class_name:
                continue
            if _iou_tlwh(dets[i].box, dets[j].box) > DUPLICATE_IOU:
                pairs += 1
    return pairs


def _track_spans(
    records: list[FrameRecord],
) -> dict[int, tuple[int, int, np.ndarray, np.ndarray]]:
    """Collect each track's first and last frame, and its endpoints.

    Args:
        records: Frame records from a run.

    Returns:
        Track ID mapped to (first frame, last frame, centre at first frame,
        centre at last frame).
    """
    spans: dict[int, tuple[int, int, np.ndarray, np.ndarray]] = {}

    for rec in records:
        for track in rec.tracks:
            tid = track.track_id
            centre = np.array(
                [track.box[0] + track.box[2] / 2, track.box[1] + track.box[3] / 2]
            )
            if tid in spans:
                first, _, first_centre, _ = spans[tid]
                spans[tid] = (first, rec.frame, first_centre, centre)
            else:
                spans[tid] = (rec.frame, rec.frame, centre, centre)

    return spans


def _coasting_ratio(records: list[FrameRecord]) -> tuple[int, int]:
    """Count track-frames, and how many were coasting predictions.

    Args:
        records: Frame records from a run.

    Returns:
        (track-frames, coasting track-frames).
    """
    total = 0
    coasting = 0
    for rec in records:
        for track in rec.tracks:
            total += 1
            if track.frames_since_update > 0:
                coasting += 1
    return total, coasting


def _drift(records: list[FrameRecord], drift_px: float = DRIFT_PX) -> tuple[float, int]:
    """Measure how far coasting predictions stray from the last sighting.

    A constant-velocity filter keeps pushing a lost track along its last
    heading. In Ultimate a player who vanishes has usually changed direction,
    so the prediction is not merely uncertain, it is aiming somewhere the player
    is not. This measures that error without ground truth: the last sighting is
    the only fact available.

    Args:
        records: Frame records from a run.
        drift_px: Distance beyond which a coasting counts as guessing.

    Returns:
        (furthest drift in px, number of coastings beyond the threshold).
    """
    last_seen: dict[int, np.ndarray] = {}
    max_drift = 0.0
    far = 0
    for rec in records:
        for track in rec.tracks:
            centre = np.array(
                [track.box[0] + track.box[2] / 2, track.box[1] + track.box[3] / 2]
            )
            if track.frames_since_update == 0:
                last_seen[track.track_id] = centre
                continue
            seen = last_seen.get(track.track_id)
            if seen is None:
                continue
            distance = float(np.linalg.norm(centre - seen))
            max_drift = max(max_drift, distance)
            if distance > drift_px:
                far += 1
    return max_drift, far


def _teleports(records: list[FrameRecord], jump_px: float = TELEPORT_PX) -> int:
    """Count jumps between consecutive frames of the same track.

    A coasting track handed to a different player shows up here as a sudden
    displacement, which is how identity errors appear without ground truth.

    Args:
        records: Frame records from a run.
        jump_px: Distance in one frame beyond which a jump counts.

    Returns:
        Number of jumps exceeding the threshold.
    """
    last: dict[int, tuple[int, np.ndarray]] = {}
    jumps = 0
    for rec in records:
        for track in rec.tracks:
            centre = np.array(
                [track.box[0] + track.box[2] / 2, track.box[1] + track.box[3] / 2]
            )
            prev = last.get(track.track_id)
            if prev is not None:
                prev_frame, prev_centre = prev
                # Only adjacent frames are comparable; a gap is not a jump.
                if rec.frame == prev_frame + 1:
                    if float(np.linalg.norm(centre - prev_centre)) > jump_px:
                        jumps += 1
            last[track.track_id] = (rec.frame, centre)
    return jumps


def _reid_events(
    ends: list[tuple[int, np.ndarray, int]],
    starts: list[tuple[int, np.ndarray, int]],
    radius: float,
    gap: int,
) -> int:
    """Count probable ID switches.

    A track that ends and another that begins nearby, shortly after, is the same
    player re-identified rather than two players.

    Args:
        ends: (frame, centre, track ID) for every track end.
        starts: (frame, centre, track ID) for every track start.
        radius: Pixels within which the two positions count as the same place.
        gap: Frames after a track ends within which a start still counts.

    Returns:
        Number of suspected switches.
    """
    events = 0
    for end_frame, end_xy, end_id in ends:
        for start_frame, start_xy, start_id in starts:
            # A track cannot re-identify itself. Its own start is within range
            # of its own end by construction, so this pair is always excluded.
            if start_id == end_id:
                continue
            if start_frame < end_frame or start_frame - end_frame > gap:
                continue
            if float(np.linalg.norm(start_xy - end_xy)) <= radius:
                events += 1
    return events


def summarise(
    records: list[FrameRecord],
    roster: int = 0,
    reid_radius: float = REID_RADIUS_PX,
    reid_gap: int = REID_GAP_FRAMES,
) -> Metrics:
    """Compute metrics from a run.

    Args:
        records: Frame records from ``run_pipeline``.
        roster: Expected players on court, 0 to skip the roster check.
        reid_radius: Pixels within which a re-ID is suspected.
        reid_gap: Frames after a track ends within which a re-ID is suspected.

    Returns:
        The computed Metrics.
    """
    metrics = Metrics(roster=roster)
    if not records:
        metrics.notes.append("no frames processed")
        return metrics

    live_counts = [len(rec.tracks) for rec in records]
    observed_counts = [
        sum(1 for track in rec.tracks if track.frames_since_update == 0)
        for rec in records
    ]
    detection_counts = [len(rec.detections) for rec in records]
    confidences = [det.confidence for rec in records for det in rec.detections]

    duplicate_pairs = sum(_duplicate_pairs_in(rec) for rec in records)
    duplicate_frames = sum(1 for rec in records if _duplicate_pairs_in(rec))
    violation_frames = (
        sum(1 for count in observed_counts if count > roster) if roster else 0
    )

    spans = _track_spans(records)
    # Only a track's final frame is an endpoint. Recording every frame it was
    # live on would match almost every end against almost every start.
    ends = [
        (last, last_centre, tid) for tid, (last, _, _, last_centre) in spans.items()
    ]
    starts = [
        (first, first_centre, tid) for tid, (first, _, first_centre, _) in spans.items()
    ]
    reid = _reid_events(ends, starts, reid_radius, reid_gap)
    lengths = [last - first + 1 for first, last, _, _ in spans.values()]
    metrics.frames = len(records)
    metrics.frames_with_tracks = sum(1 for count in live_counts if count)
    metrics.tracks = len(spans)
    metrics.median_live = float(np.median(live_counts)) if live_counts else 0.0
    metrics.peak_live = max(live_counts) if live_counts else 0
    metrics.median_observed = (
        float(np.median(observed_counts)) if observed_counts else 0.0
    )
    metrics.peak_observed = max(observed_counts) if observed_counts else 0
    metrics.mean_detections = (
        float(np.mean(detection_counts)) if detection_counts else 0.0
    )
    metrics.short_tracks = sum(1 for n in lengths if n < SHORT_TRACK_FRAMES)
    metrics.long_tracks = sum(1 for n in lengths if n > LONG_TRACK_FRAMES)
    metrics.median_track_length = float(np.median(lengths)) if lengths else 0.0
    metrics.reid_events = reid
    metrics.duplicate_frames = duplicate_frames
    metrics.duplicate_pairs = duplicate_pairs
    metrics.roster_violation_frames = violation_frames
    metrics.mean_confidence = float(np.mean(confidences)) if confidences else 0.0

    track_frames, coasting_frames = _coasting_ratio(records)
    metrics.coasting_ratio = coasting_frames / track_frames if track_frames else 0.0
    metrics.teleports = _teleports(records)
    metrics.max_drift, metrics.drift_frames = _drift(records)

    # Plain-language readings, so a number without context is not misread.
    if metrics.frames_with_tracks < metrics.frames:
        metrics.notes.append(
            f"{metrics.frames - metrics.frames_with_tracks} frames had no tracks"
        )
    if roster:
        if metrics.peak_observed > roster:
            metrics.notes.append(
                f"peak {metrics.peak_observed} observed players exceeds the "
                f"{roster}-player roster"
            )
        if metrics.median_observed < roster * 0.6:
            metrics.notes.append(
                f"median {metrics.median_observed:.0f} players is low for a "
                f"{roster}-player roster"
            )
    if metrics.short_tracks:
        metrics.notes.append(
            f"{metrics.short_tracks} of {metrics.tracks} tracks are fragments"
        )
    if metrics.coasting_ratio > 0.15:
        metrics.notes.append(
            f"{metrics.coasting_ratio:.0%} of track-frames are coasting predictions"
        )
    if metrics.teleports:
        metrics.notes.append(
            f"{metrics.teleports} track jumps too large for one player"
        )
    if metrics.drift_frames:
        metrics.notes.append(
            f"{metrics.drift_frames} coastings drifted over {DRIFT_PX:.0f} px "
            f"(max {metrics.max_drift:.0f} px)"
        )

    return metrics


def compare(
    left: Metrics, right: Metrics, left_label: str, right_label: str
) -> list[str]:
    """Describe how two runs differ, largest differences first.

    Args:
        left: Baseline metrics.
        right: Candidate metrics.
        left_label: Name of the baseline.
        right_label: Name of the candidate.

    Returns:
        One line per metric that changed, phrased as better or worse.
    """
    # Lower is better for these; higher is better for the rest.
    lower_better = {
        "short_tracks",
        "reid_events",
        "duplicate_pairs",
        "roster_violation_frames",
    }
    rows: list[tuple[str, float]] = []
    for key in lower_better:
        a, b = getattr(left, key), getattr(right, key)
        if a != b:
            rows.append((key, b - a))
    for key in ("tracks", "median_live", "long_tracks", "mean_detections"):
        a, b = getattr(left, key), getattr(right, key)
        if a != b:
            rows.append((key, b - a))

    if not rows:
        return [f"{left_label} and {right_label} produced identical metrics"]

    lines = [f"{left_label} -> {right_label}"]
    for key, delta in sorted(rows, key=lambda r: -abs(r[1])):
        good = delta < 0 if key in lower_better else delta > 0
        lines.append(f"  {'better ' if good else 'worse  '} {key}: {delta:+g}")
    return lines


__all__ = ["Metrics", "compare", "summarise"]
