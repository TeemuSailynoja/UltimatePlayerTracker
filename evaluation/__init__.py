"""Tracking evaluation for UltimatePlayerTracker.

Two pieces:

- ``pipeline``: runs detection and tracking over a video and records what the
  tracker produced, frame by frame.
- ``metrics``: turns those records into numbers that say whether the tracker is
  behaving sensibly on a clip.

Neither needs ground-truth annotations. Ultimate gives us strong priors instead:
a known roster size, and players who stay on court for whole points. The metrics
exploit that rather than pretending we have labels.
"""

from evaluation.metrics import Metrics, summarise
from evaluation.pipeline import FrameRecord, LiveTrack, RawDetection, run_pipeline

__all__ = [
    "FrameRecord",
    "LiveTrack",
    "Metrics",
    "RawDetection",
    "run_pipeline",
    "summarise",
]
