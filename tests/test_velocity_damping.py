"""Tests for velocity damping on lost tracks.

The motion model is constant velocity, which is wrong for Ultimate: a player who
disappears has usually cut or stopped rather than continued. Damping decays the
heading so a lost track converges on where it was last seen.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deep_sort.track import Track, TrackState  # noqa: E402
from deep_sort.tracker import Tracker  # noqa: E402


def _track(velocity: float) -> Track:
    """Build a confirmed track moving at `velocity` in x."""
    # State is [cx, cy, aspect, height, vx, vy, va, vh].
    mean = np.array([100.0, 100.0, 0.5, 40.0, velocity, 0.0, 0.0, 0.0])
    covariance = np.eye(8)
    return Track(mean, covariance, 1, n_init=1, max_age=60)


def test_damping_decays_velocity():
    """Each damped frame shrinks the heading."""
    track = _track(10.0)
    track.damp_velocity(0.5)

    assert track.mean[4] == pytest.approx(5.0)
    track.damp_velocity(0.5)
    assert track.mean[4] == pytest.approx(2.5)


def test_damping_leaves_position_and_size_alone():
    """Only velocity is damped; where the track is stays put."""
    track = _track(10.0)
    before = track.mean[:4].copy()
    track.damp_velocity(0.5)

    assert np.array_equal(track.mean[:4], before)


def test_zero_damping_freezes_the_track():
    """A factor of 0 stops the track dead rather than freezing state."""
    track = _track(10.0)
    track.damp_velocity(0.0)

    assert track.mean[4:] == pytest.approx(0.0)


def test_one_is_the_original_behaviour():
    """Damping of 1.0 changes nothing, so the default is untouched."""
    track = _track(10.0)
    track.damp_velocity(1.0)

    assert track.mean[4] == pytest.approx(10.0)


def test_out_of_range_is_rejected():
    """A nonsense factor fails loudly instead of silently corrupting state."""
    track = _track(10.0)

    with pytest.raises(ValueError):
        track.damp_velocity(1.5)
    with pytest.raises(ValueError):
        track.damp_velocity(-0.1)


class _Metric:
    """Distance metric stub so Tracker can be built without an encoder."""

    matching_threshold = 0.4

    def partial_fit(self, features, targets, active_targets):
        """Accept appearance features without using them."""

    def distance(self, features, targets):
        """Return a zero cost matrix so any pair matches."""
        return np.zeros((len(features), len(targets)))


def test_tracker_applies_damping_to_missed_tracks():
    """A track missed once comes back slower than it went."""
    from deep_sort.detection import Detection

    tracker = Tracker(_Metric(), max_age=60, velocity_damping=0.5)
    feature = np.zeros((128,), dtype=np.float32)
    det = Detection(
        tlwh=np.array([100.0, 100.0, 20.0, 40.0]),
        confidence=1.0,
        class_name="person",
        feature=feature,
    )
    tracker._initiate_track(det)
    tracker.tracks[0].hits = 5
    tracker.tracks[0].state = TrackState.Confirmed
    tracker.tracks[0].mean[4] = 10.0

    tracker.predict()
    tracker.update([])  # no detections: the track is missed

    assert tracker.tracks[0].time_since_update == 1
    assert tracker.tracks[0].mean[4] == pytest.approx(5.0)


def test_tracker_without_damping_keeps_velocity():
    """The default leaves the constant-velocity model intact."""
    tracker = Tracker(_Metric(), max_age=60)
    assert tracker.velocity_damping == 1.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all damping tests passed")
