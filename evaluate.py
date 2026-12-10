"""Evaluate tracking quality on a clip.

Runs the real detection and tracking pipeline and reports whether the result is
plausible: how many players are resolved per frame, how stable the IDs are, how
many duplicates survive, and whether the counts agree with the roster.

Examples:
    # 5v5 indoor clip, checking track counts against the roster
    pixi run python evaluate.py --video ./data/video/demo.mp4 --roster 10

    # Save the result, then compare a later run against it
    pixi run python evaluate.py --video ./data/video/demo.mp4 --roster 10 --json base.json
    pixi run python evaluate.py --video ./data/video/demo.mp4 --roster 10 --score 0.35 --compare base.json

Metrics need no ground truth; they measure plausibility and stability. See
evaluation/metrics.py for what each number means.

Fewer track IDs is not automatically better. A track that coasts for seconds on
a prediction keeps its ID while possibly sitting on the wrong player, which is
why coasting and teleports are reported next to the ID count.
"""

from __future__ import annotations

import json

from absl import app, flags

from evaluation.metrics import Metrics, compare, summarise
from evaluation.pipeline import run_pipeline

FLAGS = flags.FLAGS

flags.DEFINE_string("video", None, "path to the clip to evaluate")
flags.DEFINE_string("model", "yolo26n", "model variant, e.g. yolo26n or yolov10n")
flags.DEFINE_string("device", "cpu", "cpu, cuda, mps or auto")
flags.DEFINE_float("score", 0.5, "detection confidence threshold")
flags.DEFINE_float("iou", 0.45, "NMS IoU threshold")
flags.DEFINE_float("max_cosine", 0.4, "appearance gating distance for the tracker")
flags.DEFINE_integer("max_age", 60, "frames a track survives without a match")
flags.DEFINE_float(
    "velocity_damping",
    1.0,
    "velocity multiplier per missed frame; below 1.0 a lost track decelerates "
    "instead of coasting on its last heading",
)
flags.DEFINE_integer(
    "roster", 0, "players on court (5v5=10, 7v7=14); 0 skips the check"
)
flags.DEFINE_integer("max_frames", None, "evaluate only the first N frames")
flags.DEFINE_string("reid_model", "mobilenetv3_small", "appearance encoder backbone")
flags.DEFINE_string("weights", None, "explicit weights path, overriding --model")
flags.DEFINE_string("json", None, "write metrics to this JSON file")
flags.DEFINE_string("compare", None, "path to a metrics JSON to compare against")
flags.DEFINE_bool("no_progress", False, "suppress per-200-frame progress output")


def _load_baseline(path: str) -> Metrics:
    """Read a previously written metrics JSON."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    data.pop("notes", None)
    return Metrics(**data)


def main(_argv: list[str]) -> None:
    """Run the evaluation and print the report."""
    if not FLAGS.video:
        raise app.UsageError("--video is required")

    print(f"Evaluating {FLAGS.video}")
    print(f"  model={FLAGS.model} device={FLAGS.device} score={FLAGS.score}")
    if FLAGS.roster:
        print(f"  roster={FLAGS.roster}")

    records = list(
        run_pipeline(
            video_path=FLAGS.video,
            model_variant=FLAGS.model,
            device=FLAGS.device,
            score=FLAGS.score,
            iou=FLAGS.iou,
            max_cosine_distance=FLAGS.max_cosine,
            max_age=FLAGS.max_age,
            velocity_damping=FLAGS.velocity_damping,
            reid_model=FLAGS.reid_model,
            weights=FLAGS.weights,
            max_frames=FLAGS.max_frames,
            progress=not FLAGS.no_progress,
        )
    )

    metrics = summarise(records, roster=FLAGS.roster)

    print()
    print("=" * 60)
    print(f"frames          {metrics.frames}")
    print(f"tracks          {metrics.tracks}")
    print(
        f"observed/frame   {metrics.median_observed:.1f}  (peak {metrics.peak_observed})"
    )
    print(
        f"live/frame       {metrics.median_live:.1f}  (peak {metrics.peak_live}, incl. coasting)"
    )
    print(f"mean detections {metrics.mean_detections:.2f}")
    print(f"track lengths   median={metrics.median_track_length:.0f} frames")
    print(f"fragments       {metrics.short_tracks} (<30 frames)")
    print(f"long tracks     {metrics.long_tracks} (>200 frames)")
    print(f"re-ID events    {metrics.reid_events}")
    print(
        f"duplicate pairs {metrics.duplicate_pairs} over {metrics.duplicate_frames} frames"
    )
    if FLAGS.roster:
        print(f"roster breaches {metrics.roster_violation_frames} frames")
    print(f"mean confidence {metrics.mean_confidence:.2f}")
    print(f"coasting        {metrics.coasting_ratio:.1%} of track-frames")
    print(f"teleports       {metrics.teleports}")
    print(
        f"max drift       {metrics.max_drift:.1f} px  ({metrics.drift_frames} beyond 100 px)"
    )

    if metrics.notes:
        print()
        print("Read this:")
        for note in metrics.notes:
            print(f"  - {note}")

    print("=" * 60)

    if FLAGS.json:
        with open(FLAGS.json, "w", encoding="utf-8") as handle:
            json.dump(metrics.as_dict(), handle, indent=2)
        print(f"Wrote {FLAGS.json}")

    if FLAGS.compare:
        baseline = _load_baseline(FLAGS.compare)
        print()
        for line in compare(baseline, metrics, FLAGS.compare, FLAGS.model):
            print(line)


if __name__ == "__main__":
    app.run(main)
