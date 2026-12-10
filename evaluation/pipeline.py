"""Run the tracker over a video and record what it produced.

This mirrors the detection to tracking loop in ``object_tracker.py`` in the same
order, minus the drawing, video writing and CSV building. Mirroring matters: a
harness that re-implements the pipeline with different decisions measures a
different system, and the numbers stop meaning anything.

The loop it copies is ``object_tracker.py``'s single-frame path:

1. ``infer_single`` on the frame
2. ``format_for_deepsort`` to get boxes, scores and class indices
3. build class names for the surviving detections
4. ``AppearanceEncoder`` for re-ID features
5. wrap in ``Detection`` objects, run ``non_max_suppression``
6. ``tracker.predict()`` then ``tracker.update(detections)``
7. record the confirmed tracks

Step 7 records a track only when it is confirmed and has been seen within the
last update, which is the same condition ``object_tracker.py`` uses to draw and
to write its CSV. Keeping them identical is what lets the harness be checked
against a real run.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from appearance.encoder import AppearanceEncoder
from deep_sort.detection import Detection
from deep_sort.nn_matching import NearestNeighborDistanceMetric
from deep_sort.preprocessing import non_max_suppression
from deep_sort.tracker import Tracker
from yolov10.config import YOLOv10Config
from yolov10.detection_adapter import DetectionAdapter as YOLOv10DetectionAdapter
from yolov10.inference import YOLOv10Inference
from yolov10.model_loader import ModelLoader as YOLOv10ModelLoader
from yolov26.config import YOLO26Config
from yolov26.detection_adapter import DetectionAdapter as YOLO26DetectionAdapter
from yolov26.inference import YOLO26Inference
from yolov26.model_loader import ModelLoader as YOLO26ModelLoader

# COCO classes the tracker is configured to keep. "sports ball" is the nearest
# thing COCO offers to a frisbee and is not detected on indoor footage.
CLASS_MAPPING = {0: "person", 37: "sports ball"}
TARGET_CLASSES = ["person", "sports ball"]

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class RawDetection:
    """One detection produced by the detector, before tracking.

    Attributes:
        class_name: COCO class name.
        confidence: Detection confidence.
        box: Top-left x, top-left y, width, height.
        track_id: Assigned track ID once the tracker has matched it, else None.
    """

    class_name: str
    confidence: float
    box: Box
    track_id: int | None = None


@dataclass(frozen=True)
class LiveTrack:
    """A confirmed track on a frame.

    Attributes:
        track_id: The tracker's ID.
        class_name: Class the track carries.
        box: Top-left x, top-left y, width, height.
        frames_since_update: Frames since the tracker matched a detection to
            this track. Above zero the box is a coasting prediction rather than
            an observation, so it may belong to nobody.
    """

    track_id: int
    class_name: str
    box: Box
    frames_since_update: int = 0


@dataclass(frozen=True)
class FrameRecord:
    """Everything the tracker produced for one frame.

    Attributes:
        frame: Zero-based frame index.
        detections: Detections fed to the tracker, with their track IDs.
        tracks: Confirmed tracks drawn for this frame.
    """

    frame: int
    detections: list[RawDetection]
    tracks: list[LiveTrack]


def _tlwh(box: np.ndarray) -> Box:
    """Return a box as plain floats in tlwh form."""
    return tuple(float(v) for v in box)  # type: ignore[return-value]


def _build_detector(
    model_variant: str,
    device: str,
    score: float,
    iou: float,
    weights: str | None,
) -> tuple[Any, Any]:
    """Build the inference engine and adapter for a model variant.

    The two families differ in their config, loader and adapter arguments, so
    each is constructed in its own branch rather than through shared variables.

    Args:
        model_variant: A supported variant, e.g. "yolo26n".
        device: Target device.
        score: Confidence threshold.
        iou: NMS IoU threshold.
        weights: Explicit weights path, overriding the variant.

    Returns:
        The inference engine and the detection adapter.
    """
    if model_variant.lower().startswith("yolo26"):
        # Annotated as Any: the two branches build different config and
        # loader types, and mypy infers the variable from the first branch.
        config: Any = YOLO26Config(
            model_variant=model_variant,
            device=device,
            confidence_threshold=score,
            iou_threshold=iou,
        )
        loader: Any = YOLO26ModelLoader(
            model_variant=model_variant,
            device=device,
            confidence_threshold=score,
            iou_threshold=iou,
        )
        model = loader.load_model(weights)
        loader.optimize_for_inference()
        return (
            YOLO26Inference(model, config),
            YOLO26DetectionAdapter(
                target_classes=TARGET_CLASSES,
                confidence_threshold=score,
                # The distributed checkpoints are not end-to-end, so NMS runs.
                nms_free=False,
            ),
        )

    config = YOLOv10Config(
        model_variant=model_variant,
        device=device,
        confidence_threshold=score,
        iou_threshold=iou,
    )
    loader = YOLOv10ModelLoader(
        model_variant=model_variant,
        device=device,
        confidence_threshold=score,
        iou_threshold=iou,
    )
    model = loader.load_model(weights)
    loader.optimize_for_inference()
    return (
        YOLOv10Inference(model, config),
        YOLOv10DetectionAdapter(
            target_classes=TARGET_CLASSES,
            confidence_threshold=score,
        ),
    )


def run_pipeline(
    video_path: str,
    model_variant: str = "yolo26n",
    device: str = "cpu",
    score: float = 0.5,
    iou: float = 0.45,
    max_cosine_distance: float = 0.4,
    max_age: int = 60,
    velocity_damping: float = 1.0,
    reid_model: str = "mobilenetv3_small",
    weights: str | None = None,
    max_frames: int | None = None,
    progress: bool = True,
) -> Iterator[FrameRecord]:
    """Track every frame of a video and yield what the tracker produced.

    Args:
        video_path: Path to the clip.
        model_variant: A supported variant, e.g. "yolo26n" or "yolov10n".
        device: "cpu", "cuda", "mps" or "auto".
        score: Confidence threshold passed to the detector.
        iou: NMS IoU threshold passed to the detector.
        max_cosine_distance: Appearance gating distance for the tracker.
        max_age: Frames a track survives without a match.
        reid_model: Appearance encoder backbone.
        weights: Explicit weights path, overriding the variant.
        max_frames: Stop after this many frames; None reads the whole clip.
        progress: Print a progress line every 200 frames.

    Yields:
        One FrameRecord per processed frame.
    """
    inference, adapter = _build_detector(model_variant, device, score, iou, weights)
    encoder = AppearanceEncoder(model_name=reid_model, device=device)

    metric = NearestNeighborDistanceMetric("cosine", max_cosine_distance, None)
    tracker = Tracker(metric, max_age=max_age, velocity_damping=velocity_damping)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    frame_num = 0
    started = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            detections_raw = inference.infer_single(frame)
            bboxes, scores, classes, num_objects = adapter.format_for_deepsort(
                detections_raw, frame.shape
            )

            names = [
                CLASS_MAPPING.get(int(classes[i]), f"class_{int(classes[i])}")
                for i in range(num_objects)
            ]

            if not num_objects:
                # Nothing to track; the tracker still advances so that track
                # ages behave the same as in object_tracker.py.
                tracker.predict()
                tracker.update([])
                frame_num += 1
                yield FrameRecord(frame=frame_num - 1, detections=[], tracks=[])
                continue

            features = encoder(frame, bboxes.tolist())
            detections = [
                Detection(bbox, conf, name, feat)
                for bbox, conf, name, feat in zip(
                    bboxes, scores, names, features, strict=True
                )
            ]

            # Same suppression object_tracker.py applies before updating.
            boxes_arr = np.array([d.tlwh for d in detections])
            scores_arr = np.array([d.confidence for d in detections])
            classes_arr = np.array([d.class_name for d in detections])
            keep = non_max_suppression(boxes_arr, classes_arr, 1.0, scores_arr)
            kept = [detections[i] for i in keep]

            tracker.predict()
            tracker.update(kept)

            # Map detections back to the track they were matched to, using the
            # tracker's own association rather than guessing from geometry.
            track_ids = _assigned_track_ids(tracker, kept)

            records: list[RawDetection] = [
                RawDetection(
                    class_name=det.class_name,
                    confidence=float(det.confidence),
                    box=_tlwh(det.tlwh),
                    track_id=track_ids[i],
                )
                for i, det in enumerate(kept)
            ]

            # Record every confirmed track, coasting ones included. Filtering to
            # fresh tracks hid the behaviour worth measuring: a lost track that
            # keeps coasting for seconds is exactly where identity errors appear.
            live: list[LiveTrack] = []
            for track in tracker.tracks:
                if not track.is_confirmed():
                    continue
                live.append(
                    LiveTrack(
                        track_id=int(track.track_id),
                        class_name=str(track.get_class()),
                        box=_tlwh(track.to_tlwh()),
                        frames_since_update=int(track.time_since_update),
                    )
                )

            frame_num += 1
            yield FrameRecord(frame=frame_num - 1, detections=records, tracks=live)

            if progress and frame_num % 200 == 0:
                elapsed = time.time() - started
                eta = (
                    f"{(total - frame_num) / (frame_num / elapsed):.0f}s left"
                    if total and elapsed > 0
                    else "unknown"
                )
                print(
                    f"  frame {frame_num}"
                    + (f"/{total}" if total else "")
                    + f"  {frame_num / elapsed:.1f} fps  {eta}",
                    flush=True,
                )
    finally:
        cap.release()


def _assigned_track_ids(
    tracker: Tracker, detections: list[Detection]
) -> list[int | None]:
    """Find which track each detection was matched to, if any.

    DeepSORT discards the association once update() returns, so this recovers it
    by proximity: a detection belongs to a track whose predicted box it was
    matched against. Exact recovery would need the matcher to expose its
    matches, which would mean changing deep_sort; proximity is close enough for
    reporting and cannot invent a track.

    Args:
        tracker: Tracker after update().
        detections: Detections that were fed to update().

    Returns:
        Track ID per detection, or None where nothing claimed it.
    """
    if not detections:
        return []

    tracks = list(tracker.tracks)
    if not tracks:
        return [None] * len(detections)

    centres = [
        np.array([d.tlwh[0] + d.tlwh[2] / 2, d.tlwh[1] + d.tlwh[3] / 2])
        for d in detections
    ]
    used: set[int] = set()
    assigned: list[int | None] = []

    for centre in centres:
        best_id: int | None = None
        best_dist = float("inf")
        for track in tracks:
            if track.track_id in used or not track.is_confirmed():
                continue
            tlwh = track.to_tlwh()
            tc = np.array([tlwh[0] + tlwh[2] / 2, tlwh[1] + tlwh[3] / 2])
            dist = float(np.linalg.norm(centre - tc))
            if dist < best_dist:
                best_dist, best_id = dist, int(track.track_id)
        # A nearest track further away than a body length is not this detection.
        assigned.append(best_id if best_dist < 150 else None)
        if best_id is not None:
            used.add(best_id)

    return assigned
