"""
YOLO26 integration module for UltimatePlayerTracker.

This module provides YOLO26 model management, inference, and utilities
for seamless integration with the existing DeepSORT tracking pipeline.
"""

from .config import YOLO26Config
from .detection_adapter import DetectionAdapter
from .inference import YOLO26Inference
from .model_loader import ModelLoader
from .utils import (
    calculate_iou,
    clip_boxes,
    draw_detections,
    get_model_memory_usage,
    get_performance_summary,
    letterbox_image,
    log_detection_summary,
    non_max_suppression,
    optimize_inference_settings,
    scale_boxes,
    validate_image_format,
    validate_nms_free_compatibility,
    xywh_to_xyxy,
    xyxy_to_xywh,
)

__version__ = "1.0.0"
__all__ = [
    "ModelLoader",
    "DetectionAdapter",
    "YOLO26Config",
    "YOLO26Inference",
    "letterbox_image",
    "scale_boxes",
    "xyxy_to_xywh",
    "xywh_to_xyxy",
    "clip_boxes",
    "calculate_iou",
    "non_max_suppression",
    "draw_detections",
    "validate_image_format",
    "get_model_memory_usage",
    "log_detection_summary",
    "optimize_inference_settings",
    "validate_nms_free_compatibility",
    "get_performance_summary",
]
