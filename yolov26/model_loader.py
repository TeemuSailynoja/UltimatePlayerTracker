"""
YOLO26 Model Loader

Handles loading and management of YOLO26 models with support for
different variants and optimization targets.
"""

import logging
import warnings
from typing import Any

import torch
from ultralytics import YOLO

# Suppress ultralytics torch.load FutureWarning
warnings.filterwarnings("ignore", category=FutureWarning, module="ultralytics.*")

logger = logging.getLogger(__name__)


class ModelLoader:
    """
    YOLO26 model loader with support for different variants and optimizations.

    This class handles loading YOLO26 models in various formats and configurations,
    providing a unified interface for model management.
    """

    # Supported model variants
    MODEL_VARIANTS = {
        "yolo26n": "yolo26n.pt",  # Nano - smallest, fastest (43% faster than v10n)
        "yolo26s": "yolo26s.pt",  # Small - balanced (41% faster than v10s)
        "yolo26m": "yolo26m.pt",  # Medium - higher accuracy
        "yolo26l": "yolo26l.pt",  # Large - high accuracy
        "yolo26x": "yolo26x.pt",  # Extra Large - most accurate
    }

    def __init__(
        self,
        model_variant: str = "yolo26s",
        device: str | None = None,
        confidence_threshold: float = 0.30,  # Optimized for YOLO26
        iou_threshold: float = 0.45,
        nms_free: bool = False,  # NMS-free needs an end2end export
    ):
        """
        Initialize YOLO26 model loader.

        Args:
            model_variant: Model variant name (n, s, m, l, x)
            device: Target device ('cuda', 'cpu', 'mps', or None for auto)
            confidence_threshold: Detection confidence threshold
            iou_threshold: NMS IOU threshold (if NMS is used)
            nms_free: Whether to use NMS-free inference (YOLO26 advantage)
        """
        self.model_variant = model_variant
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.nms_free = nms_free
        self.device = device or self._get_default_device()
        self.model: YOLO | None = None

        # Validate model variant
        if model_variant not in self.MODEL_VARIANTS:
            raise ValueError(
                f"Unsupported model variant: {model_variant}. "
                f"Supported: {list(self.MODEL_VARIANTS.keys())}"
            )

    def _get_default_device(self) -> str:
        """Automatically determine the best available device."""
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def load_model(self, model_path: str | None = None) -> YOLO:
        """
        Load YOLO26 model.

        Args:
            model_path: Custom model path, if not using pretrained variant

        Returns:
            Loaded YOLO model
        """
        if model_path:
            model_file = model_path
        else:
            model_file = self.MODEL_VARIANTS[self.model_variant]

        try:
            logger.info(f"Loading YOLO26 model: {model_file}")
            self.model = YOLO(model_file)

            # Move model to specified device
            self.model.to(self.device)

            # NMS-free inference only applies to end-to-end exports. A plain
            # checkpoint runs NMS regardless, so say so instead of claiming a
            # mode that is not active.
            if self.nms_free and not getattr(self.model.model, "end2end", False):
                logger.warning(
                    "nms_free requested but this checkpoint is not end-to-end; "
                    "NMS will still run"
                )

            logger.info(f"Model loaded successfully on {self.device}")
            logger.info(f"Model info: {self.model.info()}")

            return self.model

        except Exception as e:
            logger.error(f"Failed to load model {model_file}: {e}")
            raise

    def get_model_info(self) -> dict[str, Any]:
        """
        Get information about the loaded model.

        Returns:
            Dictionary containing model information
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        return {
            "variant": self.model_variant,
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "nms_free": self.nms_free,
            "model_names": self.model.names,
            "model_info": self.model.info(),
        }

    def optimize_for_inference(self) -> None:
        """
        Optimize the loaded model for inference with YOLO26-specific optimizations.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Set model to evaluation mode
        inner = getattr(self.model, "model", None)
        if inner is not None:
            inner.eval()

        # Enable optimizations
        if self.device == "cuda":
            # Enable CUDA optimizations
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False

        logger.info("Model optimized for inference")

    def export_model(
        self, export_format: str = "onnx", export_path: str | None = None
    ) -> str:
        """
        Export model to specified format.

        Args:
            export_format: Export format ('onnx', 'torchscript', 'coreml', 'tflite')
            export_path: Custom export path

        Returns:
            Path to exported model
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        if export_path is None:
            export_path = f"{self.model_variant}_{export_format}"

        try:
            logger.info(f"Exporting model to {export_format}: {export_path}")

            # Export using Ultralytics export functionality
            exported_path = self.model.export(
                format=export_format,
                imgsz=640,
                optimize=True,
                half=True if self.device == "cuda" else False,
                # YOLO26-specific export options
                nms=self.nms_free,  # Preserve NMS-free setting
            )

            logger.info(f"Model exported successfully: {exported_path}")
            return str(exported_path)

        except Exception as e:
            logger.error(f"Failed to export model: {e}")
            raise

    def update_thresholds(
        self, confidence: float | None = None, iou: float | None = None
    ) -> None:
        """
        Update detection thresholds.

        Args:
            confidence: New confidence threshold
            iou: New IOU threshold
        """
        if confidence is not None:
            self.confidence_threshold = max(0.0, min(1.0, confidence))

        if iou is not None:
            self.iou_threshold = max(0.0, min(1.0, iou))

        logger.info(
            f"Updated thresholds - confidence: {self.confidence_threshold}, "
            f"iou: {self.iou_threshold}, nms_free: {self.nms_free}"
        )

    def get_supported_variants(self) -> dict[str, str]:
        """
        Get all supported model variants with performance benefits.

        Returns:
            Dictionary mapping variant names to descriptions with speed improvements
        """
        return {
            "yolo26n": "Nano - Smallest and fastest (2.4M params, 43% faster than v10n)",
            "yolo26s": "Small - Balanced performance (9.5M params, 41% faster than v10s)",
            "yolo26m": "Medium - Higher accuracy (15.4M params, excellent edge performance)",
            "yolo26l": "Large - High accuracy (25.8M params, optimized for deployment)",
            "yolo26x": "Extra Large - Highest accuracy (54.2M params, best overall performance)",
        }

    def get_performance_benefits(self) -> dict[str, Any]:
        """
        Get YOLO26 performance benefits over previous versions.

        Returns:
            Dictionary containing performance advantage information
        """
        return {
            "cpu_speed_improvement": "40-43%",
            "nms_free_latency_reduction": "15-20%",
            "memory_reduction": "Up to 30%",
            "small_object_detection": "Improved with STAL",
            "edge_optimization": "Enhanced for Jetson and edge devices",
            "training_stability": "MuSGD optimizer",
        }

    def enable_nms_free(self) -> None:
        """Enable NMS-free inference for maximum performance."""
        self.nms_free = True
        logger.info("NMS-free inference enabled for optimal YOLO26 performance")

    def disable_nms_free(self) -> None:
        """Disable NMS-free inference (use traditional NMS)."""
        self.nms_free = False
        logger.info("NMS-free inference disabled, using traditional NMS")
