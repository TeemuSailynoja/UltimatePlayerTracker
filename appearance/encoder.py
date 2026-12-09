"""Box-crop appearance encoder for the DeepSORT tracker.

The encoder turns each detected bounding box into an L2-normalised vector.
DeepSORT compares those vectors with a cosine distance, so the vectors have to
be normalised: a zero vector scores a distance of 1.0 against everything and
would silently disable appearance matching for that detection.

Boxes are `(x, y, w, h)` in pixels, matching `deep_sort.detection.Detection`.
Images are BGR, matching what `cv2.VideoCapture` hands back.
"""

import logging
from collections.abc import Sequence

import cv2
import numpy as np
import torch
from torchvision import models

logger = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class AppearanceEncoder:
    """Encode bounding-box crops into L2-normalised appearance vectors."""

    # Friendly flag name -> torchvision factory
    SUPPORTED_MODELS: dict[str, str] = {
        "mobilenetv3_small": "mobilenet_v3_small",
        "resnet18": "resnet18",
    }

    def __init__(
        self,
        model_name: str = "mobilenetv3_small",
        device: str | None = None,
        input_size: int = 128,
        batch_size: int = 64,
    ) -> None:
        """
        Build the encoder and load its weights.

        Args:
            model_name: One of SUPPORTED_MODELS.
            device: "cpu", "cuda", "mps" or "auto"/None to pick the best one.
            input_size: Crops are resized to input_size x input_size.
            batch_size: How many crops are pushed through per forward pass.

        Raises:
            ValueError: If model_name is not supported.
        """
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported appearance model: {model_name}. "
                f"Supported: {sorted(self.SUPPORTED_MODELS)}"
            )

        self.model_name = model_name
        self.input_size = int(input_size)
        self.batch_size = int(batch_size)
        self.device = torch.device(self._resolve_device(device))

        self.model = self._build(model_name)
        self.model.to(self.device)
        self.model.eval()

        with torch.no_grad():
            probe = torch.zeros(
                1, 3, self.input_size, self.input_size, device=self.device
            )
            self.feature_dim = int(self.model(probe).shape[1])

        logger.info(
            "Appearance encoder: %s on %s (%d-dim features)",
            model_name,
            self.device,
            self.feature_dim,
        )

    @staticmethod
    def _resolve_device(device: str | None) -> str:
        """Pick a device, resolving "auto" to the best available one."""
        if device in (None, "", "auto"):
            if torch.cuda.is_available():
                return "cuda"
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
            return "cpu"
        return device

    def _build(self, model_name: str) -> torch.nn.Module:
        """Load a torchvision trunk with the classifier head removed."""
        factory = getattr(models, self.SUPPORTED_MODELS[model_name])
        model = factory(weights="IMAGENET1K_V1")

        if model_name == "mobilenetv3_small":
            model.classifier[-1] = torch.nn.Identity()  # 576-d output
        else:
            model.fc = torch.nn.Identity()  # 512-d output

        return model

    def __call__(
        self, image: np.ndarray, boxes: Sequence[Sequence[float]]
    ) -> np.ndarray:
        """
        Encode every box in an image.

        Args:
            image: BGR image as (H, W, 3).
            boxes: Boxes as (x, y, w, h) in pixels.

        Returns:
            L2-normalised features, shape (len(boxes), feature_dim). Rows for
            degenerate boxes, and boxes that mostly fall outside the image,
            are zeros: they score a cosine distance of 1.0 against everything,
            so DeepSORT falls back to motion and IoU for those detections.
        """
        box_array = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if box_array.size == 0:
            return np.zeros((0, self.feature_dim), dtype=np.float32)

        crops: dict[int, np.ndarray] = {}
        for index, box in enumerate(box_array):
            crop = self._crop(image, box)
            if crop is not None:
                crops[index] = self._resize(crop)

        valid = sorted(crops)
        if not valid:
            logger.warning(
                "No encodable boxes in frame (%d detections)", len(box_array)
            )
            return np.zeros((len(box_array), self.feature_dim), dtype=np.float32)

        features = np.zeros((len(box_array), self.feature_dim), dtype=np.float32)
        for start in range(0, len(valid), self.batch_size):
            indices = valid[start : start + self.batch_size]
            batch = np.stack([crops[i] for i in indices])
            tensor = self._preprocess(batch)
            with torch.no_grad():
                out = self.model(tensor).detach().cpu().numpy().astype(np.float32)
            features[indices] = self._normalise(out)

        return features

    # A box that mostly falls outside the frame carries no useful appearance.
    MIN_VISIBLE_FRACTION = 0.25

    def _crop(self, image: np.ndarray, box: np.ndarray) -> np.ndarray | None:
        """
        Cut a box out of the image.

        Args:
            image: BGR image as (H, W, 3).
            box: Box as (x, y, w, h) in pixels.

        Returns:
            The crop, or None when the box is degenerate or mostly outside the
            frame, in which case the caller leaves that row as zeros.
        """
        height, width = image.shape[:2]
        x, y, box_w, box_h = box

        if box_w <= 0 or box_h <= 0:
            return None

        # Intersect the box with the frame and keep it only if most of it survives.
        ix1, iy1 = int(max(0, round(x))), int(max(0, round(y)))
        ix2, iy2 = int(min(width, round(x + box_w))), int(min(height, round(y + box_h)))
        if ix2 - ix1 < 1 or iy2 - iy1 < 1:
            return None
        if (ix2 - ix1) * (iy2 - iy1) < self.MIN_VISIBLE_FRACTION * box_w * box_h:
            return None

        return image[iy1:iy2, ix1:ix2]

    def _resize(self, crop: np.ndarray) -> np.ndarray:
        """Resize a crop to the encoder's input size."""
        return cv2.resize(
            crop,
            (self.input_size, self.input_size),
            interpolation=cv2.INTER_AREA,
        )

    def _preprocess(self, batch: np.ndarray) -> torch.Tensor:
        """BGR uint8 crops -> normalised RGB float tensor in CHW order."""
        # cv2.cvtColor only takes a single image, so swap BGR->RGB by hand.
        rgb = batch[:, :, :, ::-1].astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.transpose(rgb, (0, 3, 1, 2))
        return torch.from_numpy(np.ascontiguousarray(chw)).to(self.device)

    @staticmethod
    def _normalise(features: np.ndarray) -> np.ndarray:
        """L2-normalise rows so cosine distance is a plain dot product."""
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        return features / np.maximum(norms, 1e-6)
