"""Appearance embeddings for DeepSORT re-identification.

DeepSORT associates confirmed tracks with detections by comparing appearance
embeddings with a cosine distance. Without them the tracker degenerates to
motion and IoU only, which cannot tell two players in the same team apart.

The embeddings here come from a convolutional trunk trained on ImageNet. That
is enough to separate players by kit colour, pattern and build without a
re-identification specific training set, and it keeps the dependency
permissive (torchvision is BSD-3-Clause).
"""

import logging

from appearance.encoder import AppearanceEncoder

logger = logging.getLogger(__name__)

__all__ = ["AppearanceEncoder"]
