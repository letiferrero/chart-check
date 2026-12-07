"""From a chart picture to the tensor a model reads.

Every chart goes through the same steps:

1. transparency -> white background, RGB (as ``prepare_image`` does);
2. padded to a white square if it is not one yet (never cropped: cropping
   can cut an axis). The Arrow pictures are already 448 x 448 squares;
3. synthetic training charts only: the *realism augmentation* (JPEG
   re-compression, brightness / contrast, down- and up-scaling). Synthetic
   charts are too clean; real charts are never augmented. No flips or
   rotations: an inverted axis *is* an issue;
4. resized and normalised for the model:

   - CNN, EfficientNet-B0: the square resized to 224 x 224 (bilinear),
     scaled to [0, 1], ImageNet mean/std. The API's ``TorchChartModel``
     does the same for files exported by this package (they record
     ``preprocessing = SQUARE_PADDING``);
   - SigLIP: the official Hugging Face image processor of the pinned
     revision (384 x 384 bicubic, mean = std = 0.5).

Steps 1, 2 and 4 together are what an exported model must be served with:
an API that stretches the upload instead of padding it feeds the model
other pictures than it was trained on.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import torch
from PIL import Image

# The same padding as the API's, from one place.
from chart_check.preprocessing import pad_to_square

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)


def white_background(image: Image.Image) -> Image.Image:
    """Composite transparency onto white and return an RGB picture."""
    if image.mode == "RGB":
        return image
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    return Image.alpha_composite(background, rgba).convert("RGB")




def _uniform(low: float, high: float) -> float:
    """A random number from torch's generator.

    Torch's generator is seeded per DataLoader worker, so the augmentation
    is reproducible for a given seed.
    """
    return low + (high - low) * float(torch.rand(()))


class RealismAugment:
    """Make synthetic charts look less clean (synthetic training charts only).

    The same four steps as the Keras reference ``realism_image``.

    Args:
        jpeg_quality: Range of the JPEG re-compression quality.
        brightness: Largest brightness shift, in pixel values (0-255).
        contrast: Range of the contrast factor.
        scale: Range of the down-scaling factor before scaling back up
            (blurs fine lines and text, like a screenshot of a screenshot).
    """

    def __init__(
        self,
        jpeg_quality: tuple[int, int] = (30, 95),
        brightness: float = 20.0,
        contrast: tuple[float, float] = (0.8, 1.2),
        scale: tuple[float, float] = (0.6, 1.0),
    ) -> None:
        self.jpeg_quality = jpeg_quality
        self.brightness = brightness
        self.contrast = contrast
        self.scale = scale

    def __call__(self, image: Image.Image) -> Image.Image:
        """Return an augmented copy of an RGB picture."""
        # 1. JPEG re-compression at a random quality.
        quality = int(round(_uniform(*self.jpeg_quality)))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        pixels = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32)
        # 2. Brightness: the same shift for every pixel.
        pixels = pixels + _uniform(-self.brightness, self.brightness)
        # 3. Contrast: stretch around each channel's mean.
        mean = pixels.mean(axis=(0, 1), keepdims=True)
        pixels = (pixels - mean) * _uniform(*self.contrast) + mean
        augmented = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
        # 4. Down- and up-scaling: loses fine detail like a low-resolution copy.
        width, height = augmented.size
        factor = _uniform(*self.scale)
        small = (max(8, int(width * factor)), max(8, int(height * factor)))
        return augmented.resize(small, Image.Resampling.BILINEAR).resize((width, height), Image.Resampling.BILINEAR)


class ResizeNormalize:
    """Stretch to a square size, scale to [0, 1], normalise (CNN, EfficientNet).

    Args:
        size: Output side in pixels.
        mean, std: Per-channel normalisation (ImageNet by default).
    """

    def __init__(self, size: int, mean: tuple[float, ...] = IMAGENET_MEAN, std: tuple[float, ...] = IMAGENET_STD) -> None:
        self.size = size
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        """PIL RGB -> float tensor ``(3, size, size)``."""
        resized = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        array = (np.asarray(resized, dtype=np.float32) / 255.0 - self.mean) / self.std
        # Channels first, as PyTorch convolutions expect.
        return torch.from_numpy(array.transpose(2, 0, 1).copy())

    def describe(self) -> dict[str, Any]:
        """The preprocessing, for config and export files."""
        return {"resize": f"{self.size}x{self.size} bilinear", "mean": self.mean.tolist(), "std": self.std.tolist()}


class SiglipPreprocess:
    """The SigLIP image processor (or the same steps by hand).

    Args:
        processor: A Hugging Face ``SiglipImageProcessor``; ``None`` uses
            PIL bicubic resizing + mean/std 0.5 (tests, no download).
        size: Output side when no processor is given.
    """

    def __init__(self, processor: Any = None, size: int = 384) -> None:
        self.processor = processor
        self.size = size

    def __call__(self, image: Image.Image) -> torch.Tensor:
        """PIL RGB -> float tensor ``(3, size, size)``."""
        if self.processor is not None:
            return self.processor(images=[image], return_tensors="pt")["pixel_values"][0]
        resized = image.resize((self.size, self.size), Image.Resampling.BICUBIC)
        array = (np.asarray(resized, dtype=np.float32) / 255.0 - 0.5) / 0.5
        return torch.from_numpy(array.transpose(2, 0, 1).copy())

    def describe(self) -> dict[str, Any]:
        """The preprocessing, for config and export files."""
        source = type(self.processor).__name__ if self.processor is not None else "PIL bicubic"
        return {"resize": f"{self.size}x{self.size}", "mean": list(SIGLIP_MEAN), "std": list(SIGLIP_STD), "processor": source}


class ChartTransform:
    """The whole path from an Arrow picture to a model input.

    Args:
        preprocess: ``ResizeNormalize`` or ``SiglipPreprocess`` (from the
            model: ``model.preprocessor()``).
        augment: The realism augmentation for synthetic training charts
            (``None`` = never augment).
    """

    def __init__(self, preprocess: Any, augment: RealismAugment | None = None) -> None:
        self.preprocess = preprocess
        self.augment = augment

    def __call__(self, image: Image.Image, is_synthetic: bool = False, train: bool = False) -> torch.Tensor:
        """Prepare one chart.

        Args:
            image: The chart (any PIL mode).
            is_synthetic: Synthetic charts may be augmented.
            train: Augmentation only happens during training.
        """
        image = pad_to_square(white_background(image))
        if train and is_synthetic and self.augment is not None:
            image = self.augment(image)
        return self.preprocess(image)

    def augments(self, is_synthetic: bool, train: bool) -> bool:
        """Whether this chart would be randomly changed (so it cannot be cached)."""
        return bool(train and is_synthetic and self.augment is not None)
