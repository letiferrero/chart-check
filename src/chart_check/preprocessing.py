"""Shared target encoding and image preparation for chart classification."""

import pandas as pd
from PIL import Image, ImageOps

# Fixed order shared by all models and evaluation code.
ISSUE_LABELS = [
    "3d",
    "discretized continuous variable",
    "dual axis",
    "inappropriate axis range",
    "inappropriate item order",
    "inappropriate use of line chart",
    "inappropriate use of pie chart",
    "inconsistent binning size",
    "inconsistent tick intervals",
    "inverted axis",
    "misrepresentation",
    "truncated axis",
]


def encode_targets(annotations):
    """Create twelve issue columns and one binary summary target."""
    label_sets = [set(labels) for labels in annotations]

    # Reject unknown labels instead of silently ignoring them.
    unknown = set().union(*label_sets) - set(ISSUE_LABELS)
    if unknown:
        raise ValueError(f"Unknown issue labels: {sorted(unknown)}")

    # Encode each category independently: present = 1, absent = 0.
    targets = pd.DataFrame(
        [[int(issue in labels) for issue in ISSUE_LABELS]
         for labels in label_sets],
        columns=ISSUE_LABELS,
        dtype="int8",
    )

    # Preserve alignment with the original dataframe rows.
    if isinstance(annotations, pd.Series):
        targets.index = annotations.index

    # Set the binary target to 1 when any issue is present.
    targets["is_misleading"] = targets.any(axis=1).astype("int8")
    return targets


# Recorded in exported PyTorch models trained on charts padded to white
# squares, so the API pads uploads the same way before resizing.
SQUARE_PADDING = "pad_to_white_square"


def pad_to_square(image):
    """Add white borders so width == height (nothing is cropped or stretched)."""
    width, height = image.size
    if width == height:
        return image
    side = max(width, height)
    return ImageOps.pad(image, (side, side), color="white")


def prepare_image(image, size=(224, 224)):
    """Return an RGB image resized with padding, preserving proportions."""
    # Composite transparency onto a white background.
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    rgb = Image.alpha_composite(background, rgba).convert("RGB")

    # Resize without cropping or stretching the chart.
    return ImageOps.pad(
        rgb,
        size,
        method=Image.Resampling.LANCZOS,
        color="white",
    )
