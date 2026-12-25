"""JF preprocessing at the release of pre_train.pth (commit 6fe16f2).

The original implementation is preserved in
third_party/jfhealthcare/dataset_checkpoint_era.py.
"""

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def preprocess_cxr_image(image):
    """Convert an 8-bit grayscale image into float32 RGB (3, 512, 512)."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("JF preprocessing expects an 8-bit grayscale image")
    image = cv2.equalizeHist(image)
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB).astype(np.float32)
    height, width = image.shape[:2]
    if height >= width:
        new_height, new_width = 512, round(512 / (height / width))
    else:
        new_width, new_height = 512, round(512 / (width / height))
    image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    image = np.pad(
        image,
        ((0, 512 - new_height), (0, 512 - new_width), (0, 0)),
        mode="constant",
        constant_values=128.0,
    )
    # Blur follows resizing of float pixels, as in the checkpoint-era code.
    image = cv2.GaussianBlur(image, (3, 3), 0)
    image = (image - 128.0) / 64.0
    return np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)


def preprocess_symile_cxr(image):
    """Undo SYMILE ImageNet normalization, then apply the JF image transform.

    SYMILE's preceding resize/crop remains part of these stored inputs.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.shape != (3, 320, 320) or not np.isfinite(image).all():
        raise ValueError("Expected a finite SYMILE CXR shaped (3, 320, 320)")
    rgb = image * IMAGENET_STD + IMAGENET_MEAN
    rgb = np.rint(np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)
    grayscale = cv2.cvtColor(
        np.ascontiguousarray(rgb.transpose(1, 2, 0)), cv2.COLOR_RGB2GRAY
    )
    return preprocess_cxr_image(grayscale)
