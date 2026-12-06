
import cv2
import numpy as np

from src.preprocessing import preprocess


def crop_retina(rgb, threshold=15, margin=0.03):

    gray = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2GRAY
    )

    # Detect non-dark regions
    mask = (gray > threshold).astype(
        np.uint8
    ) * 255

    # Reduce small isolated regions
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (9, 9)
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return rgb

    largest = max(
        contours, key=cv2.contourArea
    )

    x, y, w, h = cv2.boundingRect(largest)

    H, W = rgb.shape[:2]

    # Avoid cropping unreliable detections
    if w * h < 0.20 * H * W:
        return rgb

    # Preserve a small safety margin
    mx = int(w * margin)
    my = int(h * margin)

    cropped = rgb[
        max(0, y - my):min(H, y + h + my),
        max(0, x - mx):min(W, x + w + mx)
    ]

    return cropped


def square_pad(rgb):

    h, w = rgb.shape[:2]

    side = max(h, w)

    top = (side - h) // 2
    bottom = side - h - top

    left = (side - w) // 2
    right = side - w - left

    return cv2.copyMakeBorder(
        rgb,
        top, bottom,
        left, right,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0)
    )


def preprocess_v5(
    rgb,
    size=224,
    kernel_size=9,
    mode="morphology"
):

    rgb = crop_retina(rgb)

    rgb = square_pad(rgb)

    # Reuse our original research preprocessing
    return preprocess(
        rgb,
        size,
        kernel_size,
        mode
    )
