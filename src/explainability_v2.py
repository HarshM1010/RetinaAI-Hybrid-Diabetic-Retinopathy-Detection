
import cv2
import numpy as np


def retinal_mask(rgb, size=224):

    gray = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2GRAY
    )

    mask = (gray > 15).astype(
        np.uint8
    )

    mask = cv2.resize(
        mask,
        (size, size),
        interpolation=cv2.INTER_NEAREST
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:

        largest = max(
            contours,
            key=cv2.contourArea
        )

        mask = np.zeros_like(mask)

        cv2.drawContours(
            mask,
            [largest],
            -1,
            1,
            thickness=-1
        )

    return mask.astype(bool)


def occlusion_sensitivity_v2(
    predictor,
    rgb,
    patch_size=24,
    stride=8,
    batch_size=32
):

    processed = predictor.preprocess_image(
        rgb
    )

    foreground = retinal_mask(
        rgb,
        size=processed.shape[0]
    )

    predictions, scores = (
        predictor.predict_processed(
            [processed]
        )
    )

    grade = int(predictions[0])

    class_idx = int(
        np.where(
            predictor.classes == grade
        )[0][0]
    )

    baseline = float(
        scores[0, class_idx]
    )

    h, w = processed.shape[:2]

    # Less disruptive perturbation
    blurred = cv2.GaussianBlur(
        processed,
        (31, 31),
        0
    )

    heatmap = np.zeros(
        (h, w),
        dtype=np.float32
    )

    counts = np.zeros_like(
        heatmap
    )

    images = []
    locations = []

    def process_batch():

        if not images:
            return

        _, modified_scores = (
            predictor.predict_processed(
                images
            )
        )

        for score, (y, x) in zip(
            modified_scores[:, class_idx],
            locations
        ):

            change = baseline - float(score)

            heatmap[
                y:y+patch_size,
                x:x+patch_size
            ] += change

            counts[
                y:y+patch_size,
                x:x+patch_size
            ] += 1

        images.clear()
        locations.clear()

    evaluated_windows = 0

    for y in range(
        0, h-patch_size+1, stride
    ):

        for x in range(
            0, w-patch_size+1, stride
        ):

            region = foreground[
                y:y+patch_size,
                x:x+patch_size
            ]

            # Skip mostly background patches
            if region.mean() < 0.60:
                continue

            occluded = processed.copy()

            occluded[
                y:y+patch_size,
                x:x+patch_size
            ] = blurred[
                y:y+patch_size,
                x:x+patch_size
            ]

            images.append(occluded)
            locations.append((y, x))

            evaluated_windows += 1

            if len(images) >= batch_size:
                process_batch()

    process_batch()

    heatmap /= np.maximum(
        counts, 1
    )

    signed_heatmap = heatmap.copy()

    # Positive contributions
    positive = np.maximum(
        heatmap, 0
    )

    positive = cv2.GaussianBlur(
        positive,
        (9, 9),
        0
    )

    # Restrict displayed sensitivity
    # to the retinal foreground
    positive[~foreground] = 0

    max_value = positive.max()

    if max_value > 1e-8:
        positive /= max_value
    else:
        positive[:] = 0

    colored = cv2.applyColorMap(
        np.uint8(255 * positive),
        cv2.COLORMAP_JET
    )

    colored = cv2.cvtColor(
        colored,
        cv2.COLOR_BGR2RGB
    )

    alpha = (
        0.60 * positive[..., None]
    )

    overlay = (
        processed * (1 - alpha)
        + colored * alpha
    ).astype(np.uint8)

    return {
        "grade": grade,
        "label": predictor.labels[grade],
        "baseline_score": baseline,
        "processed": processed,
        "retinal_mask": foreground,
        "heatmap": positive,
        "signed_heatmap": signed_heatmap,
        "overlay": overlay,
        "evaluated_windows": evaluated_windows
    }
