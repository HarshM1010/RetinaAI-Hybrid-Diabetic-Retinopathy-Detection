
import numpy as np
import cv2


def occlusion_sensitivity(
    predictor,
    rgb,
    patch_size=32,
    stride=16,
    batch_size=16
):

    processed = predictor.preprocess_image(rgb)

    pred, scores = predictor.predict_processed(
        [processed]
    )

    grade = int(pred[0])

    class_idx = int(
        np.where(predictor.classes == grade)[0][0]
    )

    baseline = float(scores[0, class_idx])

    h, w = processed.shape[:2]

    heatmap = np.zeros(
        (h, w), dtype=np.float32
    )

    counts = np.zeros(
        (h, w), dtype=np.float32
    )

    images = []
    locations = []

    # Replace occluded pixels with a neutral
    # per-channel image mean.
    fill = processed.mean(
        axis=(0, 1)
    ).astype(np.uint8)

    def process_batch():

        if not images:
            return

        _, modified_scores = (
            predictor.predict_processed(images)
        )

        for score, (y, x) in zip(
            modified_scores[:, class_idx],
            locations
        ):

            importance = baseline - float(score)

            heatmap[
                y:y+patch_size,
                x:x+patch_size
            ] += importance

            counts[
                y:y+patch_size,
                x:x+patch_size
            ] += 1

        images.clear()
        locations.clear()

    for y in range(0, h-patch_size+1, stride):

        for x in range(
            0, w-patch_size+1, stride
        ):

            occluded = processed.copy()

            occluded[
                y:y+patch_size,
                x:x+patch_size
            ] = fill

            images.append(occluded)
            locations.append((y, x))

            if len(images) >= batch_size:

                process_batch()

    process_batch()

    # Average overlapping window contributions
    heatmap /= np.maximum(counts, 1)

    # Preserve the signed sensitivity map
    signed_heatmap = heatmap.copy()

    # Positive values support the prediction
    positive = np.maximum(heatmap, 0)

    positive = cv2.GaussianBlur(
        positive, (11, 11), 0
    )

    maximum = positive.max()

    if maximum > 1e-8:

        positive /= maximum

    else:

        positive[:] = 0

    colored = cv2.applyColorMap(
        np.uint8(255 * positive),
        cv2.COLORMAP_JET
    )

    colored = cv2.cvtColor(
        colored, cv2.COLOR_BGR2RGB
    )

    alpha = (
        0.55 * positive[..., None]
    )

    overlay = (
        processed * (1-alpha)
        + colored * alpha
    ).astype(np.uint8)

    return {
        "grade": grade,
        "label": predictor.labels[grade],
        "baseline_score": baseline,
        "processed": processed,
        "heatmap": positive,
        "signed_heatmap": signed_heatmap,
        "overlay": overlay
    }
