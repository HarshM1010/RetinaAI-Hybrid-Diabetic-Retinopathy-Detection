
import time
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image

from src.predict_v3 import HybridPredictorV3


ROOT = Path(__file__).resolve().parent

verification = (
    ROOT / "v3_reference/verification"
)

print("=" * 60)
print("V3 END-TO-END INFERENCE VERIFICATION")
print("=" * 60)

start = time.perf_counter()

predictor = HybridPredictorV3()

print(
    "Model loading time:",
    round(time.perf_counter() - start, 2),
    "seconds"
)

print("Device:", predictor.device)
print("Selected features:", predictor.mask.sum())

csv_path = (
    verification / "expected_predictions.csv"
)

assert csv_path.is_file(), (
    "Extract V3_Verification.zip into "
    "v3_reference/verification first."
)

df = pd.read_csv(csv_path)

records = []

for row in df.itertuples():

    image_path = verification / row.filename

    with Image.open(image_path) as im:

        rgb = np.array(im.convert("RGB"))

    processed = predictor.preprocess_image(
        rgb
    )

    start = time.perf_counter()

    features = predictor.extract_full_batch(
        [processed]
    )

    elapsed = time.perf_counter() - start

    reference = np.load(
        verification /
        f"grade_{row.actual_grade}_features.npy"
    )

    assert features.shape == reference.shape

    prediction = int(
        predictor.pipeline.predict(
            features[:, predictor.mask]
        )[0]
    )

    expected = int(row.expected_prediction)

    mae = np.mean(
        np.abs(features - reference)
    )

    max_error = np.max(
        np.abs(features - reference)
    )

    cosine = np.dot(
        features.ravel(),
        reference.ravel()
    ) / (
        np.linalg.norm(features) *
        np.linalg.norm(reference) + 1e-12
    )

    records.append({
        "actual_grade": row.actual_grade,
        "expected_prediction": expected,
        "local_prediction": prediction,
        "prediction_match":
            prediction == expected,
        "feature_mae": float(mae),
        "max_feature_error": float(max_error),
        "cosine_similarity": float(cosine),
        "extraction_seconds": elapsed
    })

results = pd.DataFrame(records)

print("\nVerification results:\n")

print(results.to_string(index=False))

print(
    "\nMatching predictions:",
    results["prediction_match"].sum(),
    "/",
    len(results)
)

results.to_csv(
    ROOT / "v3_local_verification.csv",
    index=False
)

assert results["prediction_match"].all(), (
    "Local predictions do not reproduce "
    "the saved V3 predictions."
)

assert (
    results["cosine_similarity"] > 0.999
).all(), (
    "Feature vectors differ from the "
    "original extracted representations."
)

print("\nV3 inference verification passed!")
