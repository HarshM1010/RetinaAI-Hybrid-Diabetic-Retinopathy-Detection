
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn

from pathlib import Path

from sklearn.exceptions import InconsistentVersionWarning


ROOT = Path(__file__).resolve().parent
V3 = ROOT / "v3_reference"

print("=" * 55)
print("V3 MODEL VERIFICATION")
print("=" * 55)

required = [
    V3 / "src/googlenet.py",
    V3 / "src/resnet.py",
    V3 / "src/hybrid_features.py",
    V3 / "src/preprocessing.py",
    V3 / "experiments/version_3_apso/config.json",
    V3 / "experiments/version_3_apso/feature_mask.npy",
    V3 / "experiments/version_4_balanced/v3_svm.joblib"
]

missing = []

for file in required:

    if file.is_file():
        print("OK:", file.relative_to(ROOT))
    else:
        print("MISSING:", file.relative_to(ROOT))
        missing.append(file)

assert not missing, "Required V3 files are missing!"

print("\nScikit-learn:", sklearn.__version__)

# Load the saved V3 classifier

model_path = (
    V3 / "experiments/version_4_balanced/v3_svm.joblib"
)

with warnings.catch_warnings(record=True) as caught:

    warnings.simplefilter(
        "always",
        InconsistentVersionWarning
    )

    bundle = joblib.load(model_path)

    for warning in caught:
        print("\nWarning:", warning.message)

print("\nBundle keys:", list(bundle.keys()))

assert "pipeline" in bundle
assert "mask" in bundle

pipeline = bundle["pipeline"]

mask = np.asarray(
    bundle["mask"],
    dtype=bool
)

original_mask = np.load(
    V3 / "experiments/version_3_apso/feature_mask.npy"
).astype(bool)

assert mask.shape == (2000,)
assert mask.sum() == 976
assert np.array_equal(mask, original_mask)

print("\nOriginal features:", len(mask))
print("Selected features:", mask.sum())

print(
    "GoogleNet selected:",
    mask[:1000].sum()
)

print(
    "ResNet-50 selected:",
    mask[1000:].sum()
)

print(
    "Feature reduction:",
    round(100 * (1 - mask.mean()), 2),
    "%"
)

print("\nPipeline:")
print(pipeline)

print(
    "\nPipeline input dimensions:",
    pipeline.n_features_in_
)

assert pipeline.n_features_in_ == 976

print("\nFeature configuration:")

with open(
    V3 / "experiments/version_3_apso/config.json"
) as f:

    cfg = json.load(f)

print(json.dumps(cfg, indent=4))


# Verify predictions on exported feature vectors

verification = V3 / "verification"

csv_path = (
    verification / "expected_predictions.csv"
)

if csv_path.is_file():

    df = pd.read_csv(csv_path)

    print("\nChecking saved feature predictions:")

    matches = []

    for row in df.itertuples():

        grade = int(row.actual_grade)

        feature_path = (
            verification /
            f"grade_{grade}_features.npy"
        )

        feature = np.load(feature_path)

        assert feature.shape == (1, 2000)

        prediction = int(
            pipeline.predict(
                feature[:, mask]
            )[0]
        )

        expected = int(row.expected_prediction)

        match = prediction == expected

        matches.append(match)

        print(
            f"Grade {grade} | "
            f"Expected: {expected} | "
            f"Predicted: {prediction} | "
            f"Match: {match}"
        )

    assert all(matches), "Prediction mismatch!"

    print("\nSaved feature prediction checks: PASSED")

else:

    print("\nVerification samples not available.")
    print("Skipping saved feature prediction checks.")

print("\n" + "=" * 55)
print("V3 MODEL FILE VERIFICATION SUCCESSFUL")
print("=" * 55)
