
from pathlib import Path

from src.predict_v6 import HybridPredictorV6

root = Path("experiments/version_6_finetuning")

required = [
    root / "googlenet_best.pth",
    root / "resnet50_best.pth",
    root / "apso_workspace/models/v6_apso_svm.joblib"
]

for file in required:

    assert file.is_file(), f"Missing: {file}"

    print("OK:", file)

print("\nLoading final model...")

predictor = HybridPredictorV6()

print("Device:", predictor.device)
print("Original features:", len(predictor.mask))
print("Selected features:", predictor.mask.sum())
print("Classes:", predictor.labels)

print("\nDeployment model loaded successfully!")
