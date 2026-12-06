
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image

from src.model_manager import ModelManager


manager = ModelManager()

verification = Path(
    "v3_reference/verification"
)

df = pd.read_csv(
    verification / "expected_predictions.csv"
)

records = []

for row in df.itertuples():

    with Image.open(
        verification / row.filename
    ) as im:

        rgb = np.array(im.convert("RGB"))

    results = manager.compare(rgb)

    v3 = results["V3"]
    v6 = results["V6"]

    records.append({
        "actual_grade": row.actual_grade,
        "V3_prediction": v3["grade"],
        "V6_prediction": v6["grade"],
        "V3_correct":
            v3["grade"] == row.actual_grade,
        "V6_correct":
            v6["grade"] == row.actual_grade,
        "agreement":
            v3["grade"] == v6["grade"],
        "V3_seconds":
            round(v3["inference_seconds"], 4),
        "V6_seconds":
            round(v6["inference_seconds"], 4)
    })

comparison = pd.DataFrame(records)

print(comparison.to_string(index=False))

comparison.to_csv(
    "local_dual_model_comparison.csv",
    index=False
)

print("\nBoth models executed successfully!")
