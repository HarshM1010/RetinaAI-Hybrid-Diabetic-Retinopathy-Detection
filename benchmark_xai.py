
import time

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

from src.model_manager import ModelManager

from src.explainability import occlusion_sensitivity

from src.explainability_v2 import (
    occlusion_sensitivity_v2
)


ROOT = Path(__file__).resolve().parent

OUT = ROOT / "benchmarks"
OUT.mkdir(exist_ok=True)

verification = ROOT / "v3_reference/verification"

df = pd.read_csv(
    verification / "expected_predictions.csv"
)

row = df[df["actual_grade"] == 2].iloc[0]

with Image.open(
    verification / row["filename"]
) as im:

    rgb = np.array(im.convert("RGB"))

manager = ModelManager()

predictor = manager.get_model("V6")

baseline = predictor.predict(rgb)


def synchronize():

    if predictor.device.type == "cuda":
        torch.cuda.synchronize(predictor.device)


methods = [
    (
        "Standard",
        occlusion_sensitivity,
        32,
        16
    ),
    (
        "Foreground-restricted",
        occlusion_sensitivity_v2,
        24,
        8
    )
]

records = []
outputs = {}

for name, function, patch, stride in methods:

    print("\nRunning:", name)

    synchronize()

    start = time.perf_counter()

    result = function(
        predictor,
        rgb,
        patch_size=patch,
        stride=stride,
        batch_size=8
    )

    synchronize()

    elapsed = time.perf_counter() - start

    assert result["grade"] == baseline["grade"]

    windows = result.get(
        "evaluated_windows",
        ((224 - patch) // stride + 1) ** 2
    )

    records.append({
        "method": name,
        "device": str(predictor.device),
        "patch_size": patch,
        "stride": stride,
        "evaluated_windows": windows,
        "predicted_grade": result["grade"],
        "generation_seconds": elapsed,
        "windows_per_second": windows / elapsed
    })

    outputs[name] = result

    print("Time:", round(elapsed, 3), "seconds")

results = pd.DataFrame(records)

results.to_csv(
    OUT / "xai_benchmark.csv",
    index=False
)

print("\nXAI BENCHMARK RESULTS\n")

print(results.round(4).to_string(index=False))


fig, axes = plt.subplots(
    2, 3,
    figsize=(14, 9)
)

for i, (name, result) in enumerate(
    outputs.items()
):

    axes[i, 0].imshow(result["processed"])
    axes[i, 0].set_title("Preprocessed")

    axes[i, 1].imshow(
        result["heatmap"],
        cmap="jet",
        vmin=0,
        vmax=1
    )

    axes[i, 1].set_title(name)

    axes[i, 2].imshow(result["overlay"])
    axes[i, 2].set_title("Explanation overlay")

for ax in axes.flat:

    ax.axis("off")

plt.tight_layout()

plt.savefig(
    OUT / "xai_comparison.png",
    dpi=300
)

plt.close()

print("\nXAI benchmark completed!")
