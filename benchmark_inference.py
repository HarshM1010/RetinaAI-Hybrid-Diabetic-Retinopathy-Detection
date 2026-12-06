
import time
import json
import platform

import torch
import sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

from src.model_manager import ModelManager


ROOT = Path(__file__).resolve().parent

OUT = ROOT / "benchmarks"
OUT.mkdir(exist_ok=True)

VERIFICATION = ROOT / "v3_reference/verification"

REPEATS = 5
WARMUP = 3

manager = ModelManager()

df = pd.read_csv(
    VERIFICATION / "expected_predictions.csv"
)

samples = []

for row in df.itertuples():

    with Image.open(
        VERIFICATION / row.filename
    ) as im:

        rgb = np.array(im.convert("RGB"))

    samples.append(
        (row.filename, row.actual_grade, rgb)
    )

assert samples, "No benchmark images available"


def synchronize(model):

    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)


records = []
summary = []

for version in ["V3", "V6"]:

    print("\n" + "=" * 55)
    print("BENCHMARKING:", version)
    print("=" * 55)

    start = time.perf_counter()

    model = manager.get_model(version)

    synchronize(model)

    loading_time = time.perf_counter() - start

    print("Device:", model.device)
    print("Loading time:", round(loading_time, 3))

    print("Warming up...")

    for _ in range(WARMUP):

        model.predict(samples[0][2])

    synchronize(model)

    timings = []

    for filename, actual_grade, rgb in samples:

        for repeat in range(REPEATS):

            synchronize(model)

            start = time.perf_counter()

            result = model.predict(rgb)

            synchronize(model)

            elapsed = time.perf_counter() - start

            timings.append(elapsed)

            records.append({
                "model": version,
                "image": filename,
                "actual_grade": actual_grade,
                "predicted_grade": result["grade"],
                "repeat": repeat + 1,
                "inference_seconds": elapsed
            })

        print("Completed:", filename)

    timings = np.array(timings)

    summary.append({
        "model": version,
        "device": str(model.device),
        "selected_features": int(model.mask.sum()),
        "loading_seconds": loading_time,
        "total_runs": len(timings),
        "mean_seconds": timings.mean(),
        "median_seconds": np.median(timings),
        "std_seconds": timings.std(),
        "min_seconds": timings.min(),
        "max_seconds": timings.max(),
        "p95_seconds": np.percentile(timings, 95),
        "images_per_second": 1 / timings.mean()
    })


raw = pd.DataFrame(records)
results = pd.DataFrame(summary)

raw.to_csv(
    OUT / "inference_raw.csv",
    index=False
)

results.to_csv(
    OUT / "inference_summary.csv",
    index=False
)

print("\nFINAL BENCHMARK RESULTS\n")
print(results.round(4).to_string(index=False))


# Save hardware and software information

environment = {
    "platform": platform.platform(),
    "processor": platform.processor(),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "scikit_learn": sklearn.__version__,
    "numpy": np.__version__,
    "torch_threads": torch.get_num_threads(),
    "cuda_available": torch.cuda.is_available(),
    "warmup_runs": WARMUP,
    "repeats_per_image": REPEATS
}

with open(
    OUT / "benchmark_environment.json",
    "w"
) as f:

    json.dump(environment, f, indent=4)


# Generate performance visualization

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    results["model"],
    results["mean_seconds"],
    yerr=results["std_seconds"],
    capsize=6
)

ax.set_title("V3 vs V6 CPU/GPU Inference Latency")
ax.set_ylabel("Inference time (seconds)")
ax.set_xlabel("Model")

ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUT / "inference_comparison.png",
    dpi=300
)

plt.close()

print("\nBenchmark completed successfully!")
print("Results saved in:", OUT)
