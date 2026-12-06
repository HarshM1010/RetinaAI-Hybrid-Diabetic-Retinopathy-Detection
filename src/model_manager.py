
import time
import torch

from src.predict_v3 import HybridPredictorV3
from src.predict_v6 import HybridPredictorV6


class ModelManager:

    def __init__(self):

        self.models = {}

        self.metadata = {
            "V3": {
                "name": "Research-aligned Hybrid",
                "architecture": "Frozen CNNs",
                "features": 976,
                "test_accuracy": 0.777626,
                "macro_f1": 0.600843,
                "qwk": 0.829630,
                "feature_reduction": 51.20
            },

            "V6": {
                "name": "Enhanced Hybrid",
                "architecture": "Fine-tuned CNNs",
                "features": 1001,
                "test_accuracy": 0.800819,
                "macro_f1": 0.641019,
                "qwk": 0.838813,
                "feature_reduction": 49.95
            }
        }

    def get_model(self, version="V6"):

        if version not in self.models:

            if version == "V3":

                self.models[version] = (
                    HybridPredictorV3()
                )

            elif version == "V6":

                self.models[version] = (
                    HybridPredictorV6()
                )

            else:

                raise ValueError(
                    f"Unknown model: {version}"
                )

        return self.models[version]

    def predict(self, rgb, version="V6"):

        # Exclude initial model loading time
        model = self.get_model(version)

        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)

        start = time.perf_counter()

        result = model.predict(rgb)

        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)

        elapsed = time.perf_counter() - start

        return {
            **result,
            "version": version,
            "inference_seconds": elapsed,
            "metadata": self.metadata[version]
        }

    def compare(self, rgb):

        return {
            "V3": self.predict(rgb, "V3"),
            "V6": self.predict(rgb, "V6")
        }
