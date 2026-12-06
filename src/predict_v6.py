
import torch
import numpy as np
import joblib

from pathlib import Path

from torchvision.transforms import (
    Compose, ToTensor, Normalize
)

from src.finetune_models import FineTuneModel
from src.preprocessing import preprocess


class HybridPredictorV6:

    def __init__(self, root=None):

        self.root = Path(root or (
            Path(__file__).resolve().parents[1]
            / "experiments/version_6_finetuning"
        ))

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.google = self.load_model("googlenet")
        self.resnet = self.load_model("resnet50")

        # Match the feature extraction configuration
        self.google.backbone.transform_input = True

        bundle = joblib.load(
            self.root
            / "apso_workspace/models/v6_apso_svm.joblib"
        )

        self.pipeline = bundle["pipeline"]

        self.mask = np.asarray(
            bundle["mask"], dtype=bool
        )

        assert self.mask.shape == (2000,)
        assert self.mask.sum() == 1001

        self.classes = self.pipeline.classes_

        assert np.array_equal(
            self.classes, np.arange(5)
        )

        assert (
            self.pipeline.named_steps["svm"]
            .decision_function_shape == "ovr"
        )

        self.transform = Compose([
            ToTensor(),
            Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.labels = [
            "No DR",
            "Mild",
            "Moderate",
            "Severe",
            "Proliferative"
        ]

    def load_model(self, name):

        ckpt = torch.load(
            self.root / f"{name}_best.pth",
            map_location="cpu",
            weights_only=False
        )

        model = FineTuneModel(
            name, pretrained=False
        )

        model.load_state_dict(
            ckpt["state_dict"], strict=True
        )

        return model.to(self.device).eval()

    def preprocess_image(self, rgb):

        return preprocess(
            rgb, 224, 9, "morphology"
        )

    @torch.inference_mode()
    def extract_batch(self, images):

        x = torch.stack([
            self.transform(
                np.ascontiguousarray(im)
            )
            for im in images
        ]).to(self.device)

        g = self.google.extract(x)
        r = self.resnet.extract(x)

        features = torch.cat(
            [g, r], dim=1
        ).cpu().numpy()

        assert features.shape[1] == 2000

        return features[:, self.mask]

    def predict_processed(self, images):

        features = self.extract_batch(images)

        predictions = self.pipeline.predict(
            features
        )

        scores = self.pipeline.decision_function(
            features
        )

        return predictions, scores

    def predict(self, rgb):

        processed = self.preprocess_image(rgb)

        predictions, scores = (
            self.predict_processed([processed])
        )

        grade = int(predictions[0])

        return {
            "grade": grade,
            "label": self.labels[grade],
            "scores": scores[0],
            "processed": processed
        }
