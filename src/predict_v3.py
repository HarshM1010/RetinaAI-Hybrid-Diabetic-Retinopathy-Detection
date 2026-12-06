
import json
import torch
import numpy as np
import joblib

from pathlib import Path

from torchvision.models import (
    googlenet,
    resnet50,
    GoogLeNet_Weights,
    ResNet50_Weights
)

from torchvision.transforms import (
    Compose,
    ToTensor,
    Normalize
)

from src.preprocessing import preprocess


class HybridPredictorV3:

    def __init__(self, root=None):

        self.root = Path(root or (
            Path(__file__).resolve().parents[1]
            / "v3_reference"
        ))

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        # Original V3 feature configuration
        with open(
            self.root /
            "experiments/version_3_apso/config.json"
        ) as f:

            self.cfg = json.load(f)

        assert self.cfg["resnet"] == "resnet50"

        # Load trained SVM pipeline
        bundle = joblib.load(
            self.root /
            "experiments/version_4_balanced/"
            "v3_svm.joblib"
        )

        self.pipeline = bundle["pipeline"]

        self.mask = np.asarray(
            bundle["mask"],
            dtype=bool
        )

        original_mask = np.load(
            self.root /
            "experiments/version_3_apso/"
            "feature_mask.npy"
        ).astype(bool)

        assert self.mask.shape == (2000,)
        assert self.mask.sum() == 976
        assert np.array_equal(
            self.mask, original_mask
        )

        assert self.pipeline.n_features_in_ == 976

        # Original frozen GoogleNet
        self.google = googlenet(
            weights=GoogLeNet_Weights.DEFAULT
        )

        self.google.requires_grad_(False)

        self.google = (
            self.google.to(self.device).eval()
        )

        # Original frozen ResNet-50
        self.resnet = resnet50(
            weights=ResNet50_Weights.DEFAULT
        )

        self.resnet.requires_grad_(False)

        self.resnet = (
            self.resnet.to(self.device).eval()
        )

        # Original normalization
        self.transform = Compose([
            ToTensor(),
            Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

        self.labels = [
            "No DR",
            "Mild",
            "Moderate",
            "Severe",
            "Proliferative"
        ]

        self.classes = self.pipeline.classes_

        assert np.array_equal(
            self.classes, np.arange(5)
        )

    def preprocess_image(self, rgb):

        return preprocess(
            rgb,
            self.cfg["image_size"],
            self.cfg["kernel_size"],
            self.cfg["preprocessing"]
        )

    @torch.inference_mode()
    def extract_full_batch(self, images):

        x = torch.stack([
            self.transform(
                np.ascontiguousarray(im)
            )
            for im in images
        ]).to(self.device)

        g = self.google(x)
        r = self.resnet(x)

        features = torch.cat(
            [g, r],
            dim=1
        ).cpu().numpy()

        assert features.shape[1] == 2000

        return features

    def extract_batch(self, images):

        features = self.extract_full_batch(
            images
        )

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
