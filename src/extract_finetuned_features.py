
import json
import numpy as np
import torch

from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader

from src.finetune_models import FineTuneModel

from src.finetuned_feature_dataset import (
    FineTunedFeatureDataset
)


ROOT = Path("experiments/version_6_finetuning")

OUT = ROOT / "features"


def load_model(name, device):

    checkpoint = torch.load(
        ROOT / f"{name}_best.pth",
        map_location="cpu",
        weights_only=False
    )

    # No pretrained weight download required:
    # all learned weights are in the checkpoint
    model = FineTuneModel(
        name,
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True
    )

    model = model.to(device)

    model.eval()

    print(
        f"{name} loaded:",
        f"epoch={checkpoint['epoch']}",
        f"device={device}"
    )

    return model


def main():

    assert torch.cuda.is_available()

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    google_device = torch.device("cuda:0")

    resnet_device = torch.device(
        "cuda:1"
        if torch.cuda.device_count() > 1
        else "cuda:0"
    )

    google = load_model(
        "googlenet",
        google_device
    )

    resnet = load_model(
        "resnet50",
        resnet_device
    )

    # Match GoogLeNet's pretrained training
    # input behavior when restoring the checkpoint.
    google.backbone.transform_input = True

    for split in ["train", "val"]:

        dataset = FineTunedFeatureDataset(
            split
        )

        loader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

        xs = []
        ys = []

        with torch.inference_mode():

            for x, y in tqdm(
                loader,
                desc=f"V6 {split}"
            ):

                g = google.extract(
                    x.to(
                        google_device,
                        non_blocking=True
                    )
                )

                r = resnet.extract(
                    x.to(
                        resnet_device,
                        non_blocking=True
                    )
                )

                assert g.shape[1] == 1000
                assert r.shape[1] == 1000

                # GoogleNet first, ResNet second
                features = np.concatenate(
                    [
                        g.cpu().numpy(),
                        r.cpu().numpy()
                    ],
                    axis=1
                )

                xs.append(features)

                ys.append(y.numpy())

        X = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)

        assert X.shape == (
            len(dataset), 2000
        )

        assert np.isfinite(X).all()

        np.savez_compressed(
            OUT / f"{split}.npz",
            X=X,
            y=y
        )

        print(
            f"\n{split}:",
            X.shape,
            y.shape
        )

    with open(OUT / "config.json", "w") as f:

        json.dump({
            "version": "V6",
            "googlenet_epoch": 5,
            "resnet50_epoch": 13,
            "googlenet_features": 1000,
            "resnet_features": 1000,
            "total_features": 2000,
            "preprocessing": "morphology",
            "image_size": 224,
            "kernel_size": 9,
            "seed": 42
        }, f, indent=4)

    print("\nV6 feature extraction completed!")


if __name__ == "__main__":
    main()
