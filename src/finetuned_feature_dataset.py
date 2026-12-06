
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset

from torchvision.transforms import (
    Compose,
    ToTensor,
    Normalize
)

from src.augmentation import augment


class FineTunedFeatureDataset(Dataset):

    def __init__(self, split="train"):

        cache = Path("data/cached_v6")

        self.images = np.load(
            cache / f"{split}_images.npy",
            mmap_mode="r"
        )

        self.labels = np.load(
            cache / f"{split}_labels.npy"
        )

        self.transform = Compose([
            ToTensor(),
            Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Include all original images
        self.items = [
            (i, False)
            for i in range(len(self.labels))
        ]

        # Apply partial balancing to training only
        if split == "train":

            rng = np.random.default_rng(42)

            counts = np.bincount(
                self.labels,
                minlength=5
            )

            target = int(counts.max())

            for grade in range(5):

                indices = np.where(
                    self.labels == grade
                )[0]

                needed = min(
                    target - len(indices),
                    2 * len(indices)
                )

                if needed <= 0:
                    continue

                candidates = np.repeat(
                    indices, 2
                )

                rng.shuffle(candidates)

                self.items.extend(
                    (int(i), True)
                    for i in candidates[:needed]
                )

    def __len__(self):

        return len(self.items)

    def __getitem__(self, index):

        image_index, do_augment = (
            self.items[index]
        )

        rgb = np.array(
            self.images[image_index],
            copy=True
        )

        label = int(
            self.labels[image_index]
        )

        if do_augment:

            rng = np.random.default_rng(
                42 + index
            )

            rgb = augment(rgb, rng)

        x = self.transform(
            np.ascontiguousarray(rgb)
        )

        return x, torch.tensor(
            label,
            dtype=torch.long
        )
