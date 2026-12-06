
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


class CachedDataset(Dataset):

    def __init__(
        self,
        split="train",
        training=False
    ):

        cache = Path("data/cached_v6")

        self.images = np.load(
            cache / f"{split}_images.npy",
            mmap_mode="r"
        )

        self.labels = np.load(
            cache / f"{split}_labels.npy"
        )

        self.training = training

        self.transform = Compose([
            ToTensor(),
            Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, index):

        rgb = np.array(
            self.images[index],
            copy=True
        )

        label = int(self.labels[index])

        if self.training:

            if np.random.random() < 0.5:

                rng = np.random.default_rng(
                    np.random.randint(
                        0, 2**32 - 1
                    )
                )

                rgb = augment(rgb, rng)

        x = self.transform(
            np.ascontiguousarray(rgb)
        )

        y = torch.tensor(
            label,
            dtype=torch.long
        )

        return x, y
