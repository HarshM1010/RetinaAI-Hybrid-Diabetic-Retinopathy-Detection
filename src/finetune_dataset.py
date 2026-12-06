
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from PIL import Image

from torch.utils.data import Dataset

from torchvision.transforms import (
    Compose,
    ToTensor,
    Normalize
)

from src.common import ROOT
from src.preprocessing import preprocess
from src.augmentation import augment


class FineTuneDataset(Dataset):

    def __init__(
        self,
        csv_path,
        training=False
    ):

        self.df = pd.read_csv(csv_path)

        self.training = training

        self.rng = np.random.default_rng(42)

        self.transform = Compose([
            ToTensor(),
            Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        path = ROOT / row["path"]

        with Image.open(path) as im:

            rgb = np.array(
                im.convert("RGB")
            )

        rgb = preprocess(
            rgb,
            size=224,
            kernel_size=9,
            mode="morphology"
        )

        if self.training:

            if self.rng.random() < 0.5:

                rgb = augment(
                    rgb,
                    self.rng
                )

        x = self.transform(rgb)

        y = torch.tensor(
            int(row["label"]),
            dtype=torch.long
        )

        return x, y
