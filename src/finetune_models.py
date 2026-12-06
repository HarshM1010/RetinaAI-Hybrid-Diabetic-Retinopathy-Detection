
import torch
import torch.nn as nn

from torchvision.models import (
    googlenet,
    resnet50,
    GoogLeNet_Weights,
    ResNet50_Weights
)


class FineTuneModel(nn.Module):

    def __init__(
        self,
        name,
        pretrained=True
    ):

        super().__init__()

        self.name = name

        # GoogleNet architecture
        if name == "googlenet":

            self.backbone = googlenet(
                weights=(
                    GoogLeNet_Weights.DEFAULT
                    if pretrained else None
                ),
                init_weights=False
            )

            # Disable auxiliary classifiers
            self.backbone.aux_logits = False
            self.backbone.aux1 = None
            self.backbone.aux2 = None

        # ResNet-50 architecture
        elif name == "resnet50":

            self.backbone = resnet50(
                weights=(
                    ResNet50_Weights.DEFAULT
                    if pretrained else None
                )
            )

        else:
            raise ValueError(
                f"Unsupported model: {name}"
            )

        # Freeze all pretrained parameters
        self.backbone.requires_grad_(False)

        # Unfreeze selected GoogleNet layers
        if name == "googlenet":

            self.backbone.inception5a.requires_grad_(
                True
            )

            self.backbone.inception5b.requires_grad_(
                True
            )

        # Unfreeze selected ResNet layers
        elif name == "resnet50":

            self.backbone.layer4.requires_grad_(
                True
            )

        # Retain and fine-tune 1000-dimensional
        # fully connected output
        self.backbone.fc.requires_grad_(True)

        # Temporary five-class DR classifier
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1000, 5)
        )

    def extract(self, x):

        return self.backbone(x)

    def forward(self, x):

        features = self.extract(x)

        return self.head(features)
