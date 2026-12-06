
import argparse
import random
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score
)

from src.finetune_dataset import FineTuneDataset
from src.finetune_models import FineTuneModel


def main(name, epochs=15):

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    out = Path(
        "experiments/version_6_finetuning"
    )

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load training and validation images
    train_data = FineTuneDataset(
        "data/splits/train.csv",
        training=True
    )

    val_data = FineTuneDataset(
        "data/splits/val.csv",
        training=False
    )

    train_loader = DataLoader(
        train_data,
        batch_size=16,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_data,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    # Calculate class weights
    counts = np.bincount(
        train_data.df["label"],
        minlength=5
    )

    weights = counts.sum() / (
        5 * counts
    )

    weights = torch.tensor(
        weights,
        dtype=torch.float32
    ).to(device)

    print("Class counts:", counts)
    print("Loss weights:", weights)

    # Load pretrained model
    model = FineTuneModel(name).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=weights
    )

    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    p for p in
                    model.backbone.parameters()
                    if p.requires_grad
                ],
                "lr": 1e-5
            },
            {
                "params":
                    model.head.parameters(),
                "lr": 1e-3
            }
        ],
        weight_decay=1e-4
    )

    scheduler = (
        torch.optim.lr_scheduler
        .ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2
        )
    )

    best_f1 = -1
    patience = 4
    waiting = 0

    history = []

    print("\nTraining:", name)
    print("Device:", device)

    for epoch in range(epochs):

        # TRAINING
        model.train()

        # Keep frozen backbone layers in eval
        # mode and avoid changing BN statistics
        model.backbone.eval()

        running_loss = 0

        train_true = []
        train_pred = []

        for x, y in tqdm(
            train_loader,
            desc=f"{name} Epoch {epoch+1}"
        ):

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(x)

            loss = criterion(logits, y)

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item() * len(y)
            )

            train_true.extend(
                y.cpu().tolist()
            )

            train_pred.extend(
                logits.argmax(1)
                .detach().cpu().tolist()
            )

        train_loss = (
            running_loss / len(train_data)
        )

        train_acc = accuracy_score(
            train_true, train_pred
        )

        # VALIDATION
        model.eval()

        val_loss = 0

        val_true = []
        val_pred = []

        with torch.inference_mode():

            for x, y in val_loader:

                x = x.to(device)
                y = y.to(device)

                logits = model(x)

                loss = criterion(logits, y)

                val_loss += (
                    loss.item() * len(y)
                )

                val_true.extend(
                    y.cpu().tolist()
                )

                val_pred.extend(
                    logits.argmax(1)
                    .cpu().tolist()
                )

        val_loss /= len(val_data)

        val_acc = accuracy_score(
            val_true, val_pred
        )

        val_f1 = f1_score(
            val_true,
            val_pred,
            average="macro",
            zero_division=0
        )

        qwk = cohen_kappa_score(
            val_true,
            val_pred,
            weights="quadratic"
        )

        scheduler.step(val_f1)

        result = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "val_qwk": qwk
        }

        history.append(result)

        print(
            f"\nEpoch {epoch+1}/{epochs}"
            f" | Loss: {train_loss:.4f}"
            f" | Train Acc: {train_acc:.4f}"
            f" | Val Acc: {val_acc:.4f}"
            f" | Val F1: {val_f1:.4f}"
            f" | QWK: {qwk:.4f}",
            flush=True
        )

        # Save training history every epoch
        pd.DataFrame(history).to_csv(
            out / f"{name}_history.csv",
            index=False
        )

        # Save the best model
        if val_f1 > best_f1:

            best_f1 = val_f1

            waiting = 0

            torch.save({
                "model_name": name,
                "state_dict":
                    model.state_dict(),
                "epoch": epoch + 1,
                "val_macro_f1": val_f1,
                "val_accuracy": val_acc,
                "val_qwk": qwk
            }, out / f"{name}_best.pth")

            print("Best model saved!")

        else:

            waiting += 1

        if waiting >= patience:

            print("Early stopping activated.")

            break

    print("\nTraining completed!")
    print("Best validation macro F1:", best_f1)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["googlenet", "resnet50"],
        required=True
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=15
    )

    args = parser.parse_args()

    main(
        args.model,
        args.epochs
    )
