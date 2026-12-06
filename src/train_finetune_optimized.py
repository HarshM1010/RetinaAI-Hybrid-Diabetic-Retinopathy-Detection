
import argparse
import random
import os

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
    cohen_kappa_score,
    recall_score
)

from src.cached_dataset import CachedDataset
from src.finetune_models import FineTuneModel


def save_checkpoint(data, path):

    temp = path.with_suffix(".tmp")

    torch.save(data, temp)

    os.replace(temp, path)


def main(args):

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    torch.backends.cudnn.benchmark = True

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    torch.cuda.set_device(device)

    out = Path(
        "experiments/version_6_finetuning"
    )

    out.mkdir(parents=True, exist_ok=True)

    name = args.model

    train_data = CachedDataset(
        "train", training=True
    )

    val_data = CachedDataset(
        "val", training=False
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    counts = np.bincount(
        train_data.labels,
        minlength=5
    )

    weights = torch.tensor(
        counts.sum() / (5 * counts),
        dtype=torch.float32,
        device=device
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights
    )

    model = FineTuneModel(
        name,
        pretrained=not args.resume
    ).to(device)

    optimizer = torch.optim.AdamW([
        {
            "params": [
                p for p in
                model.backbone.parameters()
                if p.requires_grad
            ],
            "lr": 1e-5
        },
        {
            "params": model.head.parameters(),
            "lr": 1e-3
        }
    ], weight_decay=1e-4)

    scheduler = (
        torch.optim.lr_scheduler
        .ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2
        )
    )

    scaler = torch.amp.GradScaler("cuda")

    best_f1 = -1
    waiting = 0
    start_epoch = 0
    history = []

    latest_path = out / f"{name}_latest.pth"
    best_path = out / f"{name}_best.pth"

    if args.resume:

        assert latest_path.exists(), \
            "Resume checkpoint not found"

        ckpt = torch.load(
            latest_path,
            map_location=device,
            weights_only=False
        )

        model.load_state_dict(
            ckpt["state_dict"]
        )

        optimizer.load_state_dict(
            ckpt["optimizer"]
        )

        scheduler.load_state_dict(
            ckpt["scheduler"]
        )

        scaler.load_state_dict(
            ckpt["scaler"]
        )

        start_epoch = ckpt["epoch"]
        best_f1 = ckpt["best_f1"]
        waiting = ckpt["waiting"]
        history = ckpt["history"]

        print(
            "Resuming from epoch:",
            start_epoch + 1
        )

    print("Model:", name)
    print("Device:", device)
    print("GPU:", torch.cuda.get_device_name(device))
    print("Class counts:", counts)
    print("Loss weights:", weights)
    print("Batch size:", args.batch_size)

    if waiting >= 4:
        print("Early stopping already reached.")
        return

    for epoch in range(
        start_epoch, args.epochs
    ):

        model.train()

        # Keep backbone BN statistics frozen.
        # Gradients remain enabled for unfrozen layers.
        model.backbone.eval()

        train_loss = 0.0
        train_true = []
        train_pred = []

        for x, y in tqdm(
            train_loader,
            desc=f"{name} epoch {epoch+1}",
            mininterval=5
        ):

            x = x.to(
                device, non_blocking=True
            )

            y = y.to(
                device, non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                logits = model(x)

                loss = criterion(logits, y)

            scaler.scale(loss).backward()

            scaler.step(optimizer)

            scaler.update()

            train_loss += (
                loss.item() * len(y)
            )

            train_true.extend(
                y.cpu().tolist()
            )

            train_pred.extend(
                logits.detach().argmax(1)
                .cpu().tolist()
            )

        train_loss /= len(train_data)

        train_acc = accuracy_score(
            train_true, train_pred
        )

        # Validation
        model.eval()

        val_loss = 0.0
        val_true = []
        val_pred = []

        with torch.inference_mode():

            for x, y in val_loader:

                x = x.to(
                    device, non_blocking=True
                )

                y = y.to(
                    device, non_blocking=True
                )

                # FP32 validation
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

        recalls = recall_score(
            val_true,
            val_pred,
            labels=[0, 1, 2, 3, 4],
            average=None,
            zero_division=0
        )

        scheduler.step(val_f1)

        result = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "val_qwk": qwk,
            **{
                f"grade_{i}_recall":
                    float(recalls[i])
                for i in range(5)
            }
        }

        history.append(result)

        print(
            f"\nEpoch {epoch+1}/{args.epochs}"
            f" | Loss: {train_loss:.4f}"
            f" | Train Acc: {train_acc:.4f}"
            f" | Val Acc: {val_acc:.4f}"
            f" | Val F1: {val_f1:.4f}"
            f" | QWK: {qwk:.4f}",
            flush=True
        )

        improved = val_f1 > best_f1

        if improved:
            best_f1 = val_f1
            waiting = 0
        else:
            waiting += 1

        checkpoint = {
            "model_name": name,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch + 1,
            "best_f1": best_f1,
            "waiting": waiting,
            "history": history,
            "val_macro_f1": val_f1,
            "val_accuracy": val_acc,
            "val_qwk": qwk
        }

        save_checkpoint(
            checkpoint,
            latest_path
        )

        if improved:

            save_checkpoint(
                checkpoint,
                best_path
            )

            print("Best checkpoint saved!")

        pd.DataFrame(history).to_csv(
            out / f"{name}_history.csv",
            index=False
        )

        if waiting >= 4:

            print("Early stopping activated.")

            break

    print("\nTraining completed:", name)
    print("Best validation macro F1:", best_f1)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["resnet50", "googlenet"],
        required=True
    )

    parser.add_argument(
        "--gpu",
        type=int,
        default=0
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=15
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    main(args)
