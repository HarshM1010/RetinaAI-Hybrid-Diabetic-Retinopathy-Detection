
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from src.common import ROOT, config


def main():

    cfg = config()
    raw = ROOT / "data/raw"

    csv_path = raw / "train.csv"
    image_dir = raw / "train_images"

    # Step 1: Check dataset paths
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"CSV file not found: {csv_path}"
        )

    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Image folder not found: {image_dir}"
        )

    # Step 2: Read APTOS labels
    df = pd.read_csv(csv_path)

    print("Total CSV entries:", len(df))

    # Step 3: Rename columns to match our pipeline
    df = df[["id_code", "diagnosis"]].rename(
        columns={
            "id_code": "image",
            "diagnosis": "label"
        }
    )

    df["image"] = df["image"].astype(str)
    df["label"] = df["label"].astype(int)

    if df["image"].duplicated().any():
        raise ValueError("Duplicate image IDs in CSV.")

    # Step 4: Find training images
    paths = {
        p.stem: str(p.relative_to(ROOT))
        for p in image_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }
    }

    print("Total images found:", len(paths))

    # Step 5: Match image names with labels
    df["path"] = df["image"].map(paths)

    missing = df["path"].isna().sum()
    print("Missing images:", missing)

    if missing:
        raise ValueError(
            "Some labeled images are missing. "
            "Check dataset extraction."
        )

    # Step 6: Display class distribution
    print("\nClass distribution:")
    print(df["label"].value_counts().sort_index())

    if set(df["label"]) != set(range(5)):
        raise ValueError(
            "All five labels must be present."
        )

    # Step 7: Optional pilot sampling
    max_images = cfg["max_images"]

    if max_images and len(df) > max_images:

        df, _ = train_test_split(
            df,
            train_size=max_images,
            stratify=df["label"],
            random_state=cfg["seed"]
        )

    # Step 8: Split into 80% train+validation
    # and 20% testing
    train_val, test = train_test_split(
        df,
        test_size=0.20,
        stratify=df["label"],
        random_state=cfg["seed"]
    )

    # Step 9: Split remaining data
    # Final ratio: 60% train, 20% val, 20% test
    train, val = train_test_split(
        train_val,
        test_size=0.25,
        stratify=train_val["label"],
        random_state=cfg["seed"]
    )

    # Step 10: Save dataset splits
    out = ROOT / "data/splits"
    out.mkdir(parents=True, exist_ok=True)

    for name, part in [
        ("train", train),
        ("val", val),
        ("test", test)
    ]:

        if set(part["label"]) != set(range(5)):
            raise ValueError(
                f"{name} split is missing a class."
            )

        part.to_csv(
            out / f"{name}.csv",
            index=False
        )

        print(f"\n{name.upper()} SET")
        print("Total images:", len(part))
        print(
            part["label"]
            .value_counts()
            .sort_index()
        )

    print("\nDataset preparation successful!")


if __name__ == "__main__":
    main()
