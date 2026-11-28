"""
prepare_data.py - Download Construction-PPE and build a clean train/val/test split.

Steps
1. Ultralytics downloads the dataset automatically (check_det_dataset).
2. If the dataset already has a test split we use it as-is.
   If not, we move a fixed, seeded 15 % of the TRAIN images into a TEST split
   (via .txt lists, the original files are never touched). The validation set
   is kept for model selection during training, and the test set is only used
   once at the very end - so the reported numbers are unbiased.
3. We write our own YAML file (data/construction_ppe_split.yaml) that every
   later step uses.
4. We count how many boxes each class has in each split (class balance) and
   save a CSV + bar chart for the report.

Run:  python src/prepare_data.py
"""
import random
from collections import Counter
from pathlib import Path

import yaml

import config as C

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(split_path):
    """Return a sorted list of image paths for a split (dir, list of dirs, or .txt)."""
    if split_path is None:
        return []
    if isinstance(split_path, (list, tuple)):
        out = []
        for p in split_path:
            out += list_images(p)
        return sorted(out)
    p = Path(split_path)
    if p.suffix == ".txt":
        return sorted(Path(line.strip()) for line in p.read_text().splitlines() if line.strip())
    return sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXTS)


def label_path(img_path):
    """YOLO convention: .../images/xxx.jpg  ->  .../labels/xxx.txt"""
    parts = list(Path(img_path).parts)
    if "images" not in parts:            # fallback: label file next to the image
        return Path(img_path).with_suffix(".txt")
    # replace the LAST 'images' folder in the path with 'labels'
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_labels(img_path):
    """Read a YOLO label file -> list of (cls, xc, yc, w, h) with normalised coords."""
    lp = label_path(img_path)
    if not lp.exists():
        return []
    rows = []
    for line in lp.read_text().splitlines():
        vals = line.split()
        if len(vals) >= 5:
            rows.append((int(float(vals[0])), *map(float, vals[1:5])))
    return rows


def split_train_test(train_imgs, fraction=C.TEST_FRACTION, seed=C.SEED):
    """Deterministically split a list of images into (train, test)."""
    imgs = sorted(train_imgs)
    rng = random.Random(seed)
    rng.shuffle(imgs)
    n_test = max(1, int(round(len(imgs) * fraction)))
    return sorted(imgs[n_test:]), sorted(imgs[:n_test])


def write_list(paths, out_file):
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(str(Path(p).resolve()) for p in paths) + "\n")
    return out_file


def class_counts(imgs, names):
    cnt = Counter()
    for im in imgs:
        for row in read_labels(im):
            cnt[row[0]] += 1
    return {names[i]: cnt.get(i, 0) for i in sorted(names)}


def save_class_stats(splits, names):
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.DataFrame({s: class_counts(imgs, names) for s, imgs in splits.items()})
    df["total"] = df.sum(axis=1)
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.OUTPUT_DIR / "class_distribution.csv")

    ax = df.drop(columns="total").plot.bar(figsize=(11, 4.5), width=0.8)
    ax.set_ylabel("number of boxes")
    ax.set_title("Construction-PPE: boxes per class and split")
    plt.tight_layout()
    plt.savefig(C.OUTPUT_DIR / "class_distribution.png", dpi=150)
    plt.close()
    return df


def main():
    from ultralytics.data.utils import check_det_dataset

    print("Downloading / locating Construction-PPE (first run takes a minute)...")
    d = check_det_dataset(C.SOURCE_DATASET_YAML)
    names = {int(k): v for k, v in dict(enumerate(d["names"]) if isinstance(d["names"], list)
                                         else d["names"]).items()}
    if names != C.CLASS_NAMES:
        print("WARNING: dataset class list differs from config.CLASS_NAMES.\n"
              f"  dataset: {names}\n  Update CLASS_NAMES in config.py to match.")

    train = list_images(d.get("train"))
    val = list_images(d.get("val"))
    test = list_images(d.get("test"))

    if test:
        print("Dataset already has a test split - using it unchanged.")
    else:
        print(f"No test split found - holding out {C.TEST_FRACTION:.0%} of train as test "
              f"(seed={C.SEED}).")
        train, test = split_train_test(train)

    split_dir = C.DATA_DIR / "splits"
    cfg = {
        "path": str(C.DATA_DIR.resolve()),
        "train": str(write_list(train, split_dir / "train.txt").resolve()),
        "val": str(write_list(val, split_dir / "val.txt").resolve()),
        "test": str(write_list(test, split_dir / "test.txt").resolve()),
        "names": names,
    }
    C.PPE_YAML.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Images -> train: {len(train)} | val: {len(val)} | test: {len(test)}")
    print(f"Wrote {C.PPE_YAML}")

    df = save_class_stats({"train": train, "val": val, "test": test}, names)
    print("\nBoxes per class:\n", df)


if __name__ == "__main__":
    main()
