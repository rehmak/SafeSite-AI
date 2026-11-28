# Dataset: Ultralytics Construction-PPE (copy included in this repository)

> **The dataset is stored as 18 zip parts** (`construction-ppe_part01_of_18.zip` … `part18_of_18.zip`),
> because GitHub's web upload accepts files up to 25 MB. To restore it, download all 18 parts and
> extract each one into the **main folder of the repository**. Together they recreate
> `dataset/construction-ppe/` with `images/train`, `images/val`, `labels/train`, `labels/val`,
> `data.yaml` and `LICENSE.txt` (1,000 images + 1,000 label files).

* **Source:** Ultralytics Construction-PPE dataset, Ultralytics team, November 2026
  https://docs.ultralytics.com/datasets/detect/construction-ppe/
* **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0), see `construction-ppe/LICENSE.txt`
* **Contents:** 1,000 images (800 train, 200 validation), 14,863 YOLO boxes, 12 classes
  (helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest).
  Label format: one line per box `class x_center y_center width height` (normalised 0–1).

## Changes made (as required by CC BY 4.0)
* To keep the repository small, **images were resized so the longest side is at most 1024 px and
  re-saved as JPEG (quality 85)**. The original images are up to 2048 px (648 MB in total).
* Labels are **unchanged**. YOLO coordinates are relative to the image size, so they stay valid after resizing.
* Training (`src/prepare_data.py`) downloads the **original full-resolution** dataset automatically
  from Ultralytics and holds out a seeded 15 % of the training images as a test set (680 / 200 / 120).
