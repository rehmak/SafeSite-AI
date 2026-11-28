"""
train.py - Fine-tune the pretrained YOLO model on Construction-PPE.

What "fine-tuning" means here:
  We start from weights learned on COCO (the backbone already knows edges,
  textures, shapes and what a person looks like). Ultralytics replaces the
  final detection head so it outputs our 12 classes instead of COCO's 80,
  then trains the whole network on our PPE images. This is transfer learning:
  far less data and time is needed than training from scratch.

Key settings (see config.py):
  epochs   - passes over the training set (early stopping via `patience`)
  imgsz    - images are resized to 640x640 (small PPE like goggles need resolution)
  batch    - images per gradient step
  augmentation - Ultralytics defaults: mosaic, random scale/translate,
                 horizontal flip, HSV colour jitter. These help with the
                 lighting / scale variation seen on real sites.

Run:  python src/train.py [--epochs 60] [--model yolo11s.pt]
Output: outputs/train/ppe_finetune/weights/best.pt  (+ loss curves, PR curves)
"""
import argparse

from ultralytics import YOLO

import config as C


def train(epochs=C.EPOCHS, weights=C.PRETRAINED_WEIGHTS, imgsz=C.IMG_SIZE, batch=C.BATCH):
    model = YOLO(weights)
    model.train(
        data=str(C.PPE_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=C.PATIENCE,
        seed=C.SEED,
        project=str(C.OUTPUT_DIR / "train"),
        name=C.RUN_NAME,
        exist_ok=True,
        plots=True,
        # augmentation (explicit so we can explain/tune them; these are the defaults)
        mosaic=1.0, fliplr=0.5, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        scale=0.5, translate=0.1,
        close_mosaic=10,   # turn mosaic off for the last 10 epochs (more realistic images)
    )
    best = C.OUTPUT_DIR / "train" / C.RUN_NAME / "weights" / "best.pt"
    print(f"\nTraining done. Best weights: {best}")
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--model", default=C.PRETRAINED_WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=C.IMG_SIZE)
    ap.add_argument("--batch", type=int, default=C.BATCH)
    a = ap.parse_args()
    train(a.epochs, a.model, a.imgsz, a.batch)
