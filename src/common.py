"""
common.py - Helpers shared by baseline, evaluation and error analysis.
"""
import json
from pathlib import Path

import numpy as np
import yaml

import config as C
from metrics import evaluate, yolo_to_xyxy
from prepare_data import list_images, read_labels


def load_split(yaml_path, split="test"):
    """Return (image_paths, class_names) for a split defined in a dataset YAML."""
    cfg = yaml.safe_load(Path(yaml_path).read_text())
    root = Path(cfg.get("path", Path(yaml_path).parent))
    entry = cfg.get(split)
    if entry is None:
        raise ValueError(f"Split '{split}' not in {yaml_path}")
    entry = Path(entry)
    if not entry.is_absolute():
        entry = root / entry
    names = cfg["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    return list_images(entry), names


def predict_samples(model, images, class_map=None, conf=0.001, imgsz=C.IMG_SIZE):
    """
    Run the model on every image and pair predictions with ground truth.

    class_map: optional {model_class_id: dataset_class_id}. Predictions whose
               class is not in the map are dropped (used for the COCO baseline,
               where only 'person' is meaningful).
    Returns list of dicts: {path, preds (N,6), gts (M,5)}
    """
    out = []
    for r in model.predict(source=[str(p) for p in images], stream=True, conf=conf,
                           imgsz=imgsz, verbose=False):
        h, w = r.orig_shape
        b = r.boxes
        preds = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                                b.cls.cpu().numpy()[:, None]], axis=1) if len(b) else np.zeros((0, 6))
        if class_map is not None:
            keep = np.isin(preds[:, 5].astype(int), list(class_map))
            preds = preds[keep]
            preds[:, 5] = [class_map[int(c)] for c in preds[:, 5]]
        gts = yolo_to_xyxy(read_labels(r.path), w, h)
        out.append({"path": r.path, "preds": preds, "gts": gts})
    return out


def score(samples, names, conf_thr=C.CONF_THRESHOLD):
    """Compute metrics and return (results_dict, pandas DataFrame per class)."""
    import pandas as pd

    res = evaluate([(s["preds"], s["gts"]) for s in samples], list(names), conf_thr)
    rows = [{"class": names[c], **{k: round(v, 4) if isinstance(v, float) else v
                                   for k, v in m.items()}}
            for c, m in res["per_class"].items()]
    df = pd.DataFrame(rows)
    return res, df


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=float))
