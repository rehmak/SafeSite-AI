"""
compliance.py - Turn raw detections into a per-worker SAFE / UNSAFE decision.

The detector only outputs boxes ("helmet here", "Person there"). A supervisor
wants to know "which WORKER is missing gear?". So for every Person box we look
at the PPE boxes that lie mostly inside it:

  overlap = area(PPE box  ∩  Person box) / area(PPE box)     (>= 0.5 -> belongs to this person)

For each REQUIRED item (helmet, vest - see config.REQUIRED_PPE):
  * worn box found        -> OK
  * missing box found     -> MISSING   (e.g. no_helmet)
  * neither found         -> UNKNOWN   (occluded / out of frame / not detected)
  * both found            -> the higher-confidence one wins

Worker status:  UNSAFE if any required item is MISSING,
                SAFE   if all required items are OK,
                CHECK  otherwise (needs a human look).
This is decision SUPPORT - a supervisor must confirm (see proposal).

Run on images:  python src/compliance.py path/to/img_or_folder
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import config as C

STATUS_COLOUR = {"SAFE": (0, 200, 0), "UNSAFE": (0, 0, 255), "CHECK": (0, 200, 255)}


def containment(ppe_box, person_box):
    """Fraction of the PPE box that lies inside the person box."""
    x1, y1 = max(ppe_box[0], person_box[0]), max(ppe_box[1], person_box[1])
    x2, y2 = min(ppe_box[2], person_box[2]), min(ppe_box[3], person_box[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = max((ppe_box[2] - ppe_box[0]) * (ppe_box[3] - ppe_box[1]), 1e-9)
    return inter / area


def assess(preds, names, required=C.REQUIRED_PPE, min_overlap=0.5):
    """
    preds: (N,6) array x1,y1,x2,y2,conf,cls  (already confidence-filtered)
    Returns list of worker dicts: {box, status, items: {helmet: OK/MISSING/UNKNOWN,...}}
    """
    preds = np.asarray(preds, dtype=float).reshape(-1, 6)
    cls_names = [names[int(c)] for c in preds[:, 5]]
    persons = [i for i, n in enumerate(cls_names) if n == C.CLASS_NAMES[C.PERSON_ID]]
    workers = []
    for p in persons:
        pbox = preds[p, :4]
        items = {}
        for item in required:
            missing = C.PPE_PAIRS[item]
            best = {"OK": 0.0, "MISSING": 0.0}
            for i, n in enumerate(cls_names):
                if n not in (item, missing):
                    continue
                if containment(preds[i, :4], pbox) >= min_overlap:
                    key = "OK" if n == item else "MISSING"
                    best[key] = max(best[key], preds[i, 4])
            if best["OK"] == 0 and best["MISSING"] == 0:
                items[item] = "UNKNOWN"
            else:
                items[item] = "OK" if best["OK"] >= best["MISSING"] else "MISSING"
        vals = set(items.values())
        status = "UNSAFE" if "MISSING" in vals else "SAFE" if vals == {"OK"} else "CHECK"
        workers.append({"box": pbox.tolist(), "conf": float(preds[p, 4]),
                        "status": status, "items": items})
    return workers


def draw_workers(img, workers):
    for k, w in enumerate(workers):
        x1, y1, x2, y2 = map(int, w["box"])
        col = STATUS_COLOUR[w["status"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
        missing = [i for i, s in w["items"].items() if s == "MISSING"]
        label = f"W{k + 1}: {w['status']}" + (f" (no {', '.join(missing)})" if missing else "")
        cv2.putText(img, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    return img


def check_image(model, img_path, out_dir=C.OUTPUT_DIR / "compliance"):
    r = model.predict(str(img_path), conf=C.CONF_THRESHOLD, imgsz=C.IMG_SIZE, verbose=False)[0]
    b = r.boxes
    preds = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                            b.cls.cpu().numpy()[:, None]], 1) if len(b) else np.zeros((0, 6))
    workers = assess(preds, model.names)
    img = r.plot(line_width=1, font_size=8)   # all raw detections, thin
    img = draw_workers(img, workers)          # thick per-worker verdict on top
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / Path(img_path).name
    cv2.imwrite(str(out), img)
    return workers, out


if __name__ == "__main__":
    from ultralytics import YOLO

    model = YOLO(str(C.OUTPUT_DIR / "train" / C.RUN_NAME / "weights" / "best.pt"))
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else C.DATA_DIR / "own_data" / "prepared" / "images"
    files = [target] if target.is_file() else sorted(p for p in target.glob("*")
                                                     if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for f in files:
        workers, out = check_image(model, f)
        summary = ", ".join(f"W{i + 1}={w['status']}" for i, w in enumerate(workers)) or "no workers"
        print(f"{f.name}: {summary}  -> {out}")
