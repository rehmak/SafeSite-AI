"""
error_analysis.py - Find and visualise WHERE the fine-tuned model fails.

For every test image (detections with confidence >= 0.25):
  * TP  - correct detection (right class, IoU >= 0.5)
  * FP  - false alarm (nothing there, wrong class, or poor box)
  * FN  - missed object
  * worn/missing confusion - e.g. model says "helmet" where truth is "no_helmet"
    (the most dangerous error for a safety system!)

We also break recall down by
  * object size  (small < 32x32 px, medium < 96x96 px, large)  -> small-object limitation
  * image brightness (dark / normal / bright)                   -> lighting limitation

Outputs (outputs/error_analysis/):
  error_summary.json, errors_per_class.csv, recall_by_size.csv,
  recall_by_brightness.csv, worn_missing_confusions.csv,
  gallery_worst/*.jpg (images with most errors), gallery_best/*.jpg

Drawing legend: GREEN = correct detection, RED = false alarm,
                YELLOW = missed ground-truth, MAGENTA = worn/missing confusion

Run:  python src/error_analysis.py [--own]
"""
import argparse
from collections import Counter, defaultdict

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

import config as C
from common import load_split, predict_samples, save_json
from metrics import box_iou

BEST = C.OUTPUT_DIR / "train" / C.RUN_NAME / "weights" / "best.pt"
GREEN, RED, YELLOW, MAGENTA = (0, 200, 0), (0, 0, 255), (0, 220, 255), (255, 0, 255)


def size_bucket(box):
    area = (box[2] - box[0]) * (box[3] - box[1])
    return "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"


def brightness_bucket(img_path):
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    m = float(gray.mean()) if gray is not None else 128
    return "dark" if m < 80 else "bright" if m > 170 else "normal"


def opposite_class(name):
    """helmet <-> no_helmet etc. Returns None if not a PPE pair."""
    for worn, missing in C.PPE_PAIRS.items():
        if name == worn:
            return missing
        if name == missing:
            return worn
    return None


def analyse_image(preds, gts, names, iou_thr=C.IOU_MATCH):
    """Classify every prediction / GT of one image. Returns a dict of lists."""
    ious = box_iou(preds[:, :4], gts[:, 1:5])
    used = np.zeros(len(gts), bool)
    tp, fp, conf_pairs = [], [], []
    for i in np.argsort(-preds[:, 4]):
        same = np.where((gts[:, 0] == preds[i, 5]) & ~used)[0] if len(gts) else []
        best = same[np.argmax(ious[i, same])] if len(same) else None
        if best is not None and ious[i, best] >= iou_thr:
            used[best] = True
            tp.append(i)
        else:
            fp.append(i)
            # is this a worn <-> missing confusion?
            opp = opposite_class(names[int(preds[i, 5])])
            if opp is not None and len(gts):
                opp_ids = [k for k, v in names.items() if v == opp]
                cand = np.where(np.isin(gts[:, 0], opp_ids))[0]
                if len(cand) and ious[i, cand].max() >= iou_thr:
                    conf_pairs.append((i, names[int(preds[i, 5])], opp))
    fn = list(np.where(~used)[0])
    return {"tp": tp, "fp": fp, "fn": fn, "confusions": conf_pairs, "matched_gt": used}


def draw(path, preds, gts, a, names, out_file):
    img = cv2.imread(str(path))
    if img is None:
        return
    confused = {c[0] for c in a["confusions"]}
    for i in a["tp"]:
        x1, y1, x2, y2 = preds[i, :4].astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), GREEN, 2)
        cv2.putText(img, f"{names[int(preds[i, 5])]} {preds[i, 4]:.2f}", (x1, max(y1 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREEN, 1)
    for i in a["fp"]:
        col = MAGENTA if i in confused else RED
        x1, y1, x2, y2 = preds[i, :4].astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, f"FP {names[int(preds[i, 5])]}", (x1, max(y1 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    for j in a["fn"]:
        x1, y1, x2, y2 = gts[j, 1:5].astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), YELLOW, 2)
        cv2.putText(img, f"MISSED {names[int(gts[j, 0])]}", (x1, min(y2 + 12, img.shape[0] - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, YELLOW, 1)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_file), img)


def run(yaml_path, tag, n_gallery=12):
    images, names = load_split(yaml_path, "test")
    model = YOLO(str(BEST))
    samples = predict_samples(model, images, conf=C.CONF_THRESHOLD)
    out = C.OUTPUT_DIR / "error_analysis" / tag

    per_cls = defaultdict(Counter)
    size_stats = defaultdict(Counter)
    light_stats = defaultdict(Counter)
    confusions = Counter()
    per_image = []

    for s in samples:
        preds, gts = s["preds"], s["gts"]
        a = analyse_image(preds, gts, names)
        for i in a["tp"]:
            per_cls[names[int(preds[i, 5])]]["TP"] += 1
        for i in a["fp"]:
            per_cls[names[int(preds[i, 5])]]["FP"] += 1
        for j in a["fn"]:
            per_cls[names[int(gts[j, 0])]]["FN"] += 1
        for _, pred_name, true_name in a["confusions"]:
            confusions[(true_name, pred_name)] += 1
        light = brightness_bucket(s["path"])
        for j, g in enumerate(gts):
            k = "found" if a["matched_gt"][j] else "missed"
            size_stats[size_bucket(g[1:5])][k] += 1
            light_stats[light][k] += 1
        per_image.append((len(a["fp"]) + len(a["fn"]), s, a))

    def recall_table(stats):
        return pd.DataFrame([{"group": g, "n_objects": c["found"] + c["missed"],
                              "recall": round(c["found"] / max(c["found"] + c["missed"], 1), 3)}
                             for g, c in stats.items()])

    out.mkdir(parents=True, exist_ok=True)
    df_cls = pd.DataFrame(per_cls).T.fillna(0).astype(int)
    df_cls.to_csv(out / "errors_per_class.csv")
    recall_table(size_stats).to_csv(out / "recall_by_size.csv", index=False)
    recall_table(light_stats).to_csv(out / "recall_by_brightness.csv", index=False)
    pd.DataFrame([{"true": t, "predicted": p, "count": n} for (t, p), n in confusions.most_common()]
                 ).to_csv(out / "worn_missing_confusions.csv", index=False)

    tot = df_cls.sum() if len(df_cls) else Counter()
    summary = {"images": len(samples), "TP": int(tot.get("TP", 0)), "FP": int(tot.get("FP", 0)),
               "FN": int(tot.get("FN", 0)), "worn_missing_confusions": int(sum(confusions.values()))}
    save_json(summary, out / "error_summary.json")

    per_image.sort(key=lambda x: -x[0])
    for rank, (_, s, a) in enumerate(per_image[:n_gallery]):
        draw(s["path"], s["preds"], s["gts"], a, names, out / "gallery_worst" / f"{rank:02d}.jpg")
    for rank, (_, s, a) in enumerate([x for x in per_image if x[0] == 0][:n_gallery // 2]):
        draw(s["path"], s["preds"], s["gts"], a, names, out / "gallery_best" / f"{rank:02d}.jpg")

    print(f"\n[{tag}] Summary: {summary}")
    print(f"\n[{tag}] Errors per class:\n{df_cls}")
    print(f"\n[{tag}] Recall by object size:\n{recall_table(size_stats).to_string(index=False)}")
    print(f"\n[{tag}] Recall by brightness:\n{recall_table(light_stats).to_string(index=False)}")
    print(f"\n[{tag}] Worn/missing confusions: {dict(confusions)}")
    print(f"Gallery images saved to {out}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", action="store_true")
    a = ap.parse_args()
    run(C.PPE_YAML, "public")
    if a.own:
        run(C.OWN_YAML, "own")
