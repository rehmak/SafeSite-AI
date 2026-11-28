"""
metrics.py - Our own small, readable implementation of detection metrics.

Why do we have our own?  Ultralytics' model.val() can only evaluate a model
whose class list matches the dataset. The COCO-pretrained baseline has 80
COCO classes (person, car, dog ...) and none of our PPE classes, so for the
baseline we compute the metrics ourselves. We use the same definitions as
Ultralytics / COCO, so numbers are comparable:

* IoU (Intersection over Union) = overlap area / union area of two boxes.
* A prediction is a True Positive (TP) if it has the right class and
  IoU >= threshold with a ground-truth box that is not already matched.
  Otherwise it is a False Positive (FP). Unmatched ground truth = False Negative (FN).
* Precision = TP / (TP + FP)   "of what we detected, how much was right?"
* Recall    = TP / (TP + FN)   "of what exists, how much did we find?"
* AP  = area under the precision-recall curve (101-point interpolation, as COCO).
* mAP@0.5      = mean AP over classes at IoU 0.5
* mAP@0.5:0.95 = mean AP averaged over IoU thresholds 0.50, 0.55, ..., 0.95

Box format everywhere: xyxy in pixels.
preds: array (N, 6) -> x1, y1, x2, y2, confidence, class
gts:   array (M, 5) -> class, x1, y1, x2, y2
"""
import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou(a, b):
    """IoU matrix between boxes a (N,4) and b (M,4) -> (N,M)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_image(preds, gts, iou_thrs=IOU_THRESHOLDS):
    """
    Greedy matching for ONE image (highest confidence first, same class only).
    Returns tp: bool array (N_pred, n_thresholds), each pred sorted as given.
    """
    preds = np.asarray(preds, dtype=float).reshape(-1, 6)
    gts = np.asarray(gts, dtype=float).reshape(-1, 5)
    tp = np.zeros((len(preds), len(iou_thrs)), dtype=bool)
    if len(preds) == 0 or len(gts) == 0:
        return tp
    ious = box_iou(preds[:, :4], gts[:, 1:5])
    same_cls = preds[:, 5][:, None] == gts[:, 0][None, :]
    ious = ious * same_cls
    order = np.argsort(-preds[:, 4])
    for t, thr in enumerate(iou_thrs):
        used = np.zeros(len(gts), dtype=bool)
        for i in order:
            cand = np.where((ious[i] >= thr) & ~used)[0]
            if len(cand):
                j = cand[np.argmax(ious[i, cand])]
                used[j] = True
                tp[i, t] = True
    return tp


def compute_ap(recall, precision):
    """Area under PR curve with COCO 101-point interpolation."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))  # make precision monotonic
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x)) if hasattr(np, "trapezoid") \
        else float(np.trapz(np.interp(x, mrec, mpre), x))


def evaluate(samples, class_ids, conf_thr=0.25):
    """
    samples: list of (preds, gts) per image.
    Returns dict: per_class {cls: {P, R, AP50, AP50_95, n_gt}} and overall means.
    Precision / Recall are reported at confidence >= conf_thr.
    """
    all_tp, all_conf, all_cls = [], [], []
    n_gt = {c: 0 for c in class_ids}
    for preds, gts in samples:
        preds = np.asarray(preds, dtype=float).reshape(-1, 6)
        gts = np.asarray(gts, dtype=float).reshape(-1, 5)
        for c in gts[:, 0].astype(int):
            if c in n_gt:
                n_gt[c] += 1
        all_tp.append(match_image(preds, gts))
        all_conf.append(preds[:, 4])
        all_cls.append(preds[:, 5])
    tp = np.concatenate(all_tp) if all_tp else np.zeros((0, 10), bool)
    conf = np.concatenate(all_conf) if all_conf else np.zeros(0)
    cls = np.concatenate(all_cls) if all_cls else np.zeros(0)

    per_class = {}
    for c in class_ids:
        m = cls == c
        order = np.argsort(-conf[m])
        tpc, confc = tp[m][order], conf[m][order]
        ngt = n_gt[c]
        if ngt == 0:
            continue  # class not present in this test set -> not scored
        aps = []
        for t in range(tp.shape[1]):
            ctp = np.cumsum(tpc[:, t])
            cfp = np.cumsum(~tpc[:, t])
            rec = ctp / ngt
            prec = ctp / np.maximum(ctp + cfp, 1e-9)
            aps.append(compute_ap(rec, prec) if len(rec) else 0.0)
        keep = confc >= conf_thr
        tps = int(tpc[keep, 0].sum())
        fps = int(keep.sum() - tps)
        per_class[c] = {
            "P": tps / max(tps + fps, 1),
            "R": tps / ngt,
            "AP50": aps[0],
            "AP50_95": float(np.mean(aps)),
            "n_gt": ngt,
        }
    if per_class:
        overall = {k: float(np.mean([v[k] for v in per_class.values()]))
                   for k in ("P", "R", "AP50", "AP50_95")}
    else:
        overall = {"P": 0.0, "R": 0.0, "AP50": 0.0, "AP50_95": 0.0}
    return {"per_class": per_class, "overall": overall}


def yolo_to_xyxy(rows, w, h):
    """Convert YOLO label rows (cls, xc, yc, bw, bh normalised) to (cls, x1, y1, x2, y2) pixels."""
    out = []
    for c, xc, yc, bw, bh in rows:
        out.append([c, (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
    return np.array(out, dtype=float).reshape(-1, 5)
