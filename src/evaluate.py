"""
evaluate.py - Evaluate the FINE-TUNED model on the held-out test set(s)
and build the baseline-vs-fine-tuned comparison table.

Uses Ultralytics model.val(split="test"), which produces:
  precision, recall, mAP@0.5, mAP@0.5:0.95 (overall + per class),
  confusion_matrix.png, PR_curve.png, F1_curve.png ...
We ALSO score with our own metrics.py so the baseline and fine-tuned models
are measured with exactly the same code (a fair comparison).

Run:  python src/evaluate.py          (public test)
      python src/evaluate.py --own    (also own images)
"""
import argparse
import json

import pandas as pd
from ultralytics import YOLO

import config as C
from common import load_split, predict_samples, save_json, score

BEST = C.OUTPUT_DIR / "train" / C.RUN_NAME / "weights" / "best.pt"


def ultralytics_val(model, yaml_path, tag):
    m = model.val(data=str(yaml_path), split="test", imgsz=C.IMG_SIZE, plots=True,
                  project=str(C.OUTPUT_DIR / "eval"), name=f"val_{tag}", exist_ok=True)
    rows = []
    for i, c in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        rows.append({"class": model.names[int(c)], "P": round(p, 4), "R": round(r, 4),
                     "AP50": round(ap50, 4), "AP50_95": round(ap, 4)})
    df = pd.DataFrame(rows)
    overall = {"P": float(m.box.mp), "R": float(m.box.mr),
               "AP50": float(m.box.map50), "AP50_95": float(m.box.map)}
    return df, overall


def run(yaml_path, tag):
    model = YOLO(str(BEST))
    out = C.OUTPUT_DIR / "eval"
    out.mkdir(parents=True, exist_ok=True)

    # 1) Official Ultralytics metrics + plots (confusion matrix etc.)
    df_u, overall_u = ultralytics_val(model, yaml_path, tag)
    df_u.to_csv(out / f"finetuned_per_class_{tag}.csv", index=False)
    save_json(overall_u, out / f"finetuned_overall_{tag}.json")
    print(f"\n[{tag}] Fine-tuned (Ultralytics val):\n{df_u.to_string(index=False)}")
    print(f"[{tag}] overall: {overall_u}")

    # 2) Same metrics with OUR code (identical to how the baseline was scored)
    images, names = load_split(yaml_path, "test")
    res, df_o = score(predict_samples(model, images), names)
    df_o.to_csv(out / f"finetuned_per_class_ourmetrics_{tag}.csv", index=False)

    # 3) Comparison table baseline vs fine-tuned
    base_file = C.OUTPUT_DIR / "baseline" / f"baseline_overall_{tag}.json"
    base_pc = C.OUTPUT_DIR / "baseline" / f"baseline_per_class_{tag}.csv"
    if base_file.exists():
        base = json.loads(base_file.read_text())
        bp = pd.read_csv(base_pc).set_index("class")
        person = C.CLASS_NAMES[C.PERSON_ID]
        ft_person = df_o.set_index("class").loc[person] if person in set(df_o["class"]) else None
        comp = pd.DataFrame({
            "metric": ["mAP@0.5 (all classes)", "mAP@0.5:0.95 (all classes)",
                       "Precision (all)", "Recall (all)",
                       "AP@0.5 Person only", "AP@0.5:0.95 Person only"],
            "pretrained_baseline": [base["AP50"], base["AP50_95"], base["P"], base["R"],
                                    bp.loc[person, "AP50"] if person in bp.index else 0,
                                    bp.loc[person, "AP50_95"] if person in bp.index else 0],
            "fine_tuned": [res["overall"]["AP50"], res["overall"]["AP50_95"],
                           res["overall"]["P"], res["overall"]["R"],
                           ft_person["AP50"] if ft_person is not None else 0,
                           ft_person["AP50_95"] if ft_person is not None else 0],
        }).round(4)
        comp.to_csv(out / f"comparison_{tag}.csv", index=False)
        print(f"\n[{tag}] BASELINE vs FINE-TUNED (same metric code):\n{comp.to_string(index=False)}")
    return overall_u


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", action="store_true")
    a = ap.parse_args()
    run(C.PPE_YAML, "public")
    if a.own:
        run(C.OWN_YAML, "own")
