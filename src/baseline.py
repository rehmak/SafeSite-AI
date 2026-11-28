"""
baseline.py - Evaluate the PRETRAINED (not fine-tuned) YOLO model.

The pretrained model was trained on COCO (80 everyday classes). COCO has a
'person' class but NO helmet, vest, gloves, no_helmet ... classes.
So the baseline tells us two things:
  1. How well an off-the-shelf model finds PEOPLE on construction sites
     (COCO 'person' is mapped to our 'Person' class).
  2. That it scores 0 on every PPE class - it simply cannot detect them.
     This is the motivation for fine-tuning.

Run:  python src/baseline.py            (public test set)
      python src/baseline.py --own      (also our own images, if prepared)
"""
import argparse

from ultralytics import YOLO

import config as C
from common import load_split, predict_samples, save_json, score


def run_baseline(yaml_path, tag):
    images, names = load_split(yaml_path, "test")
    print(f"[{tag}] {len(images)} test images")
    model = YOLO(C.PRETRAINED_WEIGHTS)       # downloads COCO weights on first run
    samples = predict_samples(model, images, class_map={C.COCO_PERSON_ID: C.PERSON_ID})
    res, df = score(samples, names)

    out = C.OUTPUT_DIR / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"baseline_per_class_{tag}.csv", index=False)
    save_json(res["overall"], out / f"baseline_overall_{tag}.json")

    person = res["per_class"].get(C.PERSON_ID, {})
    print(f"\n[{tag}] Baseline per-class results:\n{df.to_string(index=False)}")
    print(f"\n[{tag}] Person only  -> AP50={person.get('AP50', 0):.3f}  "
          f"AP50-95={person.get('AP50_95', 0):.3f}")
    print(f"[{tag}] All classes  -> mAP50={res['overall']['AP50']:.3f}  "
          f"mAP50-95={res['overall']['AP50_95']:.3f}  (PPE classes are 0: COCO has none)")

    # Save a few example predictions (raw COCO output) for the report
    model.predict(source=[str(p) for p in images[:8]], conf=C.CONF_THRESHOLD, save=True,
                  project=str(out), name=f"examples_{tag}", exist_ok=True, verbose=False)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", action="store_true", help="also evaluate on own images")
    args = ap.parse_args()
    run_baseline(C.PPE_YAML, "public")
    if args.own:
        run_baseline(C.OWN_YAML, "own")
