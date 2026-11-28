"""
prepare_own_data.py - Turn OUR OWN annotated photos into a test set.

How to produce the input (see data/own_data/README.md for details):
  1. Label your consented photos on makesense.ai (runs in the browser, photos stay private)
     - the notebook (section 5) unzips photos + labels and writes data.yaml for you.
     A Roboflow YOLOv8 export works too.
  2. Draw boxes using EXACTLY these class names (lower/upper case doesn't matter):
       helmet, vest, Person, no_helmet, no_vest   (optionally gloves, boots, goggles ...)
  3. Export YOLO-format labels.
  4. Everything ends up in  data/own_data/roboflow_export/{images,labels,data.yaml}

The labelling tool numbers classes in ITS OWN order (e.g. 0=helmet, 2=Person ...).
Our model uses the Construction-PPE IDs (0=helmet ... 5=Person ...). This
script REMAPS every label by class NAME so the IDs match, and copies all
images into data/own_data/prepared/images + labels. It then writes
data/own_test.yaml.

Run:  python src/prepare_own_data.py
"""
import shutil
from pathlib import Path

import yaml

import config as C
from prepare_data import label_path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALIASES = {"hardhat": "helmet", "hard_hat": "helmet", "safety_vest": "vest",
           "no_hardhat": "no_helmet", "person": "Person", "worker": "Person",
           "no_goggles": "no_goggle", "goggle": "goggles"}


def normalise(name):
    n = name.strip().replace("-", "_").replace(" ", "_")
    n = ALIASES.get(n.lower(), n)
    for target in C.CLASS_NAMES.values():
        if n.lower() == target.lower():
            return target
    return None


def build_mapping(export_yaml):
    cfg = yaml.safe_load(Path(export_yaml).read_text())
    names = cfg["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    name_to_id = {v: k for k, v in C.CLASS_NAMES.items()}
    mapping, unknown = {}, []
    for rid, rname in names.items():
        t = normalise(rname)
        if t is None:
            unknown.append(rname)
        else:
            mapping[rid] = name_to_id[t]
    return mapping, unknown


def remap_label_file(src, dst, mapping):
    lines = []
    for line in Path(src).read_text().splitlines():
        v = line.split()
        if len(v) >= 5 and int(float(v[0])) in mapping:
            lines.append(" ".join([str(mapping[int(float(v[0]))])] + v[1:5]))
    Path(dst).write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def main(src=C.OWN_DATA_RAW, dst=C.OWN_DATA_DIR):
    src, dst = Path(src), Path(dst)
    ymls = list(src.rglob("data.yaml"))
    if not ymls:
        raise SystemExit(f"No data.yaml found in {src}. Run notebook section 5 (or unzip a Roboflow YOLO export there).")
    mapping, unknown = build_mapping(ymls[0])
    print(f"Labelling-tool -> project class mapping: "
          f"{ {k: C.CLASS_NAMES[v] for k, v in mapping.items()} }")
    if unknown:
        print(f"WARNING: these labels are not project classes and will be dropped: {unknown}")

    for sub in ("images", "labels"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    n_img = n_box = 0
    # We use ALL exported images (train/valid/test folders) as our own TEST set:
    # these images are never used for training.
    for img in sorted(src.rglob("*")):
        if img.suffix.lower() not in IMG_EXTS or "images" not in img.parts:
            continue
        lbl = label_path(img)
        new_name = f"own_{n_img:04d}{img.suffix.lower()}"
        shutil.copy(img, dst / "images" / new_name)
        if lbl.exists():
            n_box += remap_label_file(lbl, dst / "labels" / (Path(new_name).stem + ".txt"), mapping)
        else:
            (dst / "labels" / (Path(new_name).stem + ".txt")).write_text("")
        n_img += 1

    images = str((dst / "images").resolve())
    cfg = {"path": str(dst.resolve()), "train": images, "val": images, "test": images,
           "names": C.CLASS_NAMES}
    C.OWN_YAML.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Prepared {n_img} own images with {n_box} boxes -> {dst}")
    print(f"Wrote {C.OWN_YAML}")


if __name__ == "__main__":
    main()
