"""
config.py - Central settings for the SafeSite AI project.

Every other script imports its paths and hyper-parameters from here, so a
setting only ever has to be changed in one place.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"          # all results / plots / weights
OWN_DATA_RAW = DATA_DIR / "own_data" / "roboflow_export"   # unzip Roboflow export here
OWN_DATA_DIR = DATA_DIR / "own_data" / "prepared"          # remapped own test set

# Final dataset YAML that we create (train / val / test) for the public data
PPE_YAML = DATA_DIR / "construction_ppe_split.yaml"
OWN_YAML = DATA_DIR / "own_test.yaml"

# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
# Official Ultralytics dataset config (it downloads automatically on first use).
# Source: https://docs.ultralytics.com/datasets/detect/construction-ppe/
SOURCE_DATASET_YAML = "construction-ppe.yaml"

# Class list of Construction-PPE (index -> name). These IDs are used in every
# label file, so they must never be re-ordered.
CLASS_NAMES = {
    0: "helmet", 1: "gloves", 2: "vest", 3: "boots", 4: "goggles",
    5: "Person", 6: "no_helmet", 7: "no_goggle", 8: "no_gloves",
    9: "no_boots", 10: "forklift", 11: "no_vest",
}
PERSON_ID = 5

# Worn item  <->  missing item pairs (used for compliance + error analysis)
PPE_PAIRS = {
    "helmet": "no_helmet",
    "vest": "no_vest",
    "gloves": "no_gloves",
    "boots": "no_boots",
    "goggles": "no_goggle",
}
# The PPE that our compliance checker treats as REQUIRED on site
REQUIRED_PPE = ["helmet", "vest"]

# If the downloaded dataset has no test split, we carve one out of train.
TEST_FRACTION = 0.15
SEED = 42

# ----------------------------------------------------------------------------
# Model / training
# ----------------------------------------------------------------------------
# Small pretrained COCO model (fast enough for a free Colab T4 GPU).
# Swap for "yolo11s.pt" (more accurate, slower) or "yolo26n.pt" if you prefer.
PRETRAINED_WEIGHTS = "yolo11n.pt"
COCO_PERSON_ID = 0      # "person" is class 0 in the COCO-pretrained model

EPOCHS = 60
IMG_SIZE = 640
BATCH = 16              # lower to 8 if Colab runs out of GPU memory
PATIENCE = 15           # early stopping: stop if val mAP doesn't improve for N epochs
RUN_NAME = "ppe_finetune"

# Inference
CONF_THRESHOLD = 0.25   # minimum confidence to keep a detection
IOU_MATCH = 0.5         # IoU needed for a prediction to count as correct
