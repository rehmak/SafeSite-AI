# SafeSite AI: YOLO-Based Detection of Helmets, Vests and Missing Safety Gear on Construction Sites

**Deep Learning and Perception, Semester Project (Option B: Object Detection)** · Repository: https://github.com/rehmak/SafeSite-AI
National University of Computer and Emerging Sciences (FAST-NUCES), Karachi · Section BSE-7A

| Member | Student ID | Email |
|---|---|---|
| Rehma Khurram (coordinator) | 23K-0049 | k230049@nu.edu.pk |
| Syeda Tayyiba Fatima | 23K-0853 | k230853@nu.edu.pk |

A YOLO object detector that finds workers, their personal protective equipment (helmet, vest, gloves,
boots, goggles) and **missing** equipment (no_helmet, no_vest, …) in construction-site images. A
rule-based layer then marks each worker **SAFE / UNSAFE / CHECK**. It is a decision-support prototype:
a supervisor confirms every flag.

## Results (held-out test set: 120 images, 1,736 boxes)
| Metric | Pretrained YOLO11n (no fine-tuning) | Fine-tuned |
|---|---|---|
| mAP@0.5 (12 classes) | 0.077 | **0.794** |
| mAP@0.5:0.95 | 0.063 | **0.587** |
| Precision / Recall | 0.082 / 0.073 | **0.873 / 0.743** |
| AP@0.5, Person | 0.929 | **0.961** |

![Training curves over 60 epochs: losses fall steadily while precision, recall and mAP rise](outputs/train/ppe_finetune/results.png)

The pretrained COCO model detects people but has no PPE classes. Fine-tuning raises mAP@0.5 about 10×.
The weakest classes are missing gear (no_goggle 0.41, no_helmet 0.62), and small objects (recall 0.21) are the main failure mode.
Full details are in the [report](report/SafeSite_AI_Report.pdf).

**Tech stack:** Python · Ultralytics YOLO11 · PyTorch · OpenCV · Pandas · Gradio · Google Colab (T4 GPU)

## Repository contents
| Path | Contents |
|---|---|
| `SafeSite_AI.ipynb` | Main Google Colab notebook, **with all outputs from our run** |
| `src/` | Python application code (data preparation, metrics, baseline, training, evaluation, error analysis, compliance checker, Gradio demo) |
| `dataset/` | Copy of the Construction-PPE dataset (CC BY 4.0, images resized), stored as 18 zip parts. See `dataset/README.md` |
| `outputs/` | Our results: trained model `outputs/train/ppe_finetune/weights/best.pt`, metric tables (CSV/JSON), training curves, confusion matrix. All result images (error galleries, compliance examples, training batches) are in `output_images_part01–06.zip`; extract them in the repository's main folder |
| `report/` | Project report (PDF) |
| `proposal/` | Project proposal (DOCX + PDF) |
| `presentation/` | Slides (PPTX + PDF) |
| `papers/` | Research papers and references followed (links) |
| `data/own_data/` | Procedure and provenance log for collecting our own test images |

### Source files (`src/`)
| File | Purpose |
|---|---|
| `config.py` | All paths, class names and hyper-parameters |
| `prepare_data.py` | Downloads the dataset, creates the seeded train/val/test split, class statistics |
| `metrics.py` | IoU, precision, recall, AP, mAP@0.5, mAP@0.5:0.95 (COCO definitions) |
| `common.py` | Shared prediction and scoring helpers |
| `baseline.py` | Pretrained model evaluated without fine-tuning |
| `train.py` | Fine-tuning (60 epochs, 640 px, batch 16, augmentation, early stopping) |
| `evaluate.py` | Test-set metrics, confusion matrix, baseline-vs-fine-tuned table |
| `error_analysis.py` | Errors by class, object size, brightness and worn↔missing confusion; annotated galleries |
| `compliance.py` | Assigns PPE to each worker: SAFE / UNSAFE / CHECK |
| `prepare_own_data.py` | Imports own labelled photos (makesense.ai / Roboflow) and remaps class IDs |
| `demo.py` | Gradio web demo |

## How to run
**Google Colab (recommended):** open `SafeSite_AI.ipynb` in Colab, select a T4 GPU (Runtime → Change runtime type),
upload this repository as a zip, and run the cells in order (about 1 hour, mostly training).
To use only the trained model, run cells A–C at the top.

**Locally (GPU recommended):**
```bash
pip install -r requirements.txt
python src/prepare_data.py     # downloads the dataset + split
python src/baseline.py
python src/train.py
python src/evaluate.py
python src/error_analysis.py
python src/compliance.py path/to/image.jpg   # uses outputs/train/ppe_finetune/weights/best.pt
python src/demo.py
```

## Notes
* The own-image evaluation planned in the proposal was not completed in time. The pipeline for it is implemented (notebook section 5).
* **AI tool disclosure:** Claude (Anthropic) was used for coding assistance, debugging and drafting help, in line with university policy. All results come from our own run.

## Credits and licences
* Dataset: Ultralytics Construction-PPE, CC BY 4.0. https://docs.ultralytics.com/datasets/detect/construction-ppe/
* Model and framework: Ultralytics YOLO (AGPL-3.0). https://github.com/ultralytics/ultralytics
* See `papers/README.md` for the research papers followed.
