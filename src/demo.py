"""
demo.py - Small web demo (Gradio) for the presentation.

Upload a site photo -> see every detection plus a per-worker SAFE / UNSAFE /
CHECK verdict. In Colab, `share=True` gives a temporary public link that
works on any laptop or phone during the presentation.

Run:  pip install gradio  &&  python src/demo.py
"""
import tempfile
from pathlib import Path

import cv2
import gradio as gr
from ultralytics import YOLO

import config as C
from compliance import check_image

MODEL = YOLO(str(C.OUTPUT_DIR / "train" / C.RUN_NAME / "weights" / "best.pt"))


def predict(image):
    tmp = Path(tempfile.mkdtemp()) / "upload.jpg"
    cv2.imwrite(str(tmp), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    workers, out = check_image(MODEL, tmp, out_dir=tmp.parent / "out")
    annotated = cv2.cvtColor(cv2.imread(str(out)), cv2.COLOR_BGR2RGB)
    if not workers:
        report = "No workers detected."
    else:
        lines = [f"Worker {i + 1}: **{w['status']}**  - " +
                 ", ".join(f"{k}: {v}" for k, v in w["items"].items())
                 for i, w in enumerate(workers)]
        n_unsafe = sum(w["status"] == "UNSAFE" for w in workers)
        report = f"### {len(workers)} worker(s), {n_unsafe} UNSAFE\n" + "\n\n".join(lines)
    return annotated, report + "\n\n*Decision support only - a supervisor must confirm.*"


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Site photo"),
    outputs=[gr.Image(label="Detections"), gr.Markdown(label="Compliance report")],
    title="SafeSite AI - PPE compliance checker",
    description="YOLO fine-tuned on Construction-PPE. Green = SAFE, red = UNSAFE "
                "(missing helmet / vest), orange = CHECK (gear not visible).",
)

if __name__ == "__main__":
    demo.launch(share=True)
