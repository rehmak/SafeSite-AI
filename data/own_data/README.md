# Own data: collecting and labelling our images

The course requires us to test on our **own** images as well as the public dataset. These images are
used **only for testing**, never for training, so they show how the model copes with a new domain.

## 1. Collect (≈ 40–60 photos)
* Campus or another place where you have permission. Get consent from everyone shown.
* Mix of: helmet + vest, helmet only, vest only, neither. Vary distance, lighting and angles.
* **Avoid:** identifiable faces (shoot from behind/side or at a distance), ID cards, number plates,
  screens, documents, sensitive locations.
* Log every image in `provenance.csv`.

## 2. Label with makesense.ai (privacy-friendly)
We used **makesense.ai** instead of Roboflow because it runs entirely in the browser, so the photos
are never uploaded to a server (this matches the privacy commitment in our proposal).
1. Go to https://www.makesense.ai → Get Started → drop in all photos → **Object Detection**.
2. Create labels **in this exact order**: `helmet`, `vest`, `Person`, `no_helmet`, `no_vest`.
3. Draw a box for each object and choose its label:
   * `Person`: the whole person · `helmet` / `no_helmet`: the head · `vest` / `no_vest`: the torso
4. Actions → Export Annotations → **"A .zip package containing files in YOLO format"** → rename to `my_labels.zip`.
5. Zip the photos themselves into `my_photos.zip`.

## 3. Use in the project
Upload `my_photos.zip` and `my_labels.zip` to Colab and run notebook section 5. The cell writes the
class order, and `src/prepare_own_data.py` remaps the labels **by name** to the model's class IDs
(e.g. our "Person" = 2 becomes the model's "Person" = 5).

(A Roboflow YOLOv8 export also works: unzip it into `data/own_data/roboflow_export/` and run
`python src/prepare_own_data.py`.)
