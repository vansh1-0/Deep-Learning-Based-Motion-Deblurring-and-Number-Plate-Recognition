# ANPR Video Number Plate Detection & Recognition

End-to-end video ANPR pipeline:

`video -> sampled frames -> license-plate detector -> quality scoring -> best frame(s) -> optional Real-ESRGAN enhancement -> OCR variants -> temporal consensus -> result + evidence`

## 1. What the supplied Kaggle dataset provides

The project targets the Kaggle **Car License Plate Detection** dataset:

https://www.kaggle.com/datasets/andrewmvd/car-plate-detection

The dataset is used for **plate localization**, not OCR supervision. The public dataset examples show Pascal VOC XML annotations with image filenames such as `Cars0.png`, a `<size>` block, and plate bounding boxes using `xmin/ymin/xmax/ymax`. This project still runs an inspection step before conversion and does not fabricate plate-number labels.

A public reproduction of the dataset documents the Pascal VOC format and the same bounding-box fields. The implementation therefore converts XML -> YOLO labels only after discovering image/XML pairs. OCR remains a separate inference stage.

## 2. OCR data requirement

The Kaggle dataset does not provide verified plate-number transcriptions in the detector annotations. Therefore:

- detector training: Kaggle dataset
- OCR: pretrained EasyOCR by default
- OCR evaluation: requires a separate dataset/video set with ground-truth plate strings
- end-to-end OCR accuracy is **not** reported unless ground truth exists

Do not treat generated/enhanced characters as ground truth.

## 3. Architecture

1. **Ultralytics YOLO26n**: lightweight current YOLO-family detector, fine-tuned on the prepared plate dataset.
2. **ByteTrack through Ultralytics tracking**: keeps plate observations associated across sampled frames.
3. **Frame-quality scoring**: Laplacian variance + Tenengrad + plate size + contrast + exposure + geometry + detection confidence + OCR confidence.
4. **EasyOCR**: default OCR backend; Tesseract and PaddleOCR adapters are included.
5. **Real-ESRGAN**: optional learned enhancement for poor crops. It is used as a restoration/super-resolution candidate, not as a source of truth.
6. **Temporal consensus**: confidence-weighted similarity clustering over OCR predictions from multiple frames/variants.

Ultralytics currently documents YOLO26 Python training, validation, prediction and tracking APIs. It also documents ByteTrack as a supported tracker. Real-ESRGAN's official project provides the `RealESRGAN_x4plus` pretrained model and Python inference path.

## 4. Train the restoration model

The detector dataset has plate bounding boxes but no clean plate-image targets.
The restoration training script therefore fine-tunes the official
`RealESRGAN_x4plus` checkpoint with synthetic blur, downsampling, noise and JPEG
degradation generated from the training plate crops. This provides domain
adaptation without treating invented OCR text as ground truth.

```powershell
C:\Users\vansh\AppData\Local\Programs\Python\Python311\python.exe `
  scripts\train_restoration.py --epochs 2 --batch 1 --patch-size 16
```

The script downloads the official checkpoint once and writes the fine-tuned model
to `models/restoration/RealESRGAN_x4plus.pth`. CUDA is used automatically when
available. If the learned model cannot be loaded at runtime, the application
reports the error and uses its conventional enhancement fallback.

## 4. Directory tree

```text
ANPR_Video_System/
├── config.yaml
├── requirements.txt
├── main.py
├── README.md
├── data/
│   ├── raw/
│   └── processed/license_plate_yolo/
├── models/
│   ├── detector/
│   └── restoration/
├── notebooks/
│   └── 01_complete_anpr_pipeline.ipynb
├── scripts/
│   ├── inspect_dataset.py
│   ├── prepare_dataset.py
│   ├── train_detector.py
│   ├── train_restoration.py
│   └── evaluate_detector.py
├── src/
│   ├── config.py
│   ├── dataset_inspector.py
│   ├── plate_detector.py
│   ├── frame_quality.py
│   ├── enhancement.py
│   ├── preprocessing.py
│   ├── ocr_engine.py
│   ├── ocr_consensus.py
│   ├── pipeline.py
│   └── visualization.py
├── tests/test_pipeline.py
└── outputs/
```

## 5. Installation

Recommended: Python 3.10 or 3.11.

### GPU / Colab

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch build appropriate to your CUDA runtime if pip did not install the correct one automatically. For a CPU-only environment, the normal PyTorch CPU build is sufficient; YOLO, EasyOCR and the fallback enhancement path will use CPU.

### Tesseract backend

If using `--ocr tesseract`, install the Tesseract executable separately and ensure it is on PATH. `pytesseract` is included in Python dependencies.

### PaddleOCR backend

PaddleOCR is not forced into the base install because PaddlePaddle wheels are platform/CUDA specific. Install a compatible PaddlePaddle + PaddleOCR version for the target machine, then run `--ocr paddleocr`.

## 6. Download the Kaggle dataset

### Kaggle CLI

```bash
pip install kaggle
kaggle datasets download -d andrewmvd/car-plate-detection -p data/raw/car-plate-detection --unzip
```

If the archive extracts another top-level directory, pass that actual directory to the inspection command. Do not rename annotations manually.

### Notebook

The included notebook can also use `kagglehub` for a public dataset download.

## 7. Inspect before conversion

```bash
python scripts/inspect_dataset.py \
  --root data/raw/car-plate-detection \
  --output outputs/results/dataset_report.json
```

The inspector reports:

- image count and formats
- valid/corrupt images
- dimensions
- XML count and parsing failures
- class names
- annotation count
- bounding-box ranges
- missing image/XML pairs
- duplicate SHA-256 groups
- likely OCR-text fields
- detected directory/split organization

It also saves:

```text
outputs/results/dataset_visualizations/
├── class_distribution.png
├── bbox_size_distribution.png
├── resolution_distribution.png
└── sample_annotations.png
```

## 8. Convert Pascal VOC -> YOLO

```bash
python scripts/prepare_dataset.py \
  --input data/raw/car-plate-detection \
  --output data/processed/license_plate_yolo \
  --val 0.15 \
  --test 0.15 \
  --seed 42
```

The converter creates:

```text
data/processed/license_plate_yolo/
├── dataset.yaml
├── manifest.json
├── images/{train,val,test}/
└── labels/{train,val,test}/
```

The YOLO label is:

`class_id x_center y_center width height`

with all coordinates normalized to `[0,1]`.

## 9. Train detector

```bash
python scripts/train_detector.py --config config.yaml
```

The current configuration starts from `yolo26n.pt`, uses 80 epochs, 640px images and automatic CPU/GPU selection. For a quick smoke test:

```bash
python scripts/train_detector.py --config config.yaml --epochs 2
```

The real final model should be trained for substantially longer and selected using validation metrics. The resulting checkpoint is normally under `runs/detect/license_plate_yolo26n/weights/best.pt`.

Copy it to the configured path if desired:

```bash
cp runs/detect/license_plate_yolo26n/weights/best.pt models/detector/best.pt
```

Windows PowerShell:

```powershell
Copy-Item runs\detect\license_plate_yolo26n\weights\best.pt models\detector\best.pt
```

## 10. Evaluate detector

```bash
python scripts/evaluate_detector.py \
  --config config.yaml \
  --weights models/detector/best.pt
```

This uses Ultralytics validation metrics and reports precision, recall, mAP@50 and mAP@50:95. Do not copy example numbers into a report; use the values printed by your run.

## 11. Run video ANPR

```bash
python main.py --video input.mp4
```

Or:

```bash
python main.py \
  --video input.mp4 \
  --weights models/detector/best.pt \
  --ocr easyocr \
  --conf 0.35 \
  --sample-rate 5
```

If you put the checkpoint at `models/detector/best.pt`, `--weights` can be omitted.

## 12. What the pipeline does

### Frame sampling

Only every Nth frame is processed, controlled by `video.sample_rate`. The original frame index and timestamp are retained.

### Detection

Each sampled frame is passed to the trained plate detector. Tracking uses ByteTrack through Ultralytics when track mode is available.

### Quality scoring

The candidate score is a configurable weighted combination:

```text
detection confidence
+ normalized sharpness
+ normalized plate size
+ contrast
+ exposure
+ geometry
+ OCR confidence
```

Weights live in `config.yaml`. They are not claimed to be universally optimal; they are transparent starting values that should be tuned on validation videos.

### OCR

The system runs OCR on the strongest candidates, and optionally on several preprocessing variants:

- original/upscaled
- CLAHE
- sharpened
- adaptive threshold
- Otsu threshold

It does not force thresholding on every image.

### Enhancement

When the best candidate remains below the configured quality trigger, Real-ESRGAN is attempted. Its official implementation downloads `RealESRGAN_x4plus.pth` if it is not present. If the learned enhancement cannot be loaded and fallback is enabled, a conventional CLAHE + sharpening path is used.

The enhanced result is **accepted only if it provides better OCR evidence**. This is intentional: learned restoration can invent plausible-looking details and cannot guarantee recovery of characters destroyed by blur.

## 13. Outputs

```text
outputs/
├── frames/          # selected full video frames
├── plates/          # original plate crops
├── enhanced/       # enhancement candidate / fallback
├── visualizations/ # annotated final visualizations
└── results/
    ├── results.json
    └── dataset_report.json
```

Example JSON shape:

```json
{
  "track_id": 1,
  "plate": "ABC1234",
  "ocr_confidence": 0.91,
  "detection_confidence": 0.94,
  "frame_index": 347,
  "timestamp": 11.56,
  "blur_score": 182.4,
  "overall_score": 0.89,
  "status": "recognized",
  "support": 4,
  "paths": {
    "best_frame": "outputs/frames/track_1_frame_347.jpg",
    "original_crop": "outputs/plates/track_1_frame_347.jpg",
    "enhanced_crop": "outputs/enhanced/track_1_frame_347_not_needed.jpg",
    "visualization": "outputs/visualizations/track_1_result.jpg"
  }
}
```

## 14. Error handling

The application returns explicit states for:

- invalid/missing video
- no plate detected
- plate detected but OCR failed
- low-quality best-effort OCR
- unavailable enhancement backend
- missing detector weights
- unavailable GPU

It does not manufacture a plate number when OCR returns nothing.

## 15. Evaluation methodology

### Detector

Use the held-out test split and report actual:

- precision
- recall
- F1 if calculated from the validation output
- mAP@50
- mAP@50:95

### OCR

The supplied detector dataset alone cannot legitimately provide:

- character accuracy
- exact plate accuracy
- character error rate

For those metrics, create a separate ground-truth video/image benchmark containing plate strings.

### End-to-end experiments

Run the same benchmark under:

1. original crop OCR
2. conventional preprocessing OCR
3. learned enhancement OCR
4. temporal consensus

Populate the experiment table only from actual benchmark runs.

## 16. Reproducibility

The project records a seed and puts model/training/frame/OCR settings in `config.yaml`. For a formal experiment also record:

```bash
python --version
pip freeze > outputs/results/pip_freeze.txt
```

Record the exact detector checkpoint and the dataset manifest.

## 17. Tests

```bash
pytest -q
```

The included tests cover bounded frame scoring and temporal OCR consensus. Full integration testing requires the trained detector and a real video.

## 18. Local upload web app

The project includes a local browser interface for uploading an image or video and viewing
the detected plate, confidence values, annotated visualization and plate crop in one place.

Start it from the project root on Windows:

```powershell
& "C:\Users\vansh\AppData\Local\Programs\Python\Python311\python.exe" web_app.py
```

Open this address in a browser:

```text
http://127.0.0.1:5000
```

Upload `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.mp4`, `.avi`, `.mov`, `.mkv` or `.webm`.
The app uses `models/detector/best.pt` and the configured EasyOCR backend.

Web uploads are stored under `outputs/web_uploads/`. Image results are written to
`outputs/image_results/`, `outputs/image_crops/` and `outputs/image_visualizations/`.
Video results use the normal `outputs/results/`, `outputs/plates/` and
`outputs/visualizations/` folders.

Stop the server with `Ctrl+C`.

## 19. Scientific limitations

- Motion blur cannot always be reversed because information can be physically lost.
- Super-resolution can produce visually plausible but incorrect details.
- OCR confidence is not a calibrated probability of correctness.
- Temporal consensus improves robustness but can reinforce a repeated OCR error if the same wrong text is produced consistently.
- The Kaggle dataset is a plate-localization dataset; it does not make this an OCR training dataset.
- Results depend strongly on camera angle, plate size, compression, illumination, speed and detector quality.
- Indian plate-format rules are intentionally not hard-coded. If the target deployment is specifically India, add a configurable validation layer rather than silently changing OCR text.
- Ultralytics licensing must be reviewed for the intended deployment. This repository is a research/academic implementation and does not provide legal advice.

## 20. Recommended experiment for your project report

Use a fixed held-out set of videos and compare:

| Method | Detection | OCR input | Temporal consensus | Measure actual exact-match rate |
|---|---|---|---|---|
| A | trained detector | original | no | run experiment |
| B | trained detector | conventional preprocessing | no | run experiment |
| C | trained detector | Real-ESRGAN candidate | no | run experiment |
| D | trained detector | best of variants | yes | run experiment |

This directly tests whether enhancement and temporal information actually help rather than assuming they do.
