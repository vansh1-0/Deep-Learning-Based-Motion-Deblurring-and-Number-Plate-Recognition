# ANPR Video System - Complete Project Analysis

## Purpose of this document

This is a Claude-ready technical brief for preparing the academic report of the
Automatic Number Plate Recognition (ANPR) project. It describes the implemented
system, its methodology, data flow, algorithms, files, execution commands,
verified artifacts, evaluation plan, limitations, and suggested report
structure.

Claims marked as **verified** come from the current source tree or locally
observed artifacts. Do not copy unverified metric values into the final
academic report.

---

## 1. Project title and one-line summary

**Title:** Intelligent Video-Based Automatic Number Plate Recognition Using
YOLO, OCR, Image Enhancement, and Temporal Consensus

The project detects vehicle license plates in images and videos, extracts plate
regions with a YOLO detector, improves difficult crops with preprocessing or
optional Real-ESRGAN restoration, recognizes characters with OCR, and combines
multiple observations of the same tracked plate using confidence-weighted
temporal consensus.

---

## 2. Problem statement

Reading vehicle registration plates from real-world video is difficult because
plates may be small, blurred by motion, affected by poor illumination,
compressed, angled, or partially occluded. A single-frame OCR system can
therefore produce unstable or incorrect text.

This project addresses the problem as a staged computer-vision pipeline:

1. Locate license plates in sampled video frames.
2. Track detections across frames.
3. Rank observations by visual quality.
4. Run OCR on the strongest observations and several preprocessing variants.
5. Optionally apply learned enhancement to low-quality crops.
6. Fuse repeated OCR predictions into a final plate result.
7. Save visual evidence and machine-readable JSON results.

The detector dataset supplies plate bounding boxes, not reliable plate-number
transcriptions. Consequently, detector training and OCR recognition are
separate tasks.

---

## 3. Objectives

- Build a complete end-to-end ANPR system for images and videos.
- Train or use a lightweight YOLO-family detector for plate localization.
- Preserve temporal information using ByteTrack tracking.
- Select high-quality plate frames instead of OCR-ing every frame.
- Compare original, conventional preprocessing, and optional restoration paths.
- Use EasyOCR by default, with Tesseract and PaddleOCR adapters.
- Improve stability through temporal OCR consensus.
- Provide CLI and local browser interfaces.
- Produce reproducible outputs, visual evidence, and evaluation hooks.

---

## 4. High-level methodology diagram

```mermaid
flowchart TD
    A[Input image or video] --> B{Input type}
    B -->|Image| C[Read image]
    B -->|Video| D[Open video]
    D --> E[Sample every Nth frame]
    E --> F[Resize if required]
    C --> G[YOLO plate detection]
    F --> G
    G --> H{Plate detected?}
    H -->|No| I[Return no_plate_detected]
    H -->|Yes| J[ByteTrack association for video]
    J --> K[Crop plate with padding]
    K --> L[Quality scoring]
    L --> M[Rank candidates by overall score]
    M --> N[Select top-K observations]
    N --> O[OCR original crop]
    O --> P[OCR preprocessing variants]
    P --> Q[Clean text and confidence]
    Q --> R[Similarity clustering and consensus]
    R --> S{Best candidate below quality trigger?}
    S -->|No| T[Use consensus result]
    S -->|Yes| U[Real-ESRGAN or conventional fallback]
    U --> V[OCR enhanced crop]
    V --> W{Improves OCR evidence?}
    W -->|Yes| T
    W -->|No| X[Reject enhancement]
    X --> T
    T --> Y[Status classification]
    Y --> Z[JSON, crops, frames, visualizations]
```

### Compact methodology

```text
Video -> frame sampling -> YOLO detection -> ByteTrack -> plate crops
      -> quality score -> top-K frames -> OCR variants
      -> optional enhancement -> temporal consensus -> final result
      -> evidence files and visualization
```

---

## 5. System architecture

### 5.1 Main layers

| Layer | Responsibility | Main implementation |
|---|---|---|
| Configuration | YAML loading, paths, device selection | `src/config.py`, `config.yaml` |
| Detection | Plate bounding boxes and confidence | `src/plate_detector.py` |
| Video handling | Sampling, timestamps, frame limits | `src/pipeline.py` |
| Image handling | Single-image inference | `src/image_pipeline.py` |
| Quality assessment | Blur, sharpness, size, contrast, exposure, geometry | `src/frame_quality.py` |
| Cropping and preprocessing | Padding and OCR variants | `src/preprocessing.py` |
| OCR | EasyOCR, Tesseract, PaddleOCR adapters | `src/ocr_engine.py` |
| Enhancement | Real-ESRGAN and OpenCV fallback | `src/enhancement.py` |
| Temporal fusion | Similarity clustering and confidence weighting | `src/ocr_consensus.py` |
| Evidence generation | Annotated images and crops | `src/visualization.py` |
| Training/data preparation | Inspection, conversion, training, validation | `scripts/`, `src/dataset_inspector.py` |
| User interfaces | CLI and local Flask web app | `main.py`, `web_app.py` |

### 5.2 Entry points

- `main.py --video ...`: video ANPR.
- `main.py --image ...`: still-image ANPR.
- `web_app.py`: local upload interface at `http://127.0.0.1:5000`.
- `scripts/inspect_dataset.py`: dataset audit.
- `scripts/prepare_dataset.py`: Pascal VOC to YOLO conversion.
- `scripts/train_detector.py`: detector training.
- `scripts/evaluate_detector.py`: detector validation metrics.
- `scripts/train_restoration.py`: synthetic-degradation restoration training.
- `notebooks/01_complete_anpr_pipeline.ipynb`: notebook workflow.

---

## 6. Detailed processing methodology

### 6.1 Input and frame sampling

For video, OpenCV reads frames sequentially. The default configuration processes
every fifth frame (`sample_rate: 5`) and retains the original frame index and
timestamp. Processing is limited to 1,000 sampled frames by default. Frames
wider than 1,280 pixels are resized while preserving aspect ratio.

Sampling reduces computation while retaining enough observations for tracking
and temporal consensus. The trade-off is that very short-lived or fast-moving
plates can be missed if the sample interval is too large.

### 6.2 Plate detection

`PlateDetector` wraps Ultralytics YOLO. The default detector is a lightweight
YOLO26n-family model initialized from `yolo26n.pt`; the configured trained
checkpoint is `models/detector/best.pt`.

The detector returns:

- bounding box `(x1, y1, x2, y2)`;
- confidence;
- class ID;
- optional track ID.

The project uses one class, `license_plate`. Detection defaults are 640-pixel
inference size, confidence threshold 0.35, and IoU threshold 0.50.

For video, Ultralytics tracking is called with ByteTrack and persistent state.
The tracker associates plate observations so that multiple frames can be
combined for one logical plate.

### 6.3 Crop extraction

Each detection is cropped with a 6% padding ratio on each dimension. Padding
provides a small context margin and reduces the chance of cutting off plate
characters at the detection boundary.

### 6.4 Frame/crop quality scoring

The quality score is a weighted value clipped to `[0, 1]`. It combines:

- detector confidence: 0.24;
- normalized Laplacian sharpness: 0.25;
- normalized plate size: 0.16;
- grayscale contrast: 0.10;
- exposure quality: 0.08;
- aspect-ratio geometry: 0.07;
- OCR confidence: 0.10.

Sharpness is measured with variance of the Laplacian and Tenengrad is also
computed as a diagnostic metric. Size is based on plate area relative to frame
area, with an ideal default ratio of 0.02 and a minimum ratio of 0.0008.
Geometry is considered ideal for aspect ratios from 1.5 to 8.0.

Before OCR, candidates are ranked using the image-only score. After OCR, the
best OCR confidence contributes to the candidate score.

### 6.5 OCR preprocessing variants

For each selected crop, the system can run OCR on:

1. original crop;
2. 2.5x cubic-upscaled crop;
3. CLAHE contrast-enhanced crop;
4. bilateral-filtered and sharpened crop;
5. adaptive-threshold crop;
6. Otsu-threshold crop.

OCR output is normalized by removing non-alphanumeric characters and converting
letters to uppercase. The default allowlist is uppercase English letters and
digits. The code does not silently manufacture text when OCR returns no result.

### 6.6 OCR engines

- **EasyOCR:** default backend, English language, GPU when the configured device
  supports it.
- **Tesseract:** optional backend using page segmentation mode 7 and an optional
  character whitelist.
- **PaddleOCR:** optional adapter supporting common PaddleOCR 3.x result shapes.

The backend is selected in `config.yaml` or overridden with `--ocr`.

### 6.7 Learned and conventional enhancement

The optional enhancement stage is triggered when a video candidate has an
overall score below 0.62. The preferred backend is Real-ESRGAN
`RealESRGAN_x4plus`. Its weights are stored under
`models/restoration/RealESRGAN_x4plus.pth`.

If Real-ESRGAN is unavailable and fallback is enabled, the system uses:

1. cubic upscaling;
2. LAB-space CLAHE;
3. unsharp masking.

Enhancement is not automatically trusted. The enhanced OCR result must improve
the current OCR confidence by more than 0.03 and produce text before replacing
the original result. This protects against visually plausible but incorrect
super-resolution details.

The image pipeline currently records enhancement as `not_needed` and does not
run the video pipeline's enhancement comparison. This distinction should be
described accurately in the final report.

### 6.8 Temporal OCR consensus

All OCR predictions for a tracked plate are grouped using
`difflib.SequenceMatcher`. Predictions are assigned to a cluster when their
similarity is at least 0.72.

Cluster score is:

```text
sum(confidence ^ confidence_power)
* (1 + 0.15 * (support - 1))
```

The default confidence power is 2.0. The representative text is chosen by
similarity-weighted confidence rather than simply taking the highest individual
OCR confidence. This helps suppress repeated one-character confusions such as
`B` versus `8`.

The minimum temporal support for a consensus result is two predictions in the
video configuration. When support is insufficient, the system still returns the
best single prediction with a confidence penalty rather than fabricating a
consensus.

### 6.9 Status classification

The video pipeline returns:

- `no_plate_detected`: no detector candidate in sampled frames;
- `plate_detected_but_ocr_failed`: plate found but no OCR text;
- `best_effort_ocr_low_quality`: text exists but quality score is below trigger;
- `recognized`: text exists and quality is at or above trigger.

The image pipeline returns `recognized` or `plate_detected_but_ocr_failed`.

---

## 7. Dataset and preparation

### 7.1 Source dataset

The project targets the Kaggle Car License Plate Detection dataset. The local
inspection artifact reports:

- 433 images;
- 433 Pascal VOC XML files;
- 433 valid readable images;
- 471 bounding boxes;
- one localization class (`licence`);
- no missing image/XML pairs;
- no corrupt images;
- no detected plate-number text fields.

Image dimensions range from 225 to 600 pixels in width and 141 to 531 pixels in
height.

The dataset is therefore appropriate for plate localization, but not a valid
source for OCR character-accuracy evaluation. The report must not claim OCR
ground truth from these XML annotations.

### 7.2 Dataset conversion

`scripts/prepare_dataset.py`:

1. locates image/XML pairs recursively by filename stem;
2. parses Pascal VOC bounding boxes;
3. clips and validates boxes;
4. converts coordinates to normalized YOLO format;
5. shuffles using seed 42;
6. creates train, validation, and test folders;
7. writes `dataset.yaml` and `manifest.json`.

Verified prepared split:

| Split | Images | Label files |
|---|---:|---:|
| Train | 303 | 303 |
| Validation | 65 | 65 |
| Test | 65 | 65 |

Approximate proportions are 70%, 15%, and 15%.

### 7.3 Important dataset caveat

The inspection report identifies duplicate SHA-256 groups. A formal experiment
should decide whether duplicate images are retained, removed, or grouped before
splitting. Otherwise, visually identical samples can appear in both training and
test partitions and inflate detector metrics.

---

## 8. Model training and evaluation

### 8.1 Detector training

The detector training script reads the prepared dataset and calls Ultralytics
training with:

- model: `yolo26n.pt`;
- image size: 640;
- epochs: 80;
- early stopping patience: 20;
- automatic CPU/GPU selection;
- seed: 42;
- batch size: `-1` (Ultralytics automatic batch behavior);
- output project: `runs/detect`;
- run name: `license_plate_yolo26n`.

The current trained detector artifact exists at
`models/detector/best.pt`. Its presence proves that a checkpoint is available,
but not which exact training run or metrics produced it.

### 8.2 Detector evaluation

`scripts/evaluate_detector.py` reports:

- precision;
- recall;
- mAP@50;
- mAP@50:95.

Run the evaluator on the held-out test data and copy only the printed values
from the actual run into the final report.

### 8.3 Restoration training

The restoration script extracts plate crops from YOLO training labels and treats
the observed crop as a high-resolution target. It creates a synthetic low-quality
input using blur, downsampling, noise, and JPEG compression, then fine-tunes
Real-ESRGAN with an L1 loss.

This is a domain-adaptation experiment, not supervised recovery of true clean
plates. The observed crop may already contain blur or compression, and no
character-level ground truth is available.

### 8.4 OCR and end-to-end evaluation

The current detector dataset cannot support:

- character accuracy;
- exact plate accuracy;
- character error rate;
- end-to-end recognition accuracy.

A separate benchmark with verified plate strings is required. Recommended
comparison:

| Experiment | OCR input | Enhancement | Temporal consensus |
|---|---|---|---|
| A | Original crop | No | No |
| B | Conventional variants | No | No |
| C | Real-ESRGAN candidate | Yes | No |
| D | Best evidence across variants | Optional | Yes |

Use the same held-out videos, detector checkpoint, thresholds, and OCR backend
for every row.

---

## 9. Outputs and evidence

### Video outputs

```text
outputs/
├── frames/          selected full frames
├── plates/          original plate crops
├── enhanced/       enhancement or fallback crops
├── visualizations/ annotated evidence images
└── results/
    └── results.json
```

The video result JSON contains the input video, sampled-frame count, runtime,
candidate count, candidate details, and final result list.

### Image outputs

```text
outputs/
├── image_crops/
├── image_results/
└── image_visualizations/
```

Each image result records the detected plate text, OCR confidence, detector
confidence, bounding box, support count, OCR predictions, and evidence paths.

### Example result schema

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

### Verified local artifacts

- `models/detector/best.pt` exists.
- `models/restoration/RealESRGAN_x4plus.pth` exists.
- `input.mp4` exists.
- `image_smoke.jpg` exists.
- `outputs/smoke_test.mp4` exists.
- Focused test result: **2 passed**.

Some checked-in/generated JSON files contain absolute paths under a previous
`C:\Users\vansh\Downloads\...` location. These are stale path records and must
not be used as evidence that the current workspace produced those files.

---

## 10. Interfaces and execution

### 10.1 Installation

Recommended Python versions are 3.10 or 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For Tesseract, install the system executable separately. PaddleOCR requires a
compatible PaddlePaddle installation and is not forced into the base install.

### 10.2 Inspect and prepare data

```powershell
python scripts\inspect_dataset.py `
  --root data\raw\car-plate-detection `
  --output outputs\results\dataset_report.json

python scripts\prepare_dataset.py `
  --input data\raw\car-plate-detection `
  --output data\processed\license_plate_yolo `
  --val 0.15 `
  --test 0.15 `
  --seed 42
```

### 10.3 Train and evaluate detector

```powershell
python scripts\train_detector.py --config config.yaml
python scripts\evaluate_detector.py `
  --config config.yaml `
  --weights models\detector\best.pt
```

### 10.4 Run video and image inference

```powershell
python main.py --video input.mp4
python main.py --image image_smoke.jpg
```

Useful overrides:

```powershell
python main.py `
  --video input.mp4 `
  --weights models\detector\best.pt `
  --ocr easyocr `
  --conf 0.35 `
  --sample-rate 5
```

### 10.5 Run the web interface

```powershell
python web_app.py
```

Open `http://127.0.0.1:5000`. The app accepts common image and video formats,
limits uploads to 250 MB, runs the appropriate pipeline, and displays text,
confidence values, downloadable crops, and annotated visualizations.

### 10.6 Run tests

```powershell
pytest -q
```

The current tests cover bounded quality scoring and consensus behavior. They do
not replace full integration tests with the detector, OCR engine, video, and
restoration model.

---

## 11. Configuration summary

Important values in `config.yaml`:

| Group | Defaults |
|---|---|
| Reproducibility | seed 42 |
| Video | sample rate 5, max 1000 sampled frames, width 1280 |
| Detector | 640px, confidence 0.35, IoU 0.50, auto device |
| Quality | good blur 120, usable blur 45, min area 0.0008 |
| OCR | EasyOCR, top 12 frames per track, variants enabled |
| OCR consensus | minimum support 2, similarity 0.72, confidence power 2 |
| Enhancement | enabled, trigger 0.62, Real-ESRGAN x4, conventional fallback |
| Training | 80 epochs, 640px, patience 20, workers 4 |

The weights are transparent starting values, not universal optima. A formal
report should state whether they were tuned and on which validation set.

---

## 12. Strengths

- Complete end-to-end implementation rather than only a detector demo.
- Supports both image and video input.
- Lightweight YOLO detector suitable for near-real-time experimentation.
- ByteTrack provides identity continuity across sampled video frames.
- Quality-aware frame selection avoids wasting OCR computation on every frame.
- Multiple OCR preprocessing paths improve robustness to contrast and threshold
  variation.
- Temporal consensus uses repeated evidence rather than one OCR prediction.
- Enhancement is accepted only when OCR evidence improves.
- Explicit failure states avoid presenting empty or fabricated plate text as
  successful recognition.
- Outputs preserve visual evidence for manual inspection.
- Configuration, seed, manifest, and scripts support reproducibility.

---

## 13. Limitations and risks

1. **No OCR ground truth in the detector dataset.** OCR accuracy cannot be
   legitimately reported from the Kaggle XML files.
2. **Small localization dataset.** 433 images and 471 boxes may not represent
   all camera angles, countries, plate formats, lighting, and traffic scenes.
3. **Duplicate images.** Duplicate SHA-256 groups may cause leakage across
   splits unless deduplicated before formal evaluation.
4. **OCR confidence is not calibrated probability.** A high score can still be
   wrong.
5. **Consensus can reinforce repeated errors.** If the same wrong character is
   produced across frames, consensus can strengthen the wrong text.
6. **Super-resolution cannot restore information that was destroyed by blur or
   occlusion.** It may invent plausible details.
7. **Sampling can miss plates.** A large sample interval or low frame limit may
   skip useful observations.
8. **Tracking identity is not guaranteed.** Occlusion, crowded scenes, and
   detector instability can cause ID changes.
9. **Image and video paths differ.** Video has enhancement comparison; the image
   pipeline currently does not use the enhancer.
10. **Deployment security.** The Flask app is intended for local use and does
    not provide authentication, rate limiting, production WSGI deployment, or
    persistent result management.
11. **Licensing.** Ultralytics and model licenses must be checked before
    commercial deployment.
12. **Geographic plate rules are not hard-coded.** Country-specific validation
    should be configurable and must not silently rewrite OCR output.

---

## 14. Recommended report chapter structure

1. **Abstract**
   - Problem, method, implementation, and measured result.
2. **Introduction**
   - ANPR motivation, practical challenges, and project contribution.
3. **Literature/technology review**
   - Object detection, YOLO, tracking, OCR, image enhancement, temporal fusion.
4. **Problem definition and objectives**
5. **System requirements**
   - Hardware, software, Python libraries, model files, input/output formats.
6. **Dataset and preprocessing**
   - Dataset origin, annotation type, inspection, duplicates, conversion, splits.
7. **Proposed methodology**
   - Use the Mermaid/flowchart diagram from this document.
8. **System design**
   - Architecture, module responsibilities, data flow, configuration.
9. **Implementation**
   - Detection, tracking, quality scoring, OCR, enhancement, consensus, UI.
10. **Experimental setup**
    - Hardware, software versions, seed, hyperparameters, evaluation protocol.
11. **Results**
    - Detector metrics from actual validation; OCR metrics only from a labeled
      OCR benchmark.
12. **Ablation/comparison**
    - Original crop vs preprocessing vs enhancement vs temporal consensus.
13. **Discussion**
    - Error cases, confidence interpretation, duplicate leakage, trade-offs.
14. **Conclusion and future work**
    - Larger diverse data, labeled OCR benchmark, calibration, deployment.
15. **References and appendix**
    - Dataset, YOLO, ByteTrack, EasyOCR, Real-ESRGAN, source configuration,
      sample JSON, and screenshots.

---

## 15. Suggested figures and tables

### Figures

- Overall ANPR methodology flowchart.
- Software architecture/module diagram.
- Dataset sample with Pascal VOC plate bounding boxes.
- YOLO detection example.
- Quality-score selection across video frames.
- OCR preprocessing variants for one plate.
- Real-ESRGAN/fallback comparison.
- Temporal consensus cluster illustration.
- Flask UI screenshot.
- Final annotated result screenshot.

### Tables

- Dataset statistics.
- Train/validation/test split.
- Configuration and hyperparameters.
- Detector metrics.
- OCR experiment comparison.
- Failure-case analysis.
- Runtime and throughput by CPU/GPU.

---

## 16. Final guidance for writing the academic report

- Use the word **recognition** for OCR output, but distinguish it from
  **verified correctness** unless plate strings are manually labeled.
- Report the exact detector metrics printed by the evaluator, not illustrative
  values from documentation.
- Report the current 433-image dataset and 303/65/65 split as implementation
  facts, while explaining duplicate groups and possible leakage.
- Describe Real-ESRGAN as an optional restoration candidate, not a guaranteed
  character-recovery method.
- Include at least one failure case and one low-quality case.
- Preserve evidence paths and screenshots alongside numerical results.
- State that the current tests are focused unit tests, not complete system
  validation.
- Do not use stale absolute paths from generated JSON as current experiment
  provenance; rerun the pipeline in the current workspace before finalizing
  result tables.

