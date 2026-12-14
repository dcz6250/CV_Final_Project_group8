# Home Safety Monitoring System

**Computer Vision Course Project — Group 8**

This project implements a vision-based home-safety monitoring pipeline
that combines hazard-object detection, human pose estimation and
tracking, and skeleton-based action recognition. The system analyzes
video and identifies potentially risky situations through two
complementary risk-assessment modes.

Repository: https://github.com/dcz6250/CV_Final_Project_group8

The repository contains the ST-GCN training and integrated-demo notebooks,
the YOLO11n hazard-detector training and evaluation notebook, trained model
weights, experimental results, and sample offline-demo videos. Original
datasets and original input videos are not redistributed here.

------------------------------------------------------------------------

## 1. Project Overview

The system provides two risk-assessment modes:

- **Mode 1 — Hazard Proximity:** detects hazards and people, then
  measures the pixel distance between detected human joints and hazard
  bounding boxes.
- **Mode 2 — Action-based Risk:** recognizes human actions from tracked
  skeleton sequences using ST-GCN, then maps selected actions to risk
  states.

The demo loads trained model weights and performs inference on input
videos. It does not retrain the models during demo execution.

> **Execution type:** The provided demo is an **offline video-processing
> pipeline**, not a real-time streaming system. It processes an input
> video and exports an annotated result.

## 2. System Architecture

```mermaid
flowchart TD
    A[Input Video] --> B[YOLO Hazard Detector]
    A --> C[YOLO11n-Pose + ByteTrack]
    C --> D[Stable Person-ID Association]
    D --> E[13-Joint Skeleton Sequence]
    E --> F[2D Position and Frame Displacement Features]
    F --> G[ST-GCN Action Recognition]
    B --> H[Mode 1: Hazard Proximity Assessment]
    C --> H
    G --> I[Mode 2: Action-based Risk Assessment]
    H --> J[Risk Visualization and Event Logging]
    I --> J
    J --> K[Annotated Video, CSV, Event Screenshots]
```

### Main Components

| Component             | Method / Model                                          | Role                                                                 |
|-----------------------|---------------------------------------------------------|----------------------------------------------------------------------|
| Hazard detection      | Fine-tuned YOLO11n detector                                | Detects fire, smoke, wet floor, knife, and stairs.                   |
| Human pose estimation | YOLO11n-Pose                                            | Extracts 17 COCO keypoints for each detected person.                 |
| Person tracking       | ByteTrack with an additional stable-ID association step | Maintains person identities across short tracking gaps.              |
| Action recognition    | Custom ST-GCN                                           | Classifies 30-frame skeleton sequences into 15 macro action classes. |
| Risk assessment       | Rule-based logic                                        | Converts hazard proximity or recognized actions into risk states.    |

The hazard detector is executed in both demo modes. In Mode 2, hazard
overlays are hidden by default and the action-based classifier
determines the displayed risk state.

## 3. Risk Assessment Modes

### Mode 1 — Hazard Proximity

The system compares detected human joints with detected hazard bounding
boxes. It uses the nearest valid joint-to-box distance in the original
image coordinate system.

- Default distance threshold: **50 pixels**.
- If no hazard is detected, the person is assigned `NORMAL`.
- If a valid nearest distance is within the threshold, the risk is
  assigned `DANGER`.
- If a hazard is detected but no valid joint-to-box distance can be
  measured, the state is `UNKNOWN`.

Mode 1 measures observed keypoints only; interpolated poses are not used
for distance measurement. This is a pixel-distance heuristic, not a
metric 3D distance estimate.

### Mode 2 — Action-based Risk

The ST-GCN predicts one of 15 macro action classes from a 30-frame
skeleton window. The demo maps selected actions to risk states:

| Recognized action         | Risk state                                             |
|---------------------------|--------------------------------------------------------|
| `unstable`, `run`, `jump` | `WARNING`                                              |
| `fall`                    | `DANGER`                                               |
| Other recognized actions  | `NORMAL`, unless a previous fall alert remains latched |
| No valid prediction       | `UNKNOWN`                                              |

A fall alert is latched for each stable person ID. By default, it is
released only after fresh, observed-center predictions of a recovery
action (`stand`, `stand_activity`, or `walk`) have continued for at
least **0.5 seconds**. Interpolated poses and held predictions cannot
confirm recovery.

These risk mappings and thresholds are demonstration heuristics, not
medical or clinical validation.

## 4. Datasets and Evaluation Sources

This project uses **two datasets for model training** and **two
additional video datasets for end-to-end system testing**.

| Dataset                                                                               | Role in this project                                    | Data / annotations used                                                                                                 |
|---------------------------------------------------------------------------------------|---------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------|
| [SAFER-Activities](https://huggingface.co/datasets/SAFER-Activities/SAFER-Activities) | ST-GCN action-recognition training and held-out testing | Frame-level action annotations and released 2D/3D skeleton data.                                                        |
| Indoor elder objection — Roboflow Universe, Version 3                                 | YOLO hazard-detector training                           | Object-detection images with bounding-box labels; five target classes are used.                                         |
| [ViCaS](https://ali2500.github.io/vicas-project/)                                     | End-to-end system testing                               | Video samples are used as RGB input videos. ViCaS captions and segmentation masks are not used as training supervision. |
| [UR Fall Detection Dataset (URFD)](https://fenix.ur.edu.pl/~mkepski/ds/uf.html)       | End-to-end system testing                               | Fall and activities-of-daily-living (ADL) RGB video sequences are used as input videos.                                 |

**Dataset-role clarification:** SAFER-Activities and Indoor elder
objection V3 are the training datasets. ViCaS and URFD are both used for
system-level testing. Neither ViCaS nor URFD is used to train the YOLO
or ST-GCN models.

### 4.1 SAFER-Activities — ST-GCN Training Dataset

- **Source:** [SAFER-Activities on Hugging
  Face](https://huggingface.co/datasets/SAFER-Activities/SAFER-Activities)
- **Subset used:** non-wheelchair subset with the official train/test
  split.
- **Action annotations:** frame-level action annotations represented by
  action labels and start/end timestamps. The official dataset describes
  30 action classes and 85,310 annotated action instances.
- **Pose data:** for the non-wheelchair subset, 2D poses are
  automatically extracted using YOLOv8x and ViTPose-H; 3D poses are
  obtained by lifting the 2D poses with MotionAGFormer. These pose
  coordinates are model-generated rather than manually drawn keypoints
  for the subset used in this project.

The project uses the official non-wheelchair split. The dataset-building
notebook downloads the released keypoint archive, split files, and
supporting metadata.


### 4.2 Indoor elder objection — YOLO Hazard-Detection Training Dataset

- **Upstream dataset (as confirmed by the project team):** [Roboflow Universe — Indoor elder objection, Version 3](https://universe.roboflow.com/search?q=Indoor%20elder%20objection).
- **Task:** Object detection.
- **Annotation type:** object-level bounding boxes with class labels.
- **Usage:** training the five-class YOLO11n hazard detector.
- **Local preparation:** the training notebook documents local data preparation and class-label correction, with separate training, validation and test splits. The original images, labels and dataset YAML files are not included in the repository.

| Class ID | Category |
|---:|---|
| 0 | `fire` |
| 1 | `smoke` |
| 2 | `wet_floor` |
| 3 | `knife` |
| 4 | `stairs` |

The project team identifies the Roboflow Version 3 export as the upstream data source. The public listing does not establish how every annotation was created or independently quality-checked; no specific manual-annotation or quality-audit procedure is claimed here.

> [!IMPORTANT]
> **Dataset provenance correction — `metrics.txt` and the YOLO training notebook**
>
> The historical file [`Weights/Yolo_hazards_detection/metrics.txt`](Weights/Yolo_hazards_detection/metrics.txt) and the newly included [`Yolo_Hazard_Detection/Training.ipynb`](Yolo_Hazard_Detection/Training.ipynb) contain the original local dataset identifiers `PHELE_v2` and `PHELE_v5_target_only`.
>
> **The team confirms that the upstream dataset was Roboflow Universe — Indoor elder objection (Version 3), not the separate PHELE public dataset.** Interpreting the historical PHELE identifiers as the upstream dataset name is a metadata misidentification.
>
> For transparency, the original local configuration paths are retained:
>
> - Training and held-out test configuration: `C:\PHELE_YOLO11\PHELE_v2\data.yaml`.
> - Separate validation configuration: `C:\PHELE_YOLO11\PHELE_v5_target_only\data.yaml`.
>
> These paths are historical records, not verified public dataset identities. The new notebook explicitly notes the unresolved relationship between the local processed configurations and the Roboflow export. Because the original images, labels, YAML files and preprocessing records are not supplied here, the exact mapping cannot be independently verified.
>
> This README records the team's correction of the upstream dataset attribution while preserving the original experiment metadata. The correction does not independently revalidate the reported numerical metrics or establish the exact provenance of the validation/test samples.

### 4.3 ViCaS — End-to-End System Testing

- **Source:** [ViCaS project
  page](https://ali2500.github.io/vicas-project/) and its [CVPR 2025
  paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Athar_ViCaS_A_Dataset_for_Combining_Holistic_and_Pixel-level_Video_Understanding_using_Captions_with_Grounded_Segmentation_CVPR_2025_paper.pdf).
- **Role in this project:** video samples are used to test the complete
  home-safety pipeline. ViCaS is not used to train the YOLO or ST-GCN
  models.
- **Published annotations:** ViCaS contains human-written video captions
  with phrase-level object grounding and temporally consistent object
  segmentation masks. The paper describes a two-step annotation process:
  one annotator writes captions and identifies objects; another
  annotator draws polygon masks. Masks are annotated at 1 FPS and
  propagated to adjacent frames with SAM2 to produce temporally dense
  annotations.

In this project, ViCaS is used as a source of test videos. Its caption
and segmentation annotations are not used as model-training labels or as
ground truth for the reported model metrics.

### 4.4 UR Fall Detection Dataset (URFD) — End-to-End System Testing

- **Source:** [UR Fall Detection
  Dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html).
- **Role in this project:** RGB video sequences are used to test the
  complete home-safety pipeline. URFD is not used to train the YOLO or
  ST-GCN models.
- **Dataset contents:** 70 sequences in total, comprising 30 fall
  sequences and 40 activities-of-daily-living (ADL) sequences. The
  dataset provides Kinect RGB/depth data, synchronization information,
  and accelerometer recordings.
- **Published labels:** the official page provides extracted
  depth-feature CSV files with frame-level posture labels: `-1` means
  the person is not lying, `1` means the person is lying on the ground,
  and `0` denotes a transitional falling pose. These are posture labels
  for the extracted depth features, not object-detection bounding boxes.

The current project uses the RGB videos as inputs to its video pipeline;
it does not use the depth maps or accelerometer signals as model inputs.
The URFD labels are not used to train the project models.

### Dataset and Evaluation Notes

- **ST-GCN training and quantitative testing:** SAFER-Activities, using
  its held-out test split.
- **YOLO hazard-detection training:** Indoor elder objection (Roboflow
  Universe, Version 3).
- **End-to-end system testing:** both ViCaS and URFD provide RGB videos
  for testing the integrated pipeline.
- No separate quantitative benchmark score on ViCaS or URFD is reported
  in this repository.
- Original datasets and input videos are not redistributed here. Users
  must obtain them from their respective sources and follow the original
  terms of use.

## 5. Skeleton Representation and ST-GCN

### Skeleton Dataset Construction

The skeleton-building notebook creates sliding-window samples with the
following settings:

| Setting                                               |     Value |
|-------------------------------------------------------|----------:|
| Window length                                         | 30 frames |
| Window stride                                         | 15 frames |
| Joints                                                |        13 |
| Intermediate feature channels                         |        10 |
| Macro action classes                                  |        15 |
| Observed fine action classes                          |        34 |
| Confidence threshold used during feature construction |      0.10 |

The 13-joint layout consists of one head joint, both shoulders, elbows,
wrists, hips, knees, and ankles. The five COCO facial keypoints are
combined into one confidence-weighted head joint. Each 30-frame window
receives its action label from the mode of the central five frame labels
(window offsets 13–17); ties are excluded. Windows with a `no_label`
target are excluded, while unlabelled frames inside an otherwise valid
window are retained to preserve temporal continuity.

The intermediate feature representation contains:

- `pos_2d`: 2D joint position (2 channels)
- `vel_2d`: frame-to-frame 2D displacement (2 channels)
- `pos_3d`: hip-relative 3D joint position (3 channels)
- `vel_3d`: frame-to-frame 3D displacement (3 channels)

The 3D keypoints are based on MotionAGFormer output in Human3.6M joint
order. The stored 3D coordinates are hip-relative model outputs, not
world-coordinate measurements. The velocity features are per-frame
coordinate differences, not physical velocities in metres per second.

### Input Used by the Final ST-GCN

Although the preprocessing stage stores a 10-channel representation, the
final ST-GCN experiment uses **only the first four channels**:

`x`, `y`, `dx`, `dy` — normalized 2D joint position and frame-to-frame
2D displacement.

The final classifier therefore uses 2D skeleton features, with an input
sequence shaped as `(C, T, V) = (4, 30, 13)`.

### Action Classes

The final ST-GCN model predicts these 15 macro classes:

`stand`, `stand_activity`, `walk`, `sit`, `sit_activity`,
`sitting_down`, `getting_up`, `bend`, `unstable`, `fall`, `lie_down`,
`lying_down`, `reach`, `run`, `jump`.

The preprocessing notebook also retains 34 observed fine-label classes,
but the final reported ST-GCN experiment is the 15-class macro-label
task.

### Data Splitting

- The official SAFER-Activities train/test split is retained.
- A validation split is created from the official training data using
  subject-wise grouping (`GroupShuffleSplit`, validation ratio 0.25,
  seed 42).
- Samples crossing the independently processed 3D-clip boundaries are
  excluded from the final training/evaluation samples in the
  data-preparation notebook.
- The official test subjects are kept separate from the
  training/validation subjects.


## 6. Repository Structure

The directory names below match the case-sensitive paths in the submitted project archive.

```text
CV_Final_Project_group8/
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
│
├── ST-GCN/
│   ├── 01_download_dataset.ipynb
│   ├── 02_build_skeleton_dataset.ipynb
│   ├── 03_prepare_training_data.ipynb
│   ├── 04_train_stgcn.ipynb
│   └── 05_home_safety_demo.ipynb
│
├── Yolo_Hazard_Detection/
│   └── Training.ipynb
│
├── Weights/
│   ├── ST-GCN/
│   │   ├── best_model.pt
│   │   ├── last_model.pt
│   │   └── config.json
│   ├── Yolo_hazards_detection/
│   │   ├── best.pt
│   │   └── metrics.txt
│   └── Yolo_pose11n/
│       └── yolo11n-pose.pt
│
├── Results/
│   ├── ST-GCN/
│   │   ├── test_metrics.csv
│   │   ├── test_per_class.csv
│   │   ├── test_confusion_matrix.png
│   │   ├── val_confusion_matrix.png
│   │   ├── training_curves.png
│   │   ├── training_history.csv
│   │   └── per_class_history.csv
│   └── Yolo_hazards_detection/
│       ├── results.csv
│       ├── results.png
│       ├── val_confusion_matrix.png
│       ├── val_confusion_matrix_normalized.png
│       ├── test_confusion_matrix.png
│       └── test_confusion_matrix_normalized.png
│
└── Demo/
    ├── video1/
    │   ├── visualization.mp4
    │   ├── 1.168.jpg
    │   └── 1.293.jpg
    └── video2/
        ├── visualization.mp4
        └── 5.733.jpg
```

## 7. Experimental Results

### ST-GCN — 15-class Macro Action Recognition

The following metrics are taken from the included
`Results/ST-GCN/test_metrics.csv` file.

| Metric            | Test result |
|-------------------|------------:|
| Accuracy          |  **85.94%** |
| Macro Precision   |      73.73% |
| Macro Recall      |      79.51% |
| Macro F1-score    |  **75.46%** |
| Weighted F1-score |      86.01% |

Training configuration recorded in `Weights/ST-GCN/config.json`:

| Setting                 |                  Value |
|-------------------------|-----------------------:|
| Training windows        |                151,940 |
| Validation windows      |                 39,264 |
| Test windows            |                 56,000 |
| Batch size              |                    256 |
| Maximum epochs          |                     30 |
| Early-stopping patience |                      8 |
| Learning rate           |                  0.001 |
| Weight decay            |                 0.0001 |
| Random seed             |                     42 |
| Loss                    | Weighted cross-entropy |
| Data augmentation       |   Left/right mirroring |

The best validation Macro-F1 in the included training history was
obtained at **Epoch 13** (approximately 73.10%). The final test metrics
above were evaluated using the best checkpoint.


### Hazard Detector — YOLO11n (V1 Baseline)

Training and evaluation are documented in [`Yolo_Hazard_Detection/Training.ipynb`](Yolo_Hazard_Detection/Training.ipynb).

The final report calls the submitted model **V1 Baseline**, while the archived experiment was named `V2_Baseline`. These names refer to the same checkpoint. The newly included notebook was prepared after the original experiment to document its settings, inspect the existing checkpoint and provide optional reproduction code; it is not the original training log. Running its default cells does not retrain or reevaluate the model.

#### Recorded training configuration

| Setting | Recorded value |
|---|---|
| Pretrained architecture | `yolo11n.pt` (YOLO11 nano, detection) |
| Target classes | 5 |
| Epochs requested / completed | 50 / 50 |
| Image size | 640 |
| Batch size | 8 |
| Optimizer | `auto` |
| `lr0` (stored configuration) | 0.01 |
| Early-stopping patience | 20 |
| Random seed | 0 |
| AMP | Enabled |
| Workers | 0 |
| Original device | NVIDIA RTX 3060 Laptop GPU (6 GB VRAM), GPU 0 |
| Classification-loss coefficient (`cls`) | 0.5 |
| Class-frequency weighting (`cls_pw`) | 0.0 (no extra frequency weighting) |
| Mosaic augmentation | 1.0 |
| Cosine learning rate | Disabled |

These settings are transcribed in the training notebook from the historical experiment configuration. With `optimizer="auto"`, Ultralytics can override manually specified learning-rate or momentum settings; `lr0=0.01` is the stored configuration entry, not the effective learning rate throughout training.

The included [`results.csv`](Results/Yolo_hazards_detection/results.csv) contains 50 epoch records, with the highest recorded training-run validation mAP@50:95 at **epoch 44**. This training curve should not be confused with the separately saved validation and test evaluations below.

#### Existing trained checkpoint

- Checkpoint: [`Weights/Yolo_hazards_detection/best.pt`](Weights/Yolo_hazards_detection/best.pt).
- Historical experiment record: [`Weights/Yolo_hazards_detection/metrics.txt`](Weights/Yolo_hazards_detection/metrics.txt).
- The SHA-256 of the submitted checkpoint matches the reference in the training notebook and `metrics.txt`:

```text
48157bc9b7c102e0f9aeff1f01fe305137a5d2033ece3e2be64a43fe1d06b263
```

The hash match confirms the checkpoint bytes match the recorded reference; it does not verify model accuracy or dataset provenance.

#### Recorded validation and test results

| Evaluation | Images | Precision | Recall | mAP@50 | mAP@50:95 |
|---|---:|---:|---:|---:|---:|
| Validation | 2,261 | 55.63% | 51.20% | 53.87% | 29.82% |
| Test | 2,229 | 59.22% | 47.51% | 48.94% | 26.77% |

The table reproduces historical results from the original experiment record; the new notebook does not compute them again by default. The separate validation configuration (`PHELE_v5_target_only`) and test configuration (`PHELE_v2`) are not the same sample set.

Precision and recall are reported at the operating point selected from the Ultralytics F1-confidence curve; mAP is calculated across confidence thresholds. The archived confusion matrices use `conf=0.001` and a ground-truth matching IoU of 0.5. This is distinct from the precision/recall operating point and from the NMS IoU setting.

> **Dataset metadata notice:** The team confirms Roboflow Universe — Indoor elder objection (Version 3) as the upstream training source, not the separate PHELE public dataset. The PHELE identifiers in `metrics.txt` and the training notebook are preserved historical local configuration names, not authoritative upstream dataset labels. The exact mapping of the local configurations to the public export has not been independently verified. See Section 4.2 for the full correction and provenance limitation.

### Result Files

- ST-GCN training curves:
  [`Results/ST-GCN/training_curves.png`](Results/ST-GCN/training_curves.png)
- ST-GCN test confusion matrix:
  [`Results/ST-GCN/test_confusion_matrix.png`](Results/ST-GCN/test_confusion_matrix.png)
- ST-GCN per-class test metrics:
  [`Results/ST-GCN/test_per_class.csv`](Results/ST-GCN/test_per_class.csv)
- YOLO training curves:
  [`Results/Yolo_hazards_detection/results.png`](Results/Yolo_hazards_detection/results.png)
- YOLO test confusion matrix:
  [`Results/Yolo_hazards_detection/test_confusion_matrix.png`](Results/Yolo_hazards_detection/test_confusion_matrix.png)

## 8. Demo Results

The repository includes two rendered sample videos generated during
end-to-end system testing. The test video sources include ViCaS and
URFD.

- [Demo Video 1](Demo/video1/visualization.mp4)
- [Demo Video 2](Demo/video2/visualization.mp4)

Sample frames:

![Demo 1 sample frame](Demo/video1/1.168.jpg)

![Demo 2 sample frame](Demo/video2/5.733.jpg)

The [integrated demo notebook](ST-GCN/05_home_safety_demo.ipynb) exports an annotated MP4, a per-frame CSV log, and screenshots for newly triggered warning/danger events. The generated
output directory is configured as
`demo_results/mode1|mode2/<video_name>/` in the notebook. The input
video is not overwritten.

## 9. Installation

The notebooks were developed in a Windows environment with CUDA-enabled
PyTorch. The committed `requirements.txt` is a dependency snapshot and
pins PyTorch `2.10.0+cu128`, torchvision `0.25.0+cu128`, and torchaudio
`2.10.0+cu128`. The recorded development environment used an NVIDIA GeForce
RTX 3060 with CUDA 12.8.

For GPU execution, make sure the installed PyTorch build is compatible
with your operating system, GPU driver, and CUDA runtime. If your
machine requires a different PyTorch build, adjust the PyTorch-related
entries in `requirements.txt` before installing. See the official
[PyTorch installation
selector](https://pytorch.org/get-started/locally/).

Create and activate a Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

The pinned `+cu128` PyTorch packages may require the appropriate PyTorch
CUDA package index. If the snapshot cannot be installed as-is, install
the compatible PyTorch packages using the official selector and adjust
the corresponding entries in `requirements.txt`. The snapshot represents
the supplied development environment; a fresh installation has not been
verified as part of this documentation update.


## 10. Usage

### ST-GCN — Dataset Preparation and Training

Run the first four notebooks in sequence if rebuilding the skeleton dataset or retraining the ST-GCN classifier.

| Order | Notebook | Purpose |
|---:|---|---|
| 1 | [`01_download_dataset.ipynb`](ST-GCN/01_download_dataset.ipynb) | Download and extract SAFER-Activities keypoint files. |
| 2 | [`02_build_skeleton_dataset.ipynb`](ST-GCN/02_build_skeleton_dataset.ipynb) | Construct skeleton features, sliding windows and action labels. |
| 3 | [`03_prepare_training_data.ipynb`](ST-GCN/03_prepare_training_data.ipynb) | Pack data into training arrays and create subject-wise splits. |
| 4 | [`04_train_stgcn.ipynb`](ST-GCN/04_train_stgcn.ipynb) | Train and evaluate the 15-class ST-GCN model. |

### YOLO Hazard Detection — Training and Evaluation

Open [`Yolo_Hazard_Detection/Training.ipynb`](Yolo_Hazard_Detection/Training.ipynb). It is independent of the ST-GCN dataset preparation and training steps.

By default, the notebook prints the historical training configuration, verifies and loads the submitted `best.pt`, and displays existing result figures. It does not start training, evaluation or standalone prediction unless the corresponding flag is enabled.

> [!NOTE]
> The notebook's repository-root discovery cell still looks for a directory called `Notebooks/`, which was the earlier layout. In the submitted archive, that directory is now `ST-GCN/`. Before running the notebook, replace `(p / "Notebooks").is_dir()` in the repository-path cell with `(p / "ST-GCN").is_dir()`, or explicitly set `REPO_ROOT` to the project root in that cell. The actual notebook is located at `Yolo_Hazard_Detection/Training.ipynb`. No notebook code has been changed by this documentation update.

| Optional task | Required settings | Output |
|---|---|---|
| Reproduce training | Set `DATA_YAML` to a prepared five-class detection dataset; set `RUN_TRAINING = True`. | `local_runs/` |
| Evaluate the submitted checkpoint | Set `TEST_DATA_YAML` to a labeled dataset YAML with a valid `test` split; set `RUN_EVALUATION = True`. | `local_outputs/` |
| Standalone hazard inference | Set `INPUT_SOURCE` to an image or video; set `RUN_PREDICTION = True`. | `local_outputs/` |

For retraining, obtain the Roboflow data and reproduce the original local data preparation as far as the available documentation permits. Confirm the five class IDs match Section 4.2. The notebook starts a new run from `yolo11n.pt` and does not overwrite the submitted checkpoint. For quantitative evaluation, ground-truth bounding-box labels are required; the demo videos alone are insufficient. The optional reproduction code is not a guarantee of an exact reconstruction of the original experiment.

The notebook refers to `args.yaml` and `model_metadata.json` from the historical archive. These original supporting files are not included in the submitted ZIP; `metrics.txt`, the saved result figures, `results.csv`, and the checkpoint are included.

### Integrated System Demo

For the ordinary classroom demo or a new input video, open [`ST-GCN/05_home_safety_demo.ipynb`](ST-GCN/05_home_safety_demo.ipynb), configure the existing weight paths and input video, and select Mode 1 or Mode 2. There is no need to retrain either model. The notebook performs offline video processing and exports an annotated video, CSV log and event screenshots.

### Dataset Download

The first notebook uses `huggingface_hub.snapshot_download` to download
the required files from `SAFER-Activities/SAFER-Activities`. Run its
cells to download and extract the keypoint archive. The original dataset
is not stored in this GitHub repository.

The other datasets must be obtained separately:

- **YOLO training:** download/export **Indoor elder objection, Version
  3** from [Roboflow Universe](https://universe.roboflow.com/search?q=Indoor%20elder%20objection) in a YOLO-compatible object-detection
  format. Keep the exported images, bounding-box label files, and
  `data.yaml` together, then update the dataset paths used by your
  training setup. This is a search link for the named dataset; the exact Version 3 export URL is not recorded in the supplied notebook.
- **ViCaS system testing:** obtain the required test videos through the
  [official ViCaS project](https://ali2500.github.io/vicas-project/) and
  follow its research-use terms. The project uses the videos as input;
  ViCaS captions and segmentation masks are not required by the current
  inference pipeline.
- **URFD system testing:** download the RGB sequences from the [official
  UR Fall Detection Dataset
  page](https://fenix.ur.edu.pl/~mkepski/ds/uf.html). The current
  pipeline reads RGB video and does not require URFD depth maps or
  accelerometer files.

### Before Running the Notebooks

The notebooks were developed with local Windows paths. Some cells
contain machine-specific paths such as `E:\CV_Final` and
`E:\CV_Final\SAFER-Activities`. These paths must be changed to match the
local directory before running the relevant notebooks.

For the demo notebook, verify the paths for all three model files:

- Hazard detector: `Weights/Yolo_hazards_detection/best.pt`
- Pose model: `Weights/Yolo_pose11n/yolo11n-pose.pt`
- ST-GCN: `Weights/ST-GCN/best_model.pt`

Also set `VIDEO_PATH` to a local input video. The sample rendered videos
in `Demo/` are outputs and cannot be used as the original input unless
that is specifically intended.

The skeleton-building notebook loads a large pickle file into memory.
Ensure sufficient RAM is available, and only load trusted pickle files.

## 11. Limitations

- The supplied demo performs offline video processing and is not a
  real-time deployment.
- Mode 1 uses 2D pixel distance to hazard bounding boxes; the threshold
  is resolution-dependent and is not a physical distance measurement.
- Mode 2 relies on action-classification predictions and hand-designed
  risk mappings. These mappings are demonstration heuristics and have
  not been clinically validated.
- Person association may fail during long occlusions or close
  interactions. Short-gap interpolation is an estimate, not an observed
  pose.
- The original SAFER-Activities, Indoor elder objection, ViCaS, and URFD
  datasets and input videos are not included in this repository.
- Reproducing the exact results requires the corresponding dataset
  versions, model weights, dependency versions, and local path
  configuration.
- The YOLO notebook is a post-training documentation and reproduction
  notebook. The exact relationship between the historical local dataset
  configurations and the Roboflow export is not independently verified;
  the original dataset files and supporting archive configuration files
  are not included.

## 12. Third-party Data, Models, and License

SAFER-Activities, Indoor elder objection (Roboflow Universe), ViCaS,
URFD, YOLO pretrained weights, and other third-party resources remain
subject to their respective licenses and usage terms. Please obtain and
use them according to their original terms. The ViCaS project specifies
research use and prohibits commercial use. The URFD page specifies
non-commercial academic use under CC BY-NC-SA 4.0; contact the dataset
authors for commercial use.

No separate project-level `LICENSE` file is included in this repository
at present. The absence of a project license should not be interpreted
as granting additional rights to third-party datasets or model weights.
