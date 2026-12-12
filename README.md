# Home Safety Monitoring System

**Computer Vision Course Project — Group 8**

This project implements a vision-based home-safety monitoring pipeline
that combines hazard-object detection, human pose estimation and
tracking, and skeleton-based action recognition. The system analyzes
video and identifies potentially risky situations through two
complementary risk-assessment modes.

Repository: https://github.com/dcz6250/CV_Final_Project_group8

The repository contains the project notebooks, trained model weights,
experimental results, and sample offline-demo videos. Original datasets
and original input videos are not redistributed here.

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

``` mermaid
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
| Hazard detection      | Fine-tuned YOLO detector                                | Detects fire, smoke, wet floor, knife, and stairs.                   |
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

- **Source:** Roboflow Universe — **Indoor elder objection, Version 3**.
- **Task:** Object Detection.
- **Annotation type:** object-level bounding boxes associated with class
  labels, used as YOLO detection supervision.
- **Usage:** training the YOLO-based hazard detection model.
- **Target classes used by this project:**

| Class ID | Category  |
|---------:|-----------|
|        0 | Fire      |
|        1 | Smoke     |
|        2 | Wet Floor |
|        3 | Knife     |
|        4 | Stairs    |

The Roboflow Version 3 dataset is the actual source of the YOLO
hazard-detection training data. The original images and annotation files
are not included in this repository; obtain the Version 3 export from
Roboflow and configure the dataset paths locally before training.

The public dataset listing identifies the task as object detection and
provides class information. It does not clearly establish whether every
annotation was manually created, automatically generated, or
independently quality-checked. Therefore, this README describes the
labels as bounding-box annotations and does not claim a specific
annotation provenance or quality-audit procedure.

> **IMPORTANT — CORRECTION OF DATASET METADATA IN `metrics.txt`**
>
> The file `Weights/Yolo_hazards_detection/metrics.txt` is included in
> this repository, but its recorded YOLO dataset-source/path information
> is **incorrect**.
>
> In particular, the following entries in that file are erroneous:
>
> - `PHELE_v2`
> - `PHELE_v5_target_only`
>
> **PHELE was NOT used in this project.** These PHELE references do not
> describe the dataset used to train the YOLO hazard detector.
>
> The correct and actual YOLO training dataset is:
>
> **Roboflow Universe — Indoor elder objection (Version 3).**
>
> The original `metrics.txt` has been retained as an experiment record
> and has not been edited. For dataset provenance, **this README is the
> authoritative project record**; do not use the PHELE dataset names or
> paths shown in `metrics.txt`.
>
> This correction applies specifically to the dataset-source/path
> metadata in `metrics.txt`. It does not, by itself, establish that the
> numerical evaluation values in that file are incorrect or correct;
> those values should be interpreted as the recorded experiment metrics,
> not as independently revalidated results.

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

The directory names below match the case-sensitive paths in this GitHub
repository.

``` text
CV_Final_Project_group8/
├── README.md
├── requirements.txt
├── .gitignore
│
├── Notebooks/
│   ├── 01_download_dataset.ipynb
│   ├── 02_build_skeleton_dataset.ipynb
│   ├── 03_prepare_training_data.ipynb
│   ├── 04_train_stgcn.ipynb
│   └── 05_home_safety_demo.ipynb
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
│   └── Yolo_hazards_detection/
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

### Hazard Detector — YOLO

The following values are the saved YOLO evaluation results included with
this project. The actual training data source is **Indoor elder
objection (Roboflow Universe, Version 3)**.

| Split      | Precision | Recall | mAP@50 | mAP@50:95 |
|------------|----------:|-------:|-------:|----------:|
| Validation |    55.63% | 51.20% | 53.87% |    29.82% |
| Test       |    59.22% | 47.51% | 48.94% |    26.77% |

The recorded YOLO training run was configured for 50 epochs. Precision
and recall are reported at the operating point selected from the
Ultralytics F1-confidence curve; mAP is calculated across confidence
thresholds. The confusion matrices use a separate confidence setting, so
their operating point should not be interpreted as the same one used for
the reported precision/recall values.

> **YOLO metadata note:** `Weights/Yolo_hazards_detection/metrics.txt`
> contains incorrect dataset-source/path entries (`PHELE_v2` and
> `PHELE_v5_target_only`). PHELE was not used. The correct YOLO training
> dataset is Indoor elder objection (Roboflow Universe, Version 3), as
> documented in Section 4.2. This note corrects dataset provenance; it
> does not independently revalidate the numerical metrics.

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

<figure>
<img src="Demo/video1/1.168.jpg" alt="Demo 1 sample frame" />
<figcaption aria-hidden="true">Demo 1 sample frame</figcaption>
</figure>

<figure>
<img src="Demo/video2/5.733.jpg" alt="Demo 2 sample frame" />
<figcaption aria-hidden="true">Demo 2 sample frame</figcaption>
</figure>

The demo notebook exports an annotated MP4, a per-frame CSV log, and
screenshots for newly triggered warning/danger events. The generated
output directory is configured as
`demo_results/mode1|mode2/<video_name>/` in the notebook. The input
video is not overwritten.

## 9. Installation

The notebooks were developed in a Windows environment with CUDA-enabled
PyTorch. The committed `requirements.txt` is a dependency snapshot and
pins PyTorch `2.10.0+cu128`, torchvision `0.25.0+cu128`, and torchaudio
`2.10.0+cu128`. The original development machine used an NVIDIA GeForce
RTX 3060 with CUDA 12.8.

For GPU execution, make sure the installed PyTorch build is compatible
with your operating system, GPU driver, and CUDA runtime. If your
machine requires a different PyTorch build, adjust the PyTorch-related
entries in `requirements.txt` before installing. See the official
[PyTorch installation
selector](https://pytorch.org/get-started/locally/).

Create and activate a Python environment, then install the dependencies:

``` bash
pip install -r requirements.txt
```

If installation of the pinned PyTorch build is incompatible with the
local environment, install a compatible PyTorch build separately using
the official PyTorch selector, then adjust the corresponding entries in
`requirements.txt`.

## 10. Usage

Run the notebooks in the following order when rebuilding the skeleton
action-recognition dataset and training the ST-GCN model:

| Order | Notebook                          | Purpose                                                                                    | Main output                                        |
|------:|-----------------------------------|--------------------------------------------------------------------------------------------|----------------------------------------------------|
|     1 | `01_download_dataset.ipynb`       | Download SAFER-Activities files from Hugging Face and extract the keypoint archive.        | `SAFER-Activities/`                                |
|     2 | `02_build_skeleton_dataset.ipynb` | Build per-video skeleton features, sliding windows, labels, split indexes, and a manifest. | `processed_30f_13j_dual/`                          |
|     3 | `03_prepare_training_data.ipynb`  | Pack windows into arrays and generate subject-wise train/validation indexes.               | `processed_windows/`                               |
|     4 | `04_train_stgcn.ipynb`            | Train and evaluate the 15-class ST-GCN model.                                              | Model checkpoints and training/evaluation results. |
|     5 | `05_home_safety_demo.ipynb`       | Load the trained models and process an input video in Mode 1 or Mode 2.                    | Annotated video, CSV log, and event screenshots.   |

### Dataset Download

The first notebook uses `huggingface_hub.snapshot_download` to download
the required files from `SAFER-Activities/SAFER-Activities`. Run its
cells to download and extract the keypoint archive. The original dataset
is not stored in this GitHub repository.

The other datasets must be obtained separately:

- **YOLO training:** download/export **Indoor elder objection, Version
  3** from Roboflow Universe in a YOLO-compatible object-detection
  format. Keep the exported images, bounding-box label files, and
  `data.yaml` together, then update the dataset paths used by your
  training setup.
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
