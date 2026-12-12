# SAFER-Activities: Home Safety Monitoring

**Computer Vision Course Project — Group 8**

This project explores a vision-based home-safety monitoring pipeline. It combines hazard-object detection, human pose estimation and tracking, and skeleton-based action recognition to identify potentially risky situations in video.

The repository contains the project notebooks, trained model weights, evaluation results, and sample offline-demo videos. It does **not** contain the original datasets or the original input videos used for the demos.

---

## 1. Project Overview

The system provides two complementary risk-assessment modes:

- **Mode 1 — Hazard Proximity:** detects hazard objects and people, then measures the pixel distance between detected human joints and hazard bounding boxes.
- **Mode 2 — Action-based Risk:** recognizes human actions from tracked skeleton sequences with ST-GCN, then maps selected actions to risk states.

The demo uses pretrained YOLO models and the trained ST-GCN checkpoint. It does not retrain the models when processing a video.

> **Execution type:** The provided demo is an **offline video-processing pipeline**, not a real-time streaming system. It reads the input video in two passes to align action predictions with video frames and then exports the annotated result.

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

The hazard detector is executed in both demo modes. In Mode 2, hazard overlays are hidden by default and the action-based classifier determines the risk state.

### Main Components

| Component | Method / Model | Role |
|---|---|---|
| Hazard detection | Fine-tuned YOLO detector | Detects fire, smoke, wet floor, knife, and stairs. |
| Human pose estimation | YOLO11n-Pose | Extracts 17 COCO keypoints for each detected person. |
| Person tracking | ByteTrack with an additional stable-ID association step | Maintains person identities across short tracking gaps. |
| Action recognition | Custom ST-GCN | Classifies 30-frame skeleton sequences into 15 macro action classes. |
| Risk assessment | Rule-based logic | Converts hazard proximity or recognized actions into risk states. |

## 3. Risk Assessment Modes

### Mode 1 — Hazard Proximity

The system compares detected human joints with detected hazard bounding boxes. It uses the nearest valid joint-to-box distance in the original image coordinate system.

- Default distance threshold: **50 pixels**.
- If no hazard is detected, the person is assigned `NORMAL`.
- If a valid nearest distance is within the threshold, the risk is assigned `DANGER`.
- If a hazard is detected but no valid joint-to-box distance can be measured, the state is `UNKNOWN`.

Mode 1 measures only observed keypoints; interpolated poses are not used for distance measurement. This is a pixel-distance heuristic, not a metric 3D distance estimate.

### Mode 2 — Action-based Risk

The ST-GCN predicts one of 15 macro action classes from a 30-frame skeleton window. The demo maps selected actions to risk states:

| Recognized action | Risk state |
|---|---|
| `unstable`, `run`, `jump` | `WARNING` |
| `fall` | `DANGER` |
| Other recognized actions | `NORMAL`, unless a previous fall alert remains latched |
| No valid prediction | `UNKNOWN` |

A fall alert is latched for each stable person ID. By default, it is released only after fresh, observed-center predictions of a recovery action (`stand`, `stand_activity`, or `walk`) have continued for at least **0.5 seconds**. Interpolated poses and held predictions cannot confirm recovery.

These risk mappings and thresholds are demonstration heuristics, not medical or clinical validation.

## 4. Datasets and Evaluation Sources

This project uses two datasets for model training and two additional video datasets for end-to-end system testing. The datasets have different roles and their annotations are not interchangeable.

| Dataset | Role in this project | Data / annotations used |
|---|---|---|
| [SAFER-Activities](https://huggingface.co/datasets/SAFER-Activities/SAFER-Activities) | ST-GCN action-recognition training and held-out testing | Frame-level action annotations and the released 2D/3D skeleton data. |
| [Indoor elder objection — Roboflow Universe, Version 3](https://universe.roboflow.com/search?q=Indoor%20elder%20objection) | YOLO hazard-detector training | Object-detection images with bounding-box labels. This project uses five target classes. |
| [ViCaS](https://ali2500.github.io/vicas-project/) | End-to-end system testing | Video samples are used as RGB input videos. The dataset's captions and segmentation masks are not used as training supervision in this project. |
| [UR Fall Detection Dataset (URFD)](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) | End-to-end system testing | Fall and activities-of-daily-living (ADL) RGB video sequences are used as input videos. |

### 4.1 SAFER-Activities — ST-GCN Training Dataset

- **Source:** [SAFER-Activities on Hugging Face](https://huggingface.co/datasets/SAFER-Activities/SAFER-Activities)
- **Subset used:** non-wheelchair subset with the official train/test split.
- **Action annotations:** the dataset provides frame-level action annotations represented by action labels and start/end timestamps. The official dataset describes 30 action classes and 85,310 annotated action instances.
- **Pose data:** the non-wheelchair 2D poses are automatically extracted using YOLOv8x and ViTPose-H; 3D poses are obtained by lifting the 2D poses with MotionAGFormer. These pose coordinates are model-generated rather than manually drawn keypoints for the subset used in this project.

The project uses the official non-wheelchair split. The dataset-building notebook downloads the released keypoint archive, split files, and supporting metadata. It does not use the original video annotations to guess missing fine labels.

### 4.2 Indoor elder objection — YOLO Hazard Detection Training Dataset

- **Source:** Roboflow Universe — Indoor elder objection, Version 3.
- **Task:** Object Detection.
- **Usage:** Training the YOLO-based hazard detection model.
- **Annotation:** Bounding-box annotations with corresponding object class labels.
- **Target Classes:**

|Class ID|Category|
|---|---|
|0|Fire|
|1|Smoke|
|2|Wet Floor|
|3|Knife|
|4|Stairs|

The Roboflow Version 3 dataset provides the object detection annotations used to train the hazard detection model. The original images and annotation files are not included in this repository.

> **IMPORTANT — Dataset Metadata Correction**
> 
> The original file `weights/Yolo_hazards_detection/metrics.txt` contains incorrect dataset source information.
> 
> Specifically, the following dataset references in that file are **incorrect and should not be used**:
> 
> - `PHELE_v2`
> - `PHELE_v5_target_only`
> 
> These entries are erroneous dataset metadata from an earlier record and do not represent the actual dataset used in this project.
> 
> **The correct YOLO training dataset is Roboflow Universe — Indoor elder objection (Version 3). PHELE was NOT used in this project.**
> 
> The original `metrics.txt` is retained without modification. This README provides the corrected dataset provenance and should be treated as the authoritative source for identifying the YOLO training dataset.
> 
> Note that this correction concerns the dataset names and paths recorded in `metrics.txt`. It does not independently revalidate the numerical evaluation metrics contained in that file.

---

### Dataset and Evaluation Notes

- **ST-GCN Training:** SAFER-Activities.
    
- **YOLO Hazard Detection Training:** Indoor elder objection (Roboflow Universe, Version 3).
    
- **End-to-end System Testing:** Both ViCaS and UR Fall Detection Dataset (URFD) are used to evaluate the integrated system with RGB video inputs.
    

ViCaS and URFD are used for system-level testing, not for training the YOLO or ST-GCN models. Their original annotations are not used as training supervision.

The ST-GCN quantitative test metrics are evaluated on the held-out SAFER-Activities test split. ViCaS and URFD are used for end-to-end system testing rather than the reported ST-GCN benchmark evaluation.

### 4.3 ViCaS — End-to-End System Testing

- **Source:** [ViCaS project page](https://ali2500.github.io/vicas-project/) and its [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Athar_ViCaS_A_Dataset_for_Combining_Holistic_and_Pixel-level_Video_Understanding_using_Captions_with_Grounded_Segmentation_CVPR_2025_paper.pdf).
- **Role in this project:** video samples are used to test the complete home-safety pipeline. ViCaS is not used to train the YOLO or ST-GCN models.
- **Published annotations:** ViCaS contains human-written video captions with phrase-level object grounding and temporally consistent object segmentation masks. The paper describes a two-step annotation process: one annotator writes captions and identifies objects; another annotator draws polygon masks. Masks are annotated at 1 FPS and propagated to adjacent frames with SAM2 to produce temporally dense annotations.

In this project, ViCaS is used as a source of test videos. Its caption and segmentation annotations are not used as model-training labels or as ground truth for the reported model metrics.

### 4.4 UR Fall Detection Dataset (URFD) — End-to-End System Testing

- **Source:** [UR Fall Detection Dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html).
- **Role in this project:** RGB video sequences are used to test the complete home-safety pipeline. URFD is not used to train the YOLO or ST-GCN models.
- **Dataset contents:** 70 sequences in total, comprising 30 fall sequences and 40 activities-of-daily-living (ADL) sequences. The dataset provides Kinect RGB/depth data, synchronization information, and accelerometer recordings.
- **Published labels:** the official page also provides extracted depth-feature CSV files with frame-level posture labels: `-1` means the person is not lying, `1` means the person is lying on the ground, and `0` denotes a transitional falling pose. These are posture labels for the extracted depth features, not object-detection bounding boxes.

The current project uses the RGB videos as inputs to its video pipeline; it does not use the depth maps or accelerometer signals as model inputs. The URFD labels are not used to train the project models.

### Dataset and Evaluation Notes

- **Training:** SAFER-Activities is used for ST-GCN action recognition; Indoor elder objection (Roboflow Universe, Version 3) is used for YOLO hazard detection.
- **System testing:** both ViCaS and URFD provide videos for end-to-end testing of the integrated pipeline.
- The ST-GCN test metrics describe the held-out SAFER-Activities test split. The ViCaS and URFD videos are used for system-level video testing; no separate quantitative benchmark score on these two datasets is reported here.
- Original datasets and input videos are not redistributed in this repository. Users must obtain them from their respective official sources and follow the original terms of use.

## 5. Skeleton Representation and ST-GCN

### Skeleton Dataset Construction

The skeleton-building notebook creates sliding-window samples with the following settings:

| Setting | Value |
|---|---:|
| Window length | 30 frames |
| Window stride | 15 frames |
| Joints | 13 |
| Intermediate feature channels | 10 |
| Macro action classes | 15 |
| Observed fine action classes | 34 |
| Confidence threshold used during feature construction | 0.10 |

The 13-joint layout consists of one head joint, both shoulders, elbows, wrists, hips, knees, and ankles. The five COCO facial keypoints are combined into one confidence-weighted head joint. Each 30-frame window receives its action label from the mode of the central five frame labels (window offsets 13–17); ties are excluded. Windows with a `no_label` target are excluded, while unlabelled frames inside an otherwise valid window are retained to preserve temporal continuity.

The intermediate feature representation contains:

- `pos_2d`: 2D joint position (2 channels)
- `vel_2d`: frame-to-frame 2D displacement (2 channels)
- `pos_3d`: hip-relative 3D joint position (3 channels)
- `vel_3d`: frame-to-frame 3D displacement (3 channels)

The 3D keypoints are based on MotionAGFormer output in Human3.6M joint order. The stored 3D coordinates are hip-relative model outputs, not world-coordinate measurements. The velocity features are per-frame coordinate differences, not physical velocities in metres per second.

### Input Used by the Final ST-GCN

Although the preprocessing stage stores a 10-channel representation, the final ST-GCN experiment uses **only the first four channels**:

`x`, `y`, `dx`, `dy` — normalized 2D joint position and frame-to-frame 2D displacement.

The final classifier therefore uses 2D skeleton features, with an input sequence shaped as `(C, T, V) = (4, 30, 13)`.

### Action Classes

The final ST-GCN model predicts these 15 macro classes:

`stand`, `stand_activity`, `walk`, `sit`, `sit_activity`, `sitting_down`, `getting_up`, `bend`, `unstable`, `fall`, `lie_down`, `lying_down`, `reach`, `run`, `jump`.

The preprocessing notebook also retains 34 observed fine-label classes, but the final reported ST-GCN experiment is the 15-class macro-label task.

### Data Splitting

- The official SAFER-Activities train/test split is retained.
- A validation split is created from the official training data using subject-wise grouping (`GroupShuffleSplit`, validation ratio 0.25, seed 42).
- Samples crossing the independently processed 3D-clip boundaries are excluded from the final training/evaluation samples in the data-preparation notebook.
- The official test subjects are kept separate from the training/validation subjects.

## 6. Repository Structure

```text
CV_Group8/
├── README.md
├── requirements.txt                 # Add / maintain the Python dependencies here
├── .gitignore                       # Recommended: exclude local data and cache files
│
├── notebooks/
│   ├── 01_download_dataset.ipynb
│   ├── 02_build_skeleton_dataset.ipynb
│   ├── 03_prepare_training_data.ipynb
│   ├── 04_train_stgcn.ipynb
│   └── 05_home_safety_demo.ipynb
│
├── weights/
│   ├── ST-GCN/
│   │   ├── best_model.pt
│   │   ├── last_model.pt
│   │   └── config.json
│   ├── Yolo_hazards_detection/
│   │   └── best.pt
│   └── Yolo_pose11n/
│       └── yolo11n-pose.pt
│
├── results/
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
└── demo/
    ├── video1/
    │   ├── visualization.mp4
    │   └── sample frames (.jpg)
    └── video2/
        ├── visualization.mp4
        └── sample frames (.jpg)
```

## 7. Experimental Results

### ST-GCN — 15-class Macro Action Recognition

The following metrics are taken from the included `results/ST-GCN/test_metrics.csv` file.

| Metric | Test result |
|---|---:|
| Accuracy | **85.94%** |
| Macro Precision | 73.73% |
| Macro Recall | 79.51% |
| Macro F1-score | **75.46%** |
| Weighted F1-score | 86.01% |

Training configuration recorded in `weights/ST-GCN/config.json`:

| Setting | Value |
|---|---:|
| Training windows | 151,940 |
| Validation windows | 39,264 |
| Test windows | 56,000 |
| Batch size | 256 |
| Maximum epochs | 30 |
| Early-stopping patience | 8 |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Random seed | 42 |
| Loss | Weighted cross-entropy |
| Data augmentation | Left/right mirroring |

The best validation Macro-F1 in the included training history was obtained at **Epoch 13** (approximately 73.10%). The final test metrics above were evaluated using the best checkpoint.

### Hazard Detector — YOLO

The values below are the saved YOLO evaluation results included with this project. The training data source is Indoor elder objection (Roboflow Universe, Version 3).

| Split | Precision | Recall | mAP@50 | mAP@50:95 |
|---|---:|---:|---:|---:|
| Validation | 55.63% | 51.20% | 53.87% | 29.82% |
| Test | 59.22% | 47.51% | 48.94% | 26.77% |

The recorded YOLO training run was configured for 50 epochs. Precision and recall are reported at the operating point selected from the Ultralytics F1-confidence curve; mAP is calculated across confidence thresholds. The confusion matrices use a separate confidence setting, so their operating point should not be interpreted as the same one used for the reported precision/recall values.

### Result Files

- ST-GCN training curves: [`results/ST-GCN/training_curves.png`](results/ST-GCN/training_curves.png)
- ST-GCN test confusion matrix: [`results/ST-GCN/test_confusion_matrix.png`](results/ST-GCN/test_confusion_matrix.png)
- ST-GCN per-class test metrics: [`results/ST-GCN/test_per_class.csv`](results/ST-GCN/test_per_class.csv)
- YOLO training curves: [`results/Yolo_hazards_detection/results.png`](results/Yolo_hazards_detection/results.png)
- YOLO test confusion matrix: [`results/Yolo_hazards_detection/test_confusion_matrix.png`](results/Yolo_hazards_detection/test_confusion_matrix.png)

> **Dataset Provenance Notice:** The dataset paths recorded in `weights/Yolo_hazards_detection/metrics.txt` are incorrect. The PHELE references in that file do not represent the actual training dataset. The YOLO model was trained using Roboflow Universe — Indoor elder objection (Version 3). Please refer to Section 4.2 for the corrected dataset information.
## 8. Demo Results

The repository includes two rendered sample videos generated during end-to-end testing with videos from the ViCaS and UR Fall Detection datasets:

- [Demo Video 1](demo/video1/visualization.mp4)
- [Demo Video 2](demo/video2/visualization.mp4)

Sample frames:

![Demo 1 sample frame](demo/video1/1.168.jpg)

![Demo 2 sample frame](demo/video2/5.733.jpg)

The demo notebook exports an annotated MP4, a per-frame CSV log, and screenshots for newly triggered warning/danger events. The generated output directory is configured as `demo_results/mode1|mode2/<video_name>/` in the notebook. The input video is not overwritten.

## 9. Installation

The notebooks were developed and tested in a Windows environment with CUDA-enabled PyTorch. The recorded ST-GCN training notebook reports:

- PyTorch: `2.11.0+cu128`
- CUDA: `12.8`
- GPU: `NVIDIA GeForce RTX 3060`

Create and activate a Python environment, then install a PyTorch build compatible with the local operating system and CUDA driver. Install PyTorch separately using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

Install the remaining packages used by the notebooks:

```bash
pip install numpy pandas tqdm scikit-learn matplotlib huggingface-hub opencv-python ultralytics imageio-ffmpeg ipython ipykernel jupyterlab
```

If a `requirements.txt` is maintained in the repository, the non-PyTorch dependencies can instead be installed with:

```bash
pip install -r requirements.txt
```

## 10. Usage

Run the notebooks in the following order when rebuilding the skeleton action-recognition dataset and training the ST-GCN model:

| Order | Notebook | Purpose | Main output |
|---:|---|---|---|
| 1 | `01_download_dataset.ipynb` | Download SAFER-Activities files from Hugging Face and extract the keypoint archive. | `SAFER-Activities/` |
| 2 | `02_build_skeleton_dataset.ipynb` | Build per-video skeleton features, sliding windows, labels, split indexes, and a manifest. | `processed_30f_13j_dual/` |
| 3 | `03_prepare_training_data.ipynb` | Pack windows into arrays and generate subject-wise train/validation indexes. | `processed_windows/` |
| 4 | `04_train_stgcn.ipynb` | Train and evaluate the 15-class ST-GCN model. | Model checkpoints and training/evaluation results. |
| 5 | `05_home_safety_demo.ipynb` | Load the trained models and process an input video in Mode 1 or Mode 2. | Annotated video, CSV log, and event screenshots. |

### Dataset Download

The first notebook uses `huggingface_hub.snapshot_download` to download the required files from `SAFER-Activities/SAFER-Activities`. Run its cells to download and extract the keypoint archive. The original dataset is not stored in this GitHub repository.

The other datasets must be obtained separately:

- **YOLO training:** download/export **Indoor elder objection, Version 3** from [Roboflow Universe](https://universe.roboflow.com/search?q=Indoor%20elder%20objection) in a YOLO-compatible object-detection format. Keep the exported images, bounding-box label files, and `data.yaml` together, then update the dataset paths used by your training setup.
- **ViCaS system testing:** obtain the required test videos through the [official ViCaS project](https://ali2500.github.io/vicas-project/) and follow its research-use terms. The project uses the videos as input; ViCaS captions and segmentation masks are not required by the current inference pipeline.
- **URFD system testing:** download the RGB sequences from the [official UR Fall Detection Dataset page](https://fenix.ur.edu.pl/~mkepski/ds/uf.html). The current pipeline reads RGB video and does not require URFD depth maps or accelerometer files.

### Before Running the Notebooks

The notebooks were developed with local Windows paths. Some cells contain machine-specific paths such as `E:\CV_Final` and `E:\CV_Final\SAFER-Activities`. These paths must be changed to match the local directory before running the relevant notebooks.

For the demo notebook, verify the paths for all three model files:

- Hazard detector: `weights/Yolo_hazards_detection/best.pt`
- Pose model: `weights/Yolo_pose11n/yolo11n-pose.pt`
- ST-GCN: `weights/ST-GCN/best_model.pt`

Also set `VIDEO_PATH` to a local input video. The sample rendered videos in `demo/` are outputs and cannot be used as the original input unless that is specifically intended.

The skeleton-building notebook loads a large pickle file into memory. Ensure sufficient RAM is available, and only load trusted pickle files.

## 11. Limitations

- The supplied demo performs offline video processing and is not a real-time deployment.
- Mode 1 uses 2D pixel distance to hazard bounding boxes; the threshold is resolution-dependent and is not a physical distance measurement.
- Mode 2 relies on action-classification predictions and hand-designed risk mappings. These mappings are demonstration heuristics and have not been clinically validated.
- Person association may fail during long occlusions or close interactions. Short-gap interpolation is an estimate, not an observed pose.
- The original SAFER-Activities, Indoor elder objection, ViCaS, and URFD datasets and input videos are not included in this repository.
- Reproducing the exact results requires the corresponding dataset versions, model weights, dependency versions, and local path configuration.

## 12. Third-party Data, Models, and License

SAFER-Activities, Indoor elder objection (Roboflow Universe), ViCaS, URFD, YOLO pretrained weights, and other third-party resources remain subject to their respective licenses and usage terms. Please obtain and use them according to their original terms. The ViCaS project specifies research use and prohibits commercial use. The URFD page specifies non-commercial academic use under CC BY-NC-SA 4.0; contact the dataset authors for commercial use.

No separate project-level `LICENSE` file is included in this repository at present. The absence of a project license should not be interpreted as granting additional rights to third-party datasets or model weights.
