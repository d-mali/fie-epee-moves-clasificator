# Installation

## Requirements

- Windows 10/11 (Linux works too, adjust the activation command)
- Python **3.12** (developed on 3.12.2)
- NVIDIA GPU with a CUDA 12.6 compatible driver (recommended for training; CPU works but is slow)
- Git

## 1. Clone

```bash
git clone https://github.com/d-mali/fie-epee-moves-clasificator.git
cd fie-epee-moves-clasificator
```

## 2. Create a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS
python -m pip install --upgrade pip
```

## 3. Install PyTorch (CUDA 12.6)

```bash
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
```

CPU only: drop `--index-url ...` and install `torch torchvision torchaudio` from PyPI.

Check the GPU is visible:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 4. Install the remaining dependencies

```bash
pip install -r requirements.txt
```

## 5. Register the Jupyter kernel

The training and data collection steps live in `notebooks/`.

```bash
python -m ipykernel install --user --name fie-epee --display-name "fie-epee (.venv)"
```

Open the notebooks in VS Code or Jupyter and select the `fie-epee (.venv)` kernel.

## Project layout

| Path | In git | Contents |
|---|---|---|
| `src/` | yes | Pose extraction (MediaPipe / YOLOv8-pose), tip tracking, data combining tools |
| `notebooks/` | yes | Clip cutting, keypoint collection, tip detector training, ProtoNet / RelationNet classifiers |
| `notebooks/yolov8m-pose.pt` | yes | YOLOv8m-pose weights |
| `dataset/classification/` | yes | Classification dataset (MediaPipe keypoints) |
| `dataset/processed_vYolo/classification/` | yes | Classification dataset (YOLOv8-pose keypoints) |
| `dataset/raw_videos/`, `dataset/original/`, `dataset/processed/` | **no** | Source competition clips and intermediate processed data |
| `dataset/images/`, `dataset/labels/`, `dataset/tip_training/` | **no** | Sword tip detection training data |
| `models/` | **no** | Trained classifier weights and evaluation outputs |
| `runs/` | **no** | Ultralytics training runs (tip detector) |
| `configs/`, `docs/` | **no** | Local configs and documents |

Folders marked **no** are gitignored. To retrain from scratch, recreate them by running the
notebooks in order: `video_image_cut` → `collect_move_points_batch` → `train_tip_detect` →
`train_classifier_*`. The committed `dataset/classification` and
`dataset/processed_vYolo/classification` data are enough to train the classifiers directly.
