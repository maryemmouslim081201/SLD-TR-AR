# SLD-TR-AR: Real-Time Arabic and Turkish Sign Language Alphabet Recognition

This repository contains the code and result files for the paper:

> M. Mouslim and S. Serttas, "Real-Time Arabic and Turkish Sign Language Alphabet Recognition Using a CNN–LSTM Framework for Inclusive Communication Systems," *El-Cezeri Journal of Science and Engineering* (under review).

The same CNN–LSTM network is trained separately on a static Arabic Sign Language (ArSL) alphabet dataset (32 classes) and a static Turkish Sign Language (TSL) alphabet dataset (26 classes: 23 letters plus `del`, `nothing` and `space`). A webcam-based engine then runs the trained model in real time, with temporal smoothing and a confidence/margin gate that rejects uncertain frames.

## Results

Hold-out validation split (20% of each class; 10,797 Arabic and 23,880 Turkish validation images):

| Dataset | Accuracy | Balanced acc. | Cohen's κ | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|
| Arabic (ArSL) | 95.65% | 95.76% | 0.9551 | 95.70% | 95.63% |
| Turkish (TSL) | 99.69% | 99.62% | 0.9968 | 99.62% | 99.69% |

The full outputs for each language are in `Results/<language>_data_Q1_Final_Report/`:

| File | Content |
|---|---|
| `metrics_summary.txt` | Overall metrics in the table above |
| `classification_report.csv` | Per-class precision, recall and F1 |
| `roc_auc_scores.csv` | Per-class, micro and macro ROC-AUC |
| `top_confusions.txt` | Most frequent misclassifications |
| `01_curves.png` | Training and validation accuracy/loss |
| `02_cm.png` | Confusion matrix (absolute counts) |
| `03_roc.png` | Micro and macro ROC curves |
| `04_bars.png` | Per-class precision/recall/F1 |
| `05_conf.png` | Confidence histogram |
| `realtime_log_<language>_data.csv` | Frame log from the webcam session |
| `realtime_confusions_summary.csv`, `07_realtime_analytics_final.png` | Real-time decision space and top-2 competitors |

## Repository layout

```
SLD-TR-AR/
├── scripts/
│   ├── train.py                         # trains the CNN–LSTM model
│   └── evaluate.py                      # metrics, confusion matrix, ROC, plots
├── test_realtime.py                     # webcam recognition engine
├── Real-time Performance Analyzer.py    # analysis of the real-time log
├── Results/                             # outputs reported in the paper
└── requirements.txt
```

`Data/` and `Models/` are not tracked (see `.gitignore`). You create them locally as described below.

## Setup

Tested with Python 3.10 and TensorFlow 2.15.

```bash
git clone https://github.com/maryemmouslim081201/SLD-TR-AR.git
cd SLD-TR-AR
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The image data are public and are not redistributed here:

- **Arabic (ArSL2018):** 54,049 grayscale 64 × 64 images, 32 classes. G. Latif et al., *Data in Brief*, 23, 103777, 2019. Download: https://data.mendeley.com/datasets/y7pckrw6z2/1
- **Turkish (Tr Sign Language Dataset):** the copy used in this study has 119,400 RGB images in 26 classes (23 letters with 4,800 images each, plus `del`, `nothing` and `space` with 3,000 images each). Download: https://www.kaggle.com/datasets/berkaykocaoglu/tr-sign-language

We downloaded both datasets from Kaggle, as attached to these public notebooks: [Arabic](https://www.kaggle.com/code/gannayasser/mobilenet-arabic-sign-language-magic) and [Turkish](https://www.kaggle.com/code/davinsthomas/turkish-sl-cnn-adaptive).

Arrange them with one folder per class:

```
Data/
├── arabic_data/
│   ├── ain/
│   ├── al/
│   └── ...          # 32 class folders
└── turkish_data/
    ├── A/
    ├── B/
    └── ...          # 26 class folders (23 letters + del, nothing, space)
```

Grayscale Arabic images are loaded as three-channel input by the data generator, so both models share the same 64 × 64 × 3 input layer.

## Pretrained models

The trained models used for the reported results are attached to the GitHub release **v1.0**:
https://github.com/maryemmouslim081201/SLD-TR-AR/releases

Download `SLD-TR-AR_trained_models_v1.0.zip` and unzip it in the repository root. This creates `Models/` with both `.h5` models, their class lists and training histories, so you can run `test_realtime.py` without retraining.

## Usage

Run every command from the repository root, because the scripts use relative paths (`Data/`, `Models/`, `Results/`). Each script has a `DATA_TYPE` variable near the top; set it to `'arabic_data'` or `'turkish_data'` before running.

**1. Train**

```bash
python scripts/train.py
```

This saves `Models/<DATA_TYPE>_model.h5`, the class list and the training history.

**2. Evaluate**

```bash
python scripts/evaluate.py
```

This writes all metrics and figures to `Results/<DATA_TYPE>_Q1_Final_Report/`.

**3. Real-time recognition (webcam)**

```bash
python test_realtime.py
```

Place your hand inside the box on screen. A letter is shown only when the averaged confidence and the top-1/top-2 margin pass the thresholds (Arabic: 0.72 / 0.12, Turkish: 0.75 / 0.15); otherwise the engine shows "Searching...". Press `q` to quit. Frames are logged to the results folder.

**4. Analyze the real-time session**

```bash
python "Real-time Performance Analyzer.py"
```

## Model summary

| Stage | Details |
|---|---|
| Input | 64 × 64 × 3 RGB, rescaled to [0, 1] |
| CNN | 3 blocks of Conv2D (32/64/128, 3 × 3) + BatchNorm + ReLU + MaxPool, L2 = 0.001 |
| Reshape | 8 × 8 × 128 → sequence of 64 vectors (128-d) |
| LSTM | 128 units, dropout 0.25 |
| Head | Dense 256 (ReLU, L2) + BatchNorm + Dropout 0.5 + Softmax |
| Training | Adam, cross-entropy with label smoothing 0.1, batch 128, up to 50 epochs, ReduceLROnPlateau, EarlyStopping (patience 7) |
| Augmentation | rotation ±20°, shift 20%, shear 0.15, zoom 0.2, brightness 0.8–1.2, no horizontal flip |

## Citation

If you use this code, please cite the paper above. The citation will be updated with volume and page numbers after publication.

## Contact

Maryem Mouslim — marie88ouslim@gmail.com
Department of Computer Engineering, Kütahya Dumlupınar University, Türkiye
