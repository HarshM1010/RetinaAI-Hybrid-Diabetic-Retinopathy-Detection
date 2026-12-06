# RetinaAI — Hybrid Diabetic Retinopathy Detection

An explainable hybrid deep learning framework for diabetic retinopathy detection and five-class severity classification using GoogleNet, ResNet-50, Adaptive Particle Swarm Optimization (APSO), and Support Vector Machines (SVM).

**Python | PyTorch | Scikit-learn | OpenCV | Streamlit | Explainable AI**

> Academic research prototype. Not intended for clinical diagnosis or treatment decisions.

## Overview

RetinaAI is a final-year research project that investigates hybrid convolutional neural networks and feature optimization for automated retinal fundus image classification.

The application integrates two independently developed hybrid models:

- **V3 — Research-aligned model:** Frozen pretrained GoogleNet and ResNet-50 with APSO-based feature selection.
- **V6 — Enhanced model:** Fine-tuned GoogleNet and ResNet-50 with APSO-based feature selection and RBF SVM classification.

V6 is the primary prediction model, while V3 serves as a research comparison baseline.

## Key Features

- Five-class diabetic retinopathy severity classification.
- Binary DR detection and moderate-or-worse severity assessment.
- Hybrid CNN feature extraction.
- Adaptive Particle Swarm Optimization.
- RBF SVM classification.
- Side-by-side model comparison.
- Occlusion sensitivity-based explainability.
- Interactive performance analytics.
- Downloadable PDF analysis reports.
- CSV comparison exports.
- Retinal image demonstration gallery.
- Local CPU inference.

## System Architecture

```mermaid
flowchart TD
    A[Retinal Fundus Image] --> B[Morphological Preprocessing]
    B --> C[GoogleNet]
    B --> D[ResNet-50]
    C --> E[Hybrid Feature Fusion]
    D --> E
    E --> F[2000 Features]
    F --> G[APSO Feature Selection]
    G --> H[StandardScaler]
    H --> I[RBF SVM Classifier]
    I --> J[Five-Class Prediction]
    J --> K[Occlusion Sensitivity]
    J --> L[Streamlit Dashboard]
    K --> L
```

## Dataset

The project uses the APTOS 2019 Blindness Detection dataset.

| Dataset partition | Images |
|---|---:|
| Training | 2196 |
| Validation | 733 |
| Testing | 733 |
| Total | 3662 |

Class labels:

| Grade | Severity |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

Dataset: https://www.kaggle.com/c/aptos2019-blindness-detection

## Experimental Results

### Final Test Performance

| Metric | V3 Frozen Hybrid | V6 Fine-tuned Hybrid |
|---|---:|---:|
| Accuracy | 77.76% | 80.08% |
| Macro F1-score | 60.08% | 64.10% |
| Macro Precision | 61.27% | 66.83% |
| Macro Recall | 59.71% | 62.37% |
| Quadratic Weighted Kappa | 0.8296 | 0.8388 |
| Selected Features | 976 | 1001 |
| Feature Reduction | 51.20% | 49.95% |

Both models were evaluated on the same 733-image test partition.

### V6 Binary Classification

| Task | Accuracy |
|---|---:|
| Any DR vs No DR | 95.77% |
| Moderate-or-worse vs lower grades | 92.22% |

The moderate-or-worse task is a severity-based threshold and does not incorporate diabetic macular edema assessment.

### APSO Ablation Study

| Model | Features | Test Accuracy | Macro F1 | QWK |
|---|---:|---:|---:|---:|
| V6 Without APSO | 2000 | 80.08% | 63.98% | 0.8460 |
| V6 With APSO | 1001 | 80.08% | 64.10% | 0.8388 |

APSO reduced the feature dimensionality by 49.95% while retaining the same test accuracy. Macro F1 improved slightly, while quadratic weighted kappa declined.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Machine Learning | Scikit-learn |
| Image Processing | OpenCV, Pillow |
| Optimization | Adaptive Particle Swarm Optimization |
| Explainability | Occlusion Sensitivity |
| Frontend | Streamlit, CSS |
| Visualization | Plotly, Matplotlib |
| Report Generation | ReportLab |
| Software Testing | Pytest |

## Installation

Clone the repository and navigate to the project directory:

```bash
git clone <repository-url>
cd RetinaAI-Hybrid-Diabetic-Retinopathy-Detection
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Retrieve the trained model artifacts using Git LFS, where applicable:

```bash
git lfs pull
```

Ensure the required V3 and V6 model files are present in their expected directories.

## Running the Application

```bash
python -m streamlit run app.py
```

Open:

http://localhost:8501

## Model Verification

```bash
python check_deployment.py
python check_v3.py
python verify_v3_inference.py
python test_dual_models.py
```

## Testing and Benchmarking

Install development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run automated tests:

```bash
python -m pytest tests -v
```

Run inference and explainability benchmarks:

```bash
python benchmark_inference.py
python benchmark_xai.py
```

## Explainable AI

RetinaAI implements two occlusion sensitivity methods:

1. Standard occlusion sensitivity using constant replacement patches.
2. Foreground-restricted occlusion sensitivity using blurred replacement patches.

The resulting maps visualize model sensitivity to image perturbations. They do not constitute validated lesion segmentation or localization.

SVM decision scores are not calibrated probabilities.

## Research Paper

This project is inspired by:

*A Lesion-Based Diabetic Retinopathy Detection Through Hybrid Deep Learning Model*, IEEE Access, 2024.

DOI: https://doi.org/10.1109/ACCESS.2024.3373467

The implementation is a research-inspired adaptation rather than an exact reproduction. It uses APTOS 2019, torchvision CNN architectures, and an independently implemented optimization and classification pipeline.

## Limitations

- External clinical validation has not been performed.
- Patient-level separation could not be verified.
- Mild and advanced disease severity classes remain challenging.
- Model accuracy may not generalize to other datasets or clinical environments.
- Poor-quality and non-fundus images may produce unreliable predictions.
- Explanation maps do not establish actual lesion locations.
- Statistical superiority between model versions has not been established.

## Author

**Harsh Mane**

**Dept: Electronics and Telecommunication Engineering**

Final-Year B.Tech Research Project

IIIT Bhubaneswar

## Disclaimer

RetinaAI is intended exclusively for academic research and educational demonstrations. It is not a medical device and must not be used as a substitute for professional ophthalmological assessment.
