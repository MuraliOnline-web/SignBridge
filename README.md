<div align="center">
  
<!-- SignBridge Logo -->
<img src="docs/assets/logo.png" alt="SignBridge Logo" width="200"/>

# SignBridge
**AI-Powered Dual Sign Language Detection & Translation System**

[![Python 3.11.9](https://img.shields.io/badge/Python-3.11.9-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![PyTorch 2.3.1](https://img.shields.io/badge/PyTorch-2.3.1-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: ASL Training Phase Complete](https://img.shields.io/badge/Status-ASL%20Models%20Complete-brightgreen.svg)]()
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows-0078D6.svg?logo=windows)]()
[![Version](https://img.shields.io/badge/Version-1.0.0-blueviolet.svg)]()

</div>

---

> [!NOTE]
> This repository is actively under development as a Final Year B.Tech Machine Learning Project. The static sign classification models (**MobileNetV3**, **EfficientNet-B0**, and **ResNet50**) for the ASL Alphabet dataset have successfully completed their training, evaluation, and experiment tracking cycles.

---

## Table of Contents
- [1. Project Overview & Target Application Flow](#1-project-overview--target-application-flow)
- [2. System Architecture & ML Pipeline](#2-system-architecture--ml-pipeline)
- [3. Datasets Overview](#3-datasets-overview)
- [4. Experiment Management Infrastructure](#4-experiment-management-infrastructure)
- [5. Model Comparison & Experimental Results](#5-model-comparison--experimental-results)
- [6. ResNet50 Experiment Details](#6-resnet50-experiment-details)
- [7. Post-Training Reporting Repair](#7-post-training-reporting-repair)
- [8. Folder Structure](#8-folder-structure)
- [9. Technology Stack](#9-technology-stack)
- [10. Installation & Quick Start](#10-installation--quick-start)
- [11. Current Project Status](#11-current-project-status)
- [12. License & Author](#12-license--author)

---

## 1. Project Overview & Target Application Flow

**SignBridge** is an AI-driven Machine Learning system designed to bridge the communication gap between the Deaf/Hard-of-Hearing community and the general public. It translates sign language gestures into text and audible speech in real time.

### Intended End-to-End Application Architecture

```
  ┌─────────────────────────────────────────────────────────────┐
  │                   User Opens SignBridge                     │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │            Selects Preferred Sign Language                  │
  │        (e.g., ASL Alphabet / ISL / Dynamic Signs)           │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │        Provides Gestures via Webcam / Video Input           │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │          SignBridge Recognizes Gesture (ML Model)           │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │           Output Converted to Real-Time Text                │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │           Optional Text-to-Speech (TTS) Output              │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │    User Customization Controls (Language / Audio Settings)   │
  └─────────────────────────────────────────────────────────────┘
```

---

## 2. System Architecture & ML Pipeline

The static-sign classification pipeline operates through a modular end-to-end process:

```mermaid
graph TD
    A[Raw Dataset] --> B[Validation & Preprocessing]
    B --> C[Train / Val / Test Split]
    C --> D[Image Augmentations]
    D --> E[Model Training Loop]
    E --> F[Validation Evaluation]
    F --> G[Checkpointing & Best Model Selection]
    G --> H[Test Evaluation on Holdout Set]
    H --> I[Automated Summary & Metric Reporting]

    style A fill:#e1f5fe,stroke:#03a9f4,stroke-width:2px
    style I fill:#e8f5e9,stroke:#4caf50,stroke-width:2px
```

### Core Infrastructure Components
- **PyTorch 2.3.1 & Python 3.11.9**: Baseline machine learning and deep learning execution environment.
- **`ModelFactory`**: Decoupled factory pattern instantiating model backbones (`resnet50`, `mobilenetv3`, `efficientnet`).
- **`ExperimentManager`**: Manages isolated experiment directories (`saved_models/static/<model_name>/run_YYYYMMDD_HHMMSS/`) to prevent weight collisions.
- **`TrainingReporter` & `ExperimentRegistry`**: Automated reporting engine logging metrics to `training_summary.csv` and central `experiment_registry.csv`/`.md`.
- **TensorBoard**: Live monitoring of scalar metrics (loss, accuracy, learning rate).
- **Checkpoint Safety**: Built-in verification preventing incompatible model architectures from loading mismatched checkpoints.

---

## 3. Datasets Overview

The project accommodates four distinct sign language datasets across static and dynamic sign modalities:

| Dataset | Type | Classes / Target | Current Status in Pipeline |
|---------|------|------------------|----------------------------|
| **ASL Alphabet** | Static RGB Images | 29 Classes (A-Z, del, space, nothing) | **CURRENTLY TRAINED** (Phase 3.2 – Phase 3.4 Complete) |
| **ISL Alphabet** | Static RGB Images | 26 Classes (A-Z) | **NOT YET TRAINED IN CURRENT PIPELINE** |
| **ISL-CSLTR** | Video Sequences | Continuous Sentence Translation | **NOT YET TRAINED IN CURRENT PIPELINE** |
| **WLASL** | Video Sequences | ~2000 Dynamic Sign Words | **NOT YET TRAINED IN CURRENT PIPELINE** |

---

## 4. Experiment Management Infrastructure

### Single Source of Truth Configuration
The field `model.name` in `configs/training.yaml` serves as the **Single Source of Truth** for the entire framework. All paths, TensorBoard logs, history CSVs, metric JSONs, and evaluation reports are dynamically derived from `model.name` and timestamped run IDs.

### Experiment Directory Isolation
Every training run creates an isolated, timestamped experiment directory:
```
saved_models/
└── static/
    └── ResNet50/
        └── run_20260804_225243/       ← Isolated experiment directory
            ├── best_model.pth         ← Optimal validation checkpoint
            ├── last_model.pth         ← Last epoch checkpoint
            ├── metrics.json           ← Final evaluation metrics
            ├── history.csv            ← Epoch-by-epoch training log
            ├── training_config.yaml   ← Frozen configuration snapshot
            └── tensorboard/           ← TensorBoard event files
```

- **No Overwriting**: Checkpoints and metrics from previous runs are strictly preserved.
- **Scoped Resume**: Resumption logic operates only within the explicitly targeted experiment directory.
- **Config Snapshots**: Every experiment directory stores a copy of `training_config.yaml` for full experiment reproducibility.
- **Checkpoint Safety**: Prevents incompatible architectures from accidentally loading one another's checkpoint files.

---

## 5. Model Comparison & Experimental Results

All three static classification architectures have completed their training and evaluation cycles on the ASL Alphabet dataset. Below are the verified metrics retrieved directly from project experiment logs ([`outputs/reports/training_summary.csv`](file:///outputs/reports/training_summary.csv) and [`outputs/reports/experiment_registry.csv`](file:///outputs/reports/experiment_registry.csv)):

| Model | Dataset | Epochs Completed | Best Epoch | Best Val Acc | Test Acc | Precision | Recall | F1 Score | Training Time | Total Parameters | Hardware Device |
|-------|---------|-----------------:|-----------:|-------------:|---------:|----------:|-------:|-------:|--------------:|-----------------:|─────────────────|
| **MobileNetV3 (Small)** | ASL Alphabet | 14 (Early Stopped) | 9 | 99.99% | 99.94% | 99.94% | 99.94% | 99.94% | ~14.0h | 1,547,581 | CPU |
| **EfficientNet-B0** | ASL Alphabet | 20 | 1 | 100.00% | 3.32%* | 4.34% | 3.32% | 0.29% | 108.41h | 4,044,697 | CPU |
| **ResNet50** | ASL Alphabet | 35 | 23 | 100.00% | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **93.29h** | 23,567,453 | CPU |

*\*Note for EfficientNet-B0: EfficientNet-B0 achieved 100.00% validation accuracy, but the evaluated best_model.pth from the earlier contaminated fast-dev checkpoint produced 3.32% test accuracy. The checkpoint contamination issue was subsequently identified and resolved. ResNet50 achieved flawless convergence across all metrics.\*

---

## 6. ResNet50 Experiment Details

The **ResNet50** model represents the highest-performing static sign language classifier in the project:

- **Experiment ID**: `run_20260804_225243`
- **Experiment Directory**: `saved_models/static/ResNet50/run_20260804_225243`
- **Architecture**: `ResNet50` (23,567,453 total parameters)
- **Dataset**: ASL Alphabet (29 Classes, 224x224 input resolution)
- **Epochs Configured**: 35
- **Epochs Completed**: 35
- **Best Epoch**: 23
- **Best Validation Accuracy**: `100.00%`
- **Test Accuracy**: `100.00%`
- **Precision**: `100.00%`
- **Recall**: `100.00%`
- **F1 Score**: `100.00%`
- **Training Time**: `93.29 hours`
- **Device**: `CPU` (CPU-only execution)
- **Checkpoint Files**: `best_model.pth` and `last_model.pth` (~283.2 MB per checkpoint)

---

## 7. Post-Training Reporting Repair

Following the completion of the ResNet50 training run, the post-training reporting system underwent infrastructure hardening to prevent schema drift:

- **Issue Resolved**: A CSV header/row field count mismatch occurred when new metadata columns were appended to `training_summary.csv`.
- **Infrastructure Fixes**:
  - `TrainingReporter` and `ExperimentRegistry` now run automated schema migration (`_migrate_csv_schema`) and strict field count validation (`_validate_csv`) before any file read or Markdown rendering.
  - Older 32-column CSV files are transparently expanded to the canonical 34-column schema, with missing fields backfilled as `N/A`.
  - Silently dropping or skipping data rows (`on_bad_lines='skip'`) was rejected in favor of strict, safe row validation (`SchemaValidationError`).
- **Verification**: Verified via `pytest tests/` (**30 unit tests passed cleanly**). The ResNet50 training run itself completed without error and its model weights and metrics remain fully intact.

---

## 8. Folder Structure

```text
SignBridge/
├── configs/               # YAML configurations (Single Source of Truth)
│   ├── dataset.yaml       # Dataset paths and augmentation settings
│   └── training.yaml      # Model selection, optimizer, and experiment settings
├── data/                  # Local dataset manifests and caches (Raw datasets excluded)
├── docs/                  # Project documentation and assets
├── outputs/               # Auto-generated reports and figures
│   ├── figures/           # Confusion matrices and learning curve plots
│   └── reports/           # CSV summaries and central experiment registries
├── saved_models/          # Model weights organized by task and experiment run
│   └── static/            # Static sign classification models
│       ├── EfficientNetB0/
│       ├── MobileNetV3/
│       └── ResNet50/      # Experiment runs (e.g. run_20260804_225243/)
├── scripts/               # Entrypoint execution scripts
│   ├── evaluate_best_model.py
│   ├── run_final_readiness_audit.py
│   └── train_resnet50.py
├── src/signbridge/        # Core clean architecture package
│   ├── data/              # Dataset loaders and transforms
│   ├── evaluation/        # Metrics, evaluation, and TrainingReporter
│   ├── models/            # Model architectures and ModelFactory
│   ├── training/          # Training loop, callbacks, loss, optimizers, ExperimentManager
│   └── utils/             # Config and file utilities
└── tests/                 # Comprehensive PyTest unit test suite
```

---

## 9. Technology Stack

| Category | Technology | Purpose |
|----------|------------|---------|
| **Core Language** | Python 3.11.9 | Core implementation |
| **Deep Learning** | PyTorch 2.3.1, Torchvision 0.18.1 | Neural network architectures & training |
| **Data Processing** | OpenCV, NumPy, Pandas | Image processing & matrix math |
| **Evaluation & Metrics** | Scikit-learn, Matplotlib, Seaborn | Classification reports & chart rendering |
| **Experiment Monitoring** | TensorBoard | Live scalar logging |
| **Testing** | PyTest 9.1.1 | Automated pipeline & reporter testing |

---

## 10. Installation & Quick Start

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/SignBridge.git
   cd SignBridge
   ```

2. **Set up virtual environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

4. **Run pipeline unit tests**:
   ```bash
   pytest tests/
   ```

5. **Run production readiness audit**:
   ```bash
   python scripts/run_final_readiness_audit.py
   ```

---

## 11. Current Project Status

- [x] Dataset preparation
- [x] Training infrastructure
- [x] Experiment isolation
- [x] Checkpoint safety
- [x] MobileNetV3 ASL training
- [x] EfficientNet-B0 ASL training
- [x] ResNet50 ASL training
- [x] ResNet50 final evaluation
- [x] Training reporting repair
- [x] Experiment registry
- [ ] Model comparison / final model selection
- [ ] Multi-dataset training pipeline
- [ ] ISL Alphabet training
- [ ] ISL-CSLTR training
- [ ] WLASL training
- [ ] Application integration
- [ ] Text-to-speech integration
- [ ] Final end-to-end testing

---

## 12. License & Author

**License**: MIT License. See `LICENSE` for details.  
**Author**: Final Year B.Tech Machine Learning Project Team  
**Project Repository**: [SignBridge GitHub](https://github.com/yourusername/SignBridge)
