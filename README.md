<div align="center">
  
<!-- Placeholder for Project Logo -->
<img src="docs/assets/logo.png" alt="SignBridge Logo" width="200"/>

# SignBridge
**AI-Powered Dual Sign Language Detection & Translation System**

[![Python 3.11.9](https://img.shields.io/badge/Python-3.11.9-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: Phase 3.2 Completed](https://img.shields.io/badge/Status-In%20Progress-yellow.svg)]()
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows-0078D6.svg?logo=windows)]()
[![Version](https://img.shields.io/badge/Version-1.0.0-blueviolet.svg)]()
[![Last Updated](https://img.shields.io/badge/Last%20Updated-July%202026-brightgreen.svg)]()
[![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)]()

</div>

---

> [!NOTE]
> This repository is actively under development as a Final Year B.Tech Machine Learning Project. The current focus is on building highly robust and optimized training pipelines.

---

## 2. Table of Contents
<details>
<summary>Click to expand</summary>

- [3. Project Overview](#3-project-overview)
- [4. Problem Statement](#4-problem-statement)
- [5. Motivation](#5-motivation)
- [6. Objectives](#6-objectives)
- [7. Key Features](#7-key-features)
- [8. Complete Folder Structure](#8-complete-folder-structure)
- [9. Technology Stack](#9-technology-stack)
- [10. System Architecture](#10-system-architecture)
- [11. Dataset Section](#11-dataset-section)
- [12. Data Pipeline](#12-data-pipeline)
- [13. Training Pipeline](#13-training-pipeline)
- [14. MobileNetV3 Experiment](#14-mobilenetv3-experiment)
- [15. Training Challenges](#15-training-challenges)
- [16. Performance Metrics](#16-performance-metrics)
- [17. Generated Reports](#17-generated-reports)
- [18. Repository Structure](#18-repository-structure)
- [19. Installation Guide](#19-installation-guide)
- [20. Usage](#20-usage)
- [21. Current Project Progress](#21-current-project-progress)
- [22. Project Timeline / Milestones](#22-project-timeline--milestones)
- [23. Roadmap](#23-roadmap)
- [24. Git Ignore Policy](#24-git-ignore-policy)
- [25. Contributing](#25-contributing)
- [26. License](#26-license)
- [27. Author](#27-author)

</details>

---

## 3. Project Overview
**SignBridge** is a comprehensive, production-quality Machine Learning initiative aimed at bridging the communication gap between the Deaf/Hard-of-Hearing community and the general public. It focuses on real-time dual sign language detection, currently targeting static sign language classification (such as the ASL Alphabet). 

---

## 4. Problem Statement
Communication for individuals relying on sign language is often severely limited when interacting with those who do not understand it. Existing digital translation tools primarily focus on spoken or written languages, leaving a critical accessibility void for sign languages.

---

## 5. Motivation
> "Empowering inclusivity through advanced Computer Vision."

To foster inclusivity and accessibility by leveraging advanced Deep Learning techniques. By building a robust, real-time sign language translation system, we aim to empower the Deaf and Hard-of-Hearing community, facilitating seamless, bidirectional communication.

---

## 6. Objectives
- 🎯 **Develop High-Accuracy Classifiers:** Train efficient deep learning models capable of accurately identifying static signs.
- ⚙️ **Implement Robust Data Pipelines:** Create scalable and efficient dataloaders that handle massive datasets without bottlenecks.
- ⚡ **Real-Time Inference:** (Upcoming) Deploy models optimized for real-time webcam inference on edge/consumer hardware.
- 🌍 **Dual Language Support:** Expand classification capabilities across both ASL (American Sign Language) and ISL (Indian Sign Language).

---

## 7. Key Features

### ✅ Completed Features
- **Project Structure:** Fully modularized and scalable clean architecture.
- **Dataset Pipeline:** Comprehensive dataset ingestion, validation, and processing.
- **Dataset Validation & Statistics:** Automated scripts to verify dataset integrity and generate distribution reports.
- **Dataset Visualization:** Tools for rendering and inspecting training samples.
- **Dataset Loader:** High-performance PyTorch DataLoader wrappers with customizable augmentations.
- **Static Model Training Pipeline:** Production-ready `train_static.py` pipeline.
- **Checkpoint Manager:** Saves optimal weights based on validation performance.
- **Resume Training from Checkpoint:** Recovers and resumes seamlessly from `last_model.pth`.
- **Early Stopping:** Halts training automatically to prevent overfitting based on validation loss.
- **Evaluation Pipeline:** Computes rigorous test-set metrics post-training.
- **Metrics Generation:** Generates comprehensive JSON metrics and classification reports.
- **TensorBoard Integration:** Real-time logging of losses, accuracies, and learning rates.
- **MobileNetV3 Training & Evaluation:** Fully trained, evaluated, and verified baseline model.
- **Automated Reporting:** Generates `training_report.md` alongside Confusion Matrices and Learning Curves.

### ⏳ Upcoming Features
- EfficientNet, ResNet50, BiLSTM, GRU, Transformer Models
- Inference Pipeline
- Realtime Webcam Prediction
- Full System Deployment

---

## 8. Complete Folder Structure

<details>
<summary>View Complete Folder Tree</summary>

```text
SignBridge/
|-- configs/               # YAML configuration files (Single source of truth)
|-- data/                  # Dataset caching and manifests (Raw datasets tracked outside)
|-- docs/                  # Markdown documentation files
|-- logs/                  # System logs and TensorBoard event files
|-- notebooks/             # Exploratory Data Analysis (EDA) Jupyter notebooks
|-- outputs/               # Auto-generated reports and figures
|   |-- figures/           # Confusion matrices and learning curves
|   |-- predictions/       # Batch inference results
|   `-- reports/           # CSV distributions and evaluation metrics
|-- saved_models/          # .pth model weight files
|   |-- checkpoints/       # Periodic epoch backups
|   |-- dynamic/           # Sequence model weights
|   `-- static/            # Image classification weights
|-- scripts/               # Entrypoint execution scripts
|-- src/signbridge/        # Core application source code
|   |-- data/              # Dataloaders, transformations, and manifest parsers
|   |-- evaluation/        # Metrics and model evaluator logic
|   |-- inference/         # Prediction engine
|   |-- logger/            # Application-wide logging configuration
|   |-- models/            # Neural network architectures
|   |-- training/          # Training loops, callbacks, losses, and optimizers
|   `-- utils/             # Helper utilities and config loaders
`-- tests/                 # Unit tests for the pipeline
```
</details>

*Every directory serves a singular, focused purpose enforcing clean architecture.*

---

## 9. Technology Stack

| Category | Technologies |
|----------|--------------|
| **Core** | Python 3.11.9, YAML |
| **Deep Learning** | PyTorch, Torchvision |
| **Data Processing** | OpenCV, NumPy, Pandas |
| **Evaluation & Plotting** | Scikit-learn, Matplotlib, Seaborn |
| **Monitoring** | TensorBoard |
| **Version Control** | Git, GitHub |

---

## 10. System Architecture

```mermaid
graph TD
    A[Datasets] --> B[Preprocessing]
    B --> C[Dataset Loader]
    C --> D[Training Loop]
    D --> E[Checkpoint Manager]
    E --> F[Evaluation]
    F --> G[Inference]
    G -.-> H[Deployment Future]
    
    style A fill:#e1f5fe,stroke:#03a9f4,stroke-width:2px
    style H fill:#f3e5f5,stroke:#9c27b0,stroke-width:2px,stroke-dasharray: 5 5
```

---

## 11. Dataset Section

| Dataset | Purpose | Type | Classes | Role in Project |
|---------|---------|------|---------|-----------------|
| **ASL** | Baseline static sign recognition | Static RGB Images | 29 | First production baseline (Phase 3.2). |
| **ISL Alphabet** | Indian Sign Language static signs | Static RGB Images | 26 | Dual-language expansion. |
| **WLASL** | Complex dynamic sign recognition | Videos | ~2000 | Future sequence modeling. |
| **ISL-CSLTR** | Continuous ISL sentence translation | Videos | Sentences | Future advanced sequence modeling. |

---

## 12. Data Pipeline
The SignBridge data pipeline is built for efficiency and correctness:
- **Validation:** Verifies image/video integrity to prevent training crashes on corrupted files.
- **Manifest generation:** Crawls directories and builds rapid-access JSON mappings.
- **Statistics & Visualization:** Computes class distributions and renders augmented batches.
- **Loading:** Uses optimized PyTorch `ImageFolder` strategies encapsulated in `StaticSignDataset`.
- **Augmentation & Preprocessing:** Configurable via `dataset.yaml`, applying standard ImageNet normalizations, horizontal flips (adjusted for lateral asymmetry), and random rotations.

---

## 13. Training Pipeline
A fully modular training infrastructure driven entirely by `configs/training.yaml`:
- **Model Initialization:** Auto-detects device hardware and instantiates network architectures.
- **Optimizer & Scheduler:** Uses decoupled `AdamW` and `ReduceLROnPlateau` for optimal convergence.
- **Loss Function:** `CrossEntropyLoss` with label smoothing.
- **Training Loop:** Orchestrates forward/backward passes.
- **Validation:** Synchronous evaluation phase calculating accuracy and loss.
- **Checkpoint Saving:** `CheckpointManager` strictly evaluates validation accuracy to save `best_model.pth`.
- **Resume Training:** Seamless recovery from unexpected terminations via `last_model.pth`.
- **EarlyStopping:** Halts training based on validation loss to prevent overfitting.
- **TensorBoard Logging:** Captures rich scalar metrics during execution.
- **Evaluation:** Evaluates the final best checkpoint against a hold-out test set.

### Experiment Manager & Checkpoint Isolation

> [!IMPORTANT]
> Every training run automatically creates a **unique, timestamped experiment directory**. Checkpoints from previous runs are **never overwritten**.

```
saved_models/
└── static/
    └── EfficientNetB0/
        ├── run_20260801_143022/       ← Previous run (preserved)
        │   ├── best_model.pth
        │   ├── last_model.pth
        │   ├── metrics.json
        │   ├── history.csv
        │   ├── training_config.yaml   ← Frozen config snapshot
        │   └── tensorboard/
        └── run_20260804_191500/       ← New training run
            ├── best_model.pth
            ├── last_model.pth
            ├── metrics.json
            ├── history.csv
            ├── training_config.yaml
            └── tensorboard/
```

**Key Design Decisions:**
- **No Checkpoint Collisions:** Each run is fully isolated in its own directory.
- **Scoped Resume:** Resume training only operates within the selected experiment directory.
- **Config Snapshots:** Every run saves a frozen copy of `training.yaml` for reproducibility.
- **Experiment Tracking:** The training summary CSV records the experiment ID and directory path for each run.

**Resuming a Specific Experiment:**
```yaml
# In configs/training.yaml
checkpointing:
  resume_experiment_id: "run_20260804_191500"  # Resume this specific run
  # Or use "latest" to auto-resume the most recent run
  # Or set to null for a fresh run
```

---

## 14. MobileNetV3 Experiment
> [!IMPORTANT]  
> The baseline MobileNetV3 model has successfully completed its training cycle and reached peak convergence.

**Experiment Configuration:**
- Architecture: `MobileNetV3 (Small)`
- Output Classes: 29
- Initialization: Pretrained ImageNet weights (Full network fine-tuning)

**Hardware & Training Time:**
- Environment: CPU
- Total Compute Time: ~15 Hours

**Final Test Set Results:**
- **Test Accuracy:** 99.94%
- **Test Loss:** 0.6437
- **Precision:** 99.94%
- **Recall:** 99.94%
- **F1 Score:** 99.94%

---

## 15. Training Challenges

**Overcoming Resource Deadlocks on Windows**
During Phase 3.2, the PyTorch multiprocessing `DataLoader` on the host CPU triggered systemic deadlocks during epoch transitions (specifically `num_workers=4` and `persistent_workers=True`). 

**The Solution:**
1. **Checkpoint Recovery:** The stalling process was safely terminated.
2. **Configuration Override:** Updated `training.yaml` to enforce `num_workers: 0` to disable problematic multiprocessing on Windows.
3. **Resume Training:** Developed dynamic checkpoint resumption in `train_static.py` to seamlessly pick up from the recovered `last_model.pth` and continue CPU-only training.

*Engineering Lesson Learned:* Multiprocessing on Windows for I/O bound PyTorch DataLoaders requires aggressive resource monitoring. Graceful degradation to single-threaded loading (`num_workers=0`) guarantees stability at the cost of minor I/O latency.

---

## 16. Performance Metrics

| Model | Dataset | Best Epoch | Val Acc (Best) | Val Loss (Best) | Test Acc |
|-------|---------|------------|----------------|-----------------|----------|
| **MobileNetV3 (Small)** | ASL Alphabet | 9 | 99.99% | 0.6411 | 99.94% |

---

## 17. Generated Reports
Upon completion of the training cycle, the pipeline automatically generates detailed reports in `/outputs`:
- `metrics.json`
- `classification_report.txt`
- `training_report.md`
- Visualizations: **Confusion Matrix**, **Accuracy Curve**, **Loss Curve**, and **Learning Rate Curve**.

*(Note: Key visualizations have been preserved in the tracked `assets/images/` directory for documentation purposes).*

---

## 📊 Experimental Results

### Training Accuracy
![Training Accuracy](assets/images/accuracy_curve.png)
*Figure 1: Training and Validation Accuracy over 14 Epochs.*  
Demonstrates how the model's accuracy steadily increases and plateaus at ~99.99%. This confirms the architecture has sufficient capacity and is effectively learning the ASL alphabet without underfitting.

---

### Training Loss
![Training Loss](assets/images/loss_curve.png)
*Figure 2: Training and Validation Cross-Entropy Loss.*  
Illustrates the steady decline in loss. The gap between training and validation loss remains tight, proving that our data augmentation and regularization techniques successfully prevented overfitting.

---

### Confusion Matrix
![Confusion Matrix](assets/images/confusion_matrix.png)
*Figure 3: Confusion Matrix on the Hold-Out Test Set.*  
Provides a detailed, class-by-class breakdown of the model's predictions. The strong diagonal confirms exceptional classification performance across all 29 ASL classes with virtually zero inter-class confusion.

---

### Per-Class Accuracy
![Per-Class Accuracy](assets/images/per_class_accuracy.png)
*Figure 4: Individual Class Accuracies.*  
Highlights the accuracy achieved for each specific letter and gesture. This is critical for evaluating MobileNetV3's robustness, guaranteeing that there are no inherent biases or underperforming minority classes.

---

## 18. Repository Structure
- **`/configs`**: YAML configurations acting as the single source of truth.
- **`/src/signbridge`**: Core source code enforcing clean architecture and SOLID principles.
- **`/scripts`**: Executable entrypoints isolating pipeline stages.
- **`/outputs` & `/logs`**: Untracked artifact output directories.

---

## 19. Installation Guide
1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/SignBridge.git
   cd SignBridge
   ```
2. **Setup virtual environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Dataset Setup:**
   - Note: The raw datasets are **NOT** included in this repository due to their size. You must download them separately.
   - The `data/` directory structure is already provided in the repository.
   - Copy the configuration template:
     ```bash
     cp configs/dataset.example.yaml configs/dataset.yaml
     ```
   - Open `configs/dataset.yaml` and update the paths to point to your local dataset locations.
---

## 20. Usage
- **Verify Environment:** `python scripts/verify_environment.py`
- **Run Smoke Tests:** `python scripts/smoke_test.py`
- **Run Unit Tests:** `pytest tests/`
- **Start Training:** `python scripts/run_training.py`
- **Run Manual Evaluation:** `python scripts/evaluate_static.py`
- **Inference (Future):** `python scripts/inference.py`

---

## 21. Current Project Progress

- [x] Phase 1: Project setup and clean architecture
- [x] Phase 2: Dataset pipeline and validation
- [x] Phase 3.1: Training infrastructure & pipelines
- [x] Phase 3.2: MobileNetV3 training and evaluation
- [ ] Phase 3.3: EfficientNet training
- [ ] Phase 3.4: ResNet50 training
- [ ] Phase 4: Dynamic sign recognition models
- [ ] Phase 5: Real-time inference
- [ ] Phase 6: Deployment

---

## 22. Project Timeline / Milestones

| Phase | Description | Status |
|-------|-------------|--------|
| **Phase 1** | Project setup and architecture | ✅ Completed |
| **Phase 2** | Dataset pipeline and validation | ✅ Completed |
| **Phase 3.1** | Training infrastructure | ✅ Completed |
| **Phase 3.2** | MobileNetV3 training and evaluation | ✅ Completed |
| **Phase 3.3** | EfficientNet training | ⏳ Planned |
| **Phase 3.4** | ResNet50 training | ⏳ Planned |
| **Phase 4** | Dynamic sign recognition models | ⏳ Planned |
| **Phase 5** | Real-time inference | ⏳ Planned |
| **Phase 6** | Deployment | ⏳ Planned |

---

## 23. Roadmap
- [ ] Expand ASL evaluation to wild/unseen data.
- [ ] Integrate EfficientNet for higher accuracy baselines.
- [ ] Implement Video DataLoaders for WLASL.
- [ ] Build Transformer architectures for sequence translation.

---

## 24. Git Ignore Policy
> [!TIP]
> The repository is optimized for speed and storage efficiency.

The following artifacts are intentionally excluded via `.gitignore` to maintain repository health:
- `datasets/`: Raw images and videos are too heavy for Git tracking.
- `trained model weights`: `.pth` files exceed standard hosting limits.
- `TensorBoard event files` & `runtime logs`: Dynamic monitoring data.
- `generated reports` & `predictions`: Automatically reproducible output artifacts.
- `Python cache` & `virtual environments`: Local machine specific environment files.

*Placeholder directories (`.gitkeep`) are retained where appropriate to perfectly preserve the folder structure upon cloning.*

---

## 25. Contributing
Contributions are highly welcome! Please open an issue to discuss proposed changes or submit a Pull Request following the established `PEP8` guidelines and SOLID principles embedded within the codebase.

---

## 26. License
This project is licensed under the MIT License. See the `LICENSE` file for details.

---

## 27. Author
**[Your Name / Username]**  
- GitHub: [@yourusername](https://github.com/yourusername)  
- LinkedIn: [Your Profile](https://linkedin.com/in/yourprofile)  
- Portfolio: [Your Website](https://yourportfolio.com)  
- Email: [youremail@example.com](mailto:youremail@example.com)
