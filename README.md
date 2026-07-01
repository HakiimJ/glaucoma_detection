# Uncertainty-Aware Deep Learning for Gold-Standard Fundus-Based Glaucoma Detection

### Benchmarking Deterministic and Bayesian-Inspired Models on the Hillel Yaffe Glaucoma Dataset

This repository contains the data preprocessing pipelines, deep learning architectures, and evaluation code necessary to fully replicate the analyses, benchmark experiments, and explainability visualizations presented in the manuscript: **"Uncertainty-Aware Deep Learning for Gold-Standard Fundus-Based Glaucoma Detection: Benchmarking Deterministic and Bayesian-Inspired Models on the Hillel Yaffe Glaucoma Dataset"** by Ahmad Hakiim Jamaluddin, Nur Hanisah Mohd Wazir, Mohd Faiz Mohd Haseri, Hani Syahida Zulkafli, and Shukor Sanim Mohd Fauzi.

*Note: A permanent DOI will be minted via Zenodo upon formal acceptance and publication of the manuscript.*

---

## Overview

While deep learning systems demonstrate strong internal performance for glaucoma detection, clinical adoption is often limited by a lack of uncertainty modeling and circular reference standards (e.g., training on labels derived from image appearance alone). This project establishes a rigorous benchmark using the **Hillel Yaffe Glaucoma Dataset (HYGD v1.0.0)** via PhysioNet, where ground-truth labels are anchored on comprehensive ophthalmic evaluations (OCT, visual fields, and clinical examinations).

### Core Components Evaluated

* **Deterministic Backbones:** Baseline fine-tuning configurations for ResNet-50, DenseNet-121, and EfficientNet-B4.
* **Uncertainty-Aware Strategies:** Implementation of Monte Carlo (MC) Dropout (stochastic forward passes), Deep Ensembles, and Probabilistic/Bayesian Last-Layer modeling to capture epistemic uncertainty.
* **Leakage-Free Partitioning:** Explicit patient-level partitioning tracking to prevent data leakage from multi-image patient profiles.
* **Reliability Metrics:** Automated pipelines computing Expected Calibration Error (ECE), Brier Scores, Reliability Diagrams, and Selective Prediction (uncertainty-based abstention) frameworks.
* **Explainability Suites:** Visual validation layer interpreting model attention maps via Grad-CAM and Grad-CAM++.

---

## Computational Acceleration

All heavy deep learning training workflows, Monte Carlo simulation loops, and multi-run ensemble configurations were accelerated using the **High Performance Computing (HPC)** cluster infrastructure at the **Institute for Mathematical Research (INSPEM), Universiti Putra Malaysia (UPM)**.

---

## Repository Structure

* `data/` : Local landing folder for raw dataset resources. Expects the unzipped HYGD asset structure (`hillel-yaffe-glaucoma-dataset-1.0.0/`).
* `src/` : Core modular source code directory:
* `dataset.py` : Patient-stratified data loading, patching, and leakage avoidance checks.
* `models.py` : Architecture hooks configuring deterministic and variational/probabilistic heads.
* `uncertainty.py` : Execution backend computing entropy, mutual information, and selective prediction loops.
* `explain.py` : Saliency map hooks (Grad-CAM) targeting the final convolutional layers.


* `tables/` : Automatically generated destination folder where metrics (`AUROC`, `AUPRC`, `ECE`, `Brier score`) are dumped as spreadsheet summaries.
* `figures/` : Automated output directory for publication-ready high-DPI vector plots (`.pdf`), including ROC curves, calibration histograms, and interpretability maps.
* `run_benchmark.py` : The central pipeline controller orchestrating data preparation, network optimization, and evaluation loops.

---

## System Requirements & Dependencies

The deep learning framework is built entirely on **Python 3.10+** utilizing **PyTorch**.

### Key Python Environment Dependencies

```text
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.22.0
pandas>=1.4.0
scikit-learn>=1.0.0
scipy>=1.8.0
matplotlib>=3.5.0
seaborn>=0.11.0
opencv-python>=4.5.0

```

---

## Usage: Replicating the Benchmark

### 1. Clone the Repository

```bash
git clone https://github.com/HakiimJ/uncertainty-glaucoma-detection.git
cd uncertainty-glaucoma-detection

```

### 2. Set Up the Environment

Install the package dependencies using `pip`:

```bash
pip install -r requirements.txt

```

### 3. Position Dataset Anchors

Download the Hillel Yaffe Glaucoma Dataset from [PhysioNet](https://physionet.org/content/hillel-yaffe-glaucoma-dataset/1.0.0/). Unpack the archive so that the images and the `metadata.csv` manifest reside directly within your local `data/` folder:

```text
data/
└── hillel-yaffe-glaucoma-dataset-1.0.0/
    ├── images/
    └── metadata.csv

```

### 4. Configure the Parameter Profile

Open `run_benchmark.py` and modify the execution configuration switches to match your desired execution profile:

```python
# Select the compute and evaluation scale
# Options: "FAST_CHECK" (few epochs, 5 MC passes) or "PAPER_REPLICATION" (full training, 50 MC passes)
ACTIVE_CONFIG = "PAPER_REPLICATION"

# Specify device acceleration ('cuda' or 'cpu')
DEVICE = "cuda"

```

### 5. Fire the Control Pipeline

Execute the controller script directly from your terminal session:

```bash
python run_benchmark.py

```

The console standard output features a real-time tracking monitor tracing execution steps across folds, epoch optimization parameters, and inference sweeps. Once completed, formatted analytical tables and vector figures will be saved to the `tables/` and `figures/` directories respectively.
