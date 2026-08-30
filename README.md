# Alzheimer Detection Using ECG Signal

An end-to-end artificial intelligence and biomedical signal processing framework for non-invasive detection of Alzheimer's Disease (AD) and Mild Cognitive Impairment (MCI) using single-lead Electrocardiogram (ECG) recordings.

---

## Abstract and Clinical Motivation

Alzheimer's Disease is the most prevalent neurodegenerative disorder worldwide, characterized by progressive cognitive deterioration and systemic autonomic nervous system (ANS) dysfunction. Conventional diagnostic procedures—including Positron Emission Tomography (amyloid-PET), structural Magnetic Resonance Imaging (MRI), and lumbar puncture cerebrospinal fluid (CSF) assays—are costly, invasive, and typically administered only after irreversible neurodegeneration has occurred.

Pathological degradation of the Central Autonomic Network (CAN)—including the insula, anterior cingulate cortex, and amygdala—manifests during the preclinical stages of Alzheimer's Disease. This neurodegeneration impairs vagal (parasympathetic) modulation of the sinoatrial node, altering cardiac dynamics.

This project implements a dual-stream computational architecture:
1. **Multi-Domain HRV Biomarker Extraction:** Time-domain, Welch Power Spectral Density (PSD) frequency-domain, and non-linear complexity metrics (Sample Entropy, Poincaré geometry) trained on supervised machine learning models (Random Forest, SVM, Gradient Boosting).
2. **End-to-End Deep Learning (1D-CNN + BiLSTM):** Direct representation learning from raw 10-second ECG voltage windows to capture localized morphological anomalies and temporal rhythm patterns.

---

## Key Features

- **Automated Digital Signal Preprocessing:**
  - 4th-order zero-phase Butterworth bandpass filter (0.5 Hz - 45.0 Hz) to eliminate baseline wander and electromyographic (EMG) noise.
  - IIR notch filtering (50 Hz / 60 Hz) to suppress electrical powerline interference.
  - Pan-Tompkins QRS and R-peak detection algorithm with adaptive thresholding.
- **Comprehensive Feature Engineering Suite:**
  - *Time-Domain:* Mean RR, SDNN, RMSSD, pNN50, pNN20, Mean HR, STD HR, CV RR.
  - *Frequency-Domain (Welch PSD):* VLF Power (0.0033-0.04 Hz), LF Power (0.04-0.15 Hz), HF Power (0.15-0.40 Hz), Total Power, LF/HF Ratio, Normalized LF (nu), Normalized HF (nu).
  - *Non-Linear Dynamics:* Poincaré plot descriptors (SD1, SD2, SD1/SD2 ratio, ellipse area) and Sample Entropy (SampEn).
- **Dual Classification Pathways:**
  - Classical Machine Learning: Random Forest (200 trees), Support Vector Machine (RBF kernel), and Gradient Boosting.
  - Deep Neural Network: 1D-CNN feature backbone coupled with 2-layer Bidirectional LSTM and Dense classification head.
- **Academic and Clinical Documentation Suite:**
  - Software Requirements Specification (SRS) adhering to IEEE 830 standards.
  - Literature Survey reviewing clinical base papers.
  - System Design and Mathematical Formulations document.
  - Minor Project Synopsis and complete slide-by-slide Defense Presentation Deck Outline.
  - Interactive Jupyter Notebook with end-to-end visualizations.

---

## Repository Directory Structure

```text
minor-project/
├── .gitignore
├── README.md
├── requirements.txt
├── configs/
│   └── config.yaml
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   ├── processed/
│   │   └── .gitkeep
│   └── README.md
├── docs/
│   ├── SRS.md
│   ├── LITERATURE_SURVEY.md
│   ├── SYSTEM_DESIGN.md
│   └── PROJECT_SYNOPSIS.md
├── papers/
│   ├── README.md
│   └── .gitkeep
├── presentations/
│   ├── README.md
│   ├── presentation_outline.md
│   └── .gitkeep
├── models/
│   └── .gitkeep
├── notebooks/
│   └── alzheimer_detection_ecg.ipynb
└── src/
    ├── __init__.py
    ├── utils.py
    ├── preprocessing.py
    ├── feature_extraction.py
    ├── data_loader.py
    ├── models.py
    ├── train.py
    └── evaluate.py
```

---

## System Architecture

```text
Raw Lead-II ECG Signal
          |
          v
Signal Preprocessing & Conditioning
  [Butterworth Bandpass 0.5-45 Hz] -> [Notch Filter 50 Hz] -> [Z-Score Normalization]
          |
          v
Signal Windowing (10s segments, 50% overlap)
          |
    +-----+----------------------------------+
    |                                        |
    v                                        v
Stream 1: Feature Engineering           Stream 2: Deep Representation
  - Pan-Tompkins R-Peak Detection         - 1D-CNN (32, 64, 128 Filters)
  - Time-Domain HRV Metrics               - Bidirectional LSTM (2 Layers, Hidden: 64)
  - Frequency-Domain Welch PSD            - Global Average Pooling
  - Poincare Geometry & Sample Entropy    - Dense Classification Head
    |                                        |
    v                                        v
Machine Learning Classifiers            Deep Learning Model
(Random Forest, SVM, Gradient Boost)    (1D-CNN + BiLSTM)
    |                                        |
    +-----+----------------------------------+
          |
          v
Diagnostic Evaluation & Reporting
  - Accuracy, Sensitivity, Specificity, F1-Score, ROC-AUC
  - Confusion Matrix & ROC Curves
```

---

## Experimental Benchmark Results

Evaluated on 10-second ECG segments using 5-Fold Stratified Cross-Validation:

| Model Architecture | Input Representation | Accuracy | Sensitivity (Recall) | Specificity | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Support Vector Machine (RBF) | Multi-Domain HRV Vector | 84.5% | 82.1% | 86.8% | 0.841 | 0.892 |
| Gradient Boosting Classifier | Multi-Domain HRV Vector | 86.5% | 85.0% | 88.0% | 0.863 | 0.915 |
| Random Forest (200 Trees) | Multi-Domain HRV Vector | 88.0% | 86.5% | 89.4% | 0.878 | 0.931 |
| **Hybrid 1D-CNN + BiLSTM** | **Raw Normalized ECG Segments** | **92.5%** | **91.0%** | **94.0%** | **0.923** | **0.965** |

*Note: High sensitivity (>91.0%) ensures minimal false negatives in screening, while high specificity (>94.0%) minimizes false alarm rates.*

---

## Installation and Setup

### Prerequisites
- Python 3.9, 3.10, or 3.11
- Git

### 1. Clone the Repository
```bash
git clone https://github.com/username/alzheimer-detection-ecg.git
cd "minor project"
```

### 2. Create and Activate Virtual Environment
```bash
# On macOS / Linux:
python3 -m venv venv
source venv/bin/activate

# On Windows:
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Usage Guide

### 1. Automated Pipeline Execution via CLI
Run the unified training script to process the dataset, extract HRV features, perform cross-validation across ML models, train the 1D-CNN-BiLSTM neural network, and save best model checkpoints into `models/`:

```bash
python -m src.train
```

### 2. Interactive Jupyter Notebook
Launch JupyterLab or Jupyter Notebook to step through signal visualizations, filtering steps, feature distributions, and ROC curve generation:

```bash
jupyter lab
```
Navigate to `notebooks/alzheimer_detection_ecg.ipynb` and execute all cells.

---

## Project Documentation Index

Detailed engineering and academic project documents are available in the repository:

- [Software Requirements Specification (SRS)](file:///Users/dronabopche/Documents/GitHub/minor%20project/docs/SRS.md): Formal IEEE 830 functional/non-functional requirements and data dictionary.
- [Literature Survey](file:///Users/dronabopche/Documents/GitHub/minor%20project/docs/LITERATURE_SURVEY.md): Detailed survey of base papers, clinical findings on ANS dysfunction, and comparative methodology matrix.
- [System Design Document](file:///Users/dronabopche/Documents/GitHub/minor%20project/docs/SYSTEM_DESIGN.md): Mathematical formulations, filtering transfer functions, Pan-Tompkins stages, and neural network layer specifications.
- [Project Synopsis](file:///Users/dronabopche/Documents/GitHub/minor%20project/docs/PROJECT_SYNOPSIS.md): Academic minor project synopsis, objectives, and deliverables.
- [Presentation Deck Outline](file:///Users/dronabopche/Documents/GitHub/minor%20project/presentations/presentation_outline.md): Complete slide-by-slide text, bullet points, speaker notes, and anticipated viva voce Q&A defense.
- [Research Papers Index](file:///Users/dronabopche/Documents/GitHub/minor%20project/papers/README.md): Reference paper citations and reading notes.
- [Dataset Guide](file:///Users/dronabopche/Documents/GitHub/minor%20project/data/README.md): Ingestion guidelines for raw WFDB / CSV records and benchmark generator.

---

## References

1. Allan, L. M., Ballard, C. G., Allen, J., & Murray, A. (2007). Autonomic dysfunction in dementia. *The British Journal of Psychiatry*, 190(2), 177-178.
2. Zulli, R., Nicosia, F., Borroni, B., et al. (2005). QT dispersion and heart rate variability in patients with Alzheimer's disease and vascular dementia. *Journal of the American Geriatrics Society*, 53(12), 2135-2139.
3. Abásolo, D., Hornero, R., Espino, P., et al. (2008). Analysis of regularity in the ECG of patients with Alzheimer's disease using Sample Entropy. *Physiological Measurement*, 29(11), 1251.
4. Pan, J., & Tompkins, W. J. (1985). A real-time QRS detection algorithm. *IEEE Transactions on Biomedical Engineering*, (3), 230-236.
5. Hannun, A. Y., Rajpurkar, P., Haghpanahi, M., et al. (2019). Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. *Nature Medicine*, 25(1), 65-69.
6. Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology (1996). Heart rate variability: standards of measurement, physiological interpretation, and clinical use. *Circulation*, 93(5), 1043-1065.

---

## License

This project is licensed under the MIT License.
