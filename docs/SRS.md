# Software Requirements Specification (SRS)

## Project Title
Alzheimer's Disease Detection Using Electrocardiogram (ECG) Signals

---

## 1. Introduction

### 1.1 Purpose
This document provides a formal Software Requirements Specification (SRS) for the minor project titled "Alzheimer's Disease Detection Using Electrocardiogram (ECG) Signals". It defines the functional and non-functional requirements, system architecture, data processing pipeline, and verification criteria for academic evaluation and clinical research deployment.

### 1.2 Scope of the Project
The software system processes raw single-lead or multi-lead electrocardiogram (ECG) time-series data to detect early autonomic nervous system (ANS) degradation associated with Alzheimer's Disease (AD) and Mild Cognitive Impairment (MCI). The pipeline incorporates:
- Raw signal acquisition and bandpass/notch filtering.
- R-peak detection and RR interval time series extraction.
- Feature extraction across Time-Domain, Frequency-Domain, and Non-Linear Dynamical domains.
- Dual classification pipelines:
  1. Handcrafted feature-based Machine Learning models (Random Forest, Support Vector Machine, Gradient Boosting).
  2. End-to-end Deep Learning models (1D Convolutional Neural Network coupled with Bidirectional Long Short-Term Memory, 1D-CNN + BiLSTM).
- Model evaluation, validation metrics, and diagnostic reporting.

### 1.3 Definitions, Acronyms, and Abbreviations
- **AD**: Alzheimer's Disease
- **ANS**: Autonomic Nervous System
- **BiLSTM**: Bidirectional Long Short-Term Memory
- **CAN**: Central Autonomic Network
- **CNN**: Convolutional Neural Network
- **CWT**: Continuous Wavelet Transform
- **DFA**: Detrended Fluctuation Analysis
- **ECG**: Electrocardiogram
- **HC**: Healthy Control
- **HF**: High Frequency band (0.15 - 0.40 Hz)
- **HRV**: Heart Rate Variability
- **LF**: Low Frequency band (0.04 - 0.15 Hz)
- **MCI**: Mild Cognitive Impairment
- **pNN50**: Percentage of successive RR intervals that differ by more than 50 ms
- **PSD**: Power Spectral Density
- **QRS**: Ventricular depolarization complex on ECG
- **RMSSD**: Root Mean Square of Successive Differences
- **ROC-AUC**: Receiver Operating Characteristic - Area Under Curve
- **SDNN**: Standard Deviation of NN/RR intervals
- **SRS**: Software Requirements Specification
- **VLF**: Very Low Frequency band (0.0033 - 0.04 Hz)

### 1.4 References
- IEEE Std 830-1998: Recommended Practice for Software Requirements Specifications.
- Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology (1996). Heart rate variability: standards of measurement, physiological interpretation, and clinical use. *Circulation*, 93(5), 1043-1065.
- Allan, L. M., et al. (2007). Autonomic dysfunction in dementia. *The British Journal of Psychiatry*, 190(2), 177-178.
- Pan, J., & Tompkins, W. J. (1985). A real-time QRS detection algorithm. *IEEE Transactions on Biomedical Engineering*, (3), 230-236.

---

## 2. Overall Description

### 2.1 Product Perspective
The system operates as an end-to-end computational pipeline developed in Python. It can be executed via modular command-line scripts, Python API imports, or interactive Jupyter notebooks. It interfaces with standard medical time-series formats (WFDB, CSV, NumPy, MAT).

### 2.2 Product Functions
1. **Signal Ingestion**: Read raw ECG records with configurable sampling frequencies (default: 250 Hz / 360 Hz / 500 Hz).
2. **Noise Filtering & Denoising**:
   - Zero-phase 4th-order Butterworth bandpass filter (0.5 Hz - 45.0 Hz).
   - Notch filter (50 Hz or 60 Hz) for power-line interference suppression.
   - Baseline wander elimination.
3. **QRS Complex Detection**: Locate R-peaks and compute instantaneous RR intervals (tachogram).
4. **HRV Feature Engineering**:
   - Time-Domain: Mean RR, SDNN, RMSSD, pNN50, pNN20, Mean HR, STD HR.
   - Frequency-Domain: VLF Power, LF Power, HF Power, Total Power, LF/HF Ratio, Normalized LF (nu), Normalized HF (nu).
   - Non-Linear Dynamics: Poincaré parameters (SD1, SD2, SD1/SD2 ratio, ellipse area), Sample Entropy (SampEn), Approximate Entropy (ApEn).
5. **Machine Learning Classification**: Train and evaluate supervised classifiers with cross-validation.
6. **Deep Learning Classification**: Train 1D-CNN + BiLSTM neural network directly on filtered raw segments.
7. **Diagnostic Performance Reporting**: Generate Confusion Matrices, Classification Reports (Accuracy, Precision, Recall, F1-Score), and ROC-AUC curves.

### 2.3 User Characteristics
- Academic researchers and biomedical engineering students analyzing ECG biosignals.
- Data scientists evaluating autonomic biomarkers in neurological disorders.
- Healthcare researchers exploring non-invasive computational screening tools.

### 2.4 Operating Environment
- Operating System: Linux, macOS, or Windows (64-bit).
- Python Runtime: Python 3.9, 3.10, or 3.11.
- Compute: CPU (minimum 4 cores recommended) or CUDA-enabled GPU for accelerated neural network training.
- Memory: Minimum 8 GB RAM (16 GB recommended for large cohort records).

---

## 3. Specific System Requirements

### 3.1 Functional Requirements

- **FR-1: Data Ingestion**
  - FR-1.1: The system shall parse CSV files containing single-lead or multi-lead ECG voltage data.
  - FR-1.2: The system shall support WFDB record formats (`.dat`, `.hea`).
  - FR-1.3: The system shall provide an automated synthetic/benchmark ECG generator for reproducibility and automated testing.

- **FR-2: Preprocessing and Signal Conditioning**
  - FR-2.1: The system shall remove high-frequency electromyographic (EMG) noise and low-frequency motion artifacts using a Butterworth bandpass filter.
  - FR-2.2: The system shall remove powerline interference using an IIR notch filter.
  - FR-2.3: The system shall normalize signals using Z-score or min-max normalization.

- **FR-3: Peak Detection and Signal Segmentation**
  - FR-3.1: The system shall detect R-peaks using an implementation of the Pan-Tompkins algorithm or derivative peak-finding method.
  - FR-3.2: The system shall extract RR intervals and reject ectopic/physiological outliers.
  - FR-3.3: The system shall segment continuous signals into fixed-length windows (e.g., 10 seconds or 30 seconds) with configurable overlap.

- **FR-4: Feature Extraction**
  - FR-4.1: The system shall compute statistical time-domain features from RR intervals.
  - FR-4.2: The system shall compute frequency-domain features using Welch's Power Spectral Density (PSD) estimation across VLF, LF, and HF bands.
  - FR-4.3: The system shall compute non-linear dynamics including Poincaré plot descriptors and Sample Entropy.

- **FR-5: Model Training and Validation**
  - FR-5.1: The system shall implement stratified K-fold cross-validation.
  - FR-5.2: The system shall train Random Forest, Support Vector Machine, and Gradient Boosting models.
  - FR-5.3: The system shall train a PyTorch 1D-CNN + BiLSTM deep learning model.
  - FR-5.4: The system shall save trained model checkpoints to the `models/` directory.

- **FR-6: Evaluation and Visualization**
  - FR-6.1: The system shall output accuracy, sensitivity (recall), specificity, precision, F1-score, and ROC-AUC.
  - FR-6.2: The system shall save visual confusion matrices and ROC curves as figures.

### 3.2 Non-Functional Requirements

- **NFR-1: Modularity and Maintainability**
  - The codebase shall adhere to PEP 8 standards with dedicated modules for preprocessing, feature extraction, data loading, model definition, training, and evaluation.

- **NFR-2: Performance and Latency**
  - Preprocessing and feature extraction for a 10-minute ECG recording shall execute within 2.0 seconds on standard consumer hardware.
  - Deep learning inference per 10-second segment shall execute in under 50 milliseconds.

- **NFR-3: Portability and Dependencies**
  - The system shall run on standard Python virtual environments without requiring proprietary third-party commercial toolboxes.

- **NFR-4: Reproducibility**
  - The system shall fix random seeds across NumPy, PyTorch, and Scikit-Learn to guarantee deterministic results.

---

## 4. Verification and Acceptance Criteria
- Unit compilation without syntax errors.
- Successful end-to-end execution of both ML and DL training pipelines on benchmark data.
- Generation of performance metrics and diagnostic visualizations.
- Comprehensive documentation adhering strictly to zero-emoji formatting.
