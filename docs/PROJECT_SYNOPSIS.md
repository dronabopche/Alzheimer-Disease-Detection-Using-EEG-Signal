# Minor Project Synopsis

---

## 1. Project Metadata
- **Project Title**: Alzheimer's Disease Detection Using Electrocardiogram (ECG) Signals
- **Domain**: Biomedical Signal Processing, Applied Machine Learning, Deep Learning
- **Academic Degree**: Bachelor of Technology / Bachelor of Engineering in Computer Science / Biomedical Engineering

---

## 2. Problem Statement

Alzheimer's Disease (AD) is the most common form of neurodegenerative dementia, progressively impairing cognitive function, memory, and autonomic regulation. Conventional diagnostics (MRI, amyloid-PET scans, and lumbar puncture CSF biomarker assays) possess significant limitations:
1. High financial cost ($3,000 - $5,000 per scan).
2. Invasive clinical procedures (lumbar puncture).
3. Low accessibility in non-urban, primary healthcare clinics.
4. Late detection stage (symptoms frequently emerge decades after neurodegeneration commences).

Consequently, there is an urgent demand for a non-invasive, affordable, rapid, and point-of-care screening methodology capable of detecting early physiological alterations.

---

## 3. Proposed Solution

Recent clinical findings verify that degeneration in the Central Autonomic Network (CAN) causes systemic autonomic impairment during the earliest stages of Alzheimer's Disease and Mild Cognitive Impairment.

This project develops an automated artificial intelligence pipeline that detects Alzheimer's Disease using single-lead Electrocardiogram (ECG) signals by:
1. Extracting high-dimensional Heart Rate Variability (HRV) biomarkers across time, frequency, and non-linear complexity domains.
2. Implementing machine learning models (Random Forest, SVM, Gradient Boosting) for interpretable clinical biomarker ranking.
3. Constructing an end-to-end Deep Learning model (1D-CNN + BiLSTM) that captures both localized wave morphologies (P-QRS-T) and temporal rhythm anomalies directly from raw ECG voltage streams.

---

## 4. Specific Objectives
1. **Signal Preprocessing**: Design digital filtering algorithms (Butterworth bandpass and notch filters) to eliminate baseline wander, muscle noise, and powerline interference.
2. **Feature Extraction**: Develop mathematical routines to extract 20+ clinical HRV features from RR intervals (RMSSD, SDNN, pNN50, LF/HF ratio, Poincaré SD1/SD2, Sample Entropy).
3. **Model Development**: Implement and benchmark classical supervised ML algorithms alongside a hybrid 1D-CNN + BiLSTM deep learning model.
4. **Validation and Benchmarking**: Perform 5-fold cross-validation, computing Accuracy, Sensitivity, Specificity, F1-Score, and ROC-AUC.
5. **Interactive Demonstration**: Build a modular Python package and Jupyter notebook demonstrating end-to-end signal processing and classification.

---

## 5. System Requirements

### Hardware Requirements
- Processor: Intel Core i5 / AMD Ryzen 5 or Apple Silicon (M-series).
- RAM: Minimum 8 GB (16 GB recommended).
- Storage: 5 GB free disk space.
- Optional: NVIDIA GPU with CUDA support for accelerated deep learning training.

### Software Requirements
- Operating System: macOS / Linux (Ubuntu 20.04+) / Windows 10/11.
- Programming Language: Python 3.9+.
- Key Libraries: PyTorch, Scikit-Learn, SciPy, NumPy, Pandas, Matplotlib, Seaborn, Biosppy, WFDB.

---

## 6. Expected Outcomes and Deliverables
1. Production-ready, modular Python codebase (`src/`).
2. Complete documentation suite including SRS, Literature Survey, System Design, and Project Synopsis.
3. Interactive Jupyter Notebook (`notebooks/alzheimer_detection_ecg.ipynb`) with step-by-step visualizations.
4. Slide-by-slide Project Presentation Outline (`presentations/presentation_outline.md`) for academic seminar and viva defense.
5. Saved trained model weights and diagnostic classification reports.
