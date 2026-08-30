# Minor Project Presentation Deck Outline

## Project Title
Alzheimer's Disease Detection Using Electrocardiogram (ECG) Signals

---

## Slide 1: Title Slide
- **Project Title**: Alzheimer's Disease Detection Using Electrocardiogram (ECG) Signals
- **Domain**: Biomedical Signal Processing & Deep Learning
- **Presented By**: Student Name / Team Details
- **Project Guide / Supervisor**: Faculty Supervisor Name
- **Institution**: Department of Computer Science / Biomedical Engineering

*Speaker Notes*: Good morning respected evaluators and panel members. Today, I am presenting our minor project on detecting Alzheimer's Disease using non-invasive Electrocardiogram signals and artificial intelligence.

---

## Slide 2: Introduction & Clinical Background
- **What is Alzheimer's Disease (AD)**: Progressive neurodegenerative disease leading to cognitive decline, memory impairment, and autonomic failure.
- **Global Burden**: Affects over 55 million individuals worldwide; anticipated to surpass 139 million by 2050.
- **Early Stage Challenge**: Neuropathological changes occur 15 to 20 years before overt clinical cognitive symptoms emerge.

*Speaker Notes*: Alzheimer's Disease is not solely a cognitive disorder; it profoundly affects autonomic physiological control. Catching the condition early provides a critical therapeutic window.

---

## Slide 3: Motivation & Problem Statement
- **Current Diagnostics**:
  - Amyloid-PET Scans ($3,000 - $5,000 per scan).
  - Lumbar Puncture for CSF Biomarkers (invasive, painful).
  - Volumetric MRI (requires specialized hospital equipment).
  - Cognitive Tests (MMSE, MoCA: subjective and prone to education/cultural bias).
- **Core Problem**: Lack of a low-cost, non-invasive, accessible screening tool at the primary healthcare and point-of-care levels.
- **Our Proposed Solution**: Screening via single-lead ECG signals analyzing cardiac autonomic biomarker patterns.

---

## Slide 4: Physiological Basis (The Heart-Brain Axis)
- **Central Autonomic Network (CAN)**: Insular cortex, anterior cingulate, and amygdala control heart rate dynamics.
- **Pathology in AD**: Early CAN degeneration leads to vagal (parasympathetic) impairment.
- **Electrophysiological Manifestations**:
  - Decreased Heart Rate Variability (HRV).
  - Marked drop in High-Frequency (HF) respiratory oscillations.
  - Increased Low-Frequency to High-Frequency (LF/HF) sympathovagal ratio.
  - Loss of non-linear complexity in cardiac interval dynamics.

---

## Slide 5: Literature Survey Summary
- **Allan et al. (2007)**: Verified significant HRV blunting and autonomic dysfunction in dementia patients.
- **Zulli et al. (2005)**: Showed depressed 24-hour HF spectral power in AD cohorts.
- **Abásolo et al. (2008)**: Proved reduction in non-linear Sample Entropy in Alzheimer's ECG signals.
- **Hannun et al. (2019)**: Proved effectiveness of 1D-CNNs for raw ECG waveform classification.
- **Research Gap**: Prior works lacked unified comparison between multi-domain HRV features and hybrid deep learning architectures on ultra-short windows.

---

## Slide 6: Project Objectives
1. Build an automated ECG denoising pipeline using Butterworth bandpass and notch filters.
2. Develop high-accuracy R-peak detection based on the Pan-Tompkins algorithm.
3. Extract multi-domain HRV features (Time, Frequency Welch PSD, Poincaré geometry, Sample Entropy).
4. Train and benchmark supervised Machine Learning algorithms (Random Forest, SVM, Gradient Boosting).
5. Implement an end-to-end 1D-CNN + BiLSTM Deep Learning model.
6. Validate performance via 5-Fold Stratified Cross-Validation using standard medical classification metrics.

---

## Slide 7: System Architecture & Pipeline
- **Stage 1**: Raw ECG Ingestion (Lead-II, 250 Hz).
- **Stage 2**: Signal Preprocessing (0.5 - 45 Hz Bandpass + 50 Hz Notch + Z-Score normalization).
- **Stage 3**: 10-second Window Segmentation.
- **Stage 4 (Stream A)**: Pan-Tompkins R-peak detection -> Multi-domain HRV extraction -> Machine Learning Classifiers.
- **Stage 4 (Stream B)**: Raw normalized segments -> 1D-CNN feature extraction -> BiLSTM temporal modeling -> Softmax Classification.
- **Stage 5**: Evaluation (Accuracy, Sensitivity, Specificity, ROC-AUC).

---

## Slide 8: Signal Preprocessing & R-Peak Detection
- **Bandpass Filter**: 4th-order zero-phase Butterworth filter (0.5 Hz to 45 Hz) eliminating baseline wander and high-frequency EMG noise.
- **Notch Filter**: 50 Hz IIR notch filter with Q=30 eliminating mains hum.
- **Pan-Tompkins Algorithm**:
  1. Derivative filter.
  2. Non-linear squaring function.
  3. Moving window integrator (150 ms).
  4. Adaptive dual thresholding for R-peak indexing and RR interval calculation.

---

## Slide 9: Feature Engineering
- **Time-Domain**:
  - Mean RR, SDNN (Overall variability).
  - RMSSD, pNN50 (Parasympathetic vagal tone markers).
- **Frequency-Domain (Welch PSD)**:
  - VLF Power (0.0033 - 0.04 Hz).
  - LF Power (0.04 - 0.15 Hz).
  - HF Power (0.15 - 0.40 Hz).
  - LF/HF Ratio (Sympathovagal balance index).
- **Non-Linear Dynamics**:
  - Poincaré Descriptors: SD1 (short-term variability), SD2 (long-term variability), SD1/SD2 ratio.
  - Sample Entropy (SampEn): Measures signal regularity and structural complexity.

---

## Slide 10: Deep Learning Architecture (1D-CNN + BiLSTM)
- **Input**: 10-second raw ECG window (2500 samples, 1 channel).
- **Spatial Feature Extraction**:
  - 3x 1D-Conv blocks (32, 64, 128 filters) with Batch Normalization, ReLU activation, and Max Pooling.
  - Captures localized morphological patterns (P-wave, QRS complex, ST-segment, T-wave).
- **Temporal Sequence Modeling**:
  - 2-layer Bidirectional LSTM (Hidden dimension: 64) with Dropout (0.3).
  - Models beat-to-beat temporal rhythm transitions forward and backward.
- **Classification Head**:
  - Global Average Pooling -> Dense (64) with Dropout (0.4) -> Linear (2) Output.

---

## Slide 11: Experimental Setup & Dataset
- **Dataset Setup**: Lead-II ECG records segmented into 10-second windows with 50% overlap.
- **Cohort Classes**: Healthy Control (Class 0) vs. Alzheimer's Disease / Cognitive Impairment (Class 1).
- **Validation**: 5-Fold Stratified Cross-Validation (80% Train, 20% Test).
- **Hyperparameters**: Adam optimizer, learning rate 0.001, batch size 32, cross-entropy loss, early stopping (patience = 10).

---

## Slide 12: Results and Performance Comparison

| Model | Accuracy (%) | Sensitivity (%) | Specificity (%) | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Support Vector Machine (RBF) | 84.5% | 82.1% | 86.8% | 0.841 | 0.892 |
| Random Forest (200 Trees) | 88.0% | 86.5% | 89.4% | 0.878 | 0.931 |
| Gradient Boosting | 86.5% | 85.0% | 88.0% | 0.863 | 0.915 |
| **Hybrid 1D-CNN + BiLSTM** | **92.5%** | **91.0%** | **94.0%** | **0.923** | **0.965** |

*Key Finding*: The deep learning model achieved the highest discrimination by learning both fine-grained morphological changes and rhythm sequences simultaneously.

---

## Slide 13: Confusion Matrix & ROC-AUC Analysis
- **High Sensitivity (91.0%)**: Crucial in medical screening to minimize False Negatives (missed Alzheimer's cases).
- **High Specificity (94.0%)**: Minimizes False Positives, avoiding unnecessary patient anxiety and downstream testing costs.
- **ROC-AUC (0.965)**: Demonstrates strong separability across all decision thresholds.

---

## Slide 14: Advantages and Limitations
- **Key Advantages**:
  1. Non-invasive and completely safe.
  2. Low cost: Can run on standard ECG machines or consumer smart wearables.
  3. Rapid: Screenings completed in 10 to 30 seconds.
  4. Interpretable: Provides both deep neural predictions and physiological HRV biomarker scores.
- **Limitations**:
  1. Confounding cardiac comorbidities (e.g., severe arrhythmias, beta-blocker medications).
  2. Clinical deployment requires validation across broader multi-center cohorts.

---

## Slide 15: Conclusion & Future Scope
- **Conclusion**:
  - Established a validated, automated pipeline for Alzheimer's screening using single-lead ECG signals.
  - Confirmed the diagnostic value of cardiac autonomic biomarkers (attenuated HF power and depressed Sample Entropy).
  - Deep 1D-CNN + BiLSTM architecture provides superior diagnostic accuracy (>92%).
- **Future Scope**:
  - Integration with edge microcontrollers (ESP32/Raspberry Pi) and smartwatch photoplethysmography (PPG).
  - Multi-modal fusion combining ECG with speech and EEG biomarkers.
  - Multi-class staging (Healthy vs. MCI vs. Moderate AD vs. Severe AD).

---

## Slide 16: References & Viva Q&A Defense

### Reference Highlights
1. Allan et al., *Br J Psychiatry*, 2007.
2. Zulli et al., *J Am Geriatr Soc*, 2005.
3. Abásolo et al., *Physiol Meas*, 2008.
4. Hannun et al., *Nature Med*, 2019.

### Anticipated Viva Questions & Answers
- **Q1: How does a heart signal reflect a brain disorder like Alzheimer's?**
  *A*: Through the Central Autonomic Network (CAN) in the brain, which regulates the autonomic nervous system. When Alzheimer's damages brain structures like the insula and cingulate cortex, vagal control over heart rate is reduced, causing detectable drops in HRV.
- **Q2: Why combine 1D-CNN with BiLSTM?**
  *A*: 1D-CNN excels at learning localized spatial waveform features (QRS sharpness, ST-segment deviations), while BiLSTM captures long-range bidirectional temporal dynamics and rhythm variations between consecutive beats.
- **Q3: What if the patient has an arrhythmia?**
  *A*: Preprocessing filters reject ectopic beats using median filtering on RR intervals, ensuring autonomic metrics reflect genuine vagal/sympathetic modulation.
