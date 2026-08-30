# System Design and Architecture

---

## 1. High-Level Architecture Overview

The system implements a dual-stream computational architecture for detecting Alzheimer's Disease from single-lead Electrocardiogram (ECG) recordings. 

```mermaid
flowchart TD
    A["Raw ECG Signal Ingestion<br>(Lead-II Time Series)"] --> B["Signal Preprocessing & Conditioning"]
    B --> B1["Butterworth Bandpass Filter<br>(0.5 Hz - 45.0 Hz)"]
    B1 --> B2["50/60 Hz Notch Filter<br>(Powerline Suppression)"]
    B2 --> B3["Z-Score Normalization"]
    
    B3 --> C["Signal Segmentation<br>(10s Windows)"]
    
    C --> D1["Stream 1: Handcrafted Feature Extraction"]
    C --> D2["Stream 2: End-to-End Deep Learning"]
    
    D1 --> E1["R-Peak Detection & RR Tachogram<br>(Pan-Tompkins Algorithm)"]
    E1 --> F1["Time-Domain HRV Metrics<br>(Mean RR, SDNN, RMSSD, pNN50)"]
    E1 --> F2["Frequency-Domain PSD<br>(VLF, LF, HF, LF/HF Ratio)"]
    E1 --> F3["Non-Linear Dynamics<br>(Poincare SD1/SD2, Sample Entropy)"]
    
    F1 & F2 & F3 --> G1["Feature Matrix Fusion"]
    G1 --> H1["Machine Learning Classifiers<br>(Random Forest, SVM, Gradient Boosting)"]
    
    D2 --> H2["1D-CNN + BiLSTM Neural Network<br>(Spatial & Temporal Deep Representation)"]
    
    H1 --> I["Diagnostic Evaluation & Classification"]
    H2 --> I
    I --> J["Output: Probability of Alzheimer's Disease vs Healthy Control"]
    I --> K["Clinical Metrics, ROC-AUC, Confusion Matrix"]
```

---

## 2. Mathematical Formulations and Signal Processing

### 2.1 Filtering and Denoising
1. **Butterworth Bandpass Filter**:
   A 4th-order zero-phase digital Butterworth filter is applied:
   $$|H(j\omega)|^2 = \frac{1}{1 + \left(\frac{\omega^2 - \omega_L \omega_H}{\omega(\omega_H - \omega_L)}\right)^{2N}}$$
   Where:
   - Cutoff frequencies: $f_L = 0.5\text{ Hz}$, $f_H = 45.0\text{ Hz}$
   - Filter order: $N = 4$

2. **IIR Notch Filter**:
   Removes 50 Hz / 60 Hz electrical mains hum with a quality factor $Q = 30$:
   $$H(z) = \frac{1 - 2\cos(\omega_0)z^{-1} + z^{-2}}{1 - 2r\cos(\omega_0)z^{-1} + r^2 z^{-2}}$$

3. **Z-Score Normalization**:
   $$x_{\text{norm}}[n] = \frac{x[n] - \mu_x}{\sigma_x}$$

---

### 2.2 R-Peak Detection (Pan-Tompkins Algorithm)
The pipeline detects R-peaks via five stages:
1. **Bandpass Filtering**: Attenuates muscle noise and baseline drift (5 - 15 Hz).
2. **Differentiation**: $y[n] = \frac{1}{8T} (2x[n] + x[n-1] - x[n-3] - 2x[n-4])$
3. **Squaring Function**: $z[n] = (y[n])^2$ to emphasize QRS peaks non-linearly.
4. **Moving Window Integration**: $w[n] = \frac{1}{W} \sum_{i=0}^{W-1} z[n-i]$ (window size $W = 150\text{ ms}$).
5. **Adaptive Thresholding**: Dual threshold updating for peak classification.

The sequence of R-peak timestamps $\{t_1, t_2, \dots, t_K\}$ yields the RR-interval time series:
$$\text{RR}_k = t_{k+1} - t_k, \quad k = 1, \dots, K-1$$

---

### 2.3 Feature Extraction Equations

#### Time-Domain HRV Metrics
- **Mean RR**:
  $$\overline{\text{RR}} = \frac{1}{N} \sum_{i=1}^{N} \text{RR}_i$$
- **SDNN** (Standard Deviation of NN intervals):
  $$\text{SDNN} = \sqrt{\frac{1}{N-1} \sum_{i=1}^{N} (\text{RR}_i - \overline{\text{RR}})^2}$$
- **RMSSD** (Root Mean Square of Successive Differences):
  $$\text{RMSSD} = \sqrt{\frac{1}{N-1} \sum_{i=1}^{N-1} (\text{RR}_{i+1} - \text{RR}_i)^2}$$
- **pNN50**:
  $$\text{pNN50} = \frac{\sum_{i=1}^{N-1} \mathbb{I}(|\text{RR}_{i+1} - \text{RR}_i| > 50\text{ ms})}{N - 1} \times 100\%$$

#### Frequency-Domain Metrics (Welch's Periodogram)
Spectral power estimation using Welch's averaged modified periodogram:
- **VLF Power**: Integrated power in $[0.0033\text{ Hz}, 0.04\text{ Hz}]$
- **LF Power**: Integrated power in $[0.04\text{ Hz}, 0.15\text{ Hz}]$ (Sympathetic & Parasympathetic influence)
- **HF Power**: Integrated power in $[0.15\text{ Hz}, 0.40\text{ Hz}]$ (Parasympathetic / Vagal influence)
- **LF/HF Ratio**: Sympathovagal balance index:
  $$\text{Ratio} = \frac{\text{LF Power}}{\text{HF Power}}$$
- **Normalized Units**:
  $$\text{LF}_{\text{nu}} = \frac{\text{LF}}{\text{Total Power} - \text{VLF}} \times 100, \quad \text{HF}_{\text{nu}} = \frac{\text{HF}}{\text{Total Power} - \text{VLF}} \times 100$$

#### Non-Linear Dynamics
- **Poincaré Plot Analysis**:
  Plots $\text{RR}_{n+1}$ versus $\text{RR}_n$:
  $$\text{SD1} = \sqrt{\frac{1}{2} \text{Var}(\text{RR}_{n+1} - \text{RR}_n)} = \frac{\text{RMSSD}}{\sqrt{2}}$$
  $$\text{SD2} = \sqrt{2\cdot \text{SDNN}^2 - \frac{1}{2}\text{RMSSD}^2}$$
  $$\text{Ellipse Area} = \pi \times \text{SD1} \times \text{SD2}$$

- **Sample Entropy ($\text{SampEn}(m, r, N)$)**:
  Measures the unpredictability and complexity of the signal given embedding dimension $m$ (typically $m=2$) and tolerance $r = 0.2 \times \sigma$:
  $$\text{SampEn}(m, r, N) = -\ln\left(\frac{A^m(r)}{B^m(r)}\right)$$

---

## 3. Deep Learning Architecture Specification

The deep learning model directly accepts normalized raw ECG segments of shape $(B, 1, L)$, where $B$ is batch size and $L = 2500$ samples (10 seconds at 250 Hz).

### Layer Configuration Table

| Layer # | Layer Type | Kernel / Size | In Channels / Out Channels | Activation / Normalization | Output Shape |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 1D Convolution (Conv1D) | $k=7, s=1, p=3$ | $1 \rightarrow 32$ | BatchNorm1D + ReLU | $(B, 32, 2500)$ |
| 2 | Max Pooling (MaxPool1D) | $k=2, s=2$ | - | - | $(B, 32, 1250)$ |
| 3 | 1D Convolution (Conv1D) | $k=5, s=1, p=2$ | $32 \rightarrow 64$ | BatchNorm1D + ReLU | $(B, 64, 1250)$ |
| 4 | Max Pooling (MaxPool1D) | $k=2, s=2$ | - | - | $(B, 64, 625)$ |
| 5 | 1D Convolution (Conv1D) | $k=3, s=1, p=1$ | $64 \rightarrow 128$ | BatchNorm1D + ReLU | $(B, 128, 625)$ |
| 6 | Max Pooling (MaxPool1D) | $k=2, s=2$ | - | - | $(B, 128, 312)$ |
| 7 | Bidirectional LSTM | Hidden: 64, Layers: 2 | $128 \rightarrow 128$ (Bi) | Dropout: 0.3 | $(B, 312, 128)$ |
| 8 | Temporal Global Average Pool | - | - | - | $(B, 128)$ |
| 9 | Fully Connected (Linear) | - | $128 \rightarrow 64$ | ReLU + Dropout (0.4) | $(B, 64)$ |
| 10 | Fully Connected Output | - | $64 \rightarrow 2$ | Softmax / CrossEntropy | $(B, 2)$ |

---

## 4. Evaluation and Performance Metrics

The diagnostic effectiveness is evaluated via:

- **Accuracy**: $\frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$
- **Sensitivity / Recall (AD Detection Rate)**: $\frac{\text{TP}}{\text{TP} + \text{FN}}$
- **Specificity (Healthy Control Retention)**: $\frac{\text{TN}}{\text{TN} + \text{FP}}$
- **Precision**: $\frac{\text{TP}}{\text{TP} + \text{FP}}$
- **F1-Score**: $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$
- **Receiver Operating Characteristic - Area Under Curve (ROC-AUC)**
