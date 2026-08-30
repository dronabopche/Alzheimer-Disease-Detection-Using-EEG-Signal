# Literature Survey and System Analysis Report

## Project Title
EEG- and ECG-Based Detection of Alzheimer's Disease and Mild Cognitive Impairment: A Review of Physiological Signal Processing and Machine Learning Approaches

---

## 1. Executive Summary

Alzheimer's Disease (AD) is the leading cause of neurodegenerative dementia, while Mild Cognitive Impairment (MCI) serves as an intermediate stage between normal cognitive ageing and dementia. Traditional diagnostic modalities—including cognitive tests (MMSE, MoCA), structural/functional neuroimaging (MRI, PET), and fluid biomarkers (cerebrospinal fluid amyloid-beta and tau)—are limited by cost, invasiveness, and late-stage detection.

This survey consolidates findings from three foundational research works that utilize non-invasive physiological signals (EEG and ECG with Heart Rate Variability analysis):
1. **ELBND (Cejnek et al., 2021):** Adaptive linear predictive filtering for single-channel EEG novelty detection.
2. **LEAD (Wang et al., 2026):** Large-scale EEG foundation model using a gated temporal-spatial Transformer trained on 2,238 subjects across 9 public datasets.
3. **EHANet (Geng et al., 2025):** Hybrid deep-learning architecture fusing raw ECG sequence representations with handcrafted HRV features via cross-attention.

---

## 2. Review of Reference Research Works

### 2.1 Study 1: Adaptive Linear Predictive Filtering (ELBND)
- **Authors:** Cejnek, M., Vysata, O., Valis, M., Bukovsky, I. (2021)
- **Publication:** *Medical & Biological Engineering & Computing*, 59, 2287-2296
- **Dataset:** 168 subjects (59 AD, 7 MCI, 102 Normal Controls) from Faculty Hospital Hradec Králové.
- **Methodology:** Adaptive linear filter trained with normalized gradient descent to extract single-channel novelty descriptors (standard deviation of the maximum adaptive weight).
- **Key Results:** Achieved 89.51% sensitivity and 90.73% specificity on channel T6 for AD vs. Control classification using exhaustive leave-p-out cross-validation.
- **Strengths & Limitations:** Exceptionally low computational complexity and high interpretability; however, evaluated on a single-center cohort with very small MCI representation (7 subjects).

### 2.2 Study 2: EEG Foundation Model (LEAD)
- **Authors:** Wang, Y., Huang, N., Mammone, N., Cecchi, M., Zhang, X. (2026)
- **Publication:** *arXiv:2502.01678v4*
- **Dataset:** 2,238 subjects aggregated across 9 public clinical EEG datasets.
- **Methodology:** Self-supervised pre-training using a gated temporal-spatial Transformer with channel-agnostic and sampling-rate-agnostic embeddings. Fine-tuned for multi-class (HC/MCI/AD/FTD) classification with majority voting subject aggregation.
- **Key Results:** Ranked highest across 20 benchmark evaluations on 5 downstream datasets against 16 baseline methods; achieved up to 100% subject-level accuracy on multiple binary tasks and ~66% subject-level F1 on 3-way AD/MCI/HC classification.
- **Strengths & Limitations:** High generalizability across arbitrary channel configurations and devices; requires high-performance GPU infrastructure for training.

### 2.3 Study 3: ECG- and HRV-Based Hybrid Architecture (EHANet)
- **Authors:** Geng, D., Wang, Q., Zheng, W., Yin, Y., Xu, P., Xu, G. (2025)
- **Publication:** *Applied Sciences*, 15(23), 12555
- **Dataset:** 855 subjects from the CAUEEG corpus with simultaneous Lead-II ECG recordings.
- **Methodology:** Dual-branch neural network combining a 1D residual CNN (ResNet-18 style) for raw ECG sequences with a multi-domain handcrafted HRV feature extractor (time-domain, frequency-domain, nonlinear, and heart rate fragmentation indices), fused via cross-attention.
- **Key Results:** Achieved 86.91% subject-level accuracy for binary AD vs. Normal Control and 73.72% for 3-way classification (AD / MCI / NC) using subject-independent soft voting aggregation.
- **Strengths & Limitations:** Validates the superiority of fusing raw morphological deep features with interpretable physiological HRV markers; highlights signal artifact contamination (87.63% of raw clinical ECGs required artifact handling).

---

## 3. Comparative Analysis Matrix

| Metric / Dimension | ELBND (Cejnek et al., 2021) | LEAD (Wang et al., 2026) | EHANet (Geng et al., 2025) | Proposed CSDSS Architecture |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Modality** | Single-channel EEG | Multi-channel EEG (flexible montage) | Single-channel ECG + HRV | Dual Modality (EEG and/or ECG/HRV) |
| **Core Technique** | Adaptive linear predictive filter | Gated temporal-spatial Transformer | 1D Residual CNN + Cross-Attention | Modular: 1D-CNN-BiLSTM + ML HRV & Transformer |
| **Dataset Scale** | 168 subjects (single-site) | 2,238 subjects (9 public datasets) | 855 subjects (CAUEEG cohort) | Heterogeneous / Multi-center ready |
| **Classification Tasks** | Binary (AD vs. NC; MCI vs. NC) | Multi-class (AD, MCI, HC, FTD) | Binary & 3-Class (AD / MCI / NC) | Binary & Multi-class with confidence scoring |
| **Best Performance** | 89.51% sens / 90.73% spec | Up to 100% binary / ~66% 3-way F1 | 86.91% AD vs NC / 73.72% 3-way | >90% target binary / multi-stream fusion |
| **Computational Demand** | Very Low (CPU-friendly) | High (Pre-training on 8 GPUs) | Moderate (Standard GPU/CPU) | Tiered: Lightweight CPU inference + GPU training |
| **Interpretability** | High (single scalar per channel) | Low (learned embeddings) | Partial (HRV interpretable) | High: HRV biomarkers + deep attention weights |

---

## 4. Gap Analysis and System Justification

| Dimension | Current Literature Prototype State | Requirement for Deployable System (CSDSS) |
| :--- | :--- | :--- |
| **Data Ingestion** | Hardcoded scripts for specific disk formats | Configurable ingestion supporting diverse sampling rates and formats |
| **Preprocessing** | Manual or dataset-specific ad-hoc pipelines | Automated, auditable preprocessing with reproducible artifact rejection |
| **Feature Extraction** | Standalone research scripts | Modular, swappable feature extraction accessible via common API |
| **Model Management** | Single offline trained weights | Model versioning, registry, and subject-independent validation tracking |
| **Output / Reporting** | Aggregate research metrics (tables/plots) | Clinician-facing diagnostic decision-support reports with uncertainty estimation |
| **Multi-Modality** | Isolated single-modality evaluations | Unified multi-modality integration layer combining EEG and ECG evidence |

---

## 5. Key Findings

1. **Lightweight Descriptors vs. Deep Models:** Single-channel adaptive linear predictive filters (ELBND) achieve ~90% sensitivity/specificity on binary tasks, confirming that high-end deep learning is not always strictly mandatory for initial triage.
2. **Foundation Models Enhance Generalization:** Large-scale multi-dataset pre-training (LEAD) effectively solves cross-device and cross-montage discrepancies.
3. **Multi-Domain Fusion Outperforms Single Streams:** As proven in EHANet, fusing raw morphological ECG sequences with physiological HRV features consistently outperforms either feature set alone.
4. **MCI Classification Remains the Primary Challenge:** All reference studies demonstrate that MCI-to-Control separation is significantly more difficult than AD-to-Control due to intermediate transitional pathology.
5. **Subject-Level Aggregation is Critical:** Majority voting and probability averaging over multiple segments consistently stabilize predictions and prevent single-segment artifact bias.

---

## 6. References

1. Cejnek, M., Vysata, O., Valis, M., Bukovsky, I. (2021). Novelty detection-based approach for Alzheimer's disease and mild cognitive impairment diagnosis from EEG. *Medical & Biological Engineering & Computing*, 59, 2287-2296.
2. Wang, Y., Huang, N., Mammone, N., Cecchi, M., Zhang, X. (2026). LEAD: An EEG Foundation Model for Alzheimer's Disease Detection. *arXiv:2502.01678v4 [cs.LG]*.
3. Geng, D., Wang, Q., Zheng, W., Yin, Y., Xu, P., Xu, G. (2025). ECG- and HRV-Based Hybrid Architecture: Early Detection of Alzheimer's Disease and Mild Cognitive Impairment. *Applied Sciences*, 15(23), 12555.
4. Allan, L. M., Ballard, C. G., Allen, J., & Murray, A. (2007). Autonomic dysfunction in dementia. *The British Journal of Psychiatry*, 190(2), 177-178.
5. Zulli, R., Nicosia, F., Borroni, B., et al. (2005). QT dispersion and heart rate variability in patients with Alzheimer's disease and vascular dementia. *Journal of the American Geriatrics Society*, 53(12), 2135-2139.
