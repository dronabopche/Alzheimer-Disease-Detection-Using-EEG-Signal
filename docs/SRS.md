# Software Requirements Specification (SRS)

## Project Title
Cognitive Status Decision-Support System (CSDSS): EEG- and ECG-Based Detection of Alzheimer's Disease and Mild Cognitive Impairment

---

## 1. Introduction

### 1.1 Purpose
This Software Requirements Specification (SRS) defines the functional and non-functional requirements for the Cognitive Status Decision-Support System (CSDSS), a software system that processes electroencephalography (EEG) and electrocardiography (ECG) recordings to support the detection of Alzheimer's disease (AD) and mild cognitive impairment (MCI). The requirements in this document are derived from a consolidated analysis of three reference research works:
1. Cejnek, M., Vysata, O., Valis, M., Bukovsky, I. (2021). Novelty detection-based approach for Alzheimer's disease and mild cognitive impairment diagnosis from EEG. *Medical & Biological Engineering & Computing*, 59, 2287-2296.
2. Wang, Y., Huang, N., Mammone, N., Cecchi, M., Zhang, X. (2026). LEAD: An EEG Foundation Model for Alzheimer's Disease Detection. *arXiv:2502.01678v4*.
3. Geng, D., Wang, Q., Zheng, W., Yin, Y., Xu, P., Xu, G. (2025). ECG- and HRV-Based Hybrid Architecture: Early Detection of Alzheimer's Disease and Mild Cognitive Impairment. *Applied Sciences*, 15(23), 12555.

### 1.2 Document Conventions
- Functional requirements are identified as FR-01, FR-02, ..., FR-12.
- Non-functional requirements are identified as NFR-01, NFR-02, ..., NFR-12.
- Use cases are identified as UC-01, UC-02, UC-03.
- Priority levels follow the scale: High, Medium, Low.
- Keywords 'shall' denote mandatory requirements and 'should' denote recommended requirements.

### 1.3 Intended Audience
This document is intended for software developers and system architects implementing the CSDSS; biomedical/data-science engineers responsible for feature-extraction and classification models; quality-assurance staff verifying the system; and clinical stakeholders (neurologists, EEG/ECG technicians).

### 1.4 Product Scope
The CSDSS ingests raw EEG and/or ECG recordings, applies preprocessing and artifact handling, extracts features (ELBND novelty detection, Transformer-based foundation-model embeddings, and ECG/HRV handcrafted features with a residual-CNN deep-feature branch), classifies recording segments into diagnostic categories (Normal Control / MCI / AD / FTD), aggregates segment-level predictions into a subject-level result, and presents this result to a clinician through a reporting interface. The CSDSS is a decision-support tool providing supporting evidence to qualified clinicians.

---

## 2. Overall Description

### 2.1 Product Perspective
The CSDSS is a self-contained decision-support system designed to interoperate with existing EEG/ECG acquisition hardware (10-20 electrode placement standard and combined 21-channel EEG/ECG systems) and modeling techniques developed in the reference works.

### 2.2 Product Functions
- Recording ingestion and metadata validation (FR-01).
- Signal preprocessing and artifact handling (FR-02, FR-03).
- Signal segmentation into analysis windows (FR-04).
- Segment-level feature extraction for EEG (FR-05) and ECG/HRV (FR-06).
- Feature fusion and segment-level classification (FR-07).
- Subject-level aggregation and confidence scoring (FR-08).
- Subject-level diagnostic report generation (FR-09).
- Model training, cross-validation, and performance evaluation (FR-10).
- Model and dataset repository management (FR-11).
- Single- or multi-modality pipeline configuration (FR-12).

### 2.3 User Classes and Characteristics
- **Clinician (Neurologist / Clinical Neurophysiologist):** Primary consumer of subject-level diagnostic reports.
- **EEG/ECG Technician:** Responsible for recording acquisition, upload, and initial quality control.
- **Researcher / Data Scientist:** Configures, trains, retrains, and validates feature-extraction and classification models.
- **System Administrator:** Manages deployment, user access control, and data retention policies.

### 2.4 Operating Environment
- Software: Python 3.9+, PyTorch (for LEAD-style Transformer and EHANet-style CNN+HRV branches), NumPy, SciPy, pandas, and adaptive filtering routines (equivalent to Padasip for ELBND).
- Hardware (Inference / Lightweight branch): General-purpose workstation CPU.
- Hardware (Foundation Model Training / Fine-Tuning): GPU-accelerated hardware.

### 2.5 Design and Implementation Constraints
- Support international 10-20 electrode placement standard.
- Support heterogeneous sampling rates (128 Hz, 200 Hz, 256 Hz, 500 Hz, 1000 Hz).
- Subject-independent cross-validation protocols avoiding subject-level data leakage.
- HRV feature extraction requires a minimum recording duration (at least 5 minutes per clinical standards).

---

## 3. Functional Requirements

### FR-01: Recording Ingestion
- **Requirement Name:** Ingest raw EEG/ECG recording.
- **Description:** Accept raw, continuous, digitised EEG and/or ECG recordings together with metadata (sampling rate, channel montage/count, subject identifier).
- **Inputs:** Raw signal file(s), sampling rate, channel labels, subject/session identifier.
- **Processing:** Validate file integrity and metadata completeness; reject or flag incomplete submissions.
- **Expected Output:** Stored, validated recording entry available for preprocessing.
- **Actors:** EEG/ECG Technician, Acquisition Device (automated upload).
- **Priority:** High.

### FR-02: Signal Preprocessing
- **Requirement Name:** Preprocess raw signal.
- **Description:** Apply notch filtering (50/60 Hz), band-pass filtering, re-referencing, resampling to configurable target sampling rate, linear detrending for EEG, and artifact correction for ECG.
- **Inputs:** Validated raw recording.
- **Processing:** Apply filter chain; downsample/upsample; detrend signals.
- **Expected Output:** Cleaned, resampled signal ready for artifact handling.
- **Priority:** High.

### FR-03: Artifact Detection and Handling
- **Requirement Name:** Detect and handle signal artifacts.
- **Description:** Detect ocular, muscular, motion, electrode, or line-noise artifacts; apply ICLabel/ICA-based rejection for EEG or amplitude-threshold cycle-level stitching for ECG.
- **Inputs:** Preprocessed signal.
- **Expected Output:** Artifact-cleaned signal and log of removed/flagged segments.
- **Priority:** High.

### FR-04: Signal Segmentation
- **Requirement Name:** Segment signal into analysis windows.
- **Description:** Divide continuous recording into fixed-length analysis windows with configurable overlap (e.g., 1000-sample segments in ELBND; 1-4 second patches in LEAD; 10-60 second windows in EHANet).
- **Inputs:** Cleaned signal, window length, overlap ratio.
- **Expected Output:** Labelled signal segments per subject.
- **Priority:** High.

### FR-05: EEG Feature Extraction
- **Requirement Name:** Extract EEG-based features.
- **Description:** Compute per-segment and channel ELBND novelty descriptors via adaptive linear predictive filtering or learned embeddings from a gated temporal-spatial Transformer backbone (LEAD-style).
- **Inputs:** EEG segments, channel configuration, selected method.
- **Expected Output:** Feature vector or embedding per EEG segment.
- **Priority:** High.

### FR-06: ECG/HRV Feature Extraction
- **Requirement Name:** Extract ECG sequence and HRV features.
- **Description:** Detect R-peaks (Pan-Tompkins algorithm), extract RR intervals, derive time-domain, frequency-domain (Welch PSD), and nonlinear HRV metrics (SD1, SD2, FuzzyEn, SampEn, heart rate fragmentation), alongside deep sequence embeddings via 1D residual CNN.
- **Inputs:** ECG segments.
- **Expected Output:** HRV feature vector and deep ECG embedding per segment.
- **Priority:** High.

### FR-07: Feature Fusion and Segment-Level Classification
- **Requirement Name:** Fuse features and classify segment.
- **Description:** Classify each segment into diagnostic categories (Normal Control, MCI, AD, and optionally FTD) using single stream or cross-attention fusion of deep and handcrafted features.
- **Inputs:** EEG feature vector and/or ECG/HRV feature vector and deep embedding.
- **Expected Output:** Segment-level class probabilities.
- **Priority:** High.

### FR-08: Subject-Level Aggregation
- **Requirement Name:** Aggregate segment-level predictions to subject level.
- **Description:** Combine all segment-level predictions for a subject into a unified diagnostic result using majority voting, soft voting/probability averaging, or threshold comparison.
- **Inputs:** Set of segment-level predictions for a subject.
- **Expected Output:** Single subject-level diagnostic label and confidence score.
- **Priority:** High.

### FR-09: Report Generation
- **Requirement Name:** Generate subject-level report.
- **Description:** Generate human-readable reports presenting predicted diagnostic category, confidence scores, supporting biomarker summaries (HRV values, channel novelty), and clinical decision-support disclaimers.
- **Inputs:** Subject-level result, supporting feature summaries.
- **Expected Output:** Subject-level report (viewable on-screen or exportable).
- **Priority:** High.

### FR-10: Model Training, Validation and Cross-Validation
- **Requirement Name:** Train and validate classification models.
- **Description:** Support subject-independent cross-validation protocols (leave-p-out, stratified subject-wise 80%/10%/10% splits) and report standard metrics (sensitivity, specificity, accuracy, precision, F1-score, AUROC, AUPRC) at both segment and subject levels.
- **Inputs:** Labelled dataset, validation configuration.
- **Expected Output:** Trained model artifacts and evaluation reports.
- **Priority:** Medium.

### FR-11: Model and Dataset Management
- **Requirement Name:** Manage models and datasets.
- **Description:** Store, version, and retrieve trained model artifacts and dataset metadata; associate subject-level results with exact model versions used.
- **Inputs:** Trained model artifacts, dataset metadata.
- **Expected Output:** Queryable model repository.
- **Priority:** Medium.

### FR-12: Multi-Modality Configuration (Proposed)
- **Requirement Name:** Configure single- or multi-modality operation.
- **Description:** Allow configuration of EEG-only, ECG/HRV-only, or fused multi-modal classification pipelines.
- **Inputs:** Available recording modalities, configuration settings.
- **Expected Output:** Configured classification pipeline.
- **Priority:** Low (proposed extension).

---

## 4. Non-Functional Requirements

- **NFR-01 (Performance):** Approach reported literature benchmarks (~89-91% sensitivity/specificity for single-channel EEG ELBND; ~87% subject-level accuracy for AD vs. NC ECG/HRV EHANet; up to 100% on binary LEAD benchmarks).
- **NFR-02 (Reliability):** Subject-level aggregation shall stabilize and reduce prediction variance relative to segment-level predictions.
- **NFR-03 (Availability):** Operational availability during clinical workflows.
- **NFR-04 (Security):** Role-based access control for raw recordings, extracted features, and clinical reports.
- **NFR-05 (Privacy):** Anonymization and data-protection adherence for subject demographic and physiological records.
- **NFR-06 (Scalability):** Scale to large multi-center cohorts (>2,000 subjects) without architectural redesign.
- **NFR-07 (Maintainability):** Modular architecture permitting independent substitution of feature extraction or classification backbones.
- **NFR-08 (Usability):** Intuitive clinician-facing interface requiring no programming or data science expertise.
- **NFR-09 (Compatibility):** Support heterogeneous acquisition devices and sampling rates without code alteration.
- **NFR-10 (Data Integrity):** End-to-end traceability linking reports to raw recordings, feature sets, and model versions.
- **NFR-11 (Backup & Recovery):** Scheduled backup and restoration capabilities for data and model weights.
- **NFR-12 (Logging & Monitoring):** Comprehensive logging of artifact removal, model inference, and cross-validation metrics.

---

## 5. Use Cases

### UC-01: Submit and Classify a New Recording
- **Actor:** EEG/ECG Technician.
- **Main Flow:**
  1. Technician uploads raw recording and metadata (FR-01).
  2. System validates, preprocesses (FR-02), and handles artifacts (FR-03).
  3. System segments signal (FR-04) and extracts features (FR-05/FR-06).
  4. System executes segment classification (FR-07) and subject aggregation (FR-08).
  5. System generates clinical report (FR-09) and notifies clinician.

### UC-02: Review Subject-Level Report
- **Actor:** Clinician.
- **Main Flow:**
  1. Clinician opens subject report.
  2. System displays predicted category, confidence score, and supporting biomarker summaries.
  3. Clinician reviews evidence and records clinical assessment.

### UC-03: Train or Retrain a Classification Model
- **Actor:** Researcher / Data Scientist.
- **Main Flow:**
  1. Researcher selects dataset and feature extraction/model architecture.
  2. Researcher configures subject-independent validation protocol (FR-10).
  3. System partitions data by subject, trains model, computes metrics, and persists artifact in model repository (FR-11).

---

## 6. Acceptance Criteria
- Successful ingestion, preprocessing, segmentation, and feature extraction across standard EEG and ECG formats.
- Production of subject-level classification and confidence scores for AD vs. Control tasks matching reference literature levels.
- Verification that subject-level aggregation improves classification stability over segment-level predictions.
- Automated generation of structured clinical reports with full error logging for invalid recordings.
