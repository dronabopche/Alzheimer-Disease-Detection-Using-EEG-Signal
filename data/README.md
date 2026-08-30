# Dataset Management and Data Sources

This directory contains datasets and preprocessing scripts for ECG-based Alzheimer's Disease detection.

---

## Directory Organization

- `raw/`: Place original, unprocessed ECG recordings here (e.g., WFDB format files `.dat`, `.hea`, `.atr`, `.mat`, or raw `.csv` signals). Files in this directory are ignored by Git.
- `processed/`: Stores cleaned, segmented, and normalized ECG arrays, feature matrices (`features.csv`), and train/test split partitions.

---

## Data Sources and Provenance

Alzheimer's Disease (AD) is characterized by early impairment of the Central Autonomic Network (CAN), resulting in altered Heart Rate Variability (HRV) metrics and morphological abnormalities in electrocardiogram (ECG) signals.

Recommended open-access datasets and research repositories:

1. **PhysioNet Autonomic and Cardiovascular Databases**:
   - The MIT-BIH Arrhythmia and Normal Sinus Rhythm Databases (for baseline physiological comparisons).
   - Link: https://physionet.org/about/database/
2. **Alzheimer's Disease Neuroimaging Initiative (ADNI) Clinical Biomarker Repositories**:
   - Autonomic function and vital signs ECG sub-studies.
   - Link: https://adni.loni.usc.edu/
3. **Open Access Clinical ECG Repositories (Zenodo / IEEE DataPort / Kaggle)**:
   - Dementia vs. Healthy Controls Holter ECG records.
   - 24-hour ambulatory ECG recordings for circadian HRV analysis.

---

## Synthetic Benchmark ECG Generator

For development, testing, and automated continuous integration without proprietary clinical records, the project includes an automated synthetic ECG generator (`src.data_loader.generate_benchmark_ecg_dataset`).

This generator simulates:
- Lead-II ECG waveforms using modified Daubechies/Gaussian wavelets.
- Autonomic tone modulation:
  - Healthy Controls: Normal respiratory sinus arrhythmia (RSA), robust LF and HF power, higher RMSSD/SDNN.
  - Alzheimer's Disease: Attenuated parasympathetic modulation, depressed HF component, elevated LF/HF ratio, reduced non-linear complexity (lower Sample Entropy and restricted Poincaré geometry).

---

## Data Ingestion Format

When adding external clinical recordings to `data/raw/`:

1. Tabular CSV Format:
   - Each file should contain a timestamp/sample column and at least one ECG channel column (`ECG_Lead_II` or `signal`).
   - Metadata files must indicate subject ID, clinical label (`0` for Healthy Control, `1` for Alzheimer's Disease / Mild Cognitive Impairment), age, and gender.

2. WFDB Format:
   - Pairs of `.hea` and `.dat` files readable via the `wfdb` library.
