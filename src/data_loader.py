"""
Data Ingestion, Benchmark Signal Generation, and PyTorch Dataset Classes.
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from .preprocessing import preprocess_ecg
from .feature_extraction import extract_all_features


def generate_single_ecg_trace(duration_sec=30, fs=250, heart_rate=70.0, is_alzheimer=False, noise_level=0.03, seed=None):
    """
    Generate a physiologically grounded Lead-II ECG waveform simulating
    autonomic tone characteristics of Healthy Controls vs. Alzheimer's Disease patients.
    
    Parameters:
        duration_sec (float): Signal length in seconds.
        fs (int): Sampling frequency in Hz.
        heart_rate (float): Base heart rate in beats per minute.
        is_alzheimer (bool): If True, simulate autonomic vagal withdrawal and reduced complexity.
        noise_level (float): Baseline Gaussian noise magnitude.
        seed (int, optional): Random seed.
        
    Returns:
        np.ndarray: Simulated Lead-II ECG voltage array (in mV).
    """
    if seed is not None:
        np.random.seed(seed)

    total_samples = int(duration_sec * fs)
    time_array = np.linspace(0, duration_sec, total_samples, endpoint=False)
    
    # Generate beat timestamps with Heart Rate Variability
    base_rr = 60.0 / heart_rate  # in seconds
    rr_intervals = []
    current_time = 0.1
    
    # Autonomic Modulation Parameters
    if is_alzheimer:
        # Attenuated HRV, depressed parasympathetic modulation (HF), lower complexity
        rsa_amplitude = 0.015  # Respiratory sinus arrhythmia amplitude
        rsa_freq = 0.25        # 0.25 Hz breathing rate
        lf_amplitude = 0.035   # LF sympathetic modulation
        lf_freq = 0.08
        noise_variance = 0.01
    else:
        # Healthy autonomic tone: robust HF vagal modulation, higher variability
        rsa_amplitude = 0.065
        rsa_freq = 0.25
        lf_amplitude = 0.040
        lf_freq = 0.09
        noise_variance = 0.025

    while current_time < duration_sec:
        # Modulate RR interval with respiratory and sympathetic waves
        delta_hf = rsa_amplitude * np.sin(2 * np.pi * rsa_freq * current_time)
        delta_lf = lf_amplitude * np.sin(2 * np.pi * lf_freq * current_time)
        rand_jitter = np.random.normal(0, noise_variance)
        
        rr_step = base_rr + delta_hf + delta_lf + rand_jitter
        rr_step = max(0.4, min(1.5, rr_step))  # Keep within 40 to 150 bpm
        rr_intervals.append(rr_step)
        current_time += rr_step

    beat_times = np.cumsum(rr_intervals)
    beat_times = beat_times[beat_times < duration_sec - 0.2]

    # Synthesize Lead-II ECG waveform from individual waves (P, Q, R, S, T)
    ecg = np.zeros(total_samples)

    # Lead-II Gaussian wave components: (amplitude, duration_sec, time_offset_from_R)
    p_amp, p_width, p_offset = (0.12, 0.05, -0.16)
    q_amp, q_width, q_offset = (-0.15, 0.025, -0.04)
    r_amp, r_width, r_offset = (1.20, 0.03, 0.0)
    s_amp, s_width, s_offset = (-0.25, 0.035, 0.05)
    t_amp, t_width, t_offset = (0.28, 0.09, 0.22)

    # Subtle QRS morphology changes in neurodegeneration
    if is_alzheimer:
        r_amp *= 0.92
        t_amp *= 0.88

    for b_time in beat_times:
        # P-wave
        t_p = b_time + p_offset
        ecg += p_amp * np.exp(-0.5 * ((time_array - t_p) / p_width) ** 2)
        # Q-wave
        t_q = b_time + q_offset
        ecg += q_amp * np.exp(-0.5 * ((time_array - t_q) / q_width) ** 2)
        # R-peak
        t_r = b_time + r_offset
        ecg += r_amp * np.exp(-0.5 * ((time_array - t_r) / r_width) ** 2)
        # S-wave
        t_s = b_time + s_offset
        ecg += s_amp * np.exp(-0.5 * ((time_array - t_s) / s_width) ** 2)
        # T-wave
        t_t = b_time + t_offset
        ecg += t_amp * np.exp(-0.5 * ((time_array - t_t) / t_width) ** 2)

    # Add physiological baseline drift (respiratory baseline wander)
    ecg += 0.08 * np.sin(2 * np.pi * 0.2 * time_array)
    # Add 50 Hz powerline hum
    ecg += 0.02 * np.sin(2 * np.pi * 50.0 * time_array)
    # Add wideband Gaussian noise
    ecg += np.random.normal(0, noise_level, total_samples)

    return ecg


def generate_benchmark_ecg_dataset(num_subjects=60, duration_sec=30, fs=250, seed=42):
    """
    Create a balanced benchmark dataset of Healthy Controls and Alzheimer's Disease subjects.
    
    Parameters:
        num_subjects (int): Total number of subjects (50% HC, 50% AD).
        duration_sec (float): Recording duration per subject in seconds.
        fs (int): Sampling frequency in Hz.
        seed (int): Base random seed.
        
    Returns:
        tuple: (list_of_ecg_arrays, list_of_labels, list_of_subject_ids)
    """
    np.random.seed(seed)
    signals = []
    labels = []
    subject_ids = []

    half = num_subjects // 2

    # Healthy Controls (Label 0)
    for i in range(half):
        subj_seed = seed + i
        hr = np.random.uniform(62.0, 78.0)
        sig = generate_single_ecg_trace(duration_sec=duration_sec, fs=fs, heart_rate=hr, is_alzheimer=False, seed=subj_seed)
        signals.append(sig)
        labels.append(0)
        subject_ids.append(f"HC_{i+1:03d}")

    # Alzheimer's Disease Cohort (Label 1)
    for i in range(half):
        subj_seed = seed + 1000 + i
        hr = np.random.uniform(68.0, 84.0)
        sig = generate_single_ecg_trace(duration_sec=duration_sec, fs=fs, heart_rate=hr, is_alzheimer=True, seed=subj_seed)
        signals.append(sig)
        labels.append(1)
        subject_ids.append(f"AD_{i+1:03d}")

    return signals, labels, subject_ids


def segment_signal(signal, window_samples=2500, overlap_ratio=0.5):
    """
    Partition continuous ECG trace into overlapping fixed-length windows.
    
    Parameters:
        signal (np.ndarray): 1D ECG array.
        window_samples (int): Segment length in samples (e.g., 2500 samples for 10s at 250 Hz).
        overlap_ratio (float): Overlap between successive windows (0.0 to 0.9).
        
    Returns:
        np.ndarray: 2D array of segments with shape (num_segments, window_samples).
    """
    step = int(window_samples * (1.0 - overlap_ratio))
    if step <= 0:
        step = window_samples

    segments = []
    num_samples = len(signal)
    for start in range(0, num_samples - window_samples + 1, step):
        seg = signal[start:start + window_samples]
        segments.append(seg)

    return np.array(segments) if len(segments) > 0 else np.empty((0, window_samples))


def build_feature_dataset(signals, labels, fs=250, window_samples=2500, overlap_ratio=0.5):
    """
    Process raw ECG signals, segment them, and compute tabular HRV feature matrices alongside raw segments.
    
    Returns:
        tuple: (X_features_df, X_raw_segments, y_labels)
    """
    feature_rows = []
    raw_segments = []
    segment_labels = []

    for sig, label in zip(signals, labels):
        # Clean signal
        cleaned_sig = preprocess_ecg(sig, fs=fs)
        segs = segment_signal(cleaned_sig, window_samples=window_samples, overlap_ratio=overlap_ratio)

        for seg in segs:
            feats = extract_all_features(seg, fs=fs)
            feature_rows.append(feats)
            raw_segments.append(seg)
            segment_labels.append(label)

    features_df = pd.DataFrame(feature_rows)
    raw_segments_arr = np.array(raw_segments)
    labels_arr = np.array(segment_labels, dtype=int)

    # Impute potential NaNs with median values
    features_df = features_df.fillna(features_df.median())

    return features_df, raw_segments_arr, labels_arr


def load_or_generate_dataset(data_dir="data/raw", fs=250, window_sec=10, overlap_ratio=0.5):
    """
    Load real ECG records from data_dir if available, or generate reproducible benchmark dataset.
    """
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    
    if len(csv_files) > 0:
        print(f"Loading {len(csv_files)} local ECG recording files from {data_dir}...")
        signals = []
        labels = []
        subject_ids = []
        for path in csv_files:
            fname = os.path.basename(path).lower()
            df = pd.read_csv(path)
            col = [c for c in df.columns if "ecg" in c.lower() or "signal" in c.lower() or "lead" in c.lower()]
            sig = df[col[0]].values if len(col) > 0 else df.iloc[:, 0].values
            signals.append(sig)
            # Label heuristic from filename
            label = 1 if ("ad" in fname or "alzheimer" in fname or "dementia" in fname) else 0
            labels.append(label)
            subject_ids.append(os.path.splitext(fname)[0])
    else:
        print("No raw clinical files found in data/raw. Generating physiological benchmark dataset...")
        signals, labels, subject_ids = generate_benchmark_ecg_dataset(num_subjects=60, duration_sec=30, fs=fs, seed=42)

    window_samples = int(window_sec * fs)
    X_features, X_raw, y = build_feature_dataset(signals, labels, fs=fs, window_samples=window_samples, overlap_ratio=overlap_ratio)
    
    return X_features, X_raw, y, subject_ids


class ECGDataset(Dataset):
    """
    PyTorch Dataset for 1D raw ECG time series.
    """
    def __init__(self, raw_segments, labels):
        # Shape: (N, 1, sequence_length)
        if raw_segments.ndim == 2:
            self.data = torch.tensor(raw_segments, dtype=torch.float32).unsqueeze(1)
        else:
            self.data = torch.tensor(raw_segments, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]
