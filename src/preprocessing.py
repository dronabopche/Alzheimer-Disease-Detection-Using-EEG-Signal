"""
ECG Signal Preprocessing and R-Peak Detection Module
Includes Butterworth filtering, notch filtering, normalization, and Pan-Tompkins QRS detection.
"""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, find_peaks


def bandpass_filter(signal, lowcut=0.5, highcut=45.0, fs=250, order=4):
    """
    Apply zero-phase Butterworth bandpass filter to ECG signal.
    
    Parameters:
        signal (np.ndarray): 1D raw ECG time series.
        lowcut (float): Lower cutoff frequency in Hz.
        highcut (float): Upper cutoff frequency in Hz.
        fs (int/float): Sampling rate in Hz.
        order (int): Filter order.
        
    Returns:
        np.ndarray: Bandpass filtered ECG signal.
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    
    # Ensure frequency bounds are valid
    low = max(0.001, min(low, 0.99))
    high = max(low + 0.001, min(high, 0.99))
    
    b, a = butter(order, [low, high], btype="bandpass")
    filtered = filtfilt(b, a, signal)
    return filtered


def notch_filter(signal, notch_freq=50.0, fs=250, quality_factor=30.0):
    """
    Apply IIR notch filter to remove electrical powerline interference (50 Hz or 60 Hz).
    
    Parameters:
        signal (np.ndarray): 1D ECG signal.
        notch_freq (float): Frequency to attenuate (Hz).
        fs (int/float): Sampling rate in Hz.
        quality_factor (float): Quality factor of notch filter.
        
    Returns:
        np.ndarray: Notch-filtered ECG signal.
    """
    nyquist = 0.5 * fs
    if notch_freq >= nyquist:
        return signal  # Notch frequency above Nyquist limit
        
    w0 = notch_freq / nyquist
    b, a = iirnotch(w0, quality_factor)
    filtered = filtfilt(b, a, signal)
    return filtered


def normalize_signal(signal, method="z_score"):
    """
    Normalize ECG signal amplitudes.
    
    Parameters:
        signal (np.ndarray): 1D ECG signal.
        method (str): Normalization method ('z_score', 'min_max', or 'none').
        
    Returns:
        np.ndarray: Normalized signal.
    """
    if method == "z_score":
        std = np.std(signal)
        if std == 0:
            return signal - np.mean(signal)
        return (signal - np.mean(signal)) / std
    elif method == "min_max":
        s_min = np.min(signal)
        s_max = np.max(signal)
        if s_max == s_min:
            return np.zeros_like(signal)
        return (signal - s_min) / (s_max - s_min)
    else:
        return signal


def detect_r_peaks(signal, fs=250):
    """
    Detect R-peaks in filtered ECG signal using a Pan-Tompkins inspired algorithm.
    
    Steps:
    1. Bandpass filter (5-15 Hz) to isolate QRS energy.
    2. Five-point derivative to capture QRS slope.
    3. Squaring function to amplify high-frequency QRS complexes.
    4. Moving average window integration (~150 ms).
    5. Adaptive peak finding on integrated signal and threshold mapping to raw signal.
    
    Parameters:
        signal (np.ndarray): Preprocessed ECG signal.
        fs (int/float): Sampling rate in Hz.
        
    Returns:
        np.ndarray: Array of sample indices corresponding to detected R-peaks.
    """
    signal = np.asarray(signal, dtype=np.float64)
    N = len(signal)
    if N < int(fs * 0.5):
        return np.array([], dtype=int)

    # 1. Bandpass filtering for QRS energy isolation (5 - 15 Hz)
    nyquist = 0.5 * fs
    low = max(0.01, 5.0 / nyquist)
    high = min(0.95, 15.0 / nyquist)
    b, a = butter(2, [low, high], btype="bandpass")
    filtered_qrs = filtfilt(b, a, signal)

    # 2. Derivative filter
    diff = np.diff(filtered_qrs)
    diff = np.append(diff, diff[-1])

    # 3. Squaring
    squared = diff ** 2

    # 4. Moving Average Window Integration (approx 150 ms window)
    window_width = max(1, int(0.15 * fs))
    kernel = np.ones(window_width) / window_width
    integrated = np.convolve(squared, kernel, mode="same")

    # 5. Peak Finding on Integrated Signal
    min_distance = int(0.35 * fs)  # Minimum distance between beats (max 170 bpm)
    threshold = np.mean(integrated) + 0.5 * np.std(integrated)
    integrated_peaks, _ = find_peaks(integrated, distance=min_distance, height=threshold)

    # If no peaks found with strict threshold, use lower threshold
    if len(integrated_peaks) < 2:
        threshold = np.mean(integrated) * 0.5
        integrated_peaks, _ = find_peaks(integrated, distance=min_distance, height=threshold)

    # Refine peak locations by finding local maximum in original filtered signal
    search_radius = int(0.1 * fs)  # +/- 100 ms
    r_peaks = []
    for pk in integrated_peaks:
        start_idx = max(0, pk - search_radius)
        end_idx = min(N, pk + search_radius)
        if start_idx < end_idx:
            local_max_idx = start_idx + np.argmax(signal[start_idx:end_idx])
            r_peaks.append(local_max_idx)

    r_peaks = np.unique(r_peaks)
    return r_peaks.astype(int)


def extract_rr_intervals(r_peaks, fs=250, remove_outliers=True):
    """
    Compute RR interval series in milliseconds from detected R-peak sample indices.
    
    Parameters:
        r_peaks (np.ndarray): Indices of R-peaks.
        fs (int/float): Sampling rate in Hz.
        remove_outliers (bool): Reject physiologically implausible intervals (<300 ms or >2000 ms).
        
    Returns:
        np.ndarray: RR intervals in milliseconds.
    """
    if len(r_peaks) < 2:
        return np.array([], dtype=np.float64)

    # Calculate intervals in milliseconds
    rr_intervals = (np.diff(r_peaks) / fs) * 1000.0

    if remove_outliers:
        # Physiological boundaries: 300 ms (200 bpm) to 2000 ms (30 bpm)
        valid_mask = (rr_intervals >= 300.0) & (rr_intervals <= 2000.0)
        rr_intervals = rr_intervals[valid_mask]

    return rr_intervals


def preprocess_ecg(raw_signal, fs=250, lowcut=0.5, highcut=45.0, notch_freq=50.0, normalize="z_score"):
    """
    Complete preprocessing pipeline for an ECG signal record.
    
    Parameters:
        raw_signal (np.ndarray): 1D raw ECG time series.
        fs (int/float): Sampling rate in Hz.
        lowcut (float): Lower bandpass cutoff.
        highcut (float): Upper bandpass cutoff.
        notch_freq (float): Notch filter frequency (50 or 60 Hz).
        normalize (str): Normalization type ('z_score', 'min_max', or 'none').
        
    Returns:
        np.ndarray: Cleaned and normalized ECG signal.
    """
    # 1. Bandpass filter
    bp_filtered = bandpass_filter(raw_signal, lowcut=lowcut, highcut=highcut, fs=fs)
    
    # 2. Notch filter for mains interference
    notch_filtered = notch_filter(bp_filtered, notch_freq=notch_freq, fs=fs)
    
    # 3. Normalization
    normalized = normalize_signal(notch_filtered, method=normalize)
    
    return normalized
