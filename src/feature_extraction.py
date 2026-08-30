"""
HRV Feature Extraction Module
Extracts Time-Domain, Frequency-Domain (Welch PSD), and Non-Linear (Poincare, Sample Entropy) metrics.
"""

import numpy as np
from scipy.signal import welch
from scipy.interpolate import interp1d
from .preprocessing import detect_r_peaks, extract_rr_intervals


def extract_time_domain(rr_intervals):
    """
    Extract statistical time-domain HRV metrics from an RR-interval series (in ms).
    
    Parameters:
        rr_intervals (np.ndarray): RR intervals in milliseconds.
        
    Returns:
        dict: Dictionary of time-domain features.
    """
    if len(rr_intervals) < 2:
        return {
            "mean_rr": 0.0,
            "std_rr": 0.0,
            "mean_hr": 0.0,
            "std_hr": 0.0,
            "rmssd": 0.0,
            "sdsd": 0.0,
            "pnn50": 0.0,
            "pnn20": 0.0,
            "cv_rr": 0.0,
            "range_rr": 0.0,
        }

    # Instantaneous Heart Rate in beats per minute
    hr = 60000.0 / rr_intervals

    mean_rr = float(np.mean(rr_intervals))
    std_rr = float(np.std(rr_intervals, ddof=1)) if len(rr_intervals) > 1 else 0.0
    mean_hr = float(np.mean(hr))
    std_hr = float(np.std(hr, ddof=1)) if len(hr) > 1 else 0.0

    # Successive differences
    diff_rr = np.diff(rr_intervals)
    rmssd = float(np.sqrt(np.mean(diff_rr ** 2))) if len(diff_rr) > 0 else 0.0
    sdsd = float(np.std(diff_rr, ddof=1)) if len(diff_rr) > 1 else 0.0

    # Percentage of differences exceeding thresholds
    nn50 = np.sum(np.abs(diff_rr) > 50.0)
    pnn50 = float((nn50 / len(diff_rr)) * 100.0) if len(diff_rr) > 0 else 0.0

    nn20 = np.sum(np.abs(diff_rr) > 20.0)
    pnn20 = float((nn20 / len(diff_rr)) * 100.0) if len(diff_rr) > 0 else 0.0

    cv_rr = float(std_rr / mean_rr) if mean_rr > 0 else 0.0
    range_rr = float(np.ptp(rr_intervals))

    return {
        "mean_rr": mean_rr,
        "std_rr": std_rr,
        "mean_hr": mean_hr,
        "std_hr": std_hr,
        "rmssd": rmssd,
        "sdsd": sdsd,
        "pnn50": pnn50,
        "pnn20": pnn20,
        "cv_rr": cv_rr,
        "range_rr": range_rr,
    }


def extract_frequency_domain(rr_intervals, fs_resample=4.0):
    """
    Extract spectral frequency-domain HRV features using Welch's Power Spectral Density.
    
    Bands:
    - VLF: 0.0033 to 0.04 Hz
    - LF: 0.04 to 0.15 Hz
    - HF: 0.15 to 0.40 Hz
    
    Parameters:
        rr_intervals (np.ndarray): RR intervals in milliseconds.
        fs_resample (float): Resampling frequency for interpolation in Hz.
        
    Returns:
        dict: Spectral power metrics and ratios.
    """
    default_freq = {
        "vlf_power": 0.0,
        "lf_power": 0.0,
        "hf_power": 0.0,
        "total_power": 0.0,
        "lf_hf_ratio": 1.0,
        "lf_nu": 50.0,
        "hf_nu": 50.0,
    }

    if len(rr_intervals) < 4:
        return default_freq

    # Cumulative time series in seconds
    time_series = np.cumsum(rr_intervals) / 1000.0
    duration = time_series[-1] - time_series[0]

    if duration <= 0:
        return default_freq

    # Resample to uniform grid
    num_samples = int(duration * fs_resample)
    if num_samples < 8:
        return default_freq

    t_uniform = np.linspace(time_series[0], time_series[-1], num_samples)
    try:
        interp_func = interp1d(time_series, rr_intervals, kind="linear", fill_value="extrapolate")
        rr_resampled = interp_func(t_uniform)
    except Exception:
        return default_freq

    # Remove mean for PSD estimation
    rr_zero_mean = rr_resampled - np.mean(rr_resampled)

    # Compute Welch PSD
    nperseg = min(len(rr_zero_mean), int(256 * (fs_resample / 4.0)))
    if nperseg < 4:
        nperseg = len(rr_zero_mean)

    freqs, psd = welch(rr_zero_mean, fs=fs_resample, nperseg=nperseg)

    # Integrate spectral powers in respective frequency bands
    vlf_mask = (freqs >= 0.0033) & (freqs < 0.04)
    lf_mask = (freqs >= 0.04) & (freqs < 0.15)
    hf_mask = (freqs >= 0.15) & (freqs <= 0.40)
    total_mask = (freqs >= 0.0033) & (freqs <= 0.40)

    # Use trapezoidal integration
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    vlf_power = float(np.sum(psd[vlf_mask]) * df) if np.any(vlf_mask) else 0.0
    lf_power = float(np.sum(psd[lf_mask]) * df) if np.any(lf_mask) else 0.0
    hf_power = float(np.sum(psd[hf_mask]) * df) if np.any(hf_mask) else 0.0
    total_power = float(np.sum(psd[total_mask]) * df) if np.any(total_mask) else (vlf_power + lf_power + hf_power)

    # Avoid zero division
    safe_hf = max(hf_power, 1e-6)
    lf_hf_ratio = float(lf_power / safe_hf)

    denom_nu = max(lf_power + hf_power, 1e-6)
    lf_nu = float((lf_power / denom_nu) * 100.0)
    hf_nu = float((hf_power / denom_nu) * 100.0)

    return {
        "vlf_power": vlf_power,
        "lf_power": lf_power,
        "hf_power": hf_power,
        "total_power": total_power,
        "lf_hf_ratio": lf_hf_ratio,
        "lf_nu": lf_nu,
        "hf_nu": hf_nu,
    }


def calculate_sample_entropy(time_series, m=2, r=0.2):
    """
    Calculate Sample Entropy (SampEn) for an interval series.
    
    Parameters:
        time_series (np.ndarray): 1D array of values.
        m (int): Embedding dimension.
        r (float): Tolerance threshold fraction of standard deviation.
        
    Returns:
        float: Sample Entropy value.
    """
    N = len(time_series)
    if N <= m + 1:
        return 0.0

    sigma = np.std(time_series)
    if sigma == 0:
        return 0.0
    r_val = r * sigma

    def _phi(dim):
        # Create embedding patterns
        patterns = np.array([time_series[i:i + dim] for i in range(N - dim + 1)])
        count = 0
        total_pairs = (len(patterns) * (len(patterns) - 1)) / 2.0
        if total_pairs == 0:
            return 1e-6
        for i in range(len(patterns)):
            # Chebyshev (Chebyshev/infinity norm distance)
            dist = np.max(np.abs(patterns[i + 1:] - patterns[i]), axis=1) if i < len(patterns) - 1 else np.array([])
            count += np.sum(dist < r_val)
        return count / total_pairs

    b_m = _phi(m)
    a_m = _phi(m + 1)

    if b_m == 0 or a_m == 0:
        return 0.0

    sampen = -np.log(max(a_m / b_m, 1e-6))
    return float(max(0.0, sampen))


def extract_nonlinear_features(rr_intervals):
    """
    Extract non-linear HRV dynamics including Poincare plot descriptors and Sample Entropy.
    
    Parameters:
        rr_intervals (np.ndarray): RR intervals in milliseconds.
        
    Returns:
        dict: Non-linear HRV descriptors.
    """
    if len(rr_intervals) < 3:
        return {
            "sd1": 0.0,
            "sd2": 0.0,
            "sd_ratio": 1.0,
            "ellipse_area": 0.0,
            "sample_entropy": 0.0,
        }

    # Poincare geometry
    diff_rr = np.diff(rr_intervals)
    sd1 = float(np.sqrt(0.5 * np.var(diff_rr, ddof=1))) if len(diff_rr) > 1 else 0.0

    var_rr = np.var(rr_intervals, ddof=1) if len(rr_intervals) > 1 else 0.0
    sd2_sq = 2.0 * var_rr - 0.5 * np.var(diff_rr, ddof=1) if len(diff_rr) > 1 else 0.0
    sd2 = float(np.sqrt(max(0.0, sd2_sq)))

    sd_ratio = float(sd1 / sd2) if sd2 > 0 else 1.0
    ellipse_area = float(np.pi * sd1 * sd2)

    # Sample entropy
    sampen = calculate_sample_entropy(rr_intervals, m=2, r=0.2)

    return {
        "sd1": sd1,
        "sd2": sd2,
        "sd_ratio": sd_ratio,
        "ellipse_area": ellipse_area,
        "sample_entropy": sampen,
    }


def extract_all_features(signal, fs=250):
    """
    Complete feature extraction pipeline for a single ECG segment.
    Detects R-peaks, calculates RR intervals, and extracts Time, Frequency, and Non-linear metrics.
    
    Parameters:
        signal (np.ndarray): Preprocessed ECG segment.
        fs (int/float): Sampling rate in Hz.
        
    Returns:
        dict: Combined feature dictionary.
    """
    r_peaks = detect_r_peaks(signal, fs=fs)
    rr_intervals = extract_rr_intervals(r_peaks, fs=fs)

    time_feats = extract_time_domain(rr_intervals)
    freq_feats = extract_frequency_domain(rr_intervals)
    nonlin_feats = extract_nonlinear_features(rr_intervals)

    features = {**time_feats, **freq_feats, **nonlin_feats}
    features["num_peaks"] = int(len(r_peaks))
    return features
