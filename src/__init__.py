"""
Alzheimer's Disease Detection Using ECG Signals
Package Initialization
"""

from .preprocessing import preprocess_ecg, detect_r_peaks, bandpass_filter, notch_filter
from .feature_extraction import extract_all_features, extract_time_domain, extract_frequency_domain, extract_nonlinear_features
from .data_loader import load_or_generate_dataset, generate_benchmark_ecg_dataset
from .models import ECG_CNN_BiLSTM, get_ml_models
from .evaluate import evaluate_predictions, plot_confusion_matrix, plot_roc_curve

__version__ = "1.0.0"
__all__ = [
    "preprocess_ecg",
    "detect_r_peaks",
    "bandpass_filter",
    "notch_filter",
    "extract_all_features",
    "extract_time_domain",
    "extract_frequency_domain",
    "extract_nonlinear_features",
    "load_or_generate_dataset",
    "generate_benchmark_ecg_dataset",
    "ECG_CNN_BiLSTM",
    "get_ml_models",
    "evaluate_predictions",
    "plot_confusion_matrix",
    "plot_roc_curve",
]
