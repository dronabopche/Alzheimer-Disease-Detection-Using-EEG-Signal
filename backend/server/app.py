import os
import sys
import json
import glob
import io
import tempfile
from types import SimpleNamespace
from flask import Flask, render_template, jsonify, request, send_file
import numpy as np
import pandas as pd
import scipy.signal as signal
import torch

# Prevent MNE/Matplotlib from attempting to write ~/.mne or ~/.matplotlib on read-only serverless filesystems
os.environ.setdefault('MNE_DONTWRITE_HOME', 'true')
os.environ.setdefault('MPLCONFIGDIR', os.path.join(tempfile.gettempdir(), 'matplotlib'))

# Base paths
SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SERVER_DIR)  # backend/
PROJECT_ROOT = os.path.dirname(BASE_DIR)  # repository root
TRAINING_LEAD_DIR = os.path.join(BASE_DIR, 'training', 'lead_eeg')
if TRAINING_LEAD_DIR not in sys.path:
    sys.path.insert(0, TRAINING_LEAD_DIR)

from models import LEADv2
from data_provider.uea import normalize_batch_ts

FRONTEND_DIR = os.path.join(PROJECT_ROOT, 'frontend')

app = Flask(
    __name__,
    template_folder=os.path.join(FRONTEND_DIR, 'templates'),
    static_folder=os.path.join(FRONTEND_DIR, 'static'),
)
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.jinja_env.auto_reload = True


@app.before_request
def _handle_cors_preflight():
    if request.method == 'OPTIONS':
        return app.make_response(('', 204))


@app.after_request
def _add_cors_headers(response):
    allowed = os.environ.get('CORS_ORIGINS', '*').strip()
    origin = request.headers.get('Origin')
    if allowed == '*':
        response.headers['Access-Control-Allow-Origin'] = '*'
    elif origin:
        allowed_list = [o.strip() for o in allowed.split(',') if o.strip()]
        if origin in allowed_list:
            response.headers['Access-Control-Allow-Origin'] = origin
            response.headers['Vary'] = 'Origin'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, PUT, DELETE, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    return response

DATASET_DIR = os.path.join(PROJECT_ROOT, 'resources', 'data', 'eeg', 'APAVA')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')
SAMPLE_DIR = os.path.join(PROJECT_ROOT, 'resources', 'data', 'samples')
try:
    os.makedirs(SAMPLE_DIR, exist_ok=True)
except OSError:
    # Serverless deployments (e.g. Vercel) mount the application bundle read-only.
    pass

# Global model, continuous EEG cache & uploaded EEG state
current_model = None
current_checkpoint_path = None
model_meta = {}
last_uploaded_eeg = None
SUBJECT_STREAM_CACHE = {}

CHANNEL_NAMES = [
    'C3', 'C4', 'F3', 'F4', 'F7', 'F8', 'Fp1', 'Fp2',
    'O1', 'O2', 'P3', 'P4', 'T7', 'T8', 'P7', 'P8'
]

# Standard 10-20 2D coordinates normalized to [-1, 1] for topomap with brain lobes
ELECTRODE_COORDS_2D = {
    'Fp1': {'x': -0.30, 'y':  0.78, 'region': 'Pre-Frontal', 'lobe': 'Frontal', 'color': '#00f0ff'},
    'Fp2': {'x':  0.30, 'y':  0.78, 'region': 'Pre-Frontal', 'lobe': 'Frontal', 'color': '#00f0ff'},
    'F7':  {'x': -0.72, 'y':  0.42, 'region': 'Anterior Temporal', 'lobe': 'Temporal', 'color': '#f59e0b'},
    'F3':  {'x': -0.38, 'y':  0.42, 'region': 'Frontal Left', 'lobe': 'Frontal', 'color': '#00f0ff'},
    'F4':  {'x':  0.38, 'y':  0.42, 'region': 'Frontal Right', 'lobe': 'Frontal', 'color': '#00f0ff'},
    'F8':  {'x':  0.72, 'y':  0.42, 'region': 'Anterior Temporal', 'lobe': 'Temporal', 'color': '#f59e0b'},
    'T7':  {'x': -0.82, 'y':  0.00, 'region': 'Mid Temporal Left', 'lobe': 'Temporal', 'color': '#f59e0b'},
    'C3':  {'x': -0.38, 'y':  0.00, 'region': 'Central Left', 'lobe': 'Central', 'color': '#3b82f6'},
    'C4':  {'x':  0.38, 'y':  0.00, 'region': 'Central Right', 'lobe': 'Central', 'color': '#3b82f6'},
    'T8':  {'x':  0.82, 'y':  0.00, 'region': 'Mid Temporal Right', 'lobe': 'Temporal', 'color': '#f59e0b'},
    'P7':  {'x': -0.72, 'y': -0.42, 'region': 'Posterior Temporal Left', 'lobe': 'Temporal', 'color': '#f59e0b'},
    'P3':  {'x': -0.38, 'y': -0.42, 'region': 'Parietal Left', 'lobe': 'Parietal', 'color': '#a855f7'},
    'P4':  {'x':  0.38, 'y': -0.42, 'region': 'Parietal Right', 'lobe': 'Parietal', 'color': '#a855f7'},
    'P8':  {'x':  0.72, 'y': -0.42, 'region': 'Posterior Temporal Right', 'lobe': 'Temporal', 'color': '#f59e0b'},
    'O1':  {'x': -0.30, 'y': -0.78, 'region': 'Occipital Left', 'lobe': 'Occipital', 'color': '#f43f5e'},
    'O2':  {'x':  0.30, 'y': -0.78, 'region': 'Occipital Right', 'lobe': 'Occipital', 'color': '#f43f5e'},
}

def compute_spectral_features(raw_sample, fs=200.0):
    """
    Compute neurophysiological EEG biomarkers from 16-channel array of shape (T, 16):
    - Theta band (4-8 Hz) vs Alpha band (8-12 Hz) ratio (TAR)
    - Slowing Factor: (Delta + Theta) / (Alpha + Beta)
    - Dominant peak frequency in Hz
    - Parietal-Temporal TAR (primary Alzheimer's marker)
    """
    try:
        nperseg = min(len(raw_sample), int(fs * 0.8))
        if nperseg < 32:
            nperseg = len(raw_sample)
        freqs, psd = signal.welch(raw_sample, fs=fs, nperseg=nperseg, axis=0)
        
        delta_m = (freqs >= 0.5) & (freqs < 4.0)
        theta_m = (freqs >= 4.0) & (freqs < 8.0)
        alpha_m = (freqs >= 8.0) & (freqs < 12.0)
        beta_m  = (freqs >= 12.0) & (freqs < 30.0)
        
        delta_p = np.mean(psd[delta_m], axis=0) if np.any(delta_m) else np.zeros(16)
        theta_p = np.mean(psd[theta_m], axis=0) if np.any(theta_m) else np.zeros(16)
        alpha_p = np.mean(psd[alpha_m], axis=0) if np.any(alpha_m) else np.zeros(16)
        beta_p  = np.mean(psd[beta_m], axis=0)  if np.any(beta_m)  else np.zeros(16)
        
        tar_channels = (theta_p / (alpha_p + 1e-6)).tolist()
        avg_tar = float(np.mean(tar_channels))
        
        pt_indices = [CHANNEL_NAMES.index(c) for c in ['P3', 'P4', 'T7', 'T8'] if c in CHANNEL_NAMES]
        pt_tar = float(np.mean([tar_channels[i] for i in pt_indices])) if pt_indices else avg_tar
        
        slowing_index = float(np.mean((delta_p + theta_p) / (alpha_p + beta_p + 1e-6)))
        
        post_indices = [CHANNEL_NAMES.index(c) for c in ['O1', 'O2', 'P3', 'P4'] if c in CHANNEL_NAMES]
        post_psd = np.mean(psd[:, post_indices], axis=1) if post_indices else np.mean(psd, axis=1)
        dom_freq = float(freqs[np.argmax(post_psd)])

        mean_delta = float(np.mean(delta_p))
        mean_theta = float(np.mean(theta_p))
        mean_alpha = float(np.mean(alpha_p))
        mean_beta = float(np.mean(beta_p))
        total_band = mean_delta + mean_theta + mean_alpha + mean_beta + 1e-8

        return {
            'avg_tar': round(avg_tar, 2),
            'pt_tar': round(pt_tar, 2),
            'slowing_index': round(slowing_index, 2),
            'dominant_frequency_hz': round(dom_freq, 1),
            'tar_interpretation': 'Pathological Slowing (AD Marker)' if avg_tar >= 1.3 else ('Borderline Rhythms' if avg_tar >= 0.9 else 'Normal Rhythms (Healthy)'),
            'tar_channels': {CHANNEL_NAMES[i]: round(tar_channels[i], 2) for i in range(len(CHANNEL_NAMES))},
            'band_powers_pct': {
                'delta': round((mean_delta / total_band) * 100, 1),
                'theta': round((mean_theta / total_band) * 100, 1),
                'alpha': round((mean_alpha / total_band) * 100, 1),
                'beta': round((mean_beta / total_band) * 100, 1),
            }
        }
    except Exception as e:
        return {
            'avg_tar': 1.0,
            'pt_tar': 1.0,
            'slowing_index': 1.0,
            'dominant_frequency_hz': 10.0,
            'tar_interpretation': 'Standard',
            'tar_channels': {},
            'band_powers_pct': {'delta': 25.0, 'theta': 25.0, 'alpha': 25.0, 'beta': 25.0}
        }

def assess_signal_quality(arr_2d):
    """Assess real-time signal quality from AC variance and artifact amplitude of a (T, C) EEG window."""
    if arr_2d.size == 0:
        return 'Bad (No Signal)'
    centered = arr_2d - np.mean(arr_2d, axis=0, keepdims=True)
    stds = np.std(centered, axis=0)
    mean_std = float(np.mean(stds))
    peak_ac = float(np.max(np.abs(centered)))
    if mean_std < 0.15 or int(np.sum(stds < 0.05)) >= 4:
        return 'Bad (Flat)'
    if peak_ac > 140.0:
        return 'Bad (Artifact)'
    return 'Good'


def find_best_checkpoint():
    checkpoints = glob.glob(os.path.join(CHECKPOINT_DIR, '**', 'checkpoint.pth'), recursive=True)
    if not checkpoints:
        return None
    for ckpt in checkpoints:
        if 'APAVA' in ckpt:
            return ckpt
    return checkpoints[0]

def load_checkpoint(ckpt_path):
    global current_model, current_checkpoint_path, model_meta
    if not os.path.exists(ckpt_path):
        return False, f"File not found: {ckpt_path}"
    
    try:
        state_dict = torch.load(ckpt_path, map_location='cpu')
        
        d_model = state_dict['enc_embedding.pos_embedding'].shape[2]
        patch_len = state_dict['enc_embedding.value_embedding.weight'].shape[1]
        e_layers = max([int(k.split('.')[2]) for k in state_dict.keys() if 'encoder.attn_layers' in k]) + 1
        num_classes = state_dict['supervised_head.projection.weight'].shape[0] if 'supervised_head.projection.weight' in state_dict else 2
        d_ff = state_dict['encoder.attn_layers.0.ff.conv1.weight'].shape[0] if 'encoder.attn_layers.0.ff.conv1.weight' in state_dict else d_model * 2
        n_heads = 4 if d_model == 64 else 8

        args = SimpleNamespace(
            task_name='supervised',
            output_attention=False,
            seq_len=200,
            enc_in=len(CHANNEL_NAMES),
            c_out=num_classes,
            num_class=num_classes,
            d_model=d_model,
            n_heads=n_heads,
            e_layers=e_layers,
            d_ff=d_ff,
            patch_len=patch_len,
            stride=patch_len,
            dropout=0.1,
            activation='gelu',
            montage_name='standard_1005',
            channel_names=','.join(CHANNEL_NAMES),
            sampling_rate_list='200,100,50',
            use_gpu=False,
            augmentations='none'
        )
        
        model = LEADv2.Model(args)
        model.load_state_dict(state_dict)
        model.eval()
        
        current_model = model
        current_checkpoint_path = ckpt_path
        total_params = sum(p.numel() for p in model.parameters())
        model_meta = {
            'checkpoint_path': os.path.relpath(ckpt_path, BASE_DIR),
            'd_model': d_model,
            'patch_len': patch_len,
            'e_layers': e_layers,
            'n_heads': n_heads,
            'd_ff': d_ff,
            'total_params': total_params,
            'channels': CHANNEL_NAMES,
            'seq_len': 200,
            'classes': ['Healthy Control (Normal)', 'Alzheimer\'s Disease (AD)']
        }
        return True, "Loaded successfully"
    except Exception as e:
        return False, str(e)

# Load default checkpoint
default_ckpt = find_best_checkpoint()
if default_ckpt:
    load_checkpoint(default_ckpt)

@app.after_request
def add_header(response):
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

@app.route('/')
def index():
    if app.template_folder and os.path.isfile(os.path.join(app.template_folder, 'index.html')):
        return render_template('index.html')
    return jsonify({
        'service': 'LEAD-AI EEG Diagnostic Backend',
        'status': 'ok',
        'model_loaded': current_model is not None,
        'checkpoint': model_meta.get('checkpoint_path'),
        'dataset_available': os.path.exists(os.path.join(DATASET_DIR, 'meta.json')),
    })

@app.route('/diagnostic')
@app.route('/studio')
def diagnostic():
    if app.template_folder and os.path.isfile(os.path.join(app.template_folder, 'diagnostic.html')):
        return render_template('diagnostic.html')
    return jsonify({
        'error': 'Diagnostic UI is hosted separately in the Next.js frontend (/diagnostic).'
    }), 404

@app.route('/api/status', methods=['GET'])
def get_status():
    available_ckpts = [
        os.path.relpath(p, BASE_DIR)
        for p in glob.glob(os.path.join(CHECKPOINT_DIR, '**', 'checkpoint.pth'), recursive=True)
    ]
    return jsonify({
        'model_loaded': current_model is not None,
        'model_meta': model_meta,
        'available_checkpoints': available_ckpts,
        'dataset_available': os.path.exists(os.path.join(DATASET_DIR, 'meta.json')),
        'channels': CHANNEL_NAMES,
        'electrodes_2d': ELECTRODE_COORDS_2D
    })

@app.route('/api/load-checkpoint', methods=['POST'])
def api_load_checkpoint():
    data = request.json or {}
    ckpt_rel = data.get('checkpoint_path')
    if not ckpt_rel:
        return jsonify({'success': False, 'error': 'No checkpoint path provided'}), 400
    full_path = os.path.join(BASE_DIR, ckpt_rel)
    success, msg = load_checkpoint(full_path)
    return jsonify({'success': success, 'message': msg, 'meta': model_meta})

@app.route('/api/patients', methods=['GET'])
def get_patients():
    meta_path = os.path.join(DATASET_DIR, 'meta.json')
    y_path = os.path.join(DATASET_DIR, 'y.dat')
    
    if not os.path.exists(meta_path) or not os.path.exists(y_path):
        return jsonify({'error': 'Dataset not found'}), 404
        
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    N = int(meta['N'])
    
    y_mem = np.memmap(y_path, dtype=np.float32, mode='r', shape=(N, 3))
    labels = y_mem[:, 0].astype(int)
    sids = y_mem[:, 1].astype(int)
    
    test_ids = [1, 2, 17, 18]
    val_ids = [15, 16, 19, 20]
    
    patients = []
    for sid in np.unique(sids):
        sid = int(sid)
        idx = np.where(sids == sid)[0]
        lab = int(labels[idx[0]])
        
        split_group = "Train"
        if sid in test_ids:
            split_group = "Test"
        elif sid in val_ids:
            split_group = "Validation"
            
        patients.append({
            'subject_id': sid,
            'label': lab,
            'diagnosis': 'Alzheimer\'s Disease (AD)' if lab == 1 else 'Healthy Control (HC)',
            'clip_count': int(len(idx)),
            'split_group': split_group,
            'is_test': sid in test_ids
        })
        
    patients.sort(key=lambda p: p['subject_id'])
    return jsonify({'patients': patients, 'total_patients': len(patients)})

def get_subject_continuous_stream(sid):
    """
    Reconstruct a contiguous, overlap-deduplicated 200 Hz EEG recording for a subject
    from APAVA L200 clips so waveforms stream smoothly without backward time jumps or
    mixed 50/100 Hz speed artifacts.
    """
    if sid in SUBJECT_STREAM_CACHE:
        return SUBJECT_STREAM_CACHE[sid]

    meta_path = os.path.join(DATASET_DIR, 'meta.json')
    X_path = os.path.join(DATASET_DIR, 'X.dat')
    y_path = os.path.join(DATASET_DIR, 'y.dat')

    with open(meta_path, 'r') as f:
        meta = json.load(f)
    N, T, C = int(meta['N']), int(meta['T']), int(meta['C'])

    X_mem = np.memmap(X_path, dtype=np.float32, mode='r', shape=(N, T, C))
    y_mem = np.memmap(y_path, dtype=np.float32, mode='r', shape=(N, 3))

    sids = y_mem[:, 1].astype(int)
    fs_col = y_mem[:, 2]

    # Prefer uniform 200 Hz clips; fall back to all clips if subject has none at 200 Hz
    idx_200 = np.where((sids == sid) & (fs_col == 200.0))[0]
    if len(idx_200) > 0:
        indices = idx_200
        fs = 200.0
    else:
        indices = np.where(sids == sid)[0]
        fs = float(fs_col[indices[0]]) if len(indices) > 0 else 200.0

    if len(indices) == 0:
        return None

    true_label = int(y_mem[indices[0], 0])
    chunks = [np.array(X_mem[indices[0]], dtype=np.float32)]
    last_tail = chunks[0][-100:]
    last_end = chunks[0][-1]

    for k in range(1, len(indices)):
        curr = np.array(X_mem[indices[k]], dtype=np.float32)
        if np.max(np.abs(last_tail - curr[:100])) < 1e-2:
            # Exact half-overlap continuation: append only the new 100 samples
            new_seg = curr[100:]
            chunks.append(new_seg)
            last_tail = curr[-100:]
            last_end = curr[-1]
        else:
            # Trial boundary: align DC offset continuously to avoid jump spikes
            dc_shift = last_end - curr[0]
            aligned = curr + dc_shift
            chunks.append(aligned)
            last_tail = curr[-100:]
            last_end = aligned[-1]

    stream = np.concatenate(chunks, axis=0)  # shape: (TotalSamples, 16)
    entry = {
        'stream': stream,
        'fs': fs,
        'true_label': true_label,
        'total_clips': max(1, len(stream) // T),
        'T': T,
    }
    SUBJECT_STREAM_CACHE[sid] = entry
    return entry


@app.route('/api/eeg-sample', methods=['GET'])
def get_eeg_sample():
    sid = int(request.args.get('subject_id', 1))
    clip_idx = int(request.args.get('clip_idx', 0))
    offset = max(0, int(request.args.get('offset', 0)))
    spectral_only = request.args.get('spectral_only', '0') == '1'

    entry = get_subject_continuous_stream(sid)
    if entry is None:
        return jsonify({'error': f'Subject {sid} not found'}), 404

    stream = entry['stream']
    fs = entry['fs']
    T = entry['T']
    total_clips = entry['total_clips']
    true_label = entry['true_label']

    clip_idx = max(0, min(clip_idx, total_clips - 1))
    offset = min(offset, T)

    clip_start = clip_idx * T
    raw_sample = stream[clip_start:clip_start + T]
    if len(raw_sample) < T:
        raw_sample = np.pad(raw_sample, ((0, T - len(raw_sample)), (0, 0)), mode='edge')

    win_start = clip_start + offset
    if win_start + T <= len(stream):
        window_raw = stream[win_start:win_start + T]
    else:
        rem = (win_start + T) - len(stream)
        window_raw = np.concatenate([stream[win_start:], stream[:rem]], axis=0)[:T]

    channel_powers = np.var(window_raw, axis=0).tolist()
    spectral_metrics = compute_spectral_features(window_raw, fs=fs)

    if spectral_only:
        return jsonify({
            'channel_powers': channel_powers,
            'spectral_metrics': spectral_metrics,
            'signal_quality': assess_signal_quality(window_raw),
        })

    traces = {}
    for c_idx, ch_name in enumerate(CHANNEL_NAMES):
        traces[ch_name] = raw_sample[:, c_idx].tolist()

    return jsonify({
        'subject_id': sid,
        'clip_idx': clip_idx,
        'total_clips': total_clips,
        'true_label': true_label,
        'true_diagnosis': 'Alzheimer\'s Disease (AD)' if true_label == 1 else 'Healthy Control (HC)',
        'sampling_rate': fs,
        'montage': '10-20 System',
        'filter_band': '0.5 - 45 Hz',
        'signal_quality': assess_signal_quality(raw_sample),
        'duration_seconds': T / fs,
        'timestamps': T,
        'channels': CHANNEL_NAMES,
        'traces': traces,
        'channel_powers': channel_powers,
        'spectral_metrics': spectral_metrics
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    if current_model is None:
        return jsonify({'error': 'No model checkpoint loaded'}), 500
        
    data = request.json or {}
    sid = int(data.get('subject_id', 1))
    active_clip_idx = int(data.get('clip_idx', 0))
    run_full_subject = bool(data.get('run_full_subject', True))
    
    meta_path = os.path.join(DATASET_DIR, 'meta.json')
    X_path = os.path.join(DATASET_DIR, 'X.dat')
    y_path = os.path.join(DATASET_DIR, 'y.dat')
    
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    N, T, C = int(meta['N']), int(meta['T']), int(meta['C'])
    
    X_mem = np.memmap(X_path, dtype=np.float32, mode='r', shape=(N, T, C))
    y_mem = np.memmap(y_path, dtype=np.float32, mode='r', shape=(N, 3))
    
    sids = y_mem[:, 1].astype(int)
    subject_indices = np.where(sids == sid)[0]
    
    if len(subject_indices) == 0:
        return jsonify({'error': f'Subject {sid} not found'}), 404
        
    active_clip_idx = max(0, min(active_clip_idx, len(subject_indices) - 1))
    
    # 1. Inference on active clip
    active_global_idx = subject_indices[active_clip_idx]
    active_raw = X_mem[active_global_idx]
    active_sample = X_mem[active_global_idx:active_global_idx+1]
    norm_active = normalize_batch_ts(active_sample)
    active_fs = float(y_mem[active_global_idx, 2])
    true_label = int(y_mem[active_global_idx, 0])
    
    with torch.no_grad():
        x_tensor = torch.tensor(norm_active, dtype=torch.float32)
        fs_tensor = torch.tensor([active_fs], dtype=torch.float32)
        logits = current_model(x_tensor, None, None, None, fs_tensor, None)
        active_probs = torch.softmax(logits, dim=-1)[0].numpy().tolist()
        
    clip_pred_label = int(np.argmax(active_probs))
    spectral_metrics = compute_spectral_features(active_raw, fs=active_fs)
    
    # 2. Subject-level prediction across ALL patient clips (batched for memory safety)
    eval_indices = subject_indices if run_full_subject else subject_indices[:1]
    num_eval_clips = len(eval_indices)

    all_probs_list = []
    batch_size = 64
    with torch.no_grad():
        for start in range(0, num_eval_clips, batch_size):
            b_idx = eval_indices[start:start + batch_size]
            b_samples = X_mem[b_idx]
            b_norm = normalize_batch_ts(b_samples)
            b_fs = torch.tensor(y_mem[b_idx, 2], dtype=torch.float32)
            b_x = torch.tensor(b_norm, dtype=torch.float32)
            b_logits = current_model(b_x, None, None, None, b_fs, None)
            b_probs = torch.softmax(b_logits, dim=-1).numpy()
            all_probs_list.append(b_probs)

    all_probs = np.concatenate(all_probs_list, axis=0)
        
    clip_predictions = np.argmax(all_probs, axis=1)
    votes_ad = int(np.sum(clip_predictions == 1))
    votes_control = int(np.sum(clip_predictions == 0))
    avg_probs = np.mean(all_probs, axis=0).tolist()
    subject_pred_label = int(np.argmax(avg_probs))
    
    confidence = float(avg_probs[subject_pred_label] * 100)
    
    return jsonify({
        'subject_id': sid,
        'true_label': true_label,
        'true_diagnosis': 'Alzheimer\'s Disease (AD)' if true_label == 1 else 'Healthy Control (HC)',
        'active_clip': {
            'clip_idx': active_clip_idx,
            'prob_control': float(active_probs[0]),
            'prob_ad': float(active_probs[1]),
            'pred_label': clip_pred_label,
            'pred_diagnosis': 'Alzheimer\'s Disease (AD)' if clip_pred_label == 1 else 'Healthy Control (HC)'
        },
        'subject_level': {
            'evaluated_clips': num_eval_clips,
            'total_clips': len(subject_indices),
            'prob_control': float(avg_probs[0]),
            'prob_ad': float(avg_probs[1]),
            'pred_label': subject_pred_label,
            'pred_diagnosis': 'Alzheimer\'s Disease (AD)' if subject_pred_label == 1 else 'Healthy Control (HC)',
            'confidence': confidence,
            'votes_ad': votes_ad,
            'votes_control': votes_control,
            'consensus_ratio': float((max(votes_ad, votes_control) / num_eval_clips) * 100),
            'is_correct': (subject_pred_label == true_label)
        },
        'spectral_metrics': spectral_metrics
    })

# =========================================================================
# Custom Datasets & Sample Files API
# =========================================================================

SAMPLE_METADATA = [
    {
        'id': 'sample_1_alzheimers_patient.csv',
        'title': "Sample 1: Alzheimer's Disease (Clinical APAVA Patient)",
        'description': "Actual 16-channel scalp EEG from an Alzheimer's subject. Demonstrates temporal slowing and reduced alpha rhythms.",
        'category': "Clinical Patient",
        'expected_outcome': "Alzheimer's Disease (AD) [Confidence ~90%]"
    },
    {
        'id': 'sample_2_healthy_control.csv',
        'title': "Sample 2: Healthy Control (Clinical APAVA Subject)",
        'description': "Real EEG recording from an age-matched healthy control subject showing preserved background organization.",
        'category': "Clinical Patient",
        'expected_outcome': "Healthy Control (HC)"
    },
    {
        'id': 'sample_3_synthetic_pathological_ad.csv',
        'title': "Sample 3: Pathological AD Slowing (Synthetic 5.5 Hz Theta)",
        'description': "Pure experimental sample designed to demonstrate severe pathological slowing in parietal and temporal channels.",
        'category': "Pathological EEG",
        'expected_outcome': "Alzheimer's Disease (AD) [Confidence >95%]"
    },
    {
        'id': 'sample_4_synthetic_healthy_rhythm.csv',
        'title': "Sample 4: Healthy Alpha Rhythm (Synthetic 10.2 Hz Alpha)",
        'description': "Experimental benchmark exhibiting classical posterior dominant alpha waves (8-12 Hz) in occipital electrodes O1, O2.",
        'category': "Normal EEG",
        'expected_outcome': "Healthy Control (HC) [Confidence >75%]"
    },
    {
        'id': 'sample_16ch_blank_template.csv',
        'title': "Sample 5: Blank 16-Channel CSV Template",
        'description': "Empty template with 16 column headers for professors/students to insert their own lab or test recordings.",
        'category': "Template",
        'expected_outcome': "User Data Template"
    }
]

@app.route('/api/sample-datasets', methods=['GET'])
def get_sample_datasets():
    return jsonify({
        'samples': SAMPLE_METADATA,
        'channels': CHANNEL_NAMES,
        'format_info': {
            'expected_channels': CHANNEL_NAMES,
            'sampling_rate': 200,
            'window_length': 200,
            'unit': 'microvolts (uV)'
        }
    })

def parse_eeg_matrix(df_or_arr):
    if isinstance(df_or_arr, pd.DataFrame):
        matched_cols = []
        df_cols_upper = {str(c).strip().upper(): c for c in df_or_arr.columns}
        for ch in CHANNEL_NAMES:
            if ch.upper() in df_cols_upper:
                matched_cols.append(df_cols_upper[ch.upper()])
        
        if len(matched_cols) == len(CHANNEL_NAMES):
            arr = df_or_arr[matched_cols].values.astype(np.float32)
        elif df_or_arr.shape[1] >= 16:
            numeric_cols = df_or_arr.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) >= 16:
                arr = df_or_arr[numeric_cols[:16]].values.astype(np.float32)
            else:
                arr = df_or_arr.iloc[:, :16].values.astype(np.float32)
        else:
            raise ValueError(f"Dataset has only {df_or_arr.shape[1]} columns, need 16.")
    else:
        arr = np.array(df_or_arr, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[2] == 16:
            arr = arr[0]
        if arr.shape[1] < 16:
            raise ValueError(f"Array shape {arr.shape} has fewer than 16 channels.")
        arr = arr[:, :16]
        
    return arr

@app.route('/api/load-sample', methods=['GET'])
def load_sample():
    filename = request.args.get('filename', 'sample_1_alzheimers_patient.csv')
    file_path = os.path.join(SAMPLE_DIR, filename)
    
    if not os.path.exists(file_path):
        return jsonify({'error': f'Sample file {filename} not found'}), 404
        
    try:
        df = pd.read_csv(file_path)
        if len(df) == 0:
            return jsonify({'error': 'Template is empty. Please enter your data into this CSV and re-upload.'}), 400
            
        arr = parse_eeg_matrix(df)
        clip_idx = int(request.args.get('clip_idx', 0))
        
        total_clips = max(1, len(arr) // 200)
        clip_idx = max(0, min(clip_idx, total_clips - 1))
        
        start_idx = clip_idx * 200
        end_idx = min(start_idx + 200, len(arr))
        raw_clip = arr[start_idx:end_idx]
        
        if len(raw_clip) < 200:
            pad_len = 200 - len(raw_clip)
            raw_clip = np.pad(raw_clip, ((0, pad_len), (0, 0)), mode='edge')
            
        channel_powers = np.var(raw_clip, axis=0).tolist()
        spectral_metrics = compute_spectral_features(raw_clip, fs=200.0)
        
        traces = {}
        for c_idx, ch_name in enumerate(CHANNEL_NAMES):
            traces[ch_name] = raw_clip[:, c_idx].tolist()
            
        prediction_result = None
        if current_model is not None:
            sample_3d = raw_clip[np.newaxis, :, :]
            norm_sample = normalize_batch_ts(sample_3d)
            with torch.no_grad():
                x_t = torch.tensor(norm_sample, dtype=torch.float32)
                fs_t = torch.tensor([200.0], dtype=torch.float32)
                logits = current_model(x_t, None, None, None, fs_t, None)
                probs = torch.softmax(logits, dim=-1)[0].numpy().tolist()
                pred_label = int(np.argmax(probs))
                
            prediction_result = {
                'prob_control': float(probs[0]),
                'prob_ad': float(probs[1]),
                'pred_label': pred_label,
                'pred_diagnosis': 'Alzheimer\'s Disease (AD)' if pred_label == 1 else 'Healthy Control (HC)',
                'confidence': float(probs[pred_label] * 100)
            }
            
        meta = next((m for m in SAMPLE_METADATA if m['id'] == filename), None)
        
        return jsonify({
            'filename': filename,
            'meta': meta,
            'clip_idx': clip_idx,
            'total_clips': total_clips,
            'sampling_rate': 200,
            'duration_seconds': 200 / 200.0,
            'channels': CHANNEL_NAMES,
            'traces': traces,
            'channel_powers': channel_powers,
            'spectral_metrics': spectral_metrics,
            'prediction': prediction_result
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def parse_edf_bdf_file(uploaded_file, suffix):
    """Parse clinical .edf or .bdf EEG recordings using MNE and align to 16 channels @ 200 Hz."""
    import mne

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
            uploaded_file.save(tmp_path)

        if suffix == '.edf':
            raw = mne.io.read_raw_edf(tmp_path, preload=True, verbose=False)
        else:
            raw = mne.io.read_raw_bdf(tmp_path, preload=True, verbose=False)

        eeg_picks = mne.pick_types(raw.info, eeg=True, exclude='bads')
        if len(eeg_picks) > 0:
            raw.pick(eeg_picks)

        if abs(float(raw.info['sfreq']) - 200.0) > 1e-2:
            raw.resample(200.0, verbose=False)

        orig_sfreq = float(raw.info['sfreq'])
        hp = raw.info.get('highpass')
        lp = raw.info.get('lowpass')
        if hp is not None and lp is not None and lp > 0:
            filter_band = f"{round(float(hp), 2):g} - {round(float(lp), 1):g} Hz"
        else:
            filter_band = 'Raw / Unfiltered'

        alias_map = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}
        norm_to_idx = {}
        for idx, ch_name in enumerate(raw.ch_names):
            clean = ch_name.upper().replace('EEG ', '').split('-')[0].strip()
            clean = alias_map.get(clean, clean)
            if clean not in norm_to_idx:
                norm_to_idx[clean] = idx

        data = raw.get_data()  # shape: (n_channels, n_samples), typically in Volts
        if data.size > 0 and float(np.max(np.abs(data))) < 0.05:
            data = data * 1e6  # Convert Volts -> microvolts

        n_samples = data.shape[1]
        aligned = np.zeros((n_samples, len(CHANNEL_NAMES)), dtype=np.float32)

        matched = 0
        for c_idx, target_ch in enumerate(CHANNEL_NAMES):
            key = target_ch.upper()
            if key in norm_to_idx:
                aligned[:, c_idx] = data[norm_to_idx[key]].astype(np.float32)
                matched += 1

        if matched < len(CHANNEL_NAMES) // 2:
            take = min(data.shape[0], len(CHANNEL_NAMES))
            aligned[:, :take] = data[:take].T.astype(np.float32)

        meta_info = {
            'sampling_rate': 200.0,
            'original_sampling_rate': orig_sfreq,
            'filter_band': filter_band,
            'montage': '10-20 System (EDF/BDF)'
        }
        return aligned, meta_info
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.route('/api/upload-custom', methods=['POST'])
def upload_custom():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded in form-data key "file"'}), 400
        
    uploaded_file = request.files['file']
    if uploaded_file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
        
    filename = uploaded_file.filename.lower()
    upload_meta = {
        'sampling_rate': 200.0,
        'filter_band': '0.5 - 45 Hz',
        'montage': '10-20 System'
    }
    try:
        if filename.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
            arr = parse_eeg_matrix(df)
        elif filename.endswith('.json'):
            content = json.load(uploaded_file)
            if isinstance(content, dict) and 'data' in content:
                arr = parse_eeg_matrix(np.array(content['data']))
            else:
                arr = parse_eeg_matrix(np.array(content))
        elif filename.endswith('.npy'):
            arr = np.load(io.BytesIO(uploaded_file.read()))
            arr = parse_eeg_matrix(arr)
        elif filename.endswith('.edf'):
            arr, upload_meta = parse_edf_bdf_file(uploaded_file, '.edf')
        elif filename.endswith('.bdf'):
            arr, upload_meta = parse_edf_bdf_file(uploaded_file, '.bdf')
        else:
            return jsonify({'error': 'Unsupported format. Please upload .csv, .json, .npy, .edf, or .bdf file.'}), 400
            
        if len(arr) == 0:
            return jsonify({'error': 'Uploaded file contains no rows.'}), 400
            
        global last_uploaded_eeg
        total_clips = max(1, len(arr) // 200)
        last_uploaded_eeg = {
            'arr': arr,
            'fs': float(upload_meta.get('sampling_rate', 200.0)),
            'filename': uploaded_file.filename,
            'montage': upload_meta['montage'],
            'filter_band': upload_meta['filter_band'],
        }
        raw_clip = arr[:200]
        if len(raw_clip) < 200:
            raw_clip = np.pad(raw_clip, ((0, 200 - len(raw_clip)), (0, 0)), mode='edge')
            
        channel_powers = np.var(raw_clip, axis=0).tolist()
        spectral_metrics = compute_spectral_features(raw_clip, fs=200.0)
        
        traces = {}
        for c_idx, ch_name in enumerate(CHANNEL_NAMES):
            traces[ch_name] = raw_clip[:, c_idx].tolist()
            
        prediction_result = None
        if current_model is not None:
            eval_clips = total_clips
            clips_3d = []
            for i in range(eval_clips):
                c_data = arr[i*200 : (i+1)*200]
                if len(c_data) < 200:
                    c_data = np.pad(c_data, ((0, 200 - len(c_data)), (0, 0)), mode='edge')
                clips_3d.append(c_data)
                
            clips_3d = np.array(clips_3d, dtype=np.float32)
            all_probs_list = []
            batch_size = 64
            with torch.no_grad():
                for start in range(0, eval_clips, batch_size):
                    b_clips = normalize_batch_ts(clips_3d[start:start + batch_size])
                    x_t = torch.tensor(b_clips, dtype=torch.float32)
                    fs_t = torch.tensor([200.0] * len(b_clips), dtype=torch.float32)
                    b_logits = current_model(x_t, None, None, None, fs_t, None)
                    all_probs_list.append(torch.softmax(b_logits, dim=-1).numpy())
            all_probs = np.concatenate(all_probs_list, axis=0)
                
            clip_predictions = np.argmax(all_probs, axis=1)
            votes_ad = int(np.sum(clip_predictions == 1))
            votes_hc = int(np.sum(clip_predictions == 0))
            avg_probs = np.mean(all_probs, axis=0).tolist()
            pred_label = int(np.argmax(avg_probs))
            
            prediction_result = {
                'prob_control': float(avg_probs[0]),
                'prob_ad': float(avg_probs[1]),
                'pred_label': pred_label,
                'pred_diagnosis': 'Alzheimer\'s Disease (AD)' if pred_label == 1 else 'Healthy Control (HC)',
                'confidence': float(avg_probs[pred_label] * 100),
                'evaluated_clips': eval_clips,
                'total_clips': total_clips,
                'votes_ad': votes_ad,
                'votes_control': votes_hc,
                'consensus_ratio': float((max(votes_ad, votes_hc) / eval_clips) * 100)
            }
            
        return jsonify({
            'success': True,
            'filename': uploaded_file.filename,
            'total_rows': len(arr),
            'total_clips': total_clips,
            'clip_idx': 0,
            'sampling_rate': upload_meta['sampling_rate'],
            'montage': upload_meta['montage'],
            'filter_band': upload_meta['filter_band'],
            'signal_quality': assess_signal_quality(raw_clip),
            'channels': CHANNEL_NAMES,
            'traces': traces,
            'channel_powers': channel_powers,
            'spectral_metrics': spectral_metrics,
            'prediction': prediction_result
        })
    except Exception as e:
        return jsonify({'error': f'Parsing failed: {str(e)}'}), 400


@app.route('/api/upload-clip', methods=['GET'])
def get_uploaded_clip():
    """Stream clips and live backend Welch spectral metrics for the latest uploaded EEG file."""
    if last_uploaded_eeg is None:
        return jsonify({'error': 'No uploaded EEG file in session'}), 404

    arr = last_uploaded_eeg['arr']
    fs = last_uploaded_eeg['fs']
    T = 200
    total_clips = max(1, len(arr) // T)
    clip_idx = max(0, min(int(request.args.get('clip_idx', 0)), total_clips - 1))
    offset = max(0, min(int(request.args.get('offset', 0)), T))
    spectral_only = request.args.get('spectral_only', '0') == '1'

    start_row = clip_idx * T
    raw_clip = arr[start_row:start_row + T]
    if len(raw_clip) < T:
        raw_clip = np.pad(raw_clip, ((0, T - len(raw_clip)), (0, 0)), mode='edge')

    if offset > 0:
        prev_start = max(0, (clip_idx - 1) * T) if clip_idx > 0 else 0
        prev_clip = arr[prev_start:prev_start + T]
        if len(prev_clip) < T:
            prev_clip = np.pad(prev_clip, ((0, T - len(prev_clip)), (0, 0)), mode='edge')
        combined = np.concatenate([prev_clip, raw_clip], axis=0)
        window_raw = combined[offset:offset + T]
        if len(window_raw) < T:
            window_raw = raw_clip
    else:
        window_raw = raw_clip

    channel_powers = np.var(window_raw, axis=0).tolist()
    spectral_metrics = compute_spectral_features(window_raw, fs=fs)

    if spectral_only:
        return jsonify({
            'channel_powers': channel_powers,
            'spectral_metrics': spectral_metrics,
            'signal_quality': assess_signal_quality(window_raw),
        })

    traces = {ch_name: raw_clip[:, c_idx].tolist() for c_idx, ch_name in enumerate(CHANNEL_NAMES)}
    return jsonify({
        'clip_idx': clip_idx,
        'total_clips': total_clips,
        'sampling_rate': fs,
        'montage': last_uploaded_eeg['montage'],
        'filter_band': last_uploaded_eeg['filter_band'],
        'signal_quality': assess_signal_quality(raw_clip),
        'channels': CHANNEL_NAMES,
        'traces': traces,
        'channel_powers': channel_powers,
        'spectral_metrics': spectral_metrics,
    })


@app.route('/api/predict-upload', methods=['POST'])
def predict_upload():
    """Run LEADv2 inference on the currently uploaded EEG file (single clip or all clips)."""
    if current_model is None:
        return jsonify({'error': 'No model checkpoint loaded'}), 500
    if last_uploaded_eeg is None:
        return jsonify({'error': 'No uploaded EEG file in session'}), 404

    data = request.json or {}
    active_clip_idx = int(data.get('clip_idx', 0))
    run_full_subject = bool(data.get('run_full_subject', True))

    arr = last_uploaded_eeg['arr']
    fs = last_uploaded_eeg['fs']
    T = 200
    total_clips = max(1, len(arr) // T)
    active_clip_idx = max(0, min(active_clip_idx, total_clips - 1))

    start_row = active_clip_idx * T
    active_raw = arr[start_row:start_row + T]
    if len(active_raw) < T:
        active_raw = np.pad(active_raw, ((0, T - len(active_raw)), (0, 0)), mode='edge')

    norm_active = normalize_batch_ts(active_raw[np.newaxis, :, :])
    with torch.no_grad():
        x_tensor = torch.tensor(norm_active, dtype=torch.float32)
        fs_tensor = torch.tensor([fs], dtype=torch.float32)
        logits = current_model(x_tensor, None, None, None, fs_tensor, None)
        active_probs = torch.softmax(logits, dim=-1)[0].numpy().tolist()

    clip_pred_label = int(np.argmax(active_probs))
    spectral_metrics = compute_spectral_features(active_raw, fs=fs)

    eval_clips = total_clips if run_full_subject else 1
    clips_3d = []
    indices = range(total_clips) if run_full_subject else [active_clip_idx]
    for idx in indices:
        sr = idx * T
        c_data = arr[sr:sr + T]
        if len(c_data) < T:
            c_data = np.pad(c_data, ((0, T - len(c_data)), (0, 0)), mode='edge')
        clips_3d.append(c_data)

    clips_3d = np.array(clips_3d, dtype=np.float32)
    all_probs_list = []
    batch_size = 64
    with torch.no_grad():
        for start in range(0, len(clips_3d), batch_size):
            b_clips = normalize_batch_ts(clips_3d[start:start + batch_size])
            x_t = torch.tensor(b_clips, dtype=torch.float32)
            fs_t = torch.tensor([fs] * len(b_clips), dtype=torch.float32)
            b_logits = current_model(x_t, None, None, None, fs_t, None)
            all_probs_list.append(torch.softmax(b_logits, dim=-1).numpy())

    all_probs = np.concatenate(all_probs_list, axis=0)
    clip_predictions = np.argmax(all_probs, axis=1)
    votes_ad = int(np.sum(clip_predictions == 1))
    votes_hc = int(np.sum(clip_predictions == 0))
    avg_probs = np.mean(all_probs, axis=0).tolist()
    pred_label = int(np.argmax(avg_probs))

    return jsonify({
        'active_clip': {
            'clip_idx': active_clip_idx,
            'prob_control': float(active_probs[0]),
            'prob_ad': float(active_probs[1]),
            'pred_label': clip_pred_label,
            'pred_diagnosis': "Alzheimer's Disease (AD)" if clip_pred_label == 1 else 'Healthy Control (HC)'
        },
        'subject_level': {
            'evaluated_clips': len(clips_3d),
            'total_clips': total_clips,
            'prob_control': float(avg_probs[0]),
            'prob_ad': float(avg_probs[1]),
            'pred_label': pred_label,
            'pred_diagnosis': "Alzheimer's Disease (AD)" if pred_label == 1 else 'Healthy Control (HC)',
            'confidence': float(avg_probs[pred_label] * 100),
            'votes_ad': votes_ad,
            'votes_control': votes_hc,
            'consensus_ratio': float((max(votes_ad, votes_hc) / len(clips_3d)) * 100)
        },
        'spectral_metrics': spectral_metrics
    })

@app.route('/api/download-sample/<filename>', methods=['GET'])
def download_sample_file(filename):
    safe_name = os.path.basename(filename)
    file_path = os.path.join(SAMPLE_DIR, safe_name)
    if os.path.exists(file_path):
        return send_file(file_path, as_attachment=True, download_name=safe_name)
    if safe_name == 'sample_16ch_blank_template.csv':
        csv_bytes = ('timestamp_sec,' + ','.join(CHANNEL_NAMES) + '\r\n').encode('utf-8')
        return send_file(
            io.BytesIO(csv_bytes),
            mimetype='text/csv',
            as_attachment=True,
            download_name=safe_name,
        )
    return jsonify({'error': 'File not found'}), 404

if __name__ == '__main__':
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', '5000'))
    print("==============================================================")
    print("  LEAD-AI: Alzheimer's Disease EEG Diagnostic Web App")
    print(f"  Active Checkpoint: {model_meta.get('checkpoint_path', 'None')}")
    print(f"  Starting server at: http://{host}:{port}")
    print("==============================================================")
    app.run(host=host, port=port, debug=False)
