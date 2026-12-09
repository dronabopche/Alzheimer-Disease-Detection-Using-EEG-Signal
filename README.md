# Alzheimer's Disease Detection Using EEG

A full-stack biomedical AI and signal processing platform for non-invasive detection of **Alzheimer's Disease (AD)** using **16-channel scalp Electroencephalography (EEG)**. It combines the **LEADv2** EEG Transformer Foundation Model with an interactive Next.js (TypeScript) Clinical Diagnostic Studio and real-time 3D cortical brain heat-map visualization.

![Early Detection of Alzheimer's Disease — Landing Page](resources/docs/images/landing-page.png)

---

## Clinical Diagnostic Studio Overview

Clicking **Launch AI Studio** opens the single-viewport Diagnostic Studio (`/diagnostic`), connecting in real time to the Flask + PyTorch `LEADv2` backend (`/api/*`) to evaluate either any of the 23 APAVA clinical subjects or newly uploaded EEG recordings (`.csv`, `.json`, `.npy`, `.edf`, `.bdf`).

![Clinical Diagnostic Studio Overview](resources/docs/images/diagnostic-studio.png)

---

### Core Platform Components

#### 1. 16-Channel EEG Waveform Monitor

Real-time scalp EEG monitor configured for the international **10–20 System** (`C3`, `C4`, `F3`, `F4`, `F7`, `F8`, `Fp1`, `Fp2`, `O1`, `O2`, `P3`, `P4`, `T7`, `T8`, `P7`, `P8`), featuring:
- **Lobe & Channel Controls**: Filter channels across `All`, `Frontal`, `Central`, `Temporal`, `Parietal`, and `Occipital` lobes or step active channel count (`‹ 16 ›`).
- **Clinical Gain & Sweep Controls**: Switch amplitude scaling (`25 µV`, `50 µV`, `100 µV`), clinical recording speeds (`15 mm/s`, `30 mm/s`, `60 mm/s`, `100 mm/s`), `Play` / `Pause`, and `Quick Finish`.
- **Live Acquisition Telemetry**: Displays live `Montage`, `Sampling Rate (200 Hz)`, `Channels`, `Filter (0.5 - 45 Hz)`, and real-time `Signal Quality` status.

![16-Channel EEG Waveform Monitor](resources/docs/images/eeg-waveform-monitor.png)

---

#### 2. AI Diagnostic Result

Subject-level and window-by-window classification computed in real time by the **LEADv2** foundation model:
- Tracks elapsed analysis duration alongside a smooth completion progress bar (`% analyzed`).
- Aggregates EEG epoch predictions across the recording before revealing **Alzheimer's Disease (AD)** vs. **Healthy Control (HC)** probabilities and **Screening Confidence**.

![AI Diagnostic Result](resources/docs/images/ai-diagnostic-result.png)

---

#### 3. Visualization of Brain Heat Map & Spectral Biomarkers

Interactive 3D MNI / FreeSurfer cortical surface mesh (`frontend/public/models/mni_cortex.obj`) paired with live **SciPy Welch** spectral analysis:
- **3D Cortical Heat Map**: Rotatable 3D brain surface (`Drag to rotate`) with 16 spatially mapped scalp electrodes colored via inverse-distance weighting (`Low -> High` cortical power).
- **Clinical Biomarkers**: Live computation of `Theta / Alpha (TAR)`, `Parietal-Temp TAR` (`P3`, `P4`, `T7`, `T8`), `Dominant Peak` frequency, and global `Slowing Index` `(δ+θ)/(α+β)`.
- **Band Power Distribution**: Real-time percentage bars for `Delta (0.5–4 Hz)`, `Theta (4–8 Hz)`, `Alpha (8–12 Hz)`, and `Beta (12–30 Hz)`.

![Visualization of Brain Heat Map and Biomarkers](resources/docs/images/brain-heatmap-biomarkers.png)

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── .env                        # Shared backend host/port, CORS & API URL configuration
├── resources/                  # EEG research papers, datasets, screenshots & templates
│   ├── docs/
│   │   ├── images/             # Landing, studio & component documentation screenshots
│   │   └── papers/             # Reference EEG Alzheimer's research papers
│   └── data/
│       ├── eeg/APAVA/          # L200 APAVA 16-channel EEG dataset (git-ignored locally)
│       └── samples/            # Blank 16-channel EEG CSV upload template
│
├── frontend/                   # Next.js + TypeScript (.tsx) + Tailwind CSS + Three.js UI
│   ├── .env                    # Frontend NEXT_PUBLIC_BACKEND_URL / BACKEND_URL configuration
│   ├── public/models/          # MNI / FreeSurfer 3D cortical surface (mni_cortex.obj)
│   └── src/
│       ├── app/
│       │   ├── page.tsx               # Landing page
│       │   ├── loading.tsx            # Route-level landing skeleton
│       │   └── diagnostic/
│       │       ├── page.tsx           # Clinical Diagnostic Studio
│       │       └── loading.tsx        # Route-level studio skeleton
│       ├── components/
│       │   ├── Brain3DViewer.tsx      # Interactive 3D MNI cortex + 10-20 EEG heat map
│       │   ├── LiquidCarveButton.tsx  # Interactive CTA control
│       │   └── PageSkeletons.tsx      # Initial load & 3D mesh skeleton loaders
│       └── lib/
│           └── api.ts                 # Environment-driven backend URL helper
│
└── backend/                    # Flask API server, LEADv2 EEG training, weights & scripts
    ├── requirements.txt        # Python dependencies
    ├── server/app.py           # Flask inference server & SciPy Welch spectral analyzer
    ├── training/lead_eeg/      # LEADv2 EEG Transformer training & evaluation pipeline
    ├── checkpoints/            # Pretrained LEADv2 weights
    ├── results/                # Training & evaluation metric logs
    └── scripts/                # Setup & APAVA training scripts (.bat / .ps1)
```

---

## One-Line Run Commands

Make sure Python dependencies (`pip install -r backend/requirements.txt`) and Node dependencies (`npm --prefix frontend install`) are installed first.

- **Run Backend (Flask API on `http://127.0.0.1:5000`):**
  ```bash
  python backend/server/app.py
  ```
- **Run Frontend (Next.js TSX UI on `http://localhost:3000`):**
  ```bash
  npm --prefix frontend run dev
  ```

Open **`http://localhost:3000`** in your browser. Frontend-to-backend requests are configured through `.env` (`frontend/.env` and `.env`):
- `NEXT_PUBLIC_BACKEND_URL` — Full URL of the deployed or local Flask backend (used directly by all API requests in the frontend, e.g. `https://your-backend.onrender.com` on Vercel or `http://127.0.0.1:5000` locally).
- `BACKEND_URL` — Fallback Next.js `/api/*` rewrite destination in `frontend/next.config.ts`.
- `HOST` / `PORT` / `CORS_ORIGINS` — Backend server bind settings read by `backend/server/app.py`.

---

## Documentation & Resources

| Resource | Location |
| :--- | :--- |
| EEG Research Papers | [`resources/docs/papers/README.md`](resources/docs/papers/README.md) |
| EEG Datasets & Template Guide | [`resources/data/README.md`](resources/data/README.md) |
| Frontend UI Overview | [`frontend/README.md`](frontend/README.md) |
| Backend & Training Guide | [`backend/README.md`](backend/README.md) |
