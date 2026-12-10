'use client';

import React, { useState, useEffect, useRef, useCallback } from 'react';
import Link from 'next/link';
import dynamic from 'next/dynamic';
import LiquidCarveButton from '@/components/LiquidCarveButton';
import { DiagnosticSkeleton, BrainViewerSkeleton } from '@/components/PageSkeletons';
import { apiUrl, BACKEND_BASE_URL } from '@/lib/api';

const Brain3DViewer = dynamic(() => import('@/components/Brain3DViewer'), {
  ssr: false,
  loading: () => <BrainViewerSkeleton />,
});

interface Patient {
  subject_id: number;
  label: number;
  diagnosis: string;
  sample_count: number;
}

interface SpectralMetrics {
  avg_tar: number;
  pt_tar: number;
  slowing_index: number;
  dominant_frequency_hz: number;
  tar_interpretation: string;
  tar_channels: Record<string, number>;
  band_powers_pct?: {
    delta: number;
    theta: number;
    alpha: number;
    beta: number;
  };
}

interface PredictionResult {
  pred_label: number;
  pred_diagnosis: string;
  confidence: number;
  prob_ad: number;
  prob_control: number;
  votes_ad: number;
  votes_control: number;
  evaluated_clips: number;
  total_clips: number;
  consensus_ratio: number;
}

const CHANNEL_COLORS: Record<string, string> = {
  Fp1: '#0d9488',
  Fp2: '#0d9488',
  F7: '#d97706',
  F3: '#0284c7',
  F4: '#0d9488',
  F8: '#d97706',
  T7: '#d97706',
  C3: '#2563eb',
  C4: '#2563eb',
  T8: '#d97706',
  P7: '#d97706',
  P3: '#9333ea',
  P4: '#9333ea',
  P8: '#d97706',
  O1: '#e11d48',
  O2: '#e11d48',
};

const CHANNEL_REAL_NAMES: Record<string, string> = {
  Fp1: 'Pre-Frontal L',
  Fp2: 'Pre-Frontal R',
  F7: 'Ant. Temporal L',
  F3: 'Frontal Left',
  F4: 'Frontal Right',
  F8: 'Ant. Temporal R',
  T7: 'Mid Temporal L',
  C3: 'Central Left',
  C4: 'Central Right',
  T8: 'Mid Temporal R',
  P7: 'Post. Temporal L',
  P3: 'Parietal Left',
  P4: 'Parietal Right',
  P8: 'Post. Temporal R',
  O1: 'Occipital Left',
  O2: 'Occipital Right',
};

const LOBE_CHANNELS: Record<string, string[]> = {
  Frontal: ['Fp1', 'Fp2', 'F3', 'F4'],
  Central: ['C3', 'C4'],
  Temporal: ['F7', 'F8', 'T7', 'T8', 'P7', 'P8'],
  Parietal: ['P3', 'P4'],
  Occipital: ['O1', 'O2'],
};

const LOBES = ['All', 'Frontal', 'Central', 'Temporal', 'Parietal', 'Occipital'];

const UploadIcon = ({ className = 'h-3.5 w-3.5' }: { className?: string }) => (
  <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
    <polyline points="17 8 12 3 7 8" />
    <line x1="12" y1="3" x2="12" y2="15" />
  </svg>
);

const ExportIcon = ({ className = 'h-3.5 w-3.5' }: { className?: string }) => (
  <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
    <polyline points="7 10 12 15 17 10" />
    <line x1="12" y1="15" x2="12" y2="3" />
  </svg>
);

const PlayIcon = ({ className = 'h-3 w-3' }: { className?: string }) => (
  <svg className={className} viewBox="0 0 24 24" fill="currentColor">
    <polygon points="6 4 20 12 6 20 6 4" />
  </svg>
);

const PauseIcon = ({ className = 'h-3 w-3' }: { className?: string }) => (
  <svg className={className} viewBox="0 0 24 24" fill="currentColor">
    <rect x="6" y="4" width="4" height="16" rx="1" />
    <rect x="14" y="4" width="4" height="16" rx="1" />
  </svg>
);

const RestartIcon = ({ className = 'h-3.5 w-3.5' }: { className?: string }) => (
  <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8" />
    <path d="M3 3v5h5" />
  </svg>
);

const WaveIcon = ({ className = 'h-3.5 w-3.5' }: { className?: string }) => (
  <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
  </svg>
);

export default function DiagnosticStudio() {
  const [patients, setPatients] = useState<Patient[]>([]);
  const [datasetAvailable, setDatasetAvailable] = useState<boolean>(false);

  const [mode, setMode] = useState<'patient' | 'custom'>('patient');
  const [selectedSubjectId, setSelectedSubjectId] = useState<number | null>(null);
  const [customFilename, setCustomFilename] = useState<string>('');

  const [clipIdx, setClipIdx] = useState<number>(0);
  const [totalClips, setTotalClips] = useState<number>(1);
  const [analyzedCount, setAnalyzedCount] = useState<number>(0);
  const [targetCount, setTargetCount] = useState<number>(25);
  const [sweepFraction, setSweepFraction] = useState<number>(0);

  const [acquisitionMeta, setAcquisitionMeta] = useState<{
    montage: string;
    samplingRate: number | null;
    filterBand: string;
    signalQuality: string;
  }>({
    montage: '--',
    samplingRate: null,
    filterBand: '--',
    signalQuality: '--',
  });

  const [lobeFilter, setLobeFilter] = useState<string>('All');
  const [channelLimit, setChannelLimit] = useState<number>(16);
  const [scaleUv, setScaleUv] = useState<number>(50);
  const [speedMm, setSpeedMm] = useState<number>(30);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isQuickFinishing, setIsQuickFinishing] = useState<boolean>(false);
  const [elapsedSec, setElapsedSec] = useState<number>(0);
  const [menuOpen, setMenuOpen] = useState<boolean>(false);

  const [traces, setTraces] = useState<Record<string, number[]>>({});
  const [channels, setChannels] = useState<string[]>([]);
  const [channelPowers, setChannelPowers] = useState<number[]>([]);
  const [spectral, setSpectral] = useState<SpectralMetrics | null>(null);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);

  const [isPredicting, setIsPredicting] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string>('');
  const [apiReady, setApiReady] = useState<boolean>(false);
  const [brainReady, setBrainReady] = useState<boolean>(false);
  const [forceReady, setForceReady] = useState<boolean>(false);
  const isInitialLoading = !(forceReady || (apiReady && brainReady));

  const handleBrainReady = useCallback(() => {
    setBrainReady(true);
  }, []);

  const eegCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const sweepIndexRef = useRef<number>(0);
  const prevTracesRef = useRef<Record<string, number[]>>({});
  const nextTracesRef = useRef<Record<string, number[]>>({});
  const baselineMeansRef = useRef<Record<string, number>>({});
  const frameTickRef = useRef<number>(0);
  const isAdvancingRef = useRef<boolean>(false);

  const smoothPct =
    targetCount > 0
      ? analyzedCount >= targetCount
        ? 100
        : Math.min(
            99.9,
            ((analyzedCount + sweepFraction) / targetCount) * 100
          )
      : 0;
  const analysisPct = Math.round(smoothPct);
  const isAnalysisComplete = analyzedCount >= targetCount && prediction !== null && !isPredicting;

  const filteredChannelsByLobe =
    lobeFilter === 'All'
      ? channels
      : channels.filter((ch) => (LOBE_CHANNELS[lobeFilter] || []).includes(ch));
  const maxLobeChannels = filteredChannelsByLobe.length;
  const activeChannelCount =
    maxLobeChannels > 0 ? Math.max(1, Math.min(channelLimit, maxLobeChannels)) : 0;

  useEffect(() => {
    if (!isPlaying || isAnalysisComplete) return;
    const id = window.setInterval(() => {
      setElapsedSec((s) => s + 1);
    }, 1000);
    return () => window.clearInterval(id);
  }, [isPlaying, isAnalysisComplete]);

  const formatTimer = (sec: number) => {
    const h = String(Math.floor(sec / 3600)).padStart(2, '0');
    const m = String(Math.floor((sec % 3600) / 60)).padStart(2, '0');
    const s = String(sec % 60).padStart(2, '0');
    return `${h}:${m}:${s}`;
  };

  // Draw HiDPI 16-channel EEG waveforms
  const drawWaveforms = useCallback(() => {
    const canvas = eegCanvasRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
    const cssW = parent ? parent.clientWidth : canvas.clientWidth;
    const cssH = parent ? parent.clientHeight : canvas.clientHeight;
    if (cssW <= 0 || cssH <= 0) return;

    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const w = cssW;
    const h = cssH;
    ctx.clearRect(0, 0, w, h);

    const baseVisibleChannels =
      lobeFilter === 'All'
        ? channels
        : channels.filter((ch) => (LOBE_CHANNELS[lobeFilter] || []).includes(ch));
    const visibleChannels = baseVisibleChannels.slice(
      0,
      Math.max(1, Math.min(channelLimit, baseVisibleChannels.length))
    );

    if (visibleChannels.length === 0) {
      ctx.fillStyle = '#64748b';
      ctx.font = '500 13px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Loading 16-channel EEG signal...', w / 2, h / 2);
      return;
    }

    const leftPad = 118;
    const rightPad = 14;
    const plotW = w - leftPad - rightPad;
    const rowH = h / visibleChannels.length;

    // Darker shaded label column on the left with clean right divider
    ctx.fillStyle = 'rgba(15, 23, 42, 0.055)';
    ctx.fillRect(0, 0, leftPad - 6, h);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(leftPad - 6, 0);
    ctx.lineTo(leftPad - 6, h);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = 1;
    for (let i = 1; i <= 8; i++) {
      const gx = leftPad + (plotW * i) / 8;
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, h);
      ctx.stroke();
    }

    const rawOffset = isAnalysisComplete ? 0 : sweepIndexRef.current;
    const intOffset = Math.floor(rawOffset);
    const subFrac = rawOffset - intOffset;

    visibleChannels.forEach((ch, idx) => {
      const curr = traces[ch] || [];
      const nxt = nextTracesRef.current[ch] || [];
      const prev = prevTracesRef.current[ch] || [];
      const windowLen = curr.length || 200;

      // Seamless forward stream: if we have the upcoming clip, slide curr -> nxt; otherwise prev -> curr
      let combined = curr;
      let startIdx = 0;
      if (nxt.length > 0 && curr.length > 0) {
        combined = [...curr, ...nxt];
        startIdx = intOffset;
      } else if (prev.length > 0 && curr.length > 0) {
        combined = [...prev, ...curr];
        startIdx = intOffset;
      }
      const series =
        combined.length >= startIdx + windowLen + 1
          ? combined.slice(startIdx, startIdx + windowLen + 1)
          : combined.length >= startIdx + windowLen
            ? combined.slice(startIdx, startIdx + windowLen)
            : curr;

      const rowTop = rowH * idx;
      const cy = rowTop + rowH / 2;
      const chColor = CHANNEL_COLORS[ch] || '#2563eb';
      const realName = CHANNEL_REAL_NAMES[ch] || ch;

      // Use fixed subject/recording baseline mean and a 25-sample moving average at the reading edge
      // so the voltage readout moves calmly without raw sample-by-sample jitter
      const mean = baselineMeansRef.current[ch] ?? 0;
      let liveFluctuation = 0;
      if (series.length > 0) {
        const tailCount = Math.min(25, series.length);
        let tailSum = 0;
        for (let i = series.length - tailCount; i < series.length; i++) {
          tailSum += series[i] - mean;
        }
        liveFluctuation = tailSum / tailCount;
      }
      const formattedMv = `${liveFluctuation >= 0 ? '+' : ''}${liveFluctuation.toFixed(1)} µV`;

      // Fixed-height lane separator & subtle centerline
      if (idx > 0) {
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, rowTop);
        ctx.lineTo(w - rightPad, rowTop);
        ctx.stroke();
      }

      ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(leftPad, cy);
      ctx.lineTo(w - rightPad, cy);
      ctx.stroke();

      // Left-aligned inside darker box so no space is wasted at the start
      ctx.fillStyle = chColor;
      ctx.font = '700 10.5px sans-serif';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(`${realName} | ${ch}`, 8, cy - 5);

      ctx.fillStyle = '#475569';
      ctx.font = '500 9.5px monospace';
      ctx.fillText(`(${formattedMv})`, 8, cy + 6);

      if (series.length === 0) return;

      // Fixed constant vertical scale from scaleUv (no auto-compression/auto-gain jumping)
      const halfCap = rowH * 0.42;
      const ampScale = halfCap / Math.max(5, scaleUv);
      const stepPx = plotW / Math.max(1, windowLen - 1);

      ctx.save();
      ctx.beginPath();
      ctx.rect(leftPad, rowTop + 1, plotW, rowH - 2);
      ctx.clip();

      ctx.strokeStyle = chColor;
      ctx.lineWidth = 1.65;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      for (let i = 0; i < series.length; i++) {
        const x = leftPad + (i - subFrac) * stepPx;
        const acVal = series[i] - mean;
        const dy = Math.max(-halfCap, Math.min(halfCap, acVal * ampScale));
        const y = cy - dy;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    });
  }, [channels, traces, lobeFilter, channelLimit, scaleUv, isAnalysisComplete]);

  useEffect(() => {
    drawWaveforms();
  }, [drawWaveforms]);

  useEffect(() => {
    const onResize = () => drawWaveforms();
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, [drawWaveforms]);

  const runPrediction = useCallback(
    async (
      targetMode: 'patient' | 'custom',
      sid: number | null,
      clip: number = 0,
      fullRun: boolean = true
    ) => {
      setIsPredicting(true);
      setErrorMessage('');
      try {
        const endpoint = apiUrl(
          targetMode === 'patient' ? '/api/predict' : '/api/predict-upload'
        );
        const payload =
          targetMode === 'patient'
            ? { subject_id: sid, clip_idx: clip, run_full_subject: fullRun }
            : { clip_idx: clip, run_full_subject: fullRun };
        const res = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Prediction failed');
        if (fullRun && data.subject_level) {
          setPrediction(data.subject_level);
          if (data.subject_level.evaluated_clips) {
            setTargetCount(data.subject_level.evaluated_clips);
          }
        }
      } catch (err: unknown) {
        setErrorMessage(
          err instanceof Error && err.message ? err.message : 'Failed to run AI diagnostic'
        );
      } finally {
        setIsPredicting(false);
      }
    },
    []
  );

  const computeStaticBaselines = (traceObj: Record<string, number[]>) => {
    const means: Record<string, number> = {};
    for (const [ch, arr] of Object.entries(traceObj)) {
      if (arr && arr.length > 0) {
        let sum = 0;
        for (let i = 0; i < arr.length; i++) sum += arr[i];
        means[ch] = sum / arr.length;
      } else {
        means[ch] = 0;
      }
    }
    baselineMeansRef.current = means;
  };

  const fetchPatientClipOnly = useCallback(async (sid: number, targetClip: number) => {
    const res = await fetch(apiUrl(`/api/eeg-sample?subject_id=${sid}&clip_idx=${targetClip}`));
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Failed to load subject EEG');
    const nextTraces = data.traces || {};
    if (targetClip === 0) {
      computeStaticBaselines(nextTraces);
      prevTracesRef.current = nextTraces;
      // Preload Clip 1 so scrolling starts forward immediately without repeating Clip 0
      const tot = data.total_clips || 1;
      if (tot > 1) {
        fetch(apiUrl(`/api/eeg-sample?subject_id=${sid}&clip_idx=1`))
          .then((r) => (r.ok ? r.json() : null))
          .then((d2) => {
            if (d2?.traces) nextTracesRef.current = d2.traces;
          })
          .catch(() => {});
      } else {
        nextTracesRef.current = {};
      }
    } else {
      nextTracesRef.current = {};
    }
    setTraces((prev) => {
      if (targetClip !== 0) prevTracesRef.current = prev;
      return nextTraces;
    });
    setChannels(data.channels || []);
    setChannelPowers(data.channel_powers || []);
    setTotalClips(data.total_clips || 1);
    setClipIdx(targetClip);
    if (data.spectral_metrics) setSpectral(data.spectral_metrics);
    setAcquisitionMeta({
      montage: data.montage || '10-20 System',
      samplingRate: typeof data.sampling_rate === 'number' ? data.sampling_rate : null,
      filterBand: data.filter_band || '0.5 - 45 Hz',
      signalQuality: data.signal_quality || 'Good',
    });
    return data.total_clips || 1;
  }, []);

  const fetchUploadedClipOnly = useCallback(async (targetClip: number) => {
    const res = await fetch(apiUrl(`/api/upload-clip?clip_idx=${targetClip}`));
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Failed to load uploaded clip');
    setTraces((prev) => {
      const nextTraces = data.traces || {};
      prevTracesRef.current = targetClip === 0 ? nextTraces : prev;
      return nextTraces;
    });
    setChannels(data.channels || []);
    setChannelPowers(data.channel_powers || []);
    setTotalClips(data.total_clips || 1);
    setClipIdx(targetClip);
    if (data.spectral_metrics) setSpectral(data.spectral_metrics);
    setAcquisitionMeta({
      montage: data.montage || '10-20 System',
      samplingRate: typeof data.sampling_rate === 'number' ? data.sampling_rate : null,
      filterBand: data.filter_band || '0.5 - 45 Hz',
      signalQuality: data.signal_quality || 'Good',
    });
    return data.total_clips || 1;
  }, []);

  const loadPatient = useCallback(
    async (sid: number) => {
      setErrorMessage('');
      setMode('patient');
      setSelectedSubjectId(sid);
      setPrediction(null);
      setAnalyzedCount(0);
      setSweepFraction(0);
      setElapsedSec(0);
      setIsQuickFinishing(false);
      setIsPlaying(false); // Always start paused until user clicks Play
      sweepIndexRef.current = 0;
      try {
        const clips = await fetchPatientClipOnly(sid, 0);
        setTargetCount(clips);
      } catch (err: unknown) {
        setErrorMessage(
          err instanceof Error && err.message ? err.message : 'Unable to load subject EEG'
        );
      }
    },
    [fetchPatientClipOnly]
  );

  // Calm real-time duration EEG playback (30 mm/s = 0.12 samples / 30ms); Quick Finish = 0.8 samples / 30ms
  useEffect(() => {
    if (!isPlaying) return;
    const step = isQuickFinishing ? 0.8 : (speedMm / 30) * 0.12;
    const id = window.setInterval(async () => {
      if (isAdvancingRef.current) return;
      const nextIdx = sweepIndexRef.current + step;

      // In Quick Finish mode, smoothly accelerate completion (~1% per tick, 3x slower than before)
      if (isQuickFinishing && targetCount > 0) {
        const fastIncrement = Math.max(0.2, targetCount * 0.01);
        setAnalyzedCount((prev) => {
          const next = prev + fastIncrement;
          if (next >= targetCount) {
            return targetCount;
          }
          return next;
        });
      }

      if (nextIdx < 200) {
        sweepIndexRef.current = nextIdx;
        setSweepFraction(nextIdx / 200);
        drawWaveforms();

        // Check if Quick Finish reached 100% AND backend ML result has arrived
        if (isQuickFinishing && analyzedCount >= targetCount && prediction !== null && !isPredicting) {
          setIsPlaying(false);
          setIsQuickFinishing(false);
          setSweepFraction(1);
          return;
        }

        // Fetch real backend SciPy Welch spectral & signal quality updates (~every 300ms)
        frameTickRef.current += 1;
        if (
          BACKEND_BASE_URL &&
          frameTickRef.current % 10 === 0 &&
          (mode === 'patient' || mode === 'custom')
        ) {
          const intOff = Math.floor(nextIdx);
          const url =
            mode === 'patient' && selectedSubjectId !== null
              ? apiUrl(`/api/eeg-sample?subject_id=${selectedSubjectId}&clip_idx=${clipIdx}&offset=${intOff}&spectral_only=1`)
              : mode === 'custom'
                ? apiUrl(`/api/upload-clip?clip_idx=${clipIdx}&offset=${intOff}&spectral_only=1`)
                : '';
          if (url) {
            fetch(url)
              .then((r) => (r.ok ? r.json() : null))
              .then((d) => {
                if (!d) return;
                if (d.channel_powers) setChannelPowers(d.channel_powers);
                if (d.spectral_metrics) setSpectral(d.spectral_metrics);
                if (d.signal_quality) {
                  setAcquisitionMeta((prev) => ({
                    ...prev,
                    signalQuality: d.signal_quality,
                  }));
                }
              })
              .catch(() => {});
          }
        }
        return;
      }

      sweepIndexRef.current = 0;
      setSweepFraction(0);
      const nextCount = analyzedCount + 1;

      if (nextCount >= targetCount) {
        isAdvancingRef.current = true;
        try {
          if (!prediction) {
            await runPrediction(mode, selectedSubjectId, clipIdx, true);
          }
          setAnalyzedCount(targetCount);
          setSweepFraction(1);
        } finally {
          setIsPlaying(false);
          setIsQuickFinishing(false);
          isAdvancingRef.current = false;
        }
        drawWaveforms();
        return;
      }

      if (totalClips <= 1 || (mode === 'patient' && selectedSubjectId === null)) {
        return;
      }

      const clipStep = isQuickFinishing ? Math.max(1, Math.floor(totalClips / 18)) : 1;
      const nextClip = (clipIdx + clipStep) % totalClips;
      isAdvancingRef.current = true;
      try {
        if (mode === 'patient' && selectedSubjectId !== null) {
          await fetchPatientClipOnly(selectedSubjectId, nextClip);
          if (!isQuickFinishing) {
            await runPrediction('patient', selectedSubjectId, clipIdx, false);
          }
        } else if (mode === 'custom') {
          await fetchUploadedClipOnly(nextClip);
          if (!isQuickFinishing) {
            await runPrediction('custom', null, clipIdx, false);
          }
        }
        if (!isQuickFinishing) {
          setAnalyzedCount(nextCount);
        }
      } catch {
        setIsPlaying(false);
        setIsQuickFinishing(false);
      } finally {
        isAdvancingRef.current = false;
      }
    }, 30);
    return () => window.clearInterval(id);
  }, [
    isPlaying,
    isQuickFinishing,
    speedMm,
    clipIdx,
    totalClips,
    analyzedCount,
    targetCount,
    prediction,
    isPredicting,
    mode,
    selectedSubjectId,
    drawWaveforms,
    fetchPatientClipOnly,
    fetchUploadedClipOnly,
    runPrediction,
  ]);

  const handleQuickFinish = () => {
    if (isQuickFinishing || isAnalysisComplete) return;
    setIsQuickFinishing(true);
    setIsPlaying(true);
    // Start full-subject ML calculation in the background while fast-forwarding at 100 mm/s
    if (!prediction && !isPredicting) {
      runPrediction(mode, selectedSubjectId, clipIdx, true);
    }
  };

  const handleUpload = async (file: File) => {
    setErrorMessage('');
    setIsPlaying(false);
    setPrediction(null);
    setAnalyzedCount(0);
    setSweepFraction(0);
    setElapsedSec(0);
    const formData = new FormData();
    formData.append('file', file);
    try {
      const res = await fetch(apiUrl('/api/upload-custom'), {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Upload failed');
      setMode('custom');
      setCustomFilename(data.filename || file.name);
      const nextTraces = data.traces || {};
      computeStaticBaselines(nextTraces);
      prevTracesRef.current = nextTraces;
      nextTracesRef.current = {};
      setTraces(nextTraces);
      setChannels(data.channels || []);
      setChannelPowers(data.channel_powers || []);
      const evalClips = data.total_clips || 1;
      setTotalClips(evalClips);
      setTargetCount(evalClips);
      setClipIdx(0);
      sweepIndexRef.current = 0;
      if (data.spectral_metrics) setSpectral(data.spectral_metrics);
      setAcquisitionMeta({
        montage: data.montage || '10-20 System',
        samplingRate: typeof data.sampling_rate === 'number' ? data.sampling_rate : null,
        filterBand: data.filter_band || '0.5 - 45 Hz',
        signalQuality: data.signal_quality || 'Good',
      });
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof Error && err.message ? err.message : 'Failed to parse uploaded EEG file'
      );
    }
  };

  const handleExportReport = () => {
    const sourceName =
      mode === 'patient'
        ? `Subject ${selectedSubjectId}`
        : customFilename || 'Uploaded EEG';
    const bands = spectral?.band_powers_pct;
    const timestamp = new Date().toLocaleString();

    const html = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Clinical EEG Diagnostic Summary — ${sourceName}</title>
  <style>
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Inter", Arial, sans-serif; }
    body { margin: 36px; color: #0f172a; line-height: 1.5; }
    .header { display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 2px solid #0f172a; padding-bottom: 12px; margin-bottom: 22px; }
    .title { font-size: 20px; font-weight: 700; margin: 0; }
    .subtitle { font-size: 12px; color: #475569; margin-top: 2px; }
    .meta { text-align: right; font-size: 11px; color: #475569; }
    .section { margin-bottom: 20px; }
    .section-title { font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #64748b; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; margin-bottom: 10px; }
    .diag-box { background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px 16px; }
    .diag-label { font-size: 22px; font-weight: 700; color: ${isAD ? '#db2777' : '#0f172a'}; margin-bottom: 6px; }
    .grid-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
    .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
    .card { border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px 12px; background: #ffffff; }
    .card-k { font-size: 11px; color: #64748b; }
    .card-v { font-size: 16px; font-weight: 700; margin-top: 2px; font-family: ui-monospace, monospace; }
    .footer { margin-top: 28px; padding-top: 10px; border-top: 1px solid #e2e8f0; font-size: 10px; color: #64748b; }
    @media print { body { margin: 20px; } }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1 class="title">LEAD-AI Clinical EEG Diagnostic Summary</h1>
      <div class="subtitle">Early Detection of Alzheimer&apos;s Disease Using 16-Channel Scalp EEG</div>
    </div>
    <div class="meta">
      <div><strong>Subject / File:</strong> ${sourceName}</div>
      <div><strong>Generated:</strong> ${timestamp}</div>
    </div>
  </div>

  <div class="section">
    <div class="section-title">1. AI Screening Outcome (${analysisPct}% Analyzed)</div>
    <div class="diag-box">
      <div class="diag-label">${prediction ? prediction.pred_diagnosis : 'Pending Diagnostic'}</div>
      <div class="grid-4" style="margin-top: 10px;">
        <div class="card"><div class="card-k">Alzheimer&apos;s (AD)</div><div class="card-v">${prediction ? (prediction.prob_ad * 100).toFixed(1) + '%' : '--'}</div></div>
        <div class="card"><div class="card-k">Healthy Control (HC)</div><div class="card-v">${prediction ? (prediction.prob_control * 100).toFixed(1) + '%' : '--'}</div></div>
        <div class="card"><div class="card-k">Screening Confidence</div><div class="card-v">${prediction ? prediction.confidence.toFixed(1) + '%' : '--'}</div></div>
        <div class="card"><div class="card-k">Signal Quality</div><div class="card-v">${acquisitionMeta.signalQuality}</div></div>
      </div>
    </div>
  </div>

  <div class="section">
    <div class="section-title">2. Quantitative EEG Spectral Biomarkers</div>
    <div class="grid-4">
      <div class="card"><div class="card-k">Theta / Alpha (TAR)</div><div class="card-v">${spectral ? spectral.avg_tar : '--'}</div></div>
      <div class="card"><div class="card-k">Parietal-Temporal TAR</div><div class="card-v">${spectral ? spectral.pt_tar : '--'}</div></div>
      <div class="card"><div class="card-k">Dominant Peak</div><div class="card-v">${spectral ? spectral.dominant_frequency_hz + ' Hz' : '--'}</div></div>
      <div class="card"><div class="card-k">Slowing Index</div><div class="card-v">${spectral ? spectral.slowing_index : '--'}</div></div>
    </div>
  </div>

  <div class="section">
    <div class="section-title">3. Frequency Band Power Distribution (Relative PSD)</div>
    <div class="grid-4">
      <div class="card"><div class="card-k">Delta (0.5–4 Hz)</div><div class="card-v">${bands ? bands.delta + '%' : '--'}</div></div>
      <div class="card"><div class="card-k">Theta (4–8 Hz)</div><div class="card-v">${bands ? bands.theta + '%' : '--'}</div></div>
      <div class="card"><div class="card-k">Alpha (8–12 Hz)</div><div class="card-v">${bands ? bands.alpha + '%' : '--'}</div></div>
      <div class="card"><div class="card-k">Beta (12–30 Hz)</div><div class="card-v">${bands ? bands.beta + '%' : '--'}</div></div>
    </div>
  </div>

  <div class="section">
    <div class="section-title">4. Acquisition &amp; Montage Parameters</div>
    <div class="grid-2">
      <div class="card"><div class="card-k">Montage &amp; Channels</div><div class="card-v" style="font-size:13px;">Standard 10-20 System (16 Channels)</div></div>
      <div class="card"><div class="card-k">Sampling &amp; Filter</div><div class="card-v" style="font-size:13px;">200 Hz • 0.5–45 Hz Bandpass</div></div>
    </div>
  </div>

  <div class="footer">
    Generated by LEAD-AI EEG Diagnostic Studio. Intended for research and clinical decision-support screening only; interpret alongside neurological examination.
  </div>
  <script>window.onload = function() { window.print(); };</script>
</body>
</html>`;

    const printWin = window.open('', '_blank', 'width=900,height=750');
    if (printWin) {
      printWin.document.open();
      printWin.document.write(html);
      printWin.document.close();
      return;
    }

    // Fallback: download HTML summary if popups are blocked
    const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `eeg-clinical-summary-${Date.now()}.html`;
    a.click();
    URL.revokeObjectURL(url);
  };

  useEffect(() => {
    let active = true;
    const init = async () => {
      if (!BACKEND_BASE_URL) {
        if (active) {
          setErrorMessage(
            'NEXT_PUBLIC_BACKEND_URL is not configured in the environment.'
          );
          setApiReady(true);
        }
        return;
      }
      try {
        const [statusRes, patientsRes] = await Promise.all([
          fetch(apiUrl('/api/status')),
          fetch(apiUrl('/api/patients')),
        ]);
        if (!active) return;

        const statusData = statusRes.ok ? await statusRes.json() : {};
        const patientsData = patientsRes.ok ? await patientsRes.json() : { patients: [] };
        const loadedPatients: Patient[] = patientsData.patients || [];

        setDatasetAvailable(Boolean(statusData.dataset_available));
        setPatients(loadedPatients);

        if (loadedPatients.length > 0) {
          await loadPatient(loadedPatients[0].subject_id);
        }
      } catch {
        if (active) {
          setErrorMessage(`Backend not reachable on ${BACKEND_BASE_URL}`);
        }
      } finally {
        if (active) {
          setApiReady(true);
        }
      }
    };
    init();
    const safetyTimer = window.setTimeout(() => {
      if (active) setForceReady(true);
    }, 8000);
    return () => {
      active = false;
      window.clearTimeout(safetyTimer);
    };
  }, [loadPatient]);

  const activePersonName =
    mode === 'patient' && selectedSubjectId !== null
      ? `Subject ${selectedSubjectId}`
      : customFilename || 'Uploaded Subject';

  const isAD = prediction?.pred_label === 1;

  return (
    <div className="relative h-screen w-screen overflow-hidden">
      <div
        className={`h-screen w-screen overflow-hidden text-slate-900 flex flex-col p-4 gap-3.5 transition-opacity duration-300 ${
          isInitialLoading ? 'opacity-0 pointer-events-none' : 'opacity-100'
        }`}
        style={{
          background:
            'linear-gradient(135deg, #eff6ff 0%, #f5f3ff 48%, #fdf2f8 100%)',
          backgroundImage:
            'radial-gradient(circle at 14% 18%, rgba(147, 197, 253, 0.58) 0%, transparent 48%), radial-gradient(circle at 86% 22%, rgba(244, 182, 214, 0.52) 0%, transparent 48%), radial-gradient(circle at 50% 90%, rgba(191, 219, 254, 0.45) 0%, transparent 52%), linear-gradient(135deg, #eff6ff 0%, #f5f3ff 50%, #fdf2f8 100%)',
        }}
      >
      {/* Top Glassy Clinical Header */}
      <header className="relative z-20 bg-white/55 backdrop-blur-xl border border-white/80 shadow-sm rounded-xl px-5 py-2.5 flex flex-wrap items-center justify-between gap-4 shrink-0">
        <div className="flex items-center gap-4">
          <Link
            href="/"
            className="text-xs font-semibold text-slate-700 hover:text-slate-950 transition"
          >
            ← Home
          </Link>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {/* 23 Clinical Subjects */}
          {datasetAvailable && patients.length > 0 && (
            <select
              aria-label="Select Subject"
              value={mode === 'patient' && selectedSubjectId !== null ? selectedSubjectId : ''}
              onChange={(e) => {
                const val = Number(e.target.value);
                if (!Number.isNaN(val)) loadPatient(val);
              }}
              className="bg-transparent border-b border-slate-300/90 hover:border-slate-500 py-1 pr-2 mr-1 text-xs font-semibold text-slate-800 focus:outline-none focus:border-slate-900 cursor-pointer"
            >
              <option value="" disabled>
                Subjects ({patients.length})
              </option>
              {patients.map((p) => (
                <option key={p.subject_id} value={p.subject_id}>
                  Subject {p.subject_id}
                </option>
              ))}
            </select>
          )}

          {/* Upload (.csv, .json, .npy, .edf, .bdf) */}
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,.json,.npy,.edf,.bdf"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleUpload(f);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="py-1 px-1.5 text-xs font-medium text-slate-700 hover:text-slate-950 inline-flex items-center gap-1.5 transition cursor-pointer"
          >
            <UploadIcon className="h-3.5 w-3.5" />
            <span>Upload</span>
          </button>

          {/* Export Report */}
          <button
            type="button"
            onClick={handleExportReport}
            className="py-1 px-1.5 text-xs font-medium text-slate-700 hover:text-slate-950 inline-flex items-center gap-1.5 transition cursor-pointer"
          >
            <ExportIcon className="h-3.5 w-3.5" />
            <span>Export Report</span>
          </button>

          {/* Standalone Three-Dots Menu */}
          <div className="relative">
            <button
              type="button"
              aria-label="More options"
              onClick={() => setMenuOpen((v) => !v)}
              className="p-0.5 text-slate-500 hover:text-slate-900 inline-flex items-center justify-center transition cursor-pointer"
            >
              <svg className="h-4 w-4" viewBox="0 0 24 24" fill="currentColor">
                <circle cx="12" cy="5.5" r="1.4" />
                <circle cx="12" cy="12" r="1.4" />
                <circle cx="12" cy="18.5" r="1.4" />
              </svg>
            </button>
            {menuOpen && (
              <div className="absolute right-0 mt-2 w-48 bg-white/95 backdrop-blur-xl border border-slate-200 rounded-lg shadow-lg py-1 z-30 text-xs">
                <a
                  href={
                    BACKEND_BASE_URL
                      ? apiUrl('/api/download-sample/sample_16ch_blank_template.csv')
                      : undefined
                  }
                  onClick={(e) => {
                    setMenuOpen(false);
                    if (!BACKEND_BASE_URL) {
                      e.preventDefault();
                      setErrorMessage(
                        'NEXT_PUBLIC_BACKEND_URL is not configured in the environment.'
                      );
                    }
                  }}
                  className="flex items-center gap-2 px-3.5 py-2 text-slate-700 hover:bg-slate-100"
                >
                  <ExportIcon className="h-3.5 w-3.5 text-slate-500" />
                  <span>Download CSV</span>
                </a>
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    if (mode === 'patient' && selectedSubjectId !== null) {
                      loadPatient(selectedSubjectId);
                    } else if (mode === 'custom') {
                      setAnalyzedCount(0);
                      setPrediction(null);
                      setElapsedSec(0);
                      setSweepFraction(0);
                      sweepIndexRef.current = 0;
                      fetchUploadedClipOnly(0).catch(() => {});
                      setIsPlaying(false);
                    }
                  }}
                  className="w-full flex items-center gap-2 text-left px-3.5 py-2 text-slate-700 hover:bg-slate-100 cursor-pointer"
                >
                  <RestartIcon className="h-3.5 w-3.5 text-slate-500" />
                  <span>Restart</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false);
                    if (isAnalysisComplete) {
                      setAnalyzedCount(0);
                      setPrediction(null);
                      setElapsedSec(0);
                      setSweepFraction(0);
                      sweepIndexRef.current = 0;
                    }
                    setIsPlaying(true);
                  }}
                  className="w-full flex items-center gap-2 text-left px-3.5 py-2 text-slate-700 hover:bg-slate-100 cursor-pointer"
                >
                  <WaveIcon className="h-3.5 w-3.5 text-blue-600" />
                  <span>Real-Time Analysis</span>
                </button>
              </div>
            )}
          </div>
        </div>
      </header>

      {errorMessage && (
        <div className="bg-rose-50/90 backdrop-blur-md border border-rose-200 text-rose-700 text-xs px-4 py-2 rounded-lg shrink-0">
          {errorMessage}
        </div>
      )}

      {/* Main Single-Viewport Grid (No Scroll) */}
      <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-3.5">
        {/* Left: 16-Channel EEG Waveform Monitor */}
        <section className="lg:col-span-8 bg-white/55 backdrop-blur-xl border border-white/80 shadow-sm rounded-xl p-4 flex flex-col min-h-0">
          {/* Waveform Toolbar: tight underline directly under lobe text + Pause & Quick Finish */}
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-slate-200/70 shrink-0">
            <div className="flex items-center gap-4">
              {LOBES.map((lobe) => (
                <button
                  key={lobe}
                  type="button"
                  onClick={() => {
                    setLobeFilter(lobe);
                    const nextMax =
                      lobe === 'All'
                        ? channels.length
                        : channels.filter((ch) => (LOBE_CHANNELS[lobe] || []).includes(ch)).length;
                    if (nextMax > 0) setChannelLimit(nextMax);
                  }}
                  className={`pb-0.5 leading-tight text-xs font-medium border-b-2 transition cursor-pointer ${
                    lobeFilter === lobe
                      ? 'border-slate-900 text-slate-900 font-semibold'
                      : 'border-transparent text-slate-500 hover:text-slate-800'
                  }`}
                >
                  {lobe}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-4 text-xs text-slate-700">
              <label className="inline-flex items-center gap-1.5">
                <span className="text-slate-500">Scale</span>
                <select
                  value={scaleUv}
                  onChange={(e) => setScaleUv(Number(e.target.value))}
                  className="bg-transparent border-b border-slate-300 py-0.5 text-xs font-medium text-slate-800 focus:outline-none cursor-pointer"
                >
                  <option value={25}>25 µV</option>
                  <option value={50}>50 µV</option>
                  <option value={100}>100 µV</option>
                </select>
              </label>

              <label className="inline-flex items-center gap-1.5">
                <span className="text-slate-500">Speed</span>
                <select
                  value={speedMm}
                  onChange={(e) => setSpeedMm(Number(e.target.value))}
                  className="bg-transparent border-b border-slate-300 py-0.5 text-xs font-medium text-slate-800 focus:outline-none cursor-pointer"
                >
                  <option value={15}>15 mm/s</option>
                  <option value={30}>30 mm/s</option>
                  <option value={60}>60 mm/s</option>
                  <option value={100}>100 mm/s</option>
                </select>
              </label>

              <button
                type="button"
                onClick={() => setIsPlaying((p) => !p)}
                className="text-xs font-semibold text-slate-800 hover:text-slate-950 inline-flex items-center gap-1.5 cursor-pointer"
              >
                {isPlaying ? (
                  <>
                    <PauseIcon className="h-3 w-3" />
                    <span>Pause</span>
                  </>
                ) : (
                  <>
                    <PlayIcon className="h-3 w-3" />
                    <span>Play</span>
                  </>
                )}
              </button>

              {!isAnalysisComplete && (
                <LiquidCarveButton
                  label={isQuickFinishing ? 'Finishing...' : 'Quick Finish'}
                  onClick={handleQuickFinish}
                  colors={{ fill: '#60a5fa', textColor: '#FFFFFF' }}
                  blob={{ color: '#f472b6', size: 64, smoothness: 55 }}
                  padding="6px 14px"
                  rounded={16}
                  font={{
                    fontWeight: 600,
                    fontSize: 12,
                    lineHeight: '1.2em',
                  }}
                />
              )}
            </div>
          </div>

          {/* EEG Waveform Canvas */}
          <div className="flex-1 min-h-0 py-1.5">
            <canvas ref={eegCanvasRef} className="w-full h-full block" />
          </div>

          {/* Bottom Acquisition Strip (live metadata from backend & active montage) */}
          <div className="pt-3 border-t border-slate-200/70 flex flex-wrap items-center justify-between gap-6 shrink-0 text-xs">
            <div>
              <div className="text-[11px] text-slate-500">Montage</div>
              <div className="text-sm font-semibold text-slate-900">
                {acquisitionMeta.montage}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Sampling Rate</div>
              <div className="text-sm font-semibold text-slate-900">
                {acquisitionMeta.samplingRate ? `${acquisitionMeta.samplingRate} Hz` : '--'}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Channels</div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  aria-label="Reduce channels"
                  disabled={activeChannelCount <= 1}
                  onClick={() => setChannelLimit((c) => Math.max(1, Math.min(c, maxLobeChannels) - 1))}
                  className="text-slate-500 hover:text-slate-900 disabled:opacity-30 text-xs font-bold cursor-pointer px-0.5"
                >
                  ‹
                </button>
                <span className="text-sm font-semibold text-slate-900 font-mono min-w-[18px] text-center">
                  {activeChannelCount > 0 ? activeChannelCount : '--'}
                </span>
                <button
                  type="button"
                  aria-label="Increase channels"
                  disabled={activeChannelCount >= maxLobeChannels}
                  onClick={() => setChannelLimit((c) => Math.min(maxLobeChannels, c + 1))}
                  className="text-slate-500 hover:text-slate-900 disabled:opacity-30 text-xs font-bold cursor-pointer px-0.5"
                >
                  ›
                </button>
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Filter</div>
              <div className="text-sm font-semibold text-slate-900">
                {acquisitionMeta.filterBand}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Signal Quality</div>
              <div
                className={`text-sm font-semibold transition-colors ${
                  acquisitionMeta.signalQuality === 'Good'
                    ? 'text-emerald-600'
                    : acquisitionMeta.signalQuality === '--'
                      ? 'text-slate-900'
                      : 'text-rose-600'
                }`}
              >
                {acquisitionMeta.signalQuality}
              </div>
            </div>
          </div>
        </section>

        {/* Right: Progress + AI Result (Blurred until 100%) + 3D Brain Viewer & Biomarkers */}
        <aside className="lg:col-span-4 flex flex-col gap-3.5 min-h-0">
          {/* AI Diagnostic Result Card with Sample Progress Bar */}
          <div className="relative bg-white/55 backdrop-blur-xl border border-white/80 shadow-sm rounded-xl p-4 shrink-0">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                AI Diagnostic Result
              </span>
              <span className="text-xs font-mono text-slate-500">
                {formatTimer(elapsedSec)}
              </span>
            </div>

            {/* Subject & Percentage Analyzed (No x/25 count) */}
            <div className="flex items-center justify-between text-xs mb-1.5">
              <span className="font-semibold text-slate-800 truncate">
                {activePersonName}
              </span>
              <span className="font-mono text-[11px] font-medium text-slate-600">
                {analysisPct}% analyzed
              </span>
            </div>
            <div className="h-2 w-full bg-slate-200/75 overflow-hidden mb-3">
              <div
                className={`h-full transition-[width] duration-75 ease-linear ${
                  !isAnalysisComplete ? 'progress-bar-animated' : ''
                }`}
                style={{
                  width: `${smoothPct}%`,
                  backgroundImage:
                    'linear-gradient(90deg, #60a5fa 0%, #f472b6 50%, #60a5fa 100%)',
                }}
              />
            </div>

            {/* Result Body: Blurred until 100% analyzed */}
            <div className="relative">
              <div
                className={`transition-all duration-300 ${
                  !isAnalysisComplete
                    ? 'blur-md opacity-45 select-none pointer-events-none'
                    : ''
                }`}
              >
                <div
                  className={`text-xl font-bold ${
                    prediction
                      ? isAD
                        ? 'text-pink-600'
                        : 'text-slate-900'
                      : 'text-slate-700'
                  }`}
                >
                  {prediction ? prediction.pred_diagnosis : 'Pending Diagnostic'}
                </div>

                <div className="mt-2.5 space-y-2">
                  <div>
                    <div className="flex justify-between text-xs text-slate-800 font-medium mb-0.5">
                      <span>Alzheimer&apos;s Disease (AD)</span>
                      <span className="font-mono font-semibold text-slate-900">
                        {prediction ? `${(prediction.prob_ad * 100).toFixed(1)}%` : '--'}
                      </span>
                    </div>
                    <div className="h-2 bg-slate-200/80 overflow-hidden">
                      <div
                        className="h-full transition-all duration-500"
                        style={{
                          width: `${prediction ? Math.min(100, prediction.prob_ad * 100) : 0}%`,
                          background: 'linear-gradient(90deg, #f9a8d4 0%, #ec4899 100%)',
                        }}
                      />
                    </div>
                  </div>

                  <div>
                    <div className="flex justify-between text-xs text-slate-800 font-medium mb-0.5">
                      <span>Healthy Control (HC)</span>
                      <span className="font-mono font-semibold text-slate-900">
                        {prediction ? `${(prediction.prob_control * 100).toFixed(1)}%` : '--'}
                      </span>
                    </div>
                    <div className="h-2 bg-slate-200/80 overflow-hidden">
                      <div
                        className="h-full transition-all duration-500"
                        style={{
                          width: `${
                            prediction ? Math.min(100, prediction.prob_control * 100) : 0
                          }%`,
                          background: 'linear-gradient(90deg, #bfdbfe 0%, #2563eb 100%)',
                        }}
                      />
                    </div>
                  </div>

                  <div className="flex items-center justify-between text-[11px] text-slate-600 font-mono pt-1">
                    <span>Screening Confidence</span>
                    <span className="font-semibold text-slate-900">
                      {prediction ? `${prediction.confidence.toFixed(1)}%` : '--'}
                    </span>
                  </div>
                </div>
              </div>

              {!isAnalysisComplete && (
                <div className="absolute inset-0 flex flex-col items-center justify-center text-center px-3">
                  <div className="text-xs font-semibold text-slate-900">
                    {isPredicting
                      ? 'Generating Full AI Report...'
                      : analyzedCount === 0 && !isPlaying
                        ? 'Ready — Press Play to Analyze'
                        : isPlaying
                          ? `Evaluating EEG Windows (${analysisPct}%)`
                          : `Paused at ${analysisPct}%`}
                  </div>
                  <div className="text-[11px] text-slate-600 mt-0.5">
                    {isPlaying
                      ? 'Analyzing live brainwave activity...'
                      : 'Press Play to start analysis or Quick Finish'}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Visualization of Brain Heat Map & Biomarkers Card */}
          <div className="flex-1 min-h-0 bg-white/55 backdrop-blur-xl border border-white/80 shadow-sm rounded-xl p-4 flex flex-col justify-between">
            <div className="flex items-center justify-between shrink-0">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Visualization of Brain Heat Map
              </span>
              <div className="flex items-center gap-1.5 text-[10px] text-slate-500 font-medium">
                <span>Low</span>
                <div
                  className="w-12 h-2"
                  style={{
                    background:
                      'linear-gradient(to right, #93c5fd, #3b82f6, #f9a8d4, #ec4899)',
                  }}
                />
                <span>High</span>
              </div>
            </div>

            <div className="flex-1 min-h-0 py-1">
              <Brain3DViewer
                channels={channels}
                channelPowers={channelPowers}
                isPlaying={isPlaying}
                onReady={handleBrainReady}
              />
            </div>

            {/* 4 Single-Line Spectral Biomarker Rows with clear explanations */}
            <div className="grid grid-cols-2 gap-2 shrink-0 pt-2">
              <div
                title="Theta (4–8 Hz) / Alpha (8–12 Hz) ratio across all channels. Values > 1.3 indicate AD slowing."
                className="bg-white/60 border border-slate-200/80 rounded-lg px-2.5 py-1.5 flex items-center justify-between gap-2 cursor-help"
              >
                <div className="min-w-0">
                  <div className="text-[11px] font-medium text-slate-700 truncate">
                    Theta / Alpha (TAR)
                  </div>
                  <div className="text-[9px] text-slate-400 leading-none">
                    AD marker &gt; 1.3
                  </div>
                </div>
                <span className="text-xs font-bold text-slate-900 font-mono shrink-0">
                  {spectral ? spectral.avg_tar : '--'}
                </span>
              </div>

              <div
                title="Theta/Alpha ratio in Parietal & Temporal electrodes (P3, P4, T7, T8), where early Alzheimer's slowing appears."
                className="bg-white/60 border border-slate-200/80 rounded-lg px-2.5 py-1.5 flex items-center justify-between gap-2 cursor-help"
              >
                <div className="min-w-0">
                  <div className="text-[11px] font-medium text-slate-700 truncate">
                    Parietal-Temp TAR
                  </div>
                  <div className="text-[9px] text-slate-400 leading-none">
                    P3, P4, T7, T8 lobes
                  </div>
                </div>
                <span className="text-xs font-bold text-slate-900 font-mono shrink-0">
                  {spectral ? spectral.pt_tar : '--'}
                </span>
              </div>

              <div
                title="Peak posterior EEG rhythm (O1, O2, P3, P4). Normal resting alpha is 8–12 Hz; slows toward 4–7 Hz in AD."
                className="bg-white/60 border border-slate-200/80 rounded-lg px-2.5 py-1.5 flex items-center justify-between gap-2 cursor-help"
              >
                <div className="min-w-0">
                  <div className="text-[11px] font-medium text-slate-700 truncate">
                    Dominant Peak
                  </div>
                  <div className="text-[9px] text-slate-400 leading-none">
                    Healthy 8–12 Hz
                  </div>
                </div>
                <span className="text-xs font-bold text-slate-900 font-mono shrink-0">
                  {spectral ? `${spectral.dominant_frequency_hz} Hz` : '--'}
                </span>
              </div>

              <div
                title="Global Slowing Ratio = (Delta + Theta) / (Alpha + Beta). Higher values reflect diffuse cortical slowing."
                className="bg-white/60 border border-slate-200/80 rounded-lg px-2.5 py-1.5 flex items-center justify-between gap-2 cursor-help"
              >
                <div className="min-w-0">
                  <div className="text-[11px] font-medium text-slate-700 truncate">
                    Slowing Index
                  </div>
                  <div className="text-[9px] text-slate-400 leading-none">
                    (δ+θ) / (α+β) ratio
                  </div>
                </div>
                <span className="text-xs font-bold text-slate-900 font-mono shrink-0">
                  {spectral ? spectral.slowing_index : '--'}
                </span>
              </div>
            </div>

            {/* Frequency Band Power Breakdown */}
            <div className="grid grid-cols-4 gap-2 shrink-0 pt-2.5 border-t border-slate-200/70 mt-2">
              {[
                {
                  name: 'Delta',
                  range: '0.5–4 Hz',
                  val: spectral?.band_powers_pct?.delta,
                  bar: 'bg-slate-400',
                  txt: 'text-slate-900',
                },
                {
                  name: 'Theta',
                  range: '4–8 Hz',
                  val: spectral?.band_powers_pct?.theta,
                  bar: 'bg-pink-400',
                  txt: 'text-pink-600',
                },
                {
                  name: 'Alpha',
                  range: '8–12 Hz',
                  val: spectral?.band_powers_pct?.alpha,
                  bar: 'bg-blue-500',
                  txt: 'text-blue-600',
                },
                {
                  name: 'Beta',
                  range: '12–30 Hz',
                  val: spectral?.band_powers_pct?.beta,
                  bar: 'bg-indigo-400',
                  txt: 'text-slate-900',
                },
              ].map((b) => (
                <div key={b.name} className="space-y-1">
                  <div className="flex items-baseline justify-between gap-1">
                    <span className="text-[10px] font-semibold text-slate-700">{b.name}</span>
                    <span className={`text-[11px] font-bold font-mono ${b.txt}`}>
                      {b.val !== undefined ? `${b.val}%` : '--'}
                    </span>
                  </div>
                  <div className="h-1 w-full bg-slate-200/80 overflow-hidden">
                    <div
                      className={`h-full transition-all duration-300 ${b.bar}`}
                      style={{ width: `${b.val !== undefined ? Math.min(100, b.val) : 0}%` }}
                    />
                  </div>
                  <div className="text-[9px] text-slate-400 leading-none">{b.range}</div>
                </div>
              ))}
            </div>
          </div>
        </aside>
      </div>
    </div>

      {isInitialLoading && (
        <div className="fixed inset-0 z-50">
          <DiagnosticSkeleton />
        </div>
      )}
    </div>
  );
}
