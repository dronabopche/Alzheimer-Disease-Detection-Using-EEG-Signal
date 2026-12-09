'use client';

import React from 'react';

const WAVE_CHANNELS = Array.from({ length: 16 }, (_, idx) => ({
  id: idx,
  labelWidth: idx % 3 === 0 ? 'w-20' : idx % 2 === 0 ? 'w-24' : 'w-16',
  delay: `${(idx % 6) * 90}ms`,
}));

export function LandingSkeleton() {
  return (
    <div
      aria-busy="true"
      aria-label="Loading landing page"
      className="relative h-screen w-screen overflow-hidden font-sans antialiased p-1.5 sm:p-2 flex items-center"
      style={{
        background:
          'linear-gradient(135deg, #f8faff 0%, #f4f1ff 48%, #e8f1ff 100%)',
      }}
    >
      <div
        className="absolute inset-0 pointer-events-none"
        style={{
          background:
            'radial-gradient(circle at 20% 80%, rgba(244, 182, 214, 0.25) 0%, transparent 45%), radial-gradient(circle at 80% 20%, rgba(147, 197, 253, 0.3) 0%, transparent 50%)',
        }}
      />

      <div className="relative z-10 w-full h-full grid grid-cols-1 lg:grid-cols-12 gap-2.5 items-center">
        {/* Left Column Skeleton */}
        <section className="lg:col-span-5 flex flex-col justify-center space-y-6 px-4 sm:px-6 lg:px-8">
          <div className="border-l-2 border-blue-300/70 pl-3">
            <div className="h-4 w-64 rounded skeleton-block" />
          </div>

          <div className="space-y-2.5">
            <div className="h-11 sm:h-12 w-72 sm:w-80 rounded-lg skeleton-block" />
            <div className="h-11 sm:h-12 w-80 sm:w-96 rounded-lg skeleton-block" />
          </div>

          <div className="space-y-2 max-w-lg">
            <div className="h-4 w-full rounded skeleton-block" />
            <div className="h-4 w-5/6 rounded skeleton-block" />
          </div>

          <div className="pt-1">
            <div className="h-12 w-48 rounded-2xl bg-gradient-to-r from-blue-200/80 via-indigo-100/80 to-pink-200/80 border border-white/80 shadow-sm skeleton-block" />
          </div>

          <div className="pt-3">
            <div className="inline-grid grid-cols-3 divide-x divide-slate-300/60 bg-white/40 backdrop-blur-2xl border border-white/75 shadow-[0_4px_20px_rgba(148,163,184,0.12)] rounded-2xl py-4 px-2 w-full max-w-md">
              {[0, 1, 2].map((col) => (
                <div key={col} className="px-4 sm:px-5 space-y-2">
                  <div className="h-4 w-20 rounded skeleton-block" />
                  <div className="h-3 w-24 rounded skeleton-block" />
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Right Column Skeleton (Video Card) */}
        <section className="lg:col-span-7 hidden lg:block h-full">
          <div className="relative w-full h-full rounded-3xl overflow-hidden bg-white/50 backdrop-blur-xl border border-white/90 shadow-md flex items-center justify-center">
            <div
              className="absolute inset-0 skeleton-block opacity-55"
              style={{
                backgroundImage:
                  'linear-gradient(120deg, rgba(191, 219, 254, 0.35) 20%, rgba(255, 255, 255, 0.78) 50%, rgba(244, 182, 214, 0.32) 80%)',
              }}
            />
            <div className="relative z-10 flex flex-col items-center gap-4">
              <div className="w-48 h-56 rounded-[44%_44%_48%_48%] bg-white/45 border border-white/80 shadow-sm skeleton-block" />
              <div className="h-2 w-28 rounded-full skeleton-block" />
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}

export function BrainViewerSkeleton() {
  return (
    <div
      aria-busy="true"
      aria-label="Loading 3D brain visualization"
      className="relative w-full h-full min-h-[180px] flex flex-col items-center justify-center"
    >
      <div className="flex items-center gap-2">
        <div className="w-20 h-36 rounded-[55%_45%_42%_58%] border border-white/80 bg-blue-100/50 skeleton-block" />
        <div
          className="w-20 h-36 rounded-[45%_55%_58%_42%] border border-white/80 bg-pink-100/50 skeleton-block"
          style={{ animationDelay: '180ms' }}
        />
      </div>
      <div className="mt-3 flex items-center gap-2">
        <div className="h-2 w-20 rounded-full skeleton-block" />
      </div>
      <div className="pointer-events-none absolute bottom-0.5 left-0.5 h-2.5 w-20 rounded skeleton-block" />
    </div>
  );
}

export function DiagnosticSkeleton() {
  return (
    <div
      aria-busy="true"
      aria-label="Loading EEG diagnostic studio"
      className="h-screen w-screen overflow-hidden text-slate-900 flex flex-col p-4 gap-3.5"
      style={{
        background:
          'linear-gradient(135deg, #eff6ff 0%, #f5f3ff 48%, #fdf2f8 100%)',
        backgroundImage:
          'radial-gradient(circle at 14% 18%, rgba(147, 197, 253, 0.58) 0%, transparent 48%), radial-gradient(circle at 86% 22%, rgba(244, 182, 214, 0.52) 0%, transparent 48%), radial-gradient(circle at 50% 90%, rgba(191, 219, 254, 0.45) 0%, transparent 52%), linear-gradient(135deg, #eff6ff 0%, #f5f3ff 50%, #fdf2f8 100%)',
      }}
    >
      {/* Top Glassy Clinical Header Skeleton */}
      <header className="bg-white/55 backdrop-blur-xl border border-white/80 shadow-sm rounded-xl px-5 py-2.5 flex items-center justify-between gap-4 shrink-0">
        <div className="h-4 w-16 rounded skeleton-block" />
        <div className="flex items-center gap-4">
          <div className="h-5 w-24 rounded skeleton-block" />
          <div className="h-4 w-16 rounded skeleton-block" />
          <div className="h-4 w-24 rounded skeleton-block" />
          <div className="h-4 w-4 rounded skeleton-block" />
        </div>
      </header>

      {/* Main Single-Viewport Grid Skeleton */}
      <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-3.5">
        {/* Left: 16-Channel EEG Waveform Monitor Skeleton */}
        <section className="lg:col-span-8 bg-white/55 backdrop-blur-xl border border-white/80 shadow-sm rounded-xl p-4 flex flex-col min-h-0">
          {/* Toolbar Skeleton */}
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-slate-200/70 shrink-0">
            <div className="flex items-center gap-4">
              {[24, 48, 46, 56, 46, 52].map((w, i) => (
                <div
                  key={i}
                  className="h-3.5 rounded skeleton-block"
                  style={{ width: w }}
                />
              ))}
            </div>
            <div className="flex items-center gap-4">
              <div className="h-4 w-20 rounded skeleton-block" />
              <div className="h-4 w-24 rounded skeleton-block" />
              <div className="h-4 w-12 rounded skeleton-block" />
              <div className="h-7 w-24 rounded-xl skeleton-block" />
            </div>
          </div>

          {/* 16 EEG Trace Lane Skeletons */}
          <div className="flex-1 min-h-0 py-1.5 flex flex-col justify-between gap-1">
            {WAVE_CHANNELS.map((row) => (
              <div
                key={row.id}
                className="flex-1 min-h-0 flex items-center gap-3 border-b border-slate-200/40 last:border-b-0"
              >
                <div className="w-[106px] shrink-0 space-y-1 pr-2 border-r border-slate-200/60">
                  <div
                    className={`h-2.5 ${row.labelWidth} rounded skeleton-block`}
                    style={{ animationDelay: row.delay }}
                  />
                  <div
                    className="h-2 w-12 rounded skeleton-block"
                    style={{ animationDelay: row.delay }}
                  />
                </div>
                <div className="flex-1 flex items-center">
                  <div
                    className="h-2 w-full rounded-full skeleton-block"
                    style={{ animationDelay: row.delay }}
                  />
                </div>
              </div>
            ))}
          </div>

          {/* Bottom Acquisition Strip Skeleton */}
          <div className="pt-3 border-t border-slate-200/70 flex flex-wrap items-center justify-between gap-6 shrink-0">
            {[76, 56, 44, 68, 52].map((w, i) => (
              <div key={i} className="space-y-1.5">
                <div className="h-2.5 w-14 rounded skeleton-block" />
                <div className="h-4 rounded skeleton-block" style={{ width: w }} />
              </div>
            ))}
          </div>
        </section>

        {/* Right: AI Result + 3D Brain Heat Map Skeleton */}
        <aside className="lg:col-span-4 flex flex-col gap-3.5 min-h-0">
          {/* AI Diagnostic Result Card Skeleton */}
          <div className="bg-white/55 backdrop-blur-xl border border-white/80 shadow-sm rounded-xl p-4 shrink-0 space-y-2.5">
            <div className="flex items-center justify-between">
              <div className="h-3.5 w-36 rounded skeleton-block" />
              <div className="h-3.5 w-16 rounded skeleton-block" />
            </div>
            <div className="flex items-center justify-between">
              <div className="h-3.5 w-20 rounded skeleton-block" />
              <div className="h-3 w-20 rounded skeleton-block" />
            </div>
            <div className="h-2 w-full rounded skeleton-block" />
            <div className="pt-1 space-y-2.5">
              <div className="h-6 w-44 rounded skeleton-block" />
              <div className="space-y-1">
                <div className="flex justify-between">
                  <div className="h-3 w-36 rounded skeleton-block" />
                  <div className="h-3 w-10 rounded skeleton-block" />
                </div>
                <div className="h-2 w-full rounded skeleton-block" />
              </div>
              <div className="space-y-1">
                <div className="flex justify-between">
                  <div className="h-3 w-32 rounded skeleton-block" />
                  <div className="h-3 w-10 rounded skeleton-block" />
                </div>
                <div className="h-2 w-full rounded skeleton-block" />
              </div>
              <div className="flex justify-between pt-0.5">
                <div className="h-3 w-32 rounded skeleton-block" />
                <div className="h-3 w-10 rounded skeleton-block" />
              </div>
            </div>
          </div>

          {/* Brain Heat Map & Biomarkers Card Skeleton */}
          <div className="flex-1 min-h-0 bg-white/55 backdrop-blur-xl border border-white/80 shadow-sm rounded-xl p-4 flex flex-col justify-between">
            <div className="flex items-center justify-between shrink-0">
              <div className="h-3.5 w-48 rounded skeleton-block" />
              <div className="h-2.5 w-20 rounded skeleton-block" />
            </div>

            <div className="flex-1 min-h-0 py-1">
              <BrainViewerSkeleton />
            </div>

            <div className="grid grid-cols-2 gap-2 shrink-0 pt-2">
              {[0, 1, 2, 3].map((i) => (
                <div
                  key={i}
                  className="bg-white/60 border border-slate-200/80 rounded-lg px-2.5 py-2 flex items-center justify-between gap-2"
                >
                  <div className="space-y-1">
                    <div className="h-3 w-24 rounded skeleton-block" />
                    <div className="h-2 w-16 rounded skeleton-block" />
                  </div>
                  <div className="h-3.5 w-8 rounded skeleton-block" />
                </div>
              ))}
            </div>

            <div className="grid grid-cols-4 gap-2 shrink-0 pt-2.5 border-t border-slate-200/70 mt-2">
              {[0, 1, 2, 3].map((i) => (
                <div key={i} className="space-y-1.5">
                  <div className="flex justify-between">
                    <div className="h-2.5 w-8 rounded skeleton-block" />
                    <div className="h-2.5 w-6 rounded skeleton-block" />
                  </div>
                  <div className="h-1 w-full rounded skeleton-block" />
                  <div className="h-2 w-10 rounded skeleton-block" />
                </div>
              ))}
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}
