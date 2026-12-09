'use client';

import React, { useEffect, useRef, useState } from 'react';
import LiquidCarveButton from '@/components/LiquidCarveButton';
import { LandingSkeleton } from '@/components/PageSkeletons';

export default function LandingPage() {
  const [isInitialLoading, setIsInitialLoading] = useState(true);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    const isDesktop = window.matchMedia('(min-width: 1024px)').matches;
    if (!isDesktop) {
      const raf = window.requestAnimationFrame(() => setIsInitialLoading(false));
      return () => window.cancelAnimationFrame(raf);
    }

    if (videoRef.current && videoRef.current.readyState >= 2) {
      setIsInitialLoading(false);
      return;
    }

    const fallback = window.setTimeout(() => setIsInitialLoading(false), 1800);
    return () => window.clearTimeout(fallback);
  }, []);

  return (
    <div className="relative h-screen w-screen overflow-hidden">
      <main
        className={`relative h-screen w-screen overflow-hidden text-slate-900 font-sans antialiased p-1.5 sm:p-2 flex items-center transition-opacity duration-300 ${
          isInitialLoading ? 'opacity-0 pointer-events-none' : 'opacity-100'
        }`}
        style={{
          background:
            'linear-gradient(135deg, #f8faff 0%, #f4f1ff 48%, #e8f1ff 100%)',
        }}
      >
        {/* Subtle blue & pink ambient glow */}
        <div
          className="absolute inset-0 pointer-events-none"
          style={{
            background:
              'radial-gradient(circle at 20% 80%, rgba(244, 182, 214, 0.25) 0%, transparent 45%), radial-gradient(circle at 80% 20%, rgba(147, 197, 253, 0.3) 0%, transparent 50%)',
          }}
        />

        <div className="relative z-10 w-full h-full grid grid-cols-1 lg:grid-cols-12 gap-2.5 items-center">
          {/* Left Column: Glassy Badge, Heading, CTA, Bottom Glassy Specs */}
          <section className="lg:col-span-5 flex flex-col justify-center space-y-6 px-4 sm:px-6 lg:px-8">
            <div>
              <div className="border-l-2 border-blue-500 pl-3 text-xs sm:text-sm font-medium text-slate-700">
                LEADv2 Foundation Model • 16-Channel Scalp EEG
              </div>
            </div>

            <h1 className="text-4xl sm:text-5xl lg:text-[3.5rem] font-bold leading-[1.08] tracking-tight text-[#0f172a]">
              Early Detection of
              <br />
              Alzheimer&apos;s Disease
            </h1>

            <p className="text-base sm:text-lg text-slate-600 max-w-lg leading-relaxed">
              Using EEG — Real-time 16-channel scalp brainwave analysis, spectral
              Theta/Alpha biomarkers, and automated subject-level screening.
            </p>

            <div className="pt-1">
              <LiquidCarveButton
                label="Launch AI Studio"
                link="/diagnostic"
                newTab={false}
                colors={{ fill: '#60a5fa', textColor: '#FFFFFF' }}
                blob={{ color: '#f472b6', size: 84, smoothness: 55 }}
                padding="15px 30px"
                rounded={16}
                gap={10}
                addIcon={true}
                icon={{
                  type: 'symbol',
                  symbol: '→',
                  color: '#FFFFFF',
                  size: 18,
                  side: 'right',
                }}
                font={{
                  fontWeight: 600,
                  fontSize: 15,
                  lineHeight: '1.2em',
                }}
              />
            </div>

            <div className="pt-3">
              <div className="inline-grid grid-cols-3 divide-x divide-slate-300/60 bg-white/40 backdrop-blur-2xl border border-white/75 shadow-[0_4px_20px_rgba(148,163,184,0.12)] rounded-2xl py-4 px-2">
                <div className="px-4 sm:px-5">
                  <div className="text-sm sm:text-base font-bold text-slate-900">
                    1.0s Epoch
                  </div>
                  <div className="text-[11px] sm:text-xs text-slate-500 mt-0.5">
                    200 Hz Sampling
                  </div>
                </div>
                <div className="px-4 sm:px-5">
                  <div className="text-sm sm:text-base font-bold text-slate-900">
                    16 Channels
                  </div>
                  <div className="text-[11px] sm:text-xs text-slate-500 mt-0.5">
                    10-20 Scalp Montage
                  </div>
                </div>
                <div className="px-4 sm:px-5">
                  <div className="text-sm sm:text-base font-bold text-slate-900">
                    LEADv2
                  </div>
                  <div className="text-[11px] sm:text-xs text-slate-500 mt-0.5">
                    EEG Transformer
                  </div>
                </div>
              </div>
            </div>
          </section>

          {/* Right Column: Rounded Full-Height Moving Head Card */}
          <section className="lg:col-span-7 hidden lg:block h-full">
            <div className="relative w-full h-full rounded-3xl overflow-hidden bg-white/50 backdrop-blur-xl border border-white/90 shadow-md">
              <video
                ref={videoRef}
                autoPlay
                loop
                muted
                playsInline
                onLoadedData={() => setIsInitialLoading(false)}
                onCanPlay={() => setIsInitialLoading(false)}
                onError={() => setIsInitialLoading(false)}
                className="w-full h-full object-cover object-center"
              >
                <source
                  src="https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20260715_082433_69699cf8-444b-4484-93cc-053e57896dfd.mp4"
                  type="video/mp4"
                />
              </video>
              <div
                className="absolute inset-0 pointer-events-none"
                style={{
                  background:
                    'linear-gradient(135deg, rgba(191, 219, 254, 0.18) 0%, rgba(244, 182, 214, 0.18) 100%)',
                }}
              />
            </div>
          </section>
        </div>
      </main>

      {isInitialLoading && (
        <div className="fixed inset-0 z-50">
          <LandingSkeleton />
        </div>
      )}
    </div>
  );
}
