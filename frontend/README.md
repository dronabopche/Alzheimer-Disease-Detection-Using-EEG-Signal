# Frontend — Next.js (TypeScript) Clinical Diagnostic UI

This directory contains the **Next.js + TypeScript (`.tsx`) + Tailwind CSS** user interface for the **LEAD-AI Alzheimer's Disease EEG Diagnostic Platform**.

## Key Files

- `src/app/page.tsx` — Landing page introducing the LEAD-AI EEG platform.
- `src/app/diagnostic/page.tsx` — Interactive Clinical Diagnostic Studio (16-channel EEG trace viewer, 3D brain heat map, Theta/Alpha Ratio biomarkers, and custom EEG upload).
- `src/lib/api.ts` & `.env` — Reads `NEXT_PUBLIC_BACKEND_URL` to connect directly to the deployed or local Flask backend.
- `next.config.ts` — Uses `BACKEND_URL` / `NEXT_PUBLIC_BACKEND_URL` for optional `/api/*` proxy rewrites.

## One-Line Run Command

```bash
npm --prefix frontend run dev
```

Then open `http://localhost:3000` in your browser.
