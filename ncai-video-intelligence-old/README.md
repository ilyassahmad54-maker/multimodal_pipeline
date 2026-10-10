# NCAI Multimodal Video Intelligence — Frontend

A production-quality frontend for an existing Python multimodal video analysis
pipeline (face detection via InsightFace, speech-to-text via Whisper,
sentiment, topic detection, event summarization, temporal fusion).

This app is a **visualization and interaction layer**. It does not perform
any AI/ML processing itself — it uploads videos to a backend, polls/loads
results, and renders them.

## Getting started

```bash
npm install
npm run dev
```

Open http://localhost:3000. The app runs fully standalone against a mock API
layer — no backend required to explore the UI. Drop a video in **Analyze
Video** to see the full upload → pipeline → results flow with generated
(clearly mock) analysis data.

## Connecting the real FastAPI backend

All backend calls live in **one file**: `lib/api.ts`. Each exported function
is documented with the exact REST endpoint it corresponds to:

```
POST   /api/analyze
GET    /api/videos
GET    /api/videos/{id}
GET    /api/videos/{id}/events
GET    /api/videos/{id}/metrics
GET    /api/videos/{id}/video
DELETE /api/videos/{id}
GET    /api/health
```

To connect a real backend:

1. Copy `.env.example` to `.env.local` and set `NEXT_PUBLIC_API_BASE_URL` to
   your FastAPI server's origin.
2. In `lib/api.ts`, flip `const USE_MOCK = true` to `false`.
3. No UI component needs to change — every page consumes `lib/api.ts`, not
   the mock data directly.

The mock data generator (`lib/mock-data.ts`) is isolated and can be deleted
once you're fully wired to the real pipeline.

## Data model

`lib/types.ts` defines the TypeScript contract the frontend expects
(`VideoSummary`, `VideoEvent`, `VideoMetrics`, coverage maps, etc.), modeled
on the `metrics.json` / `events.json` shapes described in the brief. Treat
these as the normalization target for whatever the real backend returns —
not as fixed values the UI depends on.

## Structure

```
app/                 Route pages (App Router)
  page.tsx             Overview dashboard
  analyze/             Upload + pipeline progress
  timeline/             Video Intelligence workspace (player + timeline + event panel)
  analytics/            Per-video interactive charts
  library/              Video library (open / export / delete)
  reports/               Reports list
  reports/[videoId]/     Single-video report (JSON/CSV export)
components/          Reusable UI (sidebar, timeline, charts, states, ui/*)
lib/
  types.ts             Shared TypeScript data model
  api.ts               API client (the swap point for the real backend)
  mock-data.ts         Mock pipeline output generator (dev-only)
  utils.ts             Formatting helpers
```

## Design notes

- Dark, charcoal-first interface with a single restrained amber accent
  (`#E3A23C`), used sparingly for signal/emphasis.
- "Coverage" is explicitly labeled and never conflated with prediction
  accuracy — see the tooltip text on the Overview page.
- Fusion output is always labeled "evidence strength," never "confidence" in
  a predictive sense.
- No videos are hard-coded. The library is empty until a video is analyzed,
  matching the required empty-state UX.

## Notes on this container's build check

This project was built and typechecked in a sandboxed environment without
access to `fonts.googleapis.com`, so `next build` here temporarily used
system fonts to verify the rest of the app compiles cleanly (it does — zero
TypeScript errors, zero build errors). The shipped `app/layout.tsx` uses
`next/font/google` (Inter + IBM Plex Mono) as intended; this will fetch and
self-host the fonts normally the first time you run `npm run build` or
`npm run dev` with normal internet access.
