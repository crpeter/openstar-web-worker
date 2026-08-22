# OpenStar WebGPU generic compute worker

This repository is the browser worker for **OpenStar**, a distributed generic-compute network. It is deliberately not an astronomy or TESS application. The Python coordinator owns investigation planning, archive access, science, provenance, and projects; this client reports privacy-respecting capabilities, claims opaque generic work, runs a supported plugin, validates its output locally, and reports a generic result or failure.

The first plugin supports `openstar.lomb-scargle.v1`. The legacy identifier `openstar.tess-period-search.v1` is accepted only as an alias for the same Lomb–Scargle implementation. The GPU frequency grid and WGSL arithmetic use Float32, while each selected result is independently checked with JavaScript Number/Float64 arithmetic before submission.

## Consent, privacy, and browser behavior

Nothing computes on page load. A person must select **Start contributing**, active state and measurements remain visible, and **Stop** cancels future work immediately. A random UUID is stored in IndexedDB; the worker does not derive identity from IP addresses, canvas data, advertising identifiers, or fingerprints. Only privacy-safe browser capability hints are reported.

WebGPU requires a secure context. `localhost` is suitable for development; production must use HTTPS and should serve this static app and the coordinator behind one same-origin HTTPS reverse proxy. Background tabs may be throttled or suspended. The worker respects that behavior rather than attempting to evade it; claimed but unsubmitted units are left for coordinator expiry/recovery.

## Development

Requires Node.js 20 or newer.

```sh
npm install
npm run dev
npm test
npm run typecheck
npm run build
```

Vite proxies same-origin `/v1/*` requests to `OPENSTAR_COORDINATOR_URL`, defaulting to `http://127.0.0.1:8080`:

```sh
OPENSTAR_COORDINATOR_URL=http://127.0.0.1:8080 npm run dev
```

Start a local `openstarserver` coordinator on port 8080, open the Vite localhost URL in a WebGPU-capable browser, and explicitly press **Start contributing**. No permissive coordinator CORS configuration is needed. The UI reports GPU duration, frequency and sample counts, total sample-frequency evaluations, and evaluations per GPU second. These measurements cover only command submission through mapped-result availability and are identified as GPU work rather than end-to-end elapsed time.

## Design

- `src/coordinator` is the existing generic HTTP contract (`register`, batch `claim`, opaque dataset retrieval, generic result submission, and status).
- `src/workloads/lombScargle` owns dataset/payload interpretation, Float32 frequency construction, reduction, and independent CPU validation.
- `src/gpu` is a narrow WebGPU backend and WGSL compute kernel.
- `src/worker` is the Dedicated Worker lifecycle and bounded-backoff orchestration.
- `src/core` provides generic types, LRU dataset caching, identity, failures, and contiguous batching.
- `src/main.ts` is the small consent/status UI.

Future generic workloads should add a separately named workload plugin with its own decoding, backend, result reduction, and validator, then advertise that exact coordinator workload identifier. They must not add server-owned domain orchestration to this worker.

## Current integration status

The required GitHub reference repositories were not reachable from this build environment (GitHub access returned HTTP 403/401), so the live `main` protocol could not be independently re-inspected here. This implementation follows the supplied current contract without modifying either reference repository. Before a real coordinator run, compare request/response envelopes and exact result payload keys against current `openstarserver` and the Apple client. In particular, confirm that capability parsing permits the honest arbitrary backend identifier `webgpu`; if it is allow-listed, the minimal server change is to add `webgpu` to that backend enum/list without changing endpoints or workload semantics.

A real WebGPU integration test was not possible in the headless Node test environment. The exact remaining step before testing Cody's live local coordinator is to put that coordinator's reachable URL in `OPENSTAR_COORDINATOR_URL`, start Vite on the same machine/network, open its localhost/HTTPS page in a WebGPU-capable browser, press **Start contributing**, and confirm one coordinator-issued unit is accepted and credited to the displayed node UUID.
