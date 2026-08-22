# OpenStar WebGPU generic compute worker

This repository is the browser worker for **OpenStar**, a distributed generic-compute network. It is deliberately not an astronomy or TESS application. The Python coordinator owns investigation planning, archive access, science, provenance, and projects; this client reports privacy-respecting capabilities, claims opaque generic work, runs a supported plugin, validates its output locally, and reports a generic result or failure.

The first plugin supports `openstar.lomb-scargle.v1`. The legacy identifier `openstar.tess-period-search.v1` is accepted only as an alias for the same Lomb–Scargle implementation. The GPU frequency grid and WGSL arithmetic use Float32. The `openstar.lomb-scargle.local-double.v1` validator checks the winning bin and its valid immediate neighbors with independent JavaScript Number/Float64 arithmetic before submission.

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
- `src/gpu` is a narrow WebGPU backend and WGSL compute kernel. Prepared coordinate/value GPU buffers are retained in a bounded LRU and adjacent frequency ranges are fused into one conservative dispatch while retaining independent work-unit results.
- `src/worker` is the Dedicated Worker lifecycle and bounded-backoff orchestration. Its browser-safe adaptive controller hard-shrinks dispatch batches above 75 ms, requires sustained sub-35 ms execution to grow, and never requests more than the coordinator's 128-unit claim cap.
- `src/core` provides generic types, LRU dataset caching, identity, failures, and contiguous batching.
- `src/main.ts` is the small consent/status UI.

Future generic workloads should add a separately named workload plugin with its own decoding, backend, result reduction, and validator, then advertise that exact coordinator workload identifier. They must not add server-owned domain orchestration to this worker.

## Current integration status

No server protocol modification is required. Current coordinator capability parsing does not impose a backend allow-list merely to register, so the browser honestly advertises `webgpu`; it never claims Metal, CUDA, or CPU. The generic result payload includes the native-compatible best-frequency, period, power, frequency-index, and validator information. Existing contribution accounting credits accepted duration to the submitting browser node.

Current server accounting retains Metal-specific naming for some accelerator timing. This worker does not put WebGPU duration into a Metal-named field. It reports allocated `webgpuDurationSeconds` and diagnostic `webgpuFusedDispatchDurationSeconds` truthfully in its generic payload. The minimal future server change for backend-neutral comparisons is to add a generic accelerator execution-duration/throughput field (with backend identity), normalize the existing Metal measurement into it, and use it in reporting while retaining the current fields for compatibility.

GitHub access from this execution environment returned HTTP 403/401, preventing a fresh source fetch of the two authoritative repositories during the correction run. The contract corrections in this version therefore use the current behavior and exact requirements supplied with PR #1: positive `{accepted, message}` receipts, honest arbitrary `webgpu` registration, structured workload capabilities, the native raw-value/total-squared-value normalization, and local-double validator identity.

A real WebGPU integration test was not possible in the headless Node test environment. The exact remaining step before testing Cody's live local coordinator is to put that coordinator's reachable URL in `OPENSTAR_COORDINATOR_URL`, start Vite on the same machine/network, open its localhost/HTTPS page in a WebGPU-capable browser, press **Start contributing**, and confirm one coordinator-issued unit is accepted and credited to the displayed node UUID.
