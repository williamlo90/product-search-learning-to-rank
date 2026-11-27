# Local monitoring and compatible recovery

Run a 64-request monitoring window against the accepted search application, evaluate error/latency thresholds, and exercise recovery to its compatible serving configuration.

## Reproduce

Use Python 3.11+, Docker and the retained accepted image. Run from the project root:

```powershell
python step-12/test_controls.py
python step-12/monitor.py probe
python step-12/monitor.py recover
python step-12/monitor.py stop
python step-12/monitor.py seal
```

`probe` creates or starts `project1-step12-probe` on `127.0.0.1:18763`, verifies the image/package/runtime, and saves real responses and request timings. `recover` exercises a failed serving configuration and its restoration. `stop` closes all owned Step 12 containers. `seal` packages the observed evidence for saved review.

## Frozen window and metrics

`monitoring-plan.json` and its checksum were fixed before execution. The window contains eight cycles of four frozen queries in BM25/reranker modes: 64 sequential attempts, concurrency one, 100 ms idle between requests, five-second request timeout and a 60-second deadline. Startup/readiness and two warmups are excluded. Actual UTC start/end times and elapsed duration are saved.

Service error rate is HTTP 5xx or transport failure divided by operational attempts. HTTP 4xx uses a separate numerator and the same denominator. Successful HTTP 200 responses supply retrieval, queue and server-total stage measurements. Model-reranking p95 includes only successful requests with `request_model_batch > 0`; BM25-only and empty-head requests are excluded. Skipped paths can retain tiny phase-clock overhead, so checks assert skipped model work rather than exactly zero milliseconds.

The client round trip includes HTTP transfer and JSON decoding. Server processing includes queue, retrieval, title lookup, reranking and formatting, checked for additivity per request. It excludes startup and HTTP serialization. Percentiles use nearest rank, `ceil(0.95*n)`, with a minimum of 20 samples. Smaller populations produce `unevaluable`, never a clear/pass decision. Percentiles over different populations are not additive. Empty-result counts describe the deliberately mixed fixture.

| Predeclared local limit | Maximum |
| --- | --- |
| Service-error rate | 5% |
| Client-error rate | 0% |
| Retrieval p95 | 250 ms |
| Eligible reranking p95 | 500 ms |
| Queue p95 | 250 ms |
| Server-total p95 | 1,000 ms |
| Client-round-trip p95 | 2,000 ms |

These are bounded local-probe observations and acceptance limits, rather than production telemetry, calibrated SLOs or a throughput benchmark. Historical Step 7 quality/latency results retain their separate scope.

Seven offline synthetic controls validate percentile rank, minimum counts, denominator/phase separation, HTTP/transport errors, HTTP 4xx classification, rerank eligibility and latency breaches. Three real invalid-input requests return expected 422 responses. Readiness, warmup, synthetic controls, invalid-input controls and the injected serving fault stay outside operational metrics.

## Compatible package and recovery

`compatible-package.json` pins the image/context/payload, model/checkpoint/tokenizer hashes, catalog index/database identity, retrieval policy, selected depth, query bundle and actual Python/SQLite/Unicode identity. The image is `sha256:6f1fbaf981bf42abed01540a97a1e08e6c8f2d1905b02b98749277eaf56e3cfe`. Restore this complete package and its default configuration together; startup checks verify compatibility.

There is one accepted learned package. The drill therefore demonstrates **serving-configuration recovery**, not rollback between learned model/index revisions. `recover` stops the verified owned probe, confirms the endpoint is unavailable, then launches `project1-step12-config-fault` from the same image with the explicitly injected entrypoint `/bin/false`. Exit code 1 and unavailable HTTP are recorded as controls. It then starts `project1-step12-recovery` with the accepted default entrypoint at the same port. Three ranking modes, compatible identities and exact pre-fault reranker response parity must pass. `recovery.json` and timestamped `lifecycle.json` capture the transition.

For an incompatible serving configuration, stop its verified owned instance, restore the digest-pinned package/default configuration, await readiness, check `/api/health` and `/api/staging-identity`, and verify both ranking modes against accepted references before reopening traffic. The isolated `recover` command executes this procedure on Step 12 resources. The Step 11 runbook provides lifecycle commands for the retained local release.

## Resources, cleanup and evidence

Each owned container uses two allocated CPUs, 2 GiB RAM, a 128-process limit, CPU FP32/four inference threads, a read-only filesystem, nonroot UID/GID 65532 and bounded `/tmp`. An ordinary owned bridge permits outbound networking; model downloads are disabled by application configuration. Published ports bind to loopback. Ownership, image/context and resource limits are checked before lifecycle operations.

Run `stop` after successful or failed drills. It closes the probe, fault and recovery containers and confirms port 18763 is unreachable, retaining containers, image and network. Native service 8761 and prior accepted resources remain untouched. Explicitly rerun `probe` when the local endpoint is needed again.

`probe.json` contains actual request records, denominators, alert decisions and executed source checksums. `controls.json`, `recovery.json`, `lifecycle.json` and `stopped.json` supply the independent controls, restoration and final state. `seal` copies these into `artifacts/esci-local-monitoring/<run-id>`, hashes evidence/sources, and writes `step-12/evidence.json`. `12-local-monitoring.ipynb` verifies and displays saved results while Docker and endpoints are stopped.
