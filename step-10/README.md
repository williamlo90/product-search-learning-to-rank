# Container and staging gate

Step 10 packages the accepted Step 9 full-catalog service. It does not retrain, select a different model/depth, rebuild the index, publish an image, or deploy externally. The original local service on port 8761 is independent. `10-container-staging.ipynb` defaults to hash-verified saved review and does not invoke Docker or load models.

## Creation chain

1. Steps 2/4/7/8 produced the frozen bundle, checkpoint, selected depth, catalog and retrieval judgments. `accepted.json` records the required 19 artifact files and their SHA-256 values. Provide them below an artifact root with the original relative directory structure. The app verifies these artifacts again at startup. No training/source catalog acquisition is required here.
2. Accepted Step 9 evidence produced `reference.json`: four real compare responses (ordinary query, empty retrieval, known-exact retrieval miss, and a product-level reranking regression). Its checksum and originating Step 9 manifest are pinned in `accepted.json`. Query labels illustrate failures; they do not tune the model. Original source/UI files are copied byte-for-byte.
3. `runtime-assets.json` records exact CPython 3.13/Linux amd64 wheel URLs and hashes, the Python base digest, and official SQLite source hashes. `requirements.lock` pins the complete runtime package set; `builder.lock` pins Zig, used only to compile SQLite. Most wheels in this local run were reused from the existing cache; missing runtime packages and compiler/source assets were fetched from their recorded public URLs. No model was downloaded. Reprovision runtime inputs with the command below. Provision the exact base image using `docker pull` separately if absent.
4. `prepare` verifies every source/artifact/runtime checksum, extracts the pinned SQLite source and copies the explicit build context into `data/step-10/contexts/<id>`. `prepared.json` records that context identity and payload checksum. There are no host-specific paths inside the context.
5. `stage` builds with network access disabled and hash-required offline pip installation. A separate builder compiles SQLite 3.50.4; only its shared library enters the runtime. Python 3.13.6 retains Unicode 15.1.0. The unchanged catalog verification runs normally. The image starts one resident model and a read-only full catalog; it serves the actual UI/API at loopback port 18761.
6. The real HTTP gate verifies all four queries in compare/BM25/reranker modes against accepted references, plus identities, input rejection/recovery, additive timings, resident reuse, exact UI assets, actual SQLite/FTS5/Unicode, read-only connection, catalog row count and locked packages. BM25 tolerance is `1e-12` absolute; reranker tolerance was fixed before staging at `1e-6` absolute plus `1e-5` relative. BM25 order, candidate IDs, titles and labels must match exactly. Reranker scores are compared by product ID; actual ranks and movement must follow actual scores with the original BM25 rank as tie-break. Reference pair inversions are allowed only within the paired error budget derived from the same fixed absolute/relative tolerance. The local Linux result has one numerical-neighbor pair at positions 2/3 for `!qscreen fence without holes`: two scores become exactly equal on Linux while their Windows reference gap is 5.96e-8. This is numerical equivalence, not exact Windows order parity for that pair. The affected products and both scores/ranks are recorded in staging evidence. These are functional checks, not a live latency p95 benchmark.
7. `seal` stores actual build logs, runtime/gate outputs and source checksums under `artifacts/esci-container-staging/<run-id>`, then writes `step-10/evidence.json`. The notebook verifies and displays that evidence in sequential cells.

## Reproduction

Use Python 3.11+ for the standard-library helpers, Docker with BuildKit and Linux amd64 support. The application runtime inside the image is pinned independently. From the project root:

```powershell
python step-10/test_controlled.py
python step-10/pipeline.py fetch-runtime
docker pull python:3.13.6-slim-bookworm@sha256:2b09112b54420d2e3e814f2cbe34e8e54d32b8c5abd4e72e89cda4758fc6400a
python step-10/pipeline.py prepare --asset-root artifacts --runtime-root data/step-10/runtime
python step-10/pipeline.py stage --port 18761
python step-10/pipeline.py seal
```

`--asset-root` may point to any provisioned artifact directory; `--runtime-root` may point to a shared verified cache. Acquisition is explicit and separate from the build. A missing/corrupt input fails before building. Do not change the prospective tolerance to accommodate an unexplained failure.

The staging container uses a dedicated ordinary bridge, a loopback-only published port, a nonroot user, read-only filesystem, dropped capabilities and a bounded temporary directory. Outbound networking is available; Hugging Face offline settings and `local_files_only=True` disable model download in application logic. This is not a claim of OS-level egress isolation. Ordinary bridge mode is used because Docker Desktop internal networks did not reliably publish host ports in prior local staging.

Matching running owned resources can be reused on a repeat gate. Mismatched/stopped containers or incorrectly owned networks fail with a cleanup message. For cleanup, read the exact `container_name` and `container_state.network` from saved staging evidence, inspect their image/context labels, then use `docker stop <container>`, `docker rm <container>`, and `docker network rm <network>`. Failed first runs can be inspected with `docker ps -a --filter name=project1-step10` and `docker logs <name>`; use only that failed run's exact names. The pipeline never stops other project services.

After idle-port cleanup, restart the saved accepted container with `docker start project1-step10-7a77fd1c7948` before running `python step-10/pipeline.py stage --port 18761` to recheck it. The gate waits for readiness and reuses the matching running container; cached image layers avoid a fresh dependency build. Alternatively, inspect and remove only that owned container and its saved network, then run `stage` to recreate it. Stopping the container closes port 18761 while preserving the image, container and saved evidence. Starting or rechecking staging is an explicit action; default notebook review works while Docker is stopped.

## Configurable CI/CD

`.github/workflows/project1-step10.yml` has two distinct gates. Push/PR runs only standard-library source integrity, boundary and controlled contract tests. Mutated fixtures exercise rejection of wrong candidates/order/scores/identities/judgments, corrupt data and bad timing. This gate loads no model and makes no real staging claim.

The real staging job is opt-in via `workflow_dispatch` with `real_staging=true` and depends on controlled success. It requires a provisioned self-hosted Linux amd64 Docker runner, the pinned base image and verified model/catalog/runtime assets. Configure repository variables `PROJECT1_DIR` (default `.`), `PROJECT1_ASSET_ROOT`, `PROJECT1_RUNTIME_ROOT`, optional `PROJECT1_STAGING_PORT` (18761), and optional `PROJECT1_STAGING_LABELS` (JSON runner labels). No local Windows path is hardcoded. Staging jobs are serialized. This workflow is provided as configuration; no remote Actions execution, registry push or external CI charge was triggered during this step. Save the generated evidence directory before cleaning a self-hosted workspace.

The current image/base and wheel identities are deliberately fixed. Updating them is a separate reviewed lock update requiring a new staging gate. Steps 11 and 12 cover final deployment and monitoring.

References: [Docker digest pinning](https://docs.docker.com/build/building/best-practices/), [pip hash-required installs](https://pip.pypa.io/en/stable/topics/secure-installs/), [SQLite 3.50.4 source identity](https://www.sqlite.org/releaselog/3_50_4.html).
