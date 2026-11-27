# Local release deployment

Step 11 deploys the **exact accepted Step 10 image**, without building, selecting a model, changing an index, pushing a registry or provisioning hosting. This is a local deployment, with distinct endpoint roles. It is not a public internet release or a load benchmark.

## Frozen plan and inputs

`deployment-plan.json` was written and its SHA-256 frozen before the first container start. `deployment-plan.sha256` records that checksum. It identifies accepted Step 10 evidence `68abe0fbb27a236938bee851f27962eeb79e166eedd992d9822c36bad9b2a516`, image `sha256:6f1fbaf981bf42abed01540a97a1e08e6c8f2d1905b02b98749277eaf56e3cfe`, context, payload, roles, limits and verification policy. The helpers refuse changed plans or mismatched ownership. The plan is tied to this retained local staging container; restoring to another machine requires a separately reviewed plan before execution.

| Role | Retained container | Endpoint when started |
| --- | --- | --- |
| Staging | `project1-step10-7a77fd1c7948` | `http://127.0.0.1:18761` |
| Local release | `project1-step11-release-6f1fbaf981bf` | `http://127.0.0.1:18762` |

Steps 1–10, their evidence and the original native service on 8761 are preserved. The image already bundles the verified full catalog (1,215,854 products), selected checkpoint and actual UI. Both containers run CPU FP32 with four intra-op threads, one inter-op thread, two allocated CPUs, 2 GiB memory, 128-process limit, a bounded 128 MiB `/tmp`, nonroot UID/GID 65532 and a read-only filesystem. No mutable data volume is used. The ordinary owned bridge permits outbound networking; model downloads remain disabled in the application. Published ports bind only to loopback. No restart policy automatically reopens them.

## Creation and verification chain

From the project root, use Python 3.11+, local Docker with the retained image/container, and Node 22+ with the installed-browser harness described in Step 10:

```powershell
python step-11/deploy.py start
python step-11/deploy.py verify
python step-11/deploy.py restart-smoke
node step-11/verify_browser.mjs
python step-11/deploy.py stop
python step-11/deploy.py seal
```

`start` verifies ownership and exact image/context identities, restarts staging and creates or restarts only the owned release. Both services load the bundled artifacts and expose real HTTP endpoints. `--role stage` or `--role release` can start a single role. No base pull, dependency install or image build occurs.

`verify` saves actual responses for all four accepted queries in compare/BM25/reranker modes at both endpoints. It reuses the hash-verified Step 10 contract: exact BM25 order and candidate identity, per-product expected ESCI gain scores under the original tolerance, and actual score order with BM25 tie-breaks. The documented Windows/Linux numerical-neighbor case is retained; it is not claimed as exact Windows rank parity. Stage and release must produce **exactly identical semantic responses**, excluding request IDs and request timings. Actual runtime packages/SQLite/Unicode/payload must match accepted Step 10. Checks also cover resource limits, resident model reuse, malformed inputs and recovery. `verification.json` binds the executed gate source hashes.

`restart-smoke` stops and starts the release once, verifies the same container/image and identical search response, and confirms one model load in the new process. Persistence here means the immutable bundled catalog/model survive restart; it is not a database-write test. `restart.json` and timestamped `lifecycle.json` record the observed transition.

`verify_browser.mjs` drives the installed Chromium browser at both real URLs, submits via native Enter, switches native mobile radio controls and checks desktop panels, overflow and JavaScript exceptions. It writes `browser/report.json` plus screenshots. No UI source is changed and no OS IME is exercised.

`stop` verifies ownership, stops both containers, checks both endpoints are unreachable and writes `stopped.json`. Images, containers and networks remain available. For later use, explicitly run `start`; when finished run `stop` again. Failed operations can be inspected with `docker logs <exact-container-name>` and safely closed with this same owned stop command. No other project service is stopped.

`seal` copies actual HTTP/restart/browser/lifecycle/final-stop evidence into `artifacts/esci-local-release/<run-id>`, hashes it and the current Step 11 sources, then writes `step-11/evidence.json`. `11-local-release.ipynb` defaults to verifying these saved files without Docker, live endpoints, model loading or network access. Its outputs remain readable with both containers stopped. Step 12 monitoring/rollback is outside this work.
