# Screenshots

Project 1 - Product Search & Ranking

Application images are preserved captures from the recorded local runs. Evaluation images render actual saved notebook outputs; capture does not execute training or inference.

## Search comparison

Recorded local release: BM25 and neural reranking in the same search interface.

![Search comparison](screenshots/01-search-desktop.png)

Source: [artifacts/esci-local-release/5396644e8291ff0990d6658594b67499c0626766024e10d509eaf8338b93809c/browser/release-desktop.png](../artifacts/esci-local-release/5396644e8291ff0990d6658594b67499c0626766024e10d509eaf8338b93809c/browser/release-desktop.png)

## Mobile search

The same local search workflow at a mobile viewport.

![Mobile search](screenshots/02-search-mobile.png)

Source: [artifacts/esci-local-release/5396644e8291ff0990d6658594b67499c0626766024e10d509eaf8338b93809c/browser/release-mobile.png](../artifacts/esci-local-release/5396644e8291ff0990d6658594b67499c0626766024e10d509eaf8338b93809c/browser/release-mobile.png)

## Held-out ranking quality

Full judged-candidate evaluation: 8,956 test queries; 181,701 query–product pairs.

![Held-out ranking quality](screenshots/03-ranking-quality.png)

Source: [06-test-reproduction.ipynb](../06-test-reproduction.ipynb) · saved output cells 4, 6 (zero-based) · [readable output](screenshots/reports/03-ranking-quality.html)

## Candidate-depth trade-off

Quality on all test queries; each CPU latency p95 uses a separate 720-request timing sample.

![Candidate-depth trade-off](screenshots/04-quality-latency.png)

Source: [07-depth-analysis.ipynb](../07-depth-analysis.ipynb) · saved output cells 3, 7 (zero-based) · [readable output](screenshots/reports/04-quality-latency.html)

## Monitoring and recovery

Saved bounded local HTTP window and compatible serving-configuration recovery; no learned-version rollback claim.

![Monitoring and recovery](screenshots/05-monitoring-recovery.png)

Source: [12-local-monitoring.ipynb](../12-local-monitoring.ipynb) · saved output cells 4, 6 (zero-based) · [readable output](screenshots/reports/05-monitoring-recovery.html)

## Recreate the documentation images

From the project root, with Node.js 22 or later:

```powershell
npm install --prefix docs/tools
npx --prefix docs/tools playwright install chromium
node docs/tools/capture.cjs
```

Saved notebook outputs are the inputs. No Python environment, model weights or GPU is required. Original UI captures are copied byte-for-byte when available; otherwise the retained copies are checksum-verified against [the manifest](screenshots/manifest.json). Fresh live application capture uses the project's demo guide.

Verify screenshot hashes, source bindings and local documentation links with standard-library Python:

```powershell
python docs/tools/verify_docs.py
```
