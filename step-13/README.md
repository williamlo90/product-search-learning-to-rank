# Frozen two-tower retrieval evaluation

Evaluate a shared-weight sentence bi-encoder against the accepted BM25 retriever on the complete **1,215,854-product US catalog**, using all 2,089 validation and 8,956 test queries. Query and product titles are encoded independently, then retrieved by exhaustive normalized-vector cosine search. This experiment uses a frozen generic encoder; it does not fine-tune on ESCI. The deployed BM25/cross-encoder application remains the accepted earlier release.

The final test comparison retains higher macro known E and E/S Recall@50 for BM25 than this frozen MiniLM baseline. The saved report and notebook show the paired recall, setup cost and device-specific latency measurements.

## Inputs and model staging

Steps 2/8 supplied the query-disjoint roster, complete catalog index, saved BM25 rankings and known ESCI judgments. `prepare.py` verifies their pinned identities and original SQLite/Unicode compatibility in the existing native CPU environment, then exports the entire catalog in ascending frozen docid/product-ID order. No query/judgment-driven corpus or positive-coverage query filtering occurs.

The encoder is `sentence-transformers/all-MiniLM-L6-v2`, revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`, weights SHA-256 `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`. The [pinned model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/c9745ed1d9f207416be6d2e6f8de32d1f16199bf/README.md) describes generic contrastive sentence-pair training and attention-mask mean pooling with L2 normalization. Both towers share these frozen weights. The earlier ESCI cross-encoder classifier is not used.

`stage_model.py` verifies the eleven model/tokenizer/config/model-card files named in `plan.json`. This run used existing cached weights. On a fresh machine, the explicit optional `--download` command below fetches only those pinned files through `allow_patterns`, then verifies every checksum; it does not fetch ONNX or other repository extras. `prepare.py` copies the verified snapshot into the isolated experiment workspace before use.

The actual inference environment is the existing Project 3 Python 3.12.13 / Torch 2.7.1+cu126 environment and RTX 4050 Laptop GPU. Only small inference/data dependencies were staged into `data/step-13/cuda-deps`; Torch/CUDA were not installed or replaced. `inference-dependencies.json` records exact wheel URLs/hashes and `inference-requirements.lock` permits a hash-required reinstall into this target. Existing native services retain their own environments.

## Validation, held-out test and numerical policy

`plan.json` and its checksum are frozen before quality execution. Attention-mask mean pooling and L2 normalization are fixed; validation compares max lengths 64/128. Highest validation macro known E/S Recall@50 selects length; ties within 1e-12 prefer the shorter input. The smallest K in 10/20/50 retaining at least 95% of selected-length validation Recall@50 is selected. `validation.json`, `selection.json` and its checksum are written before `test` reads test judgments. No ESCI training, negative sampling, or test-driven setting changes occur.

Products are processed in token-length order to reduce padding, but each vector is written to its original catalog row. For the 128-token candidate, reuse occurs only when actual unpadded input IDs, masks and segment IDs match the 64-token sequence. Longer products are independently encoded. A separate short/long product/query audit recomputes weighted pooling and FP64 returned-vector dot products. Cached arrays bind plan, input text file, model/tokenizer, max length, dtype, pooling, source and reused-array checksums; stale contracts are rejected.

Vectors and scores are FP32; no AMP or ANN is used. Exhaustive cosine scores cover every product. `topk` supplies a cutoff only: the complete equal-score group is expanded before stable ascending product-ID tie-breaking. Original vectors, row mapping, query vectors, top-50 indices/scores and all provenance are retained locally.

Quality reuses the verified Step 8 BM25 top-50 rankings, then recomputes paired metrics against the same qrels/roster. Known-relevant Recall@10/20/50 uses all known positives, including any missing from the catalog. Macro recall excludes only queries without a positive for that definition and reports their count. Exact E and E/S definitions, micro recall, known-positive catalog coverage and per-K judged/unjudged counts are saved. Unjudged products remain unknown; catalog precision/NDCG is not inferred from incomplete labels.

## Reproduction

From the project root, use the existing CPU and GPU environments:

```powershell
$cpuPython = '..\Project 6 - ML Deployment Platform\data-local\step-4\_venv\Scripts\python.exe'
$gpuPython = '..\Project 3 - Edge Visual Inspection\data\prepared\.baseline-venv\Scripts\python.exe'
# Only when provisioning the isolated inference target on a fresh machine:
& $gpuPython -m pip install --target data/step-13/cuda-deps --no-deps --require-hashes -r step-13/inference-requirements.lock
$env:PYTHONPATH = (Join-Path (Get-Location) 'data/step-13/cuda-deps')
$env:OPENBLAS_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:RAYON_NUM_THREADS = '4'
# Optional when the exact cached snapshot is absent:
& $gpuPython step-13/stage_model.py --download
& $gpuPython step-13/stage_model.py
# Keep the CPU preparation runtime free of the Python 3.12 target packages:
Remove-Item Env:PYTHONPATH
& $cpuPython step-13/prepare.py
& $cpuPython step-13/test_experiment.py
$env:PYTHONPATH = (Join-Path (Get-Location) 'data/step-13/cuda-deps')
& $gpuPython step-13/experiment.py validate
& $gpuPython step-13/experiment.py test
& $gpuPython step-13/experiment.py latency
& $gpuPython step-13/audit_vectors.py
Remove-Item Env:PYTHONPATH
& $cpuPython step-13/bm25_latency.py
& $cpuPython step-13/finalize.py
```

`pilot_cuda.py` is a score-blind compute pilot using 512 hash-selected train titles. Its synthetic full-size search matrix measures shape cost only; it is not the product index or quality evaluation. CPU and CUDA pilot reports distinguish measured values from full-size extrapolations. Visible encoding logs include completed batches, elapsed time and ETA. Fresh runs should use a clean isolated Step 13 workspace when changing the frozen plan or input identities.

## Latency and saved review

`latency-protocol.json` is frozen before timing. All profiles use the same 64 score-blind hash-selected queries per split, concurrency one, two warmups and the selected length/K. The fixed phases are validation dense CPU, validation dense CUDA, test dense CPU, test dense CUDA, then validation/test BM25 in its original Python 3.13.6 / SQLite 3.50.4 / Unicode 15.1 runtime. No method alternation is claimed.

Dense requests include fresh query encoding and a full in-memory cosine scan/top-K, with explicit CUDA synchronization. Vector-row-to-product display mapping and transport are outside this timing. BM25 includes normalization, posting accumulation, top-K and product-ID lookup. Model/index loading, catalog encoding and hash verification are separate setup measurements. Nearest-rank p95 is reported by device/profile; CPU/GPU and historical timings are not pooled. These are bounded warm single-query probes, not a service throughput benchmark.

`finalize.py` verifies the frozen validation→test chain, measured paired metrics, common timing roster and independent controls. It copies complete local vector indices and provenance into `artifacts/esci-two-tower/<run-id>`, then writes `step-13/evidence.json`. `13-two-tower-retrieval.ipynb` defaults to saved review without inference, training, network or model downloads. Default review hashes saved reports, model files, receipts and result arrays; the two large product-vector arrays remain present with recorded SHA-256 values. Use `review.load(ROOT, verify_large=True)` for a complete streaming vector checksum check.
