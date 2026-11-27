# Product Search & Learning to Rank

Product search comparing BM25 retrieval with a fine-tuned BERT-Tiny reranker, served through FastAPI with a local comparison UI.

**Stack:** Python, PyTorch, Hugging Face Transformers, BM25, SQLite, FastAPI, Docker

## Results

| Measure | BM25 | Reranker |
| --- | ---: | ---: |
| nDCG@10, 8,956 held-out queries | 0.6907 | **0.7180** |
| Exact-match Recall@10, 8,955 eligible queries | 0.6584 | **0.6790** |

Catalog: 1,215,854 products. Ranking: 181,701 judged query-product pairs. CPU in-process p95 at depth 50: 27.23 ms on a separate 720-request sample.

## Quick verification

```sh
python scripts/check_repository.py
python step-10/test_controlled.py
```

These commands verify source or recorded evidence without model downloads or retraining.

## Workflow

Prepare Amazon ESCI query-disjoint splits; establish BM25; fine-tune BERT-Tiny; select reranking depth on validation; evaluate ranking and CPU latency; restore pinned artifacts for local serving.

## Data and dependencies

Use the US locale of [Amazon ESCI](https://github.com/amazon-science/esci-data), following its dataset terms. Start with `01-input-selection.ipynb` and `02-input-preparation.ipynb`. Keep query-disjoint splits. Training and index outputs belong in ignored `artifacts/`. The native API expects the pinned index, retrieval bundle, and checkpoint named in `search_api.py`; restore those before inference. The source-only tests do not download models or the catalog.

See [data instructions](data/README.md) and [dependencies](requirements.txt).

## Repository map

- `data/`: dataset and checkpoint setup.
- `results/`: measured results and scope.
- `tests/`: test entry points.
- `scripts/`: source-package validation.
- `docs/`: report screenshots and documentation.
- Original modules and phase folders retain their import paths for reproduction.

## Notebooks

- [01-input-selection.ipynb](01-input-selection.ipynb)
- [02-input-preparation.ipynb](02-input-preparation.ipynb)
- [03-baseline.ipynb](03-baseline.ipynb)
- [04-experiment.ipynb](04-experiment.ipynb)
- [06-test-reproduction.ipynb](06-test-reproduction.ipynb)
- [07-depth-analysis.ipynb](07-depth-analysis.ipynb)
- [08-catalog-retrieval.ipynb](08-catalog-retrieval.ipynb)
- [09-local-search.ipynb](09-local-search.ipynb)
- [10-container-staging.ipynb](10-container-staging.ipynb)
- [11-local-release.ipynb](11-local-release.ipynb)
- [12-local-monitoring.ipynb](12-local-monitoring.ipynb)
- [13-two-tower-retrieval.ipynb](13-two-tower-retrieval.ipynb)
