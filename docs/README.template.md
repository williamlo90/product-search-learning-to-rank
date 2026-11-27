# Product Search & Learning to Rank

**Case study · Search relevance and model serving**

## Problem
Product search needs more than literal keyword overlap. This project compares BM25 with a learned reranker while keeping inference cost visible.

## Approach
1. Prepare the US Amazon ESCI catalog and query-disjoint train/validation/test data.
2. Establish BM25, then fine-tune a BERT-Tiny cross-encoder on query–product pairs.
3. Select candidate depth on validation and compare quality against CPU latency.
4. Serve both modes through FastAPI and Docker, with version checks and recovery controls.

## Results
| Held-out judged-candidate ranking | BM25 | Reranker |
| --- | ---: | ---: |
| nDCG@10 · 8,956 queries | 0.6907 | **0.7180** |
| Exact-match Recall@10 · 8,955 eligible queries | 0.6584 | **0.6790** |

The catalog contains **1,215,854 products**. Ranking metrics use 181,701 judged pairs; catalog retrieval is evaluated separately. At depth 50, CPU in-process p95 was **27.23 ms** on a separate 720-request sample. [Evaluation](07-depth-analysis.ipynb).

**Stack:** Python, PyTorch, BERT, BM25, SQLite, FastAPI, Docker.

![BM25 and neural search comparison](docs/screenshots/01-search-desktop.png)

[Screenshots and evidence](docs/SCREENSHOTS.md) · [Run the local demo](step-11/README.md) · [Full-test reproduction](06-test-reproduction.ipynb) · [Monitoring and recovery](step-12/README.md)

Data: [Amazon ESCI](https://github.com/amazon-science/esci-data). Demo deployment is local.
