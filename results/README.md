# Recorded evaluation

| Measure | BM25 | Reranker |
| --- | ---: | ---: |
| nDCG@10, 8,956 held-out queries | 0.6907 | **0.7180** |
| Exact-match Recall@10, 8,955 eligible queries | 0.6584 | **0.6790** |

Catalog: 1,215,854 products. Ranking: 181,701 judged query-product pairs. CPU in-process p95 at depth 50: 27.23 ms on a separate 720-request sample.

[Machine-readable summary](metrics.json). [Report screenshots](../docs/screenshots/).
