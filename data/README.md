# Data and checkpoints

Use the US locale of [Amazon ESCI](https://github.com/amazon-science/esci-data), following its dataset terms. Start with `01-input-selection.ipynb` and `02-input-preparation.ipynb`. Keep query-disjoint splits. Training and index outputs belong in ignored `artifacts/`. The native API expects the pinned index, retrieval bundle, and checkpoint named in `search_api.py`; restore those before inference. The source-only tests do not download models or the catalog.
