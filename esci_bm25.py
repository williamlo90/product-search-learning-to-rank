"""Deterministic title-only BM25 and nDCG@10 for the pinned ESCI candidate sets."""

from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from math import fsum, log1p, log2
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
import unicodedata

import pandas as pd
import pyarrow as pa

BUNDLE_ID = "b4cd7bb0b4d1d6ba10c97cbe0c7ff7d5ffc9c20fd0f11d3b09a9840bb0d241e4"
STEP2_HASHES = {
    "manifest.json": "5e7ff79890da08e6a21f9e40121b338cb039241669e79fb7d17bec29000121f7",
    "candidates.parquet": "805086f4c913ade4e987a1a8e0b4d2a9e0afdfafa116761203f6033bf90ad746",
    "query_splits.parquet": "32ab670dd91f767c0f2bb9955d86e5b05cc460ed2234644bbbcdfc29a1ff6578",
}
PRODUCT_KEY = ["product_locale", "product_id"]
QUERY_KEY = ["split", "query_id"]
SCORING_COLUMNS = [*QUERY_KEY, "example_id", "query", *PRODUCT_KEY, "product_title"]
PREDICTION_COLUMNS = [*QUERY_KEY, "rank", "example_id", *PRODUCT_KEY, "bm25_score"]
EVAL_SPLITS = ("validation", "test")
GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
CUTOFF = 10
DISCOUNTS = tuple(1.0 / log2(rank + 1) for rank in range(1, CUTOFF + 1))
TOKEN_PATTERN = re.compile(r"[^\W_]+")
K1 = 1.2
B = 0.75


def checksum(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def load_bundle(directory, output_directory):
    directory = directory.resolve()
    output_directory = output_directory.resolve()
    if directory == output_directory or directory in output_directory.parents or output_directory in directory.parents:
        raise ValueError("Use separate input and output directories.")
    for name, expected in STEP2_HASHES.items():
        path = directory / name
        if not path.is_file():
            raise ValueError(f"Missing Step 2 file: {name}. Set BUNDLE_DIR to the prepared bundle.")
        if checksum(path) != expected:
            raise ValueError(f"Step 2 SHA-256 mismatch: {name}. Use the pinned bundle.")
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest["bundle_id"] != BUNDLE_ID:
        raise ValueError("Unexpected Step 2 bundle ID.")
    candidates = pd.read_parquet(
        directory / "candidates.parquet", columns=[*SCORING_COLUMNS, "esci_label", "official_split"]
    )
    counts = candidates.groupby("split").agg(rows=("example_id", "size"), queries=("query_id", "nunique"))
    expected = {split: {key: item[key] for key in ("rows", "queries")} for split, item in manifest["final_splits"].items()}
    if counts.to_dict("index") != expected or not candidates["split"].eq("test").equals(candidates["official_split"].eq("test")):
        raise ValueError("Candidate coverage or official test membership differs from Step 2.")
    return candidates, manifest


def tokens(text):
    return TOKEN_PATTERN.findall(text.lower())


@dataclass(frozen=True)
class BM25Stats:
    documents: int
    average_length: float
    idf: dict[str, float]


def build_stats(training_titles):
    if training_titles.empty or training_titles.duplicated(PRODUCT_KEY).any():
        raise ValueError("BM25 statistics require one title per training product.")
    document_frequency = Counter()
    total_length = 0
    for title in training_titles["product_title"]:
        terms = tokens(title)
        total_length += len(terms)
        document_frequency.update(set(terms))
    if not total_length:
        raise ValueError("The training titles contain no tokens.")
    count = len(training_titles)
    idf = {term: log1p((count - df + 0.5) / (df + 0.5)) for term, df in document_frequency.items()}
    return BM25Stats(count, total_length / count, idf)


def score_title(title, query_terms, stats):
    words = tokens(title)
    frequency = Counter(words)
    length_penalty = K1 * (1 - B + B * len(words) / stats.average_length)
    return fsum(
        stats.idf[term] * frequency[term] * (K1 + 1) / (frequency[term] + length_penalty)
        for term in query_terms if frequency[term]
    )


def order_by_score(rows):
    return rows.sort_values(
        [*QUERY_KEY, "bm25_score", *PRODUCT_KEY],
        ascending=[True, True, False, True, True],
        ignore_index=True,
    )


def rank_candidates(candidates, stats):
    queries = candidates[[*QUERY_KEY, "query"]].drop_duplicates()
    if queries.duplicated(QUERY_KEY).any():
        raise ValueError("A candidate group has more than one query text.")
    query_terms = {
        (split, query_id): sorted(set(tokens(query)) & stats.idf.keys())
        for split, query_id, query in queries.itertuples(index=False, name=None)
    }
    ranked = candidates[[*QUERY_KEY, "example_id", *PRODUCT_KEY]].copy()
    ranked["bm25_score"] = [
        score_title(title, query_terms[split, query_id], stats)
        for split, query_id, title in candidates[[*QUERY_KEY, "product_title"]].itertuples(index=False, name=None)
    ]
    ranked = order_by_score(ranked)
    ranked["rank"] = ranked.groupby(QUERY_KEY, sort=False).cumcount() + 1
    return ranked[PREDICTION_COLUMNS]


def ndcg_at_10(labels):
    gains = [GAINS[label] for label in labels]
    ideal = fsum(gain * weight for gain, weight in zip(sorted(gains, reverse=True), DISCOUNTS))
    actual = fsum(gain * weight for gain, weight in zip(gains, DISCOUNTS))
    return (actual / ideal if ideal else 0.0), bool(ideal)


def evaluate(ranked, judgments):
    labeled = ranked.merge(judgments, on="example_id", how="left", validate="one_to_one")
    records = []
    for (split, query_id), rows in labeled.groupby(QUERY_KEY, sort=False):
        value, positive = ndcg_at_10(rows.sort_values("rank")["esci_label"])
        records.append((split, query_id, len(rows), value, not positive, rows["bm25_score"].max() == 0))
    per_query = pd.DataFrame(records, columns=[
        *QUERY_KEY, "candidates", "ndcg_at_10", "no_positive_gain", "all_scores_zero"
    ])
    metrics = {}
    for split in EVAL_SPLITS:
        group = per_query.loc[per_query["split"].eq(split)]
        if group.empty:
            raise ValueError(f"Missing {split} queries.")
        metrics[split] = {
            "queries": len(group),
            "candidate_rows": int(group["candidates"].sum()),
            "ndcg_at_10": fsum(group["ndcg_at_10"]) / len(group),
            "no_positive_gain_queries": int(group["no_positive_gain"].sum()),
            "all_scores_zero_queries": int(group["all_scores_zero"].sum()),
        }
    return metrics, per_query


def comparison_examples(ranked, evaluation, stats):
    """Use the lowest validation query ID with each rank-one outcome."""
    details = evaluation[["example_id", "query", "product_title", "esci_label"]]
    validation = ranked.loc[ranked["split"].eq("validation")].merge(details, on="example_id", validate="one_to_one")
    cases = {}
    for query_id, group in validation.groupby("query_id", sort=True):
        top = group.iloc[0]
        if top.bm25_score <= 0:
            continue
        kind, other_label = ("Exact first", "I") if top.esci_label == "E" else ("Irrelevant first", "E")
        if top.esci_label not in {"E", "I"} or kind in cases:
            continue
        other = group.loc[group["esci_label"].eq(other_label)]
        if other.empty or other.iloc[0].bm25_score >= top.bm25_score:
            continue
        preview = group.loc[[top.name, other.index[0]], ["rank", "product_id", "product_title", "esci_label", "bm25_score"]].copy()
        query_terms = set(tokens(top["query"])) & stats.idf.keys()
        preview["matched_terms"] = preview["product_title"].map(lambda title: ", ".join(sorted(query_terms.intersection(tokens(title)))))
        cases[kind] = (int(query_id), top["query"], preview)
        if len(cases) == 2:
            break
    return cases


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def save_run(output_dir, ranked, per_query, metrics, manifest, stats):
    """Publish only a complete run. Identical reruns verify and reuse it."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "contract_version": 1,
        "input": {
            "bundle_id": manifest["bundle_id"],
            "source_revision": manifest["source"]["revision"],
            "license": manifest["source"]["license"],
            "sha256": STEP2_HASHES,
        },
        "implementation_sha256": checksum(Path(__file__)),
        "runtime": {"device": "CPU", "python": platform.python_version(), "pandas": pd.__version__, "pyarrow": pa.__version__},
        "bm25": {
            "k1": K1, "b": B, "field": "product_title",
            "corpus": "unique (product_locale, product_id) from prepared train only; one title per product",
            "training_queries": manifest["final_splits"]["train"]["queries"],
            "training_candidate_rows": manifest["final_splits"]["train"]["rows"],
            "documents": stats.documents, "average_title_tokens": stats.average_length, "vocabulary_terms": len(stats.idf),
            "tokenizer": TOKEN_PATTERN.pattern, "normalization": "str.lower(); Unicode regex, no stemming or stopword filtering",
            "unicode_version": unicodedata.unidata_version, "repeated_query_tokens": "count once",
            "idf": "ln(1 + (N - df + 0.5)/(df + 0.5))",
            "unknown_term_contribution": 0,
            "tie_break": ["product_locale ascending", "product_id ascending"],
            "candidate_scope": "judged candidates provided for each query",
        },
        "metric": {
            "name": "macro nDCG@10 (linear ESCI paper gains)", "cutoff": CUTOFF,
            "gains": GAINS, "discount": "1/log2(rank + 1), one-based rank",
            "ideal_order": "descending gain over the same judged candidates",
            "zero_ideal_dcg": "include query with nDCG=0",
            "comparison_scope": "project metric; distinct from the repository's trec_eval command",
        },
        "splits": metrics,
    }
    with TemporaryDirectory(prefix=".bm25-", dir=output_dir) as directory:
        pending = Path(directory) / "run"
        pending.mkdir()
        outputs = {"predictions.parquet": ranked, "query_metrics.parquet": per_query}
        for name, frame in outputs.items():
            frame.to_parquet(pending / name, engine="pyarrow", compression="zstd", index=False)
        hashes = {name: checksum(pending / name) for name in outputs}
        metadata["output_sha256"] = hashes
        run_id = sha256(json_bytes(metadata)).hexdigest()
        report = json_bytes({**metadata, "run_id": run_id})
        (pending / "metrics.json").write_bytes(report)
        destination = output_dir / run_id
        if not destination.exists():
            try:
                pending.rename(destination)
                return destination
            except OSError:
                if not destination.is_dir():
                    raise
        if (destination / "metrics.json").read_bytes() != report:
            raise ValueError("Existing run metrics differ from the replay.")
        for name, expected in hashes.items():
            if checksum(destination / name) != expected:
                raise ValueError(f"Existing run artifact failed SHA-256 verification: {name}")
        return destination
