"""Build the versioned ESCI title catalog and evaluate known-relevant recall."""

from array import array
from collections import Counter
from contextlib import closing
import argparse
from hashlib import sha256
import json
from math import fsum, isfinite, log
from pathlib import Path
import platform
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata

import numpy as np
import pandas as pd

import esci_bm25 as bm25

POLICY_PATH = Path("step-8/policy.json")
SOURCE_DIR = Path("data/esci-source")
BUNDLE = Path("artifacts/esci-us-task1") / bm25.BUNDLE_ID
INDEX_ROOT = Path("artifacts/esci-catalog-index")
RESULT_ROOT = Path("artifacts/esci-catalog-retrieval")
RELEVANCE = {"exact": {"E"}, "exact_or_substitute": {"E", "S"}}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def policy():
    value = json.loads(POLICY_PATH.read_text("utf-8-sig"))
    require(value["locale"] == "us" and value["retrieval_cap"] == 50, "Expected the fixed US catalog and cap 50.")
    require(value["report_cutoffs"] == [10, 20, 50], "Unexpected recall cutoffs.")
    return value


def normalize(text, rules):
    stopwords = set(rules["stopwords"])
    return [word for word in bm25.tokens(text) if word not in stopwords]


def verify_source():
    rules = policy()
    receipt = json.loads((SOURCE_DIR / "source.json").read_bytes())
    require(receipt["revision"] == rules["source_revision"], "Source revision differs from the pinned snapshot.")
    source = SOURCE_DIR / "products.parquet"
    expected = rules["products_projection_sha256"]
    entry = receipt["files"]["products"]
    require(entry["projected_sha256"] == expected and bm25.checksum(source) == expected, "Products snapshot SHA-256 mismatch.")
    require(entry["lfs_pointer_sha256"] == rules["products_lfs_pointer_sha256"], "Original product LFS pointer differs.")
    products = pd.read_parquet(source, columns=["product_locale", "product_id", "product_title"])
    require(len(products) == entry["rows"], "Product snapshot row count differs from its receipt.")
    require(products["product_locale"].notna().all(), "Blank source product locale.")
    us = products.loc[products["product_locale"].eq("us")].copy()
    for column in ("product_id", "product_title"):
        require(us[column].notna().all() and us[column].str.strip().ne("").all(), f"Blank US {column}.")
    require(not us.duplicated(["product_locale", "product_id"]).any(), "Duplicate US product identity.")
    return rules, us.sort_values("product_id", ignore_index=True), len(products)


def create_database(path, products, rules):
    connection = sqlite3.connect(path)
    logical = sha256()
    token_count, empty_count = 0, 0
    try:
        connection.execute("PRAGMA page_size=4096")
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA user_version=1")
        connection.execute(
            "CREATE TABLE products (docid INTEGER PRIMARY KEY, product_locale TEXT NOT NULL, "
            "product_id TEXT NOT NULL, product_title TEXT NOT NULL, tokens TEXT NOT NULL, "
            "token_count INTEGER NOT NULL, UNIQUE(product_locale,product_id))"
        )
        connection.execute(
            "CREATE VIRTUAL TABLE title_index USING fts5(tokens,content='products',content_rowid='docid',tokenize='ascii')"
        )
        batch = []
        for docid, row in enumerate(products.itertuples(index=False), start=1):
            terms = normalize(row.product_title, rules)
            text = " ".join(terms)
            token_count += len(terms)
            empty_count += not terms
            values = (docid, row.product_locale, row.product_id, row.product_title, text, len(terms))
            logical.update(bm25.json_bytes(list(values)))
            batch.append(values)
            if len(batch) == 10_000:
                connection.executemany("INSERT INTO products VALUES (?,?,?,?,?,?)", batch)
                batch.clear()
        if batch:
            connection.executemany("INSERT INTO products VALUES (?,?,?,?,?,?)", batch)
        connection.execute("INSERT INTO title_index(title_index) VALUES ('rebuild')")
        connection.execute("INSERT INTO title_index(title_index) VALUES ('optimize')")
        connection.execute("CREATE VIRTUAL TABLE vocabulary USING fts5vocab(title_index,'row')")
        connection.commit()
        require(connection.execute("PRAGMA integrity_check").fetchone() == ("ok",), "SQLite integrity check failed.")
        connection.execute("INSERT INTO title_index(title_index,rank) VALUES ('integrity-check',1)")
        connection.commit()
        minimum, maximum, count = connection.execute("SELECT min(docid),max(docid),count(*) FROM products").fetchone()
        require((minimum, maximum, count) == (1, len(products), len(products)), "Doc IDs are not contiguous.")
        observed_tokens, vocabulary = connection.execute("SELECT sum(cnt),count(*) FROM vocabulary").fetchone()
        require(observed_tokens == token_count, "Indexed token occurrences differ from normalized titles.")
        posting_count = materialize_weights(connection, len(products), token_count)
        connection.commit()
        require(connection.execute("PRAGMA integrity_check").fetchone() == ("ok",), "Weighted index integrity check failed.")
        connection.execute("VACUUM")
    finally:
        connection.close()
    return {
        "products": len(products), "token_occurrences": token_count, "vocabulary_terms": vocabulary,
        "tokenless_titles": int(empty_count), "weighted_postings": posting_count, "logical_catalog_sha256": logical.hexdigest(),
        "integrity": "SQLite integrity_check, external-content FTS integrity-check, contiguous IDs and token counts passed",
    }


def materialize_weights(connection, documents, tokens):
    vocabulary = connection.execute("SELECT term,doc FROM vocabulary ORDER BY term").fetchall()
    postings = {term: (array("I"), array("d")) for term, _ in vocabulary}
    idf = {}
    for term, frequency in vocabulary:
        value = log((documents - frequency + 0.5) / (frequency + 0.5))
        idf[term] = value if value > 0 else 1e-6
    average = tokens / documents
    for docid, text, length in connection.execute("SELECT docid,tokens,token_count FROM products ORDER BY docid"):
        penalty = 1.2 * (1 - 0.75 + 0.75 * length / average)
        for term, frequency in Counter(text.split()).items():
            ids, weights = postings[term]
            ids.append(docid)
            weights.append(idf[term] * (frequency * (1.2 + 1)) / (frequency + penalty))
    connection.execute(
        "CREATE TABLE term_weights (term TEXT PRIMARY KEY, docids BLOB NOT NULL, weights BLOB NOT NULL, df INTEGER NOT NULL) WITHOUT ROWID"
    )
    total = 0
    for term, expected in vocabulary:
        ids, weights = postings.pop(term)
        require(len(ids) == expected, f"Posting count differs for {term!r}.")
        connection.execute("INSERT INTO term_weights VALUES (?,?,?,?)", (
            term, np.asarray(ids, dtype="<i4").tobytes(), np.asarray(weights, dtype="<f8").tobytes(), len(ids)
        ))
        total += len(ids)
    expected = connection.execute("SELECT sum(doc) FROM vocabulary").fetchone()[0]
    require(total == expected, "Weighted posting coverage differs from FTS5 document frequencies.")
    return total


def verify_index(directory, full=True):
    path = directory / "index.json"
    require(path.is_file(), "Index missing. Run the build command and set INDEX_DIR.")
    manifest = json.loads(path.read_bytes())
    canonical = {key: value for key, value in manifest.items() if key != "index_id"}
    require(sha256(bm25.json_bytes(canonical)).hexdigest() == manifest["index_id"] == directory.name, "Index identity mismatch.")
    require(manifest["policy_sha256"] == bm25.checksum(POLICY_PATH), "Current policy differs from the index policy.")
    require(manifest["sqlite"] == sqlite3.sqlite_version, "Use the SQLite version recorded in the index manifest.")
    require(manifest["unicode"] == unicodedata.unidata_version, "Query Unicode version differs from the index.")
    if full:
        require(bm25.checksum(directory / "catalog.sqlite") == manifest["database_sha256"], "Index database SHA-256 mismatch.")
    return manifest


def readonly(database):
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def retrieve_fts(connection, query, rules, k=50):
    require(k > 0, "Retrieval cutoff must be positive.")
    terms = sorted(set(normalize(query, rules)))
    if not terms:
        return []
    expression = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
    cursor = connection.execute(
        "SELECT rowid,rank FROM title_index WHERE title_index MATCH ? ORDER BY rank", (expression,)
    )
    hits = []
    try:
        while True:
            batch = cursor.fetchmany(128)
            if not batch:
                break
            hits.extend(batch)
            if len(hits) >= k and hits[-1][1] > hits[k - 1][1]:
                break
    finally:
        cursor.close()
    if not hits:
        return []
    ordered = sorted(hits, key=lambda item: (item[1], item[0]))[:k]
    identifiers = [docid for docid, _ in ordered]
    placeholders = ",".join("?" for _ in identifiers)
    mapping = dict(connection.execute(f"SELECT docid,product_id FROM products WHERE docid IN ({placeholders})", identifiers))
    require(len(mapping) == len(identifiers), "Retrieved doc ID missing from product lookup.")
    return [(docid, mapping[docid], -cost) for docid, cost in ordered]


def retrieve(connection, query, rules, k=50):
    require(k > 0, "Retrieval cutoff must be positive.")
    terms = sorted(set(normalize(query, rules)))
    document_parts, weight_parts = [], []
    for term in terms:
        found = connection.execute("SELECT docids,weights FROM term_weights WHERE term=?", (term,)).fetchone()
        if found is not None:
            document_parts.append(np.frombuffer(found[0], dtype="<i4"))
            weight_parts.append(np.frombuffer(found[1], dtype="<f8"))
    if not document_parts:
        return []
    documents, inverse = np.unique(np.concatenate(document_parts), return_inverse=True)
    scores = np.bincount(inverse, weights=np.concatenate(weight_parts))
    if len(scores) > k:
        threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
        keep = scores >= threshold
        documents, scores = documents[keep], scores[keep]
    order = np.lexsort((documents, -scores))[:k]
    documents, scores = documents[order], scores[order]
    placeholders = ",".join("?" for _ in documents)
    mapping = dict(connection.execute(
        f"SELECT docid,product_id FROM products WHERE docid IN ({placeholders})", [int(value) for value in documents]
    ))
    require(len(mapping) == len(documents), "Weighted retrieval returned an unknown doc ID.")
    return [(int(docid), mapping[int(docid)], float(score)) for docid, score in zip(documents, scores)]


def check_fts_equivalence(connection, rules):
    # Only training text is read; labels and evaluation query outcomes are excluded.
    frame = pd.read_parquet(BUNDLE / "candidates.parquet", columns=["split", "query_id", "query"])
    queries = frame.loc[frame["split"].eq("train")].drop_duplicates("query_id")
    queries["audit_key"] = queries["query_id"].map(lambda value: sha256(f"catalog-engine-check-v1\\n{value}".encode()).hexdigest())
    sample = queries.sort_values("audit_key").head(12)
    rows = []
    for query_id, text in sample[["query_id", "query"]].itertuples(index=False, name=None):
        cached = retrieve(connection, text, rules)
        direct = retrieve_fts(connection, text, rules)
        require([row[1] for row in cached] == [row[1] for row in direct], "Weighted scorer order differs from direct FTS5.")
        difference = max((abs(a[2] - b[2]) for a, b in zip(cached, direct)), default=0.0)
        require(difference < 1e-10, "Weighted scorer values differ from direct FTS5.")
        rows.append({"query_id": int(query_id), "max_abs_score_difference": difference, "returned": len(cached)})
    return rows


def build(root, check_rebuild):
    rules, products, source_rows = verify_source()
    root.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with TemporaryDirectory(prefix=".pending-", dir=root) as temporary:
        staged = Path(temporary) / "index"
        staged.mkdir()
        database = staged / "catalog.sqlite"
        statistics = create_database(database, products, rules)
        if check_rebuild:
            replay_db = Path(temporary) / "rebuild.sqlite"
            replay_statistics = create_database(replay_db, products, rules)
            require(replay_statistics == statistics, "Rebuilt catalog content differs.")
            require(bm25.checksum(replay_db) == bm25.checksum(database), "Rebuilt database byte hash differs.")
            print("Independent second build: database bytes and logical catalog digest identical.", flush=True)
        manifest = {
            "contract_version": 1, "policy": rules, "policy_sha256": bm25.checksum(POLICY_PATH),
            "source_rows": source_rows, "excluded_other_locales": source_rows - len(products),
            "source_revision": rules["source_revision"], "license": "Apache-2.0",
            "products_projection_sha256": rules["products_projection_sha256"],
            "products_lfs_pointer_sha256": rules["products_lfs_pointer_sha256"],
            "sqlite": sqlite3.sqlite_version, "python": platform.python_version(), "unicode": unicodedata.unidata_version,
            "implementation_sha256": bm25.checksum(Path(__file__)),
            "tokenizer_helper_sha256": bm25.checksum(Path("esci_bm25.py")),
            "statistics": statistics, "database_sha256": bm25.checksum(database),
        }
        index_id = sha256(bm25.json_bytes(manifest)).hexdigest()
        payload = bm25.json_bytes({**manifest, "index_id": index_id})
        (staged / "index.json").write_bytes(payload)
        destination = root / index_id
        if destination.exists():
            require((destination / "index.json").read_bytes() == payload, "Existing index manifest differs.")
            verify_index(destination)
        else:
            staged.rename(destination)
    print(f"Index: {destination.as_posix()}", flush=True)
    print(f"{len(products):,} US titles; build and checks completed in {perf_counter() - started:.1f} seconds.", flush=True)
    return destination


def load_queries():
    for name, digest in bm25.STEP2_HASHES.items():
        path = BUNDLE / name
        require(path.is_file() and bm25.checksum(path) == digest, f"Step 2 SHA-256 mismatch: {name}")
    frame = pd.read_parquet(BUNDLE / "candidates.parquet")
    frame = frame.loc[frame["split"].isin(["validation", "test"])].copy()
    require(frame["product_locale"].eq("us").all(), "Unexpected query locale.")
    require(not frame.duplicated(["split", "query_id", "product_id"]).any(), "Duplicate judged product for a query.")
    require(frame.groupby("query_id")["split"].nunique().max() == 1, "Query overlap across evaluation splits.")
    queries = frame[["split", "query_id", "query"]].drop_duplicates()
    require(not queries.duplicated(["split", "query_id"]).any(), "Query ID has multiple query texts.")
    return frame, queries.sort_values(["split", "query_id"])


def summarize(per_query):
    summaries = []
    for (split, definition, cutoff), group in per_query.groupby(["split", "relevance", "k"], sort=True):
        eligible = group["known_relevant"].gt(0)
        rated = group.loc[eligible]
        total = int(rated["known_relevant"].sum())
        summaries.append({
            "split": split, "relevance": definition, "k": int(cutoff), "all_queries": len(group),
            "eligible_queries": len(rated), "no_positive_queries": int((~eligible).sum()),
            "known_relevant_pairs": total, "indexed_relevant_pairs": int(rated["indexed_relevant"].sum()),
            "relevant_pairs_retrieved": int(rated["hits"].sum()),
            "macro_known_recall": fsum(rated["recall"]) / len(rated),
            "micro_known_recall": int(rated["hits"].sum()) / total,
            "query_hit_rate": int(rated["hits"].gt(0).sum()) / len(rated),
            "catalog_relevance_coverage": int(rated["indexed_relevant"].sum()) / total,
        })
    return summaries


def evaluate_split(connection, index, rules, labels, queries, split):
    subset = labels.loc[labels["split"].eq(split)]
    query_rows = queries.loc[queries["split"].eq(split)]
    judged = {
        query_id: rows.set_index("product_id")["esci_label"].to_dict()
        for query_id, rows in subset.groupby("query_id", sort=False)
    }
    indexed = {product_id for (product_id,) in connection.execute("SELECT product_id FROM products")}
    records, recall_rows, coverage_rows = [], [], []
    for position, row in enumerate(query_rows.itertuples(index=False), start=1):
        started = perf_counter()
        hits = retrieve(connection, row.query, rules, rules["retrieval_cap"])
        elapsed = perf_counter() - started
        known = judged[row.query_id]
        retrieved_ids = [product_id for _, product_id, _ in hits]
        require(len(retrieved_ids) == len(set(retrieved_ids)), "Duplicate retrieved product identity.")
        for rank, (docid, product_id, score) in enumerate(hits, start=1):
            require(isfinite(score), "Non-finite retrieval score.")
            label = known.get(product_id)
            records.append((split, row.query_id, rank, docid, "us", product_id, score, label, label is not None))
        for definition, relevant_labels in RELEVANCE.items():
            relevant = {product_id for product_id, label in known.items() if label in relevant_labels}
            in_catalog = len(relevant.intersection(indexed))
            for cutoff in rules["report_cutoffs"]:
                found = len(relevant.intersection(retrieved_ids[:cutoff]))
                recall_rows.append((split, row.query_id, definition, cutoff, len(relevant), in_catalog, found,
                                    found / len(relevant) if relevant else float("nan")))
        coverage_rows.append((split, row.query_id, row.query, len(normalize(row.query, rules)), len(hits),
                              sum(product_id in known for product_id in retrieved_ids),
                              sum(product_id not in known for product_id in retrieved_ids), elapsed))
        if position % 500 == 0 or position == len(query_rows):
            print(f"{split}: retrieved {position:,}/{len(query_rows):,} queries", flush=True)
    predictions = pd.DataFrame(records, columns=[
        "split", "query_id", "rank", "docid", "product_locale", "product_id", "retrieval_score", "esci_label", "judged_for_query",
    ])
    per_query = pd.DataFrame(recall_rows, columns=[
        "split", "query_id", "relevance", "k", "known_relevant", "indexed_relevant", "hits", "recall",
    ])
    coverage = pd.DataFrame(coverage_rows, columns=[
        "split", "query_id", "query", "normalized_query_tokens", "returned", "judged_returned", "unjudged_returned", "retrieval_seconds",
    ])
    return predictions, per_query, coverage


def write_results(root, frames, report):
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pending-", dir=root) as temporary:
        pending = Path(temporary) / "run"
        pending.mkdir()
        report["files"] = {}
        for name, frame in frames.items():
            frame.to_parquet(pending / name, index=False, compression="zstd")
            pd.testing.assert_frame_equal(pd.read_parquet(pending / name), frame)
            report["files"][name] = {"rows": len(frame), "sha256": bm25.checksum(pending / name)}
        run_id = sha256(bm25.json_bytes(report)).hexdigest()
        payload = bm25.json_bytes({**report, "run_id": run_id})
        (pending / "report.json").write_bytes(payload)
        target = root / run_id
        if target.exists():
            require((target / "report.json").read_bytes() == payload, "Existing retrieval report differs.")
            for name, entry in report["files"].items():
                require(bm25.checksum(target / name) == entry["sha256"], "Existing retrieval artifact changed.")
        else:
            pending.rename(target)
    return target


def evaluate(index_dir, output):
    require(index_dir.resolve() != output.resolve() and index_dir.resolve() not in output.resolve().parents
            and output.resolve() not in index_dir.resolve().parents, "Keep index and results in separate directories.")
    manifest = verify_index(index_dir)
    require(manifest["implementation_sha256"] == bm25.checksum(Path(__file__)), "Index builder implementation changed.")
    labels, queries = load_queries()
    rules = manifest["policy"]
    require(rules == policy(), "Frozen retrieval rules changed.")
    predictions, measures, coverage = [], [], []
    started = perf_counter()
    with closing(readonly(index_dir / "catalog.sqlite")) as connection:
        require(connection.execute("PRAGMA integrity_check").fetchone() == ("ok",), "Index integrity check failed.")
        equivalence = check_fts_equivalence(connection, rules)
        print("Sparse scorer matched direct FTS5 on 12 score-blind training queries.", flush=True)
        for split in ("validation", "test"):
            result, metrics, counts = evaluate_split(connection, manifest, rules, labels, queries, split)
            predictions.append(result)
            measures.append(metrics)
            coverage.append(counts)
            # Validation is completed before any test retrieval; no configuration is selected from outcomes.
            print(f"{split} complete: frozen policy retained.", flush=True)
    retrieved = pd.concat(predictions, ignore_index=True)
    per_query = pd.concat(measures, ignore_index=True)
    query_coverage = pd.concat(coverage, ignore_index=True)
    summary = summarize(per_query)
    statuses = []
    for split, group in query_coverage.groupby("split"):
        statuses.append({
            "split": split, "queries": len(group), "no_result_queries": int(group["returned"].eq(0).sum()),
            "fewer_than_50_queries": int(group["returned"].lt(50).sum()),
            "returned_pairs": int(group["returned"].sum()),
            "judged_returned_pairs": int(group["judged_returned"].sum()),
            "unjudged_returned_pairs": int(group["unjudged_returned"].sum()),
        })
    # Freeze truth separately from retrieval so independent recall recomputation needs no scoring rerun.
    qrels = labels[["split", "query_id", "product_locale", "product_id", "esci_label"]].sort_values(
        ["split", "query_id", "product_id"], ignore_index=True
    )
    report = {
        "contract_version": 1, "index_id": manifest["index_id"], "index_manifest_sha256": bm25.checksum(index_dir / "index.json"),
        "database_sha256": manifest["database_sha256"], "policy_sha256": manifest["policy_sha256"],
        "source_revision": manifest["source_revision"], "products_projection_sha256": manifest["products_projection_sha256"],
        "products_lfs_pointer_sha256": manifest["products_lfs_pointer_sha256"],
        "query_bundle_id": bm25.BUNDLE_ID, "query_bundle_sha256": bm25.STEP2_HASHES,
        "index_products": manifest["statistics"]["products"],
        "selection": "Fixed title-only OR retrieval; no validation or test tuning; cap50 preserved.",
        "known_relevance": {name: sorted(values) for name, values in RELEVANCE.items()},
        "summary": summary, "coverage": statuses, "training_engine_checks": equivalence,
        "limits": "Recall is measured only against known judged positives. Unjudged products remain unknown. No precision, catalog nDCG, reranker or live API measurement.",
        "runtime": {"sqlite": sqlite3.sqlite_version, "python": platform.python_version(), "cpu": platform.processor(),
                    "device": "CPU", "execution": "one sequential local retrieval connection", "wall_seconds": perf_counter() - started},
        "implementation_sha256": bm25.checksum(Path(__file__)),
        "tokenizer_helper_sha256": bm25.checksum(Path("esci_bm25.py")),
    }
    frames = {"retrieved.parquet": retrieved, "query_recall.parquet": per_query,
              "query_coverage.parquet": query_coverage, "qrels.parquet": qrels}
    target = write_results(output, frames, report)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    print(pd.DataFrame(statuses).to_string(index=False), flush=True)
    print(f"Results: {target.as_posix()}", flush=True)
    return target


def review(run, index_dir):
    manifest = verify_index(index_dir)
    path = run / "report.json"
    require(path.is_file(), "Retrieval results missing. Run the evaluation command and set RUN_DIR.")
    report = json.loads(path.read_bytes())
    canonical = {key: value for key, value in report.items() if key != "run_id"}
    require(sha256(bm25.json_bytes(canonical)).hexdigest() == report["run_id"] == run.name, "Retrieval report identity mismatch.")
    require(report["index_id"] == manifest["index_id"] and report["database_sha256"] == manifest["database_sha256"],
            "Retrieval results refer to a different index.")
    require(report["index_manifest_sha256"] == bm25.checksum(index_dir / "index.json"), "Index manifest SHA-256 mismatch.")
    for name, entry in report["files"].items():
        require(bm25.checksum(run / name) == entry["sha256"], f"Retrieval result SHA-256 mismatch: {name}")
    return manifest, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    builder = sub.add_parser("build")
    builder.add_argument("--output", type=Path, default=INDEX_ROOT)
    builder.add_argument("--check-rebuild", action="store_true")
    evaluator = sub.add_parser("evaluate")
    evaluator.add_argument("--index", type=Path, required=True)
    evaluator.add_argument("--output", type=Path, default=RESULT_ROOT)
    args = parser.parse_args()
    if args.command == "build":
        build(args.output, args.check_rebuild)
    else:
        evaluate(args.index, args.output)


if __name__ == "__main__":
    main()
