"""Recompute BM25 and BERT-Tiny rankings on the frozen ESCI official test set."""

import argparse
from datetime import datetime, timezone
import json
from math import fsum, isclose
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import esci_bm25 as lexical
import esci_experiment as experiment

DEFAULT_BUNDLE = Path("artifacts/esci-us-task1") / lexical.BUNDLE_ID
DEFAULT_REFERENCE = Path("artifacts/esci-reranker/colab-7cd47d6e149f")
DEFAULT_BASELINE = Path("artifacts/esci-bm25/bf1cbc6b27fcaf663dc3f405d63dc69fbc4bb3de803f504832cf3b8cfc654840")
DEFAULT_OUTPUT = Path("artifacts/esci-test-reproduction")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_inputs(bundle, reference, baseline, output):
    for source in (bundle, reference, baseline):
        source = source.resolve()
        target = output.resolve()
        require(source != target and source not in target.parents and target not in source.parents,
                "Input and output directories must be separate and non-nested.")
    report, rows = experiment.verify_run(reference, bundle, experiment.RUN_HASH)
    require((report["validation"]["selected_epoch"], report["validation"]["selected_top_k"]) == (1, 50),
            "Expected validation-fixed epoch 1 and top 50.")
    baseline_report = baseline / "metrics.json"
    require(baseline_report.is_file(), "Missing saved BM25 metrics.json.")
    require(lexical.checksum(baseline_report) == "1550001e5f1b1a0699284726aa6a6c842bac534ddc16bb2fd4fdd5100365e5b1",
            "Saved BM25 report SHA-256 mismatch.")
    bm25_report = json.loads(baseline_report.read_bytes())
    for name, digest in bm25_report["output_sha256"].items():
        path = baseline / name
        require(path.is_file() and lexical.checksum(path) == digest, f"Saved BM25 SHA-256 mismatch: {name}")
    return report, rows


def infer_titles(head, checkpoint, batch_size, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True,
    ).to(device="cpu", dtype=torch.float32)
    model.eval()
    require(model.config.id2label == {0: "E", 1: "S", 2: "C", 3: "I"}, "Checkpoint label order differs from ESCI.")
    weights = torch.tensor([lexical.GAINS[label] for label in ("E", "S", "C", "I")], dtype=torch.float32)
    result = np.empty(len(head), dtype=np.float32)
    batches = (len(head) + batch_size - 1) // batch_size
    with torch.inference_mode():
        for batch, start in enumerate(range(0, len(head), batch_size), start=1):
            rows = head.iloc[start:start + batch_size]
            features = tokenizer(
                rows["query"].tolist(), rows["product_title"].tolist(),
                truncation=True, padding="max_length", max_length=64, return_tensors="pt",
            )
            result[start:start + len(rows)] = (model(**features).logits.float().softmax(-1) @ weights).numpy()
            if batch == 1 or batch % 100 == 0 or batch == batches:
                print(f"Checkpoint inference: batch {batch}/{batches}", flush=True)
    require(np.isfinite(result).all(), "Non-finite reranker scores.")
    return result


def rerank(baseline, head):
    ordered = head.sort_values(["split", "query_id", "reranker_score", "rank"],
                               ascending=[True, True, False, True]).copy()
    ordered["rank"] = ordered.groupby(lexical.QUERY_KEY, sort=False).cumcount() + 1
    tail = baseline.loc[baseline["rank"].gt(50)].assign(reranker_score=np.nan)
    columns = [*lexical.PREDICTION_COLUMNS, "reranker_score"]
    return pd.concat([ordered[columns], tail[columns]], ignore_index=True).sort_values(
        [*lexical.QUERY_KEY, "rank"], ignore_index=True
    )


def check_ranks(ranked, test):
    require(len(ranked) == len(test) and set(ranked["example_id"]) == set(test["example_id"]),
            "Predictions must cover every frozen test candidate exactly once.")
    require(not ranked["example_id"].duplicated().any(), "Duplicate prediction ID.")
    observed = ranked.sort_values([*lexical.QUERY_KEY, "rank"])
    require(observed["rank"].eq(observed.groupby(lexical.QUERY_KEY).cumcount() + 1).all(),
            "Prediction ranks are not contiguous within queries.")
    mapping = ranked[["example_id", "query_id"]].merge(test[["example_id", "query_id"]], on="example_id", validate="one_to_one")
    require(mapping["query_id_x"].eq(mapping["query_id_y"]).all(), "Candidate assigned to the wrong query.")


def measure(ranked, judgments):
    records = []
    labeled = ranked.merge(judgments, on="example_id", validate="one_to_one")
    for query_id, rows in labeled.groupby("query_id", sort=True):
        rows = rows.sort_values("rank")
        value, positive = lexical.ndcg_at_10(rows["esci_label"])
        exact = rows["esci_label"].eq("E")
        total = int(exact.sum())
        found = int((exact & rows["rank"].le(10)).sum())
        records.append((query_id, len(rows), value, total, found,
                        found / total if total else np.nan, not positive))
    per_query = pd.DataFrame(records, columns=[
        "query_id", "candidates", "ndcg_at_10", "exact_candidates", "exact_found_at_10",
        "exact_recall_at_10", "no_positive_gain",
    ])
    eligible = per_query["exact_candidates"].gt(0)
    metrics = {
        "queries": len(per_query), "candidate_rows": int(per_query["candidates"].sum()),
        "ndcg_at_10": fsum(per_query["ndcg_at_10"]) / len(per_query),
        "exact_recall_at_10": fsum(per_query.loc[eligible, "exact_recall_at_10"]) / int(eligible.sum()),
        "queries_with_exact": int(eligible.sum()), "no_positive_gain_queries": int(per_query["no_positive_gain"].sum()),
    }
    return metrics, per_query


def compare_reference(baseline, ranked, baseline_dir, reference_dir):
    original_bm25 = pd.read_parquet(baseline_dir / "predictions.parquet")
    original_bm25 = original_bm25.loc[original_bm25["split"].eq("test")]
    fields = ["example_id", "rank", "bm25_score"]
    left = baseline[fields].sort_values("example_id").reset_index(drop=True)
    right = original_bm25[fields].sort_values("example_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_exact=True)
    original = pd.read_parquet(reference_dir / "test_predictions.parquet")
    current = ranked[["example_id", "rank", "reranker_score"]].merge(
        original[["example_id", "rank", "reranker_score"]], on="example_id", validate="one_to_one", suffixes=("_cpu", "_t4")
    )
    scored = current["reranker_score_cpu"].notna()
    require(scored.equals(current["reranker_score_t4"].notna()), "Scored candidate membership differs from Step 4.")
    difference = np.abs(current.loc[scored, "reranker_score_cpu"] - current.loc[scored, "reranker_score_t4"])
    changed = current["rank_cpu"].ne(current["rank_t4"])
    queries = ranked[["example_id", "query_id"]].merge(current[["example_id"]].loc[changed], on="example_id")
    return {
        "bm25_scores_and_ranks_exact": True,
        "reranker_rank_changed_rows": int(changed.sum()),
        "reranker_rank_changed_queries": int(queries["query_id"].nunique()),
        "reranker_score_max_abs_difference": float(difference.max()),
        "reranker_score_mean_abs_difference": float(difference.mean()),
    }


def publish(output, frames, report):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pending-", dir=output) as directory:
        pending = Path(directory) / "run"
        pending.mkdir()
        report["files"] = {}
        for name, frame in frames.items():
            path = pending / name
            frame.to_parquet(path, index=False, compression="zstd")
            restored = pd.read_parquet(path)
            pd.testing.assert_frame_equal(restored, frame)
            report["files"][name] = {"sha256": lexical.checksum(path), "rows": len(frame)}
        run_id = lexical.sha256(lexical.json_bytes(report)).hexdigest()
        payload = lexical.json_bytes({**report, "run_id": run_id})
        (pending / "metrics.json").write_bytes(payload)
        destination = output / run_id
        if destination.exists():
            require((destination / "metrics.json").read_bytes() == payload, "Existing report differs.")
            for name, entry in report["files"].items():
                require(lexical.checksum(destination / name) == entry["sha256"], f"Existing artifact differs: {name}")
        else:
            pending.rename(destination)
    return destination


def review(run):
    path = run / "metrics.json"
    require(path.is_file(), "Reproduction run missing. Run python reproduce_test.py first and set RUN_DIR.")
    report = json.loads(path.read_bytes())
    canonical = {key: value for key, value in report.items() if key != "run_id"}
    require(lexical.sha256(lexical.json_bytes(canonical)).hexdigest() == report["run_id"] == run.name,
            "Run report identity mismatch.")
    for name, entry in report["files"].items():
        require(lexical.checksum(run / name) == entry["sha256"], f"Reproduction artifact SHA-256 mismatch: {name}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    require(args.batch_size > 0 and args.threads > 0, "Batch size and CPU threads must be positive.")
    started = perf_counter()
    reference, expected_rows = verify_inputs(args.bundle, args.reference, args.baseline, args.output)
    data, manifest = lexical.load_bundle(args.bundle, args.output)
    print("Verified frozen inputs and epoch 1 / top 50 checkpoint.", flush=True)
    train = data.loc[data["split"].eq("train"), [*lexical.PRODUCT_KEY, "product_title"]].drop_duplicates(lexical.PRODUCT_KEY)
    test = data.loc[data["split"].eq("test")].copy()
    require(len(test) == expected_rows, "Frozen test row count mismatch.")
    phase = perf_counter()
    stats = lexical.build_stats(train)
    baseline = lexical.rank_candidates(test[lexical.SCORING_COLUMNS], stats)
    bm25_seconds = perf_counter() - phase
    check_ranks(baseline, test)
    head = baseline.loc[baseline["rank"].le(50)].merge(
        test[["example_id", "query", "product_title"]], on="example_id", validate="one_to_one"
    )
    phase = perf_counter()
    head["reranker_score"] = infer_titles(head, args.reference / "checkpoint", args.batch_size, args.threads)
    inference_seconds = perf_counter() - phase
    ranked = rerank(baseline, head)
    check_ranks(ranked, test)
    require(ranked.equals(rerank(baseline, head)), "Non-deterministic tie ordering.")
    parity = compare_reference(baseline, ranked, args.baseline, args.reference)
    judgments = test[["example_id", "esci_label"]]
    metrics, query_frames = {}, {}
    for name, predictions in (("bm25", baseline), ("reranker", ranked)):
        metrics[name], query_frames[name] = measure(predictions, judgments)
        metrics[name]["ndcg_difference_from_step4"] = metrics[name]["ndcg_at_10"] - reference["test"][name]["ndcg_at_10"]
        metrics[name]["recall_difference_from_step4"] = metrics[name]["exact_recall_at_10"] - reference["test"][name]["exact_recall_at_10"]
    require(isclose(metrics["bm25"]["ndcg_difference_from_step4"], 0, abs_tol=1e-15), "BM25 metric mismatch.")
    frames = {
        "bm25_predictions.parquet": baseline,
        "reranker_predictions.parquet": ranked,
        "bm25_query_metrics.parquet": query_frames["bm25"],
        "reranker_query_metrics.parquet": query_frames["reranker"],
    }
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"bundle_id": lexical.BUNDLE_ID, "sha256": lexical.STEP2_HASHES,
                  "step4_metrics_sha256": experiment.RUN_HASH, "checkpoint_sha256": reference["sha256"]},
        "selection": {"epoch": 1, "top_k": 50, "selected_on": "validation", "tuned_on_test": False},
        "metric": {"gains": lexical.GAINS, "cutoff": 10, "discount": "1/log2(rank+1)", "aggregation": "macro query mean",
                   "zero_ideal_dcg": "include as zero", "exact_recall_denominator": "queries with at least one E"},
        "runtime": {"device": "CPU", "precision": "FP32; no autocast", "torch": torch.__version__,
                    "transformers": transformers.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
                    "python": platform.python_version(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
                    "threads": args.threads, "batch_size": args.batch_size, "max_length": 64,
                    "reference_device": reference["runtime"]["gpu"], "reference_precision": reference["config"]["precision"]},
        "implementation_sha256": {name: lexical.checksum(Path(name)) for name in
                                   ("reproduce_test.py", "esci_bm25.py", "esci_experiment.py")},
        "metrics": metrics, "parity": parity,
        "timing_seconds": {"bm25_training_statistics_and_full_test_scoring": bm25_seconds,
                           "checkpoint_load_tokenization_and_batched_full_test_inference": inference_seconds,
                           "verification_scoring_evaluation_before_publication": perf_counter() - started},
        "scope": "Frozen judged-candidate replay. Batch CPU wall times; no per-query p95, retrieval, or API measurement.",
    }
    destination = publish(args.output, frames, report)
    print(pd.DataFrame(metrics).T.to_string(float_format=lambda v: f"{v:.9f}"), flush=True)
    print(json.dumps(parity, indent=2), flush=True)
    print(f"Complete run: {destination.as_posix()}", flush=True)


if __name__ == "__main__":
    main()
