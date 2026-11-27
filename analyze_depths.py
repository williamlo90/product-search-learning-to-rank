"""Candidate-depth quality and sequential CPU request timing on frozen ESCI data."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import esci_bm25 as bm25
import reproduce_test as replay
import esci_experiment as experiment

POLICY = Path("step-7/policy.json")
DESIGN = Path("data/esci-step7-design")
STEP6 = Path("artifacts/esci-test-reproduction/db4cc065118c133742f431693e29d14cd7d7ceaa205f26b678d7c9952ff8286f")
OUTPUT = Path("artifacts/esci-depth-analysis")
DEPTHS = (10, 20, 50)


def read_policy():
    policy = json.loads(POLICY.read_text("utf-8-sig"))
    replay.require(policy["depths"] == list(DEPTHS), "Expected the frozen depth grid.")
    return policy


def phrase(pattern, text):
    return bool(re.search(r"\b(?:" + pattern + r")\b", text.lower()))


def make_design():
    policy = read_policy()
    for name, digest in bm25.STEP2_HASHES.items():
        replay.require(bm25.checksum(replay.DEFAULT_BUNDLE / name) == digest, f"Step 2 changed: {name}")
    # Labels and prediction outcomes are deliberately absent from this projection.
    frame = pd.read_parquet(replay.DEFAULT_BUNDLE / "candidates.parquet", columns=[
        "split", "query_id", "query", "product_id", "product_title",
    ])
    frame = frame.loc[frame["split"].isin(["validation", "test"])].sort_values(["split", "query_id", "product_id"])
    records, opportunities = [], []
    terms = set(policy["slices"]["attribute_terms"])
    families = policy["slices"]["synonym_families"]
    for (split, query_id), rows in frame.groupby(["split", "query_id"], sort=True):
        query = rows["query"].iloc[0]
        query_terms = set(bm25.tokens(query))
        literal = bool(query_terms) and any(query_terms.issubset(bm25.tokens(title)) for title in rows["product_title"])
        attribute = bool(query_terms.intersection(terms))
        matched_families = []
        for family, (first, second) in enumerate(families):
            for source, alternate in ((first, second), (second, first)):
                if not phrase(source, query):
                    continue
                for row in rows.itertuples(index=False):
                    if phrase(alternate, row.product_title) and not phrase(source, row.product_title):
                        matched_families.append(family)
                        opportunities.append((split, query_id, family, query, row.product_id, row.product_title, source, alternate))
                        break
                if family in matched_families:
                    break
        records.append((split, query_id, query, len(rows), literal, attribute, bool(matched_families)))
    membership = pd.DataFrame(records, columns=[
        "split", "query_id", "query", "candidate_count", "literal", "attribute", "synonym_opportunity",
    ])
    evidence = pd.DataFrame(opportunities, columns=[
        "split", "query_id", "family", "query", "product_id", "product_title", "source_pattern", "alternate_pattern",
    ])
    audit = evidence.sort_values(["split", "family", "query_id", "product_id"]).drop_duplicates(["split", "family"])
    DESIGN.mkdir(parents=True, exist_ok=True)
    membership.to_parquet(DESIGN / "slice_membership.parquet", index=False)
    audit.to_csv(DESIGN / "score_blind_examples.csv", index=False)
    receipt = {
        "policy_sha256": bm25.checksum(POLICY),
        "notes_sha256": bm25.checksum(Path("step-7/train-slice-notes.json")),
        "membership_sha256": bm25.checksum(DESIGN / "slice_membership.parquet"),
        "examples_sha256": bm25.checksum(DESIGN / "score_blind_examples.csv"),
        "input_sha256": bm25.STEP2_HASHES,
        "stage": "score-blind design; no labels or model predictions loaded",
    }
    (DESIGN / "design.json").write_bytes(bm25.json_bytes(receipt))
    print(audit[["split", "query_id", "family", "query", "product_id", "product_title"]].to_string(index=False))
    print(membership.groupby("split")[["literal", "attribute", "synonym_opportunity"]].sum())


def read_design():
    policy = read_policy()
    receipt = json.loads((DESIGN / "design.json").read_bytes())
    for name, digest in {
        POLICY: receipt["policy_sha256"],
        Path("step-7/train-slice-notes.json"): receipt["notes_sha256"],
        DESIGN / "slice_membership.parquet": receipt["membership_sha256"],
        DESIGN / "score_blind_examples.csv": receipt["examples_sha256"],
    }.items():
        replay.require(bm25.checksum(name) == digest, f"Frozen design changed: {name.name}")
    annotations = pd.read_csv(DESIGN / "manual_notes.csv")
    expected = pd.read_csv(DESIGN / "score_blind_examples.csv")
    replay.require(
        set(zip(annotations["split"], annotations["query_id"], annotations["product_id"])) ==
        set(zip(expected["split"], expected["query_id"], expected["product_id"])),
        "Manual audit IDs differ from the score-blind sample.",
    )
    replay.require(annotations["text_assessment"].notna().all(), "Complete the text-only manual audit before evaluation.")
    return policy, receipt, pd.read_parquet(DESIGN / "slice_membership.parquet"), annotations


def depth_rank(baseline, scored, depth):
    head = baseline.loc[baseline["rank"].le(depth)].merge(
        scored[["example_id", "reranker_score"]], on="example_id", validate="one_to_one"
    )
    replay.require(head["reranker_score"].notna().all(), "Missing head scores.")
    head = head.sort_values([*bm25.QUERY_KEY, "reranker_score", "rank"], ascending=[True, True, False, True]).copy()
    head["rank"] = head.groupby(bm25.QUERY_KEY, sort=False).cumcount() + 1
    tail = baseline.loc[baseline["rank"].gt(depth)].assign(reranker_score=np.nan)
    columns = [*bm25.PREDICTION_COLUMNS, "reranker_score"]
    parts = [part[columns] for part in (head, tail) if len(part)]
    return pd.concat(parts, ignore_index=True).sort_values([*bm25.QUERY_KEY, "rank"], ignore_index=True)


def aggregate(per_query):
    eligible = per_query["exact_candidates"].gt(0)
    return {
        "queries": len(per_query),
        "rows": int(per_query["candidates"].sum()),
        "ndcg_at_10": fsum(per_query["ndcg_at_10"]) / len(per_query),
        "exact_recall_at_10": fsum(per_query.loc[eligible, "exact_recall_at_10"]) / int(eligible.sum()) if eligible.any() else None,
        "queries_with_exact": int(eligible.sum()),
    }


def evaluate_split(baseline, scores, data, membership, split):
    judgments = data[["example_id", "esci_label"]]
    records, query_frames, rankings = [], [], []
    for depth in (0, *DEPTHS):
        ranked = baseline.assign(reranker_score=np.nan) if depth == 0 else depth_rank(baseline, scores, depth)
        replay.check_ranks(ranked, data)
        metrics, queries = replay.measure(ranked, judgments)
        queries["split"], queries["depth"] = split, depth
        query_frames.append(queries)
        rankings.append(ranked.assign(depth=depth))
        for slice_name in ("all", "literal", "attribute", "synonym_opportunity"):
            if slice_name == "all":
                selected = queries
            else:
                ids = membership.loc[(membership["split"] == split) & membership[slice_name], "query_id"]
                selected = queries.loc[queries["query_id"].isin(ids)]
            if len(selected):
                records.append({"split": split, "depth": depth, "slice": slice_name, **aggregate(selected)})
    return pd.DataFrame(records), pd.concat(query_frames, ignore_index=True), pd.concat(rankings, ignore_index=True)


def timing_sample(data, policy):
    split = data["split"].iloc[0]
    count = policy["timing"][f"{split}_queries"]
    ids = data["query_id"].unique()
    salt = policy["timing"]["salt"]
    key = lambda value: sha256(f"{salt}\n{split}\n{value}".encode()).hexdigest()
    return sorted(ids, key=key)[:count]


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(replay.DEFAULT_REFERENCE / "checkpoint", local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        replay.DEFAULT_REFERENCE / "checkpoint", local_files_only=True, use_safetensors=True
    ).to(dtype=torch.float32, device="cpu").eval()
    replay.require(model.config.id2label == {0: "E", 1: "S", 2: "C", 3: "I"}, "Unexpected checkpoint label order.")
    return tokenizer, model


def request(group, stats, tokenizer, model, depth):
    query_terms = sorted(set(bm25.tokens(group["query"].iloc[0])) & stats.idf.keys())
    scores = [bm25.score_title(title, query_terms, stats) for title in group["product_title"]]
    ordered = group.assign(bm25_score=scores).sort_values(
        ["bm25_score", *bm25.PRODUCT_KEY], ascending=[False, True, True]
    )
    if depth == 0:
        return ordered["example_id"].to_numpy(), np.array([], dtype=np.float32)
    head = ordered.head(depth)
    encoded = tokenizer(
        head["query"].tolist(), head["product_title"].tolist(),
        truncation=True, padding="max_length", max_length=64, return_tensors="pt"
    )
    weights = torch.tensor([bm25.GAINS[label] for label in ("E", "S", "C", "I")], dtype=torch.float32)
    neural = (model(**encoded).logits.float().softmax(-1) @ weights).numpy()
    # Stable sort preserves the BM25 ordering for equal neural scores.
    order = np.argsort(-neural, kind="stable")
    ids = np.concatenate([head["example_id"].to_numpy()[order], ordered.iloc[len(head):]["example_id"].to_numpy()])
    return ids, neural


def benchmark(data, stats, tokenizer, model, policy, reused_scores):
    ids = timing_sample(data, policy)
    split = data["split"].iloc[0]
    groups = {query_id: rows for query_id, rows in data.loc[data["query_id"].isin(ids)].groupby("query_id", sort=False)}
    records, checks = [], []
    warmups = policy["timing"]["warmup_requests_per_depth"]
    repeats = policy["timing"]["repeats"]
    fixed_scores = reused_scores.set_index("example_id")["reranker_score"]
    with torch.inference_mode():
        for depth in (0, *DEPTHS):
            for query_id in ids[:warmups]:
                request(groups[query_id], stats, tokenizer, model, depth)
        for repeat in range(repeats):
            for index, query_id in enumerate(ids):
                depths = [0, *DEPTHS]
                offset = (index + repeat) % len(depths)
                depths = depths[offset:] + depths[:offset]
                group = groups[query_id]
                for depth in depths:
                    started = perf_counter()
                    ranked_ids, values = request(group, stats, tokenizer, model, depth)
                    elapsed = (perf_counter() - started) * 1000
                    replay.require(len(ranked_ids) == len(group) and set(ranked_ids) == set(group["example_id"]), "Timing request lost candidates.")
                    records.append((split, repeat, int(query_id), depth, len(group), min(depth, len(group)), elapsed))
                    if repeat == 0 and depth:
                        # Reconstruct the head's BM25 input order, outside the timed request.
                        lexical = bm25.rank_candidates(group[bm25.SCORING_COLUMNS], stats).head(depth)
                        reference = fixed_scores.loc[lexical["example_id"]].to_numpy()
                        difference = float(np.max(np.abs(reference - values)))
                        checks.append((split, int(query_id), depth, difference))
                if (index + 1) % 80 == 0:
                    print(f"{split} timing repeat {repeat + 1}: {index + 1}/{len(ids)} queries", flush=True)
    return (
        pd.DataFrame(records, columns=["split", "repeat", "query_id", "depth", "candidates", "model_pairs", "elapsed_ms"]),
        pd.DataFrame(checks, columns=["split", "query_id", "depth", "max_abs_score_difference_from_quality"]),
    )


def save(output, frames, report):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pending-", dir=output) as temporary:
        pending = Path(temporary) / "bundle"
        pending.mkdir()
        report["files"] = {}
        for name, frame in frames.items():
            frame.to_parquet(pending / name, index=False, compression="zstd")
            pd.testing.assert_frame_equal(pd.read_parquet(pending / name), frame)
            report["files"][name] = {"rows": len(frame), "sha256": bm25.checksum(pending / name)}
        identity = sha256(bm25.json_bytes(report)).hexdigest()
        (pending / "report.json").write_bytes(bm25.json_bytes({**report, "run_id": identity}))
        target = output / identity
        if target.exists():
            replay.require((target / "report.json").read_bytes() == (pending / "report.json").read_bytes(), "Existing report changed.")
            for name, entry in report["files"].items():
                replay.require(bm25.checksum(target / name) == entry["sha256"], "Existing artifact changed.")
        else:
            pending.rename(target)
    return target


def review(run):
    report = json.loads((run / "report.json").read_bytes())
    canonical = {key: value for key, value in report.items() if key != "run_id"}
    replay.require(sha256(bm25.json_bytes(canonical)).hexdigest() == report["run_id"] == run.name, "Report identity changed.")
    for name, entry in report["files"].items():
        replay.require(bm25.checksum(run / name) == entry["sha256"], f"Artifact changed: {name}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", action="store_true", help="Prepare score-blind membership and examples only.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.design:
        make_design()
        return
    policy, design, membership, annotations = read_design()
    reference, _ = replay.verify_inputs(replay.DEFAULT_BUNDLE, replay.DEFAULT_REFERENCE, replay.DEFAULT_BASELINE, args.output)
    data, manifest = bm25.load_bundle(replay.DEFAULT_BUNDLE, args.output)
    train = data.loc[data["split"].eq("train"), [*bm25.PRODUCT_KEY, "product_title"]].drop_duplicates(bm25.PRODUCT_KEY)
    stats = bm25.build_stats(train)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    validation = data.loc[data["split"].eq("validation")].copy()
    val_baseline = bm25.rank_candidates(validation[bm25.SCORING_COLUMNS], stats)
    val_head = val_baseline.loc[val_baseline["rank"].le(50)].merge(
        validation[["example_id", "query", "product_title"]], on="example_id", validate="one_to_one"
    )
    val_head["reranker_score"] = replay.infer_titles(val_head, replay.DEFAULT_REFERENCE / "checkpoint", 256, 4)
    val_summary, val_queries, val_rankings = evaluate_split(val_baseline, val_head, validation, membership, "validation")
    eligible = val_summary.loc[(val_summary["slice"] == "all") & val_summary["depth"].isin(DEPTHS)]
    selected = eligible.sort_values(["ndcg_at_10", "depth"], ascending=[False, True]).iloc[0]
    selected_depth = int(selected["depth"])
    print(f"Validation selected depth {selected_depth}; frozen before test depth evaluation.", flush=True)
    prior = replay.review(STEP6)
    # This decision is made before opening any test score artifacts or computing test metrics.
    test = data.loc[data["split"].eq("test")].copy()
    test_baseline = pd.read_parquet(STEP6 / "bm25_predictions.parquet")
    test_scores = pd.read_parquet(STEP6 / "reranker_predictions.parquet")
    test_summary, test_queries, test_rankings = evaluate_split(test_baseline, test_scores, test, membership, "test")
    # Exact top-50 reproduction must hold before proceeding.
    at50 = test_summary.loc[(test_summary["slice"] == "all") & test_summary["depth"].eq(50)].iloc[0]
    replay.require(abs(at50["ndcg_at_10"] - prior["metrics"]["reranker"]["ndcg_at_10"]) < 1e-14, "Depth 50 differs from Step 6.")
    tokenizer, model = load_model()
    val_times, val_checks = benchmark(validation, stats, tokenizer, model, policy, val_head)
    test_times, test_checks = benchmark(test, stats, tokenizer, model, policy, test_scores)
    times = pd.concat([val_times, test_times], ignore_index=True)
    checks = pd.concat([val_checks, test_checks], ignore_index=True)
    replay.require(checks["max_abs_score_difference_from_quality"].max() < 1e-5, "Request scores drifted from batch scores beyond FP32 tolerance.")
    timing = []
    for (split, depth), group in times.groupby(["split", "depth"], sort=True):
        timing.append({
            "split": split, "depth": int(depth), "requests": len(group), "queries": int(group["query_id"].nunique()),
            "p50_ms": float(np.percentile(group["elapsed_ms"], 50, method="linear")),
            "p95_ms": float(np.percentile(group["elapsed_ms"], 95, method="linear")),
            "mean_model_pairs": float(group["model_pairs"].mean()), "max_model_pairs": int(group["model_pairs"].max()),
        })
    summary = pd.concat([val_summary, test_summary], ignore_index=True)
    per_query = pd.concat([val_queries, test_queries], ignore_index=True)
    rankings = pd.concat([val_rankings, test_rankings], ignore_index=True)
    examples = []
    selected_rows = test_queries.loc[test_queries["depth"].eq(selected_depth)].set_index("query_id")
    baseline_rows = test_queries.loc[test_queries["depth"].eq(0)].set_index("query_id")
    deltas = (selected_rows["ndcg_at_10"] - baseline_rows["ndcg_at_10"]).sort_index()
    for outcome, eligible_ids in (("benefit", deltas[deltas.gt(0.05)].index), ("failure", deltas[deltas.lt(-0.05)].index)):
        replay.require(len(eligible_ids) > 0, f"No {outcome} example under the declared example rule.")
        query_id = int(eligible_ids[0])
        for depth in (0, selected_depth):
            head = test_rankings.loc[test_rankings["query_id"].eq(query_id) & test_rankings["depth"].eq(depth)].head(2)
            rows = head.merge(test[["example_id", "query", "product_title", "esci_label"]], on="example_id", validate="one_to_one")
            examples.append(rows.assign(outcome=outcome, ndcg_change=float(deltas.loc[query_id])))
    examples = pd.concat(examples, ignore_index=True)
    report = {
        "policy": policy, "policy_sha256": design["policy_sha256"], "design": design,
        "manual_notes_sha256": bm25.checksum(DESIGN / "manual_notes.csv"),
        "source": {"bundle_id": bm25.BUNDLE_ID, "step2_sha256": bm25.STEP2_HASHES,
                   "step4_metrics_sha256": experiment.RUN_HASH, "step6_run": prior["run_id"],
                   "step6_report_sha256": bm25.checksum(STEP6 / "metrics.json")},
        "selection": {"depth": selected_depth, "split": "validation", "ndcg_at_10": float(selected["ndcg_at_10"]),
                      "epoch": 1, "test_tuning": False},
        "runtime": {"device": "CPU", "precision": "FP32", "threads": 4, "interop_threads": 1,
                    "cpu": platform.processor(), "torch": torch.__version__, "transformers": transformers.__version__,
                    "python": platform.python_version(), "pandas": pd.__version__,
                    "batch_quality": 256, "batch_timing": "one query, up to candidate depth", "max_length": 64},
        "timing": timing,
        "request_batch_max_abs_score_difference": float(checks["max_abs_score_difference_from_quality"].max()),
        "implementation_sha256": {name: bm25.checksum(Path(name)) for name in
                                   ("analyze_depths.py", "reproduce_test.py", "esci_bm25.py")},
        "score_reuse": "Test uses verified Step 6 independent pair scores. For each k, reorder only the BM25 top k; leave tail unchanged. Validation and per-query timing run actual checkpoint inference.",
        "metric": prior["metric"],
    }
    frames = {"quality.parquet": summary, "query_metrics.parquet": per_query, "rankings.parquet": rankings,
              "timing_requests.parquet": times, "timing_score_checks.parquet": checks, "examples.parquet": examples,
              "slice_membership.parquet": membership, "manual_notes.parquet": annotations}
    target = save(args.output, frames, report)
    print(summary.loc[summary["slice"].eq("all")].to_string(index=False), flush=True)
    print(pd.DataFrame(timing).to_string(index=False), flush=True)
    print(f"Complete run: {target.as_posix()}", flush=True)


if __name__ == "__main__":
    main()
