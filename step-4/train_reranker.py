"""Train a title-only ESCI cross-encoder on a Colab CUDA runtime."""

import json
from math import fsum
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed
import transformers

from esci_bm25 import (
    BUNDLE_ID, GAINS, PRODUCT_KEY, QUERY_KEY, STEP2_HASHES,
    build_stats, checksum, ndcg_at_10, rank_candidates, score_title, tokens,
)

MODEL = "google/bert_uncased_L-2_H-128_A-2"
REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
LABELS = ("E", "S", "C", "I")
TOP_K = (10, 20, 50)
MAX_LENGTH = 64
BATCH = 256
EPOCHS = 2
SEED = 42
LEARNING_RATE = 3e-4
DEVICE = "cuda"


def load_data(path):
    if checksum(path) != STEP2_HASHES["candidates.parquet"]:
        raise ValueError("ESCI candidate file differs from the pinned Step 2 bundle.")
    return pd.read_parquet(path, columns=[
        *QUERY_KEY, "example_id", "query", *PRODUCT_KEY, "product_title", "esci_label",
    ])


def tokenize_pairs(frame, tokenizer):
    encoded = tokenizer(
        frame["query"].tolist(), frame["product_title"].tolist(),
        truncation=True, padding="max_length", max_length=MAX_LENGTH, return_tensors="pt",
    )
    return {name: values.to(DEVICE) for name, values in encoded.items()}


def train_epoch(model, features, labels, optimizer, schedule):
    model.train()
    scaler = torch.amp.GradScaler(DEVICE)
    losses = []
    for indices in torch.randperm(len(labels), device=DEVICE).split(BATCH):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, dtype=torch.float16):
            logits = model(**{name: values[indices] for name, values in features.items()}).logits
            loss = F.cross_entropy(logits, labels[indices])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= before:
            schedule.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()


@torch.inference_mode()
def scores(model, features):
    model.eval()
    weights = torch.tensor([GAINS[label] for label in LABELS], device=DEVICE)
    values = []
    for start in range(0, len(features["input_ids"]), BATCH):
        batch = {name: value[start:start + BATCH] for name, value in features.items()}
        with torch.autocast(DEVICE, dtype=torch.float16):
            logits = model(**batch).logits
        values.append(logits.float().softmax(dim=-1) @ weights)
    return torch.cat(values).cpu().numpy()


def rerank(baseline, scored, top_k):
    head = scored.loc[scored["rank"].le(top_k)].sort_values(
        [*QUERY_KEY, "reranker_score", "rank"], ascending=[True, True, False, True],
    ).copy()
    head["rank"] = head.groupby(QUERY_KEY, sort=False).cumcount() + 1
    return pd.concat([head, baseline.loc[baseline["rank"].gt(top_k)]], ignore_index=True)


def metrics(ranked, labels):
    labeled = ranked.merge(labels, on="example_id", validate="one_to_one")
    ranked_labels = labeled.sort_values("rank").groupby("query_id")["esci_label"]
    ndcg = [ndcg_at_10(group)[0] for _, group in ranked_labels]
    exact = labeled["esci_label"].eq("E")
    counts = labeled.assign(exact=exact, found=exact & labeled["rank"].le(10)).groupby("query_id")[["exact", "found"]].sum()
    recall = counts.loc[counts["exact"].gt(0)]
    return {
        "ndcg_at_10": fsum(ndcg) / len(ndcg),
        "exact_recall_at_10": float((recall["found"] / recall["exact"]).mean()),
        "queries": len(counts),
        "queries_with_exact": len(recall),
    }


def benchmark(frame, stats, model, tokenizer):
    sample_ids = frame["query_id"].drop_duplicates().sample(n=250, random_state=SEED)
    sample = frame.loc[frame["query_id"].isin(sample_ids)]
    times = {0: [], **{k: [] for k in TOP_K}}
    for index, (_, group) in enumerate(sample.groupby("query_id", sort=False)):
        start = time.perf_counter()
        terms = sorted(set(tokens(group["query"].iloc[0])) & stats.idf.keys())
        lexical = [score_title(title, terms, stats) for title in group["product_title"]]
        ordered = group.assign(score=lexical).sort_values(
            ["score", *PRODUCT_KEY], ascending=[False, True, True],
        )
        baseline = time.perf_counter() - start
        for k in TOP_K:
            start = time.perf_counter()
            np.argsort(-scores(model, tokenize_pairs(ordered.head(k), tokenizer)), kind="stable")
            if index >= 10:
                times[k].append(baseline + time.perf_counter() - start)
        if index >= 10:
            times[0].append(baseline)
    return {str(k): float(np.percentile(values, 95) * 1000) for k, values in times.items()}


def main(path, output):
    if not torch.cuda.is_available():
        raise RuntimeError("Select a Google Colab GPU runtime before training.")
    set_seed(SEED)
    torch.set_num_threads(2)
    output.mkdir(exist_ok=False)
    print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
    data = load_data(path)
    train, val, test = (data.loc[data["split"].eq(split)] for split in ("train", "validation", "test"))
    stats = build_stats(train.drop_duplicates(PRODUCT_KEY))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={label: index for index, label in enumerate(LABELS)}, use_safetensors=True,
    ).to(DEVICE)
    train_features = tokenize_pairs(train, tokenizer)
    labels = torch.tensor(train["esci_label"].map(model.config.label2id).to_numpy(), device=DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    steps = ((len(train) + BATCH - 1) // BATCH) * EPOCHS
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    val_bm25 = rank_candidates(val, stats)
    val_labels = val[["example_id", "esci_label"]]
    val_head = val_bm25.loc[val_bm25["rank"].le(max(TOP_K))].merge(
        val[["example_id", "query", "product_title"]], on="example_id", validate="one_to_one",
    )
    val_features = tokenize_pairs(val_head, tokenizer)
    history = []
    best = -1.0
    checkpoint = output / "checkpoint"
    for epoch in range(1, EPOCHS + 1):
        started = time.perf_counter()
        loss = train_epoch(model, train_features, labels, optimizer, schedule)
        val_head["reranker_score"] = scores(model, val_features)
        for k in TOP_K:
            result = metrics(rerank(val_bm25, val_head, k), val_labels)
            history.append({"epoch": epoch, "top_k": k, "train_loss": loss, **result})
            if result["ndcg_at_10"] > best:
                best, selected_k, selected_epoch = result["ndcg_at_10"], k, epoch
                model.save_pretrained(checkpoint)
                tokenizer.save_pretrained(checkpoint)
        print(f"Epoch {epoch} | {time.perf_counter() - started:.0f}s | loss {loss:.4f} | best val nDCG@10 {best:.4f}", flush=True)
    del train_features, val_features, optimizer, schedule
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(DEVICE)
    test_bm25 = rank_candidates(test, stats)
    test_labels = test[["example_id", "esci_label"]]
    test_head = test_bm25.loc[test_bm25["rank"].le(max(TOP_K))].merge(
        test[["example_id", "query", "product_title"]], on="example_id", validate="one_to_one",
    )
    test_head["reranker_score"] = scores(model, tokenize_pairs(test_head, tokenizer))
    selected = rerank(test_bm25, test_head, selected_k)
    selected[[*QUERY_KEY, "example_id", "rank", "bm25_score", "reranker_score"]].sort_values(
        [*QUERY_KEY, "rank"],
    ).to_parquet(output / "test_predictions.parquet", index=False)
    report = {
        "dataset": {"bundle_id": BUNDLE_ID, "sha256": STEP2_HASHES["candidates.parquet"],
                    "rows": {"train": len(train), "validation": len(val), "test": len(test)}},
        "config": {"model": MODEL, "model_revision": REVISION, "seed": SEED, "top_k_grid": TOP_K,
                   "batch_size": BATCH, "max_length": MAX_LENGTH, "learning_rate": LEARNING_RATE,
                   "epochs": EPOCHS, "optimizer": "AdamW", "precision": "FP16 autocast",
                   "score": "Expected ESCI gain under four-class softmax"},
        "runtime": {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                    "cuda": torch.version.cuda, "transformers": transformers.__version__,
                    "python": platform.python_version()},
        "validation": {"bm25": metrics(val_bm25, val_labels), "trials": history,
                       "selected_epoch": selected_epoch, "selected_top_k": selected_k},
        "test": {"bm25": metrics(test_bm25, test_labels), "reranker": metrics(selected, test_labels)},
        "benchmark": {"queries": 240, "warmup_queries": 10, "scope": "In-memory judged-candidate replay, one query at a time; includes tokenization, transfer and sorting. Excludes catalog retrieval and API.",
                      "test_p95_ms": benchmark(test, stats, model, tokenizer)},
    }
    report["sha256"] = {
        str(file.relative_to(output)): checksum(file)
        for file in sorted(output.rglob("*")) if file.is_file()
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["test"], indent=2), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.candidates, args.output)

