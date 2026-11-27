"""Saved-run verification and optional Colab packaging for the experiment notebook."""

from hashlib import file_digest
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd

from esci_bm25 import BUNDLE_ID, STEP2_HASHES

RUN_HASH = "4707abb14da365a7817174e1e49fb2278f08a3f1108a1ec499bdcc17920167c2"


def checksum(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def verify_run(run, bundle, metrics_sha256):
    report_path = run / "metrics.json"
    if not report_path.is_file():
        raise ValueError("Saved run missing. Prepare it using the optional training sections below and set RUN_DIR.")
    if checksum(report_path) != metrics_sha256:
        raise ValueError("Saved metrics differ from the verified reference run.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for name, expected in report["sha256"].items():
        path = run / name
        if not path.is_file() or checksum(path) != expected:
            raise ValueError(f"Saved artifact verification failed: {name}")
    for name, expected in STEP2_HASHES.items():
        path = bundle / name
        if not path.is_file() or checksum(path) != expected:
            raise ValueError(f"Step 2 verification failed: {name}")
    if report["dataset"]["bundle_id"] != BUNDLE_ID:
        raise ValueError("The saved run uses a different Step 2 bundle.")
    selected = max(report["validation"]["trials"], key=lambda trial: trial["ndcg_at_10"])
    validation = report["validation"]
    if (selected["epoch"], selected["top_k"]) != (validation["selected_epoch"], validation["selected_top_k"]):
        raise ValueError("Saved validation selection differs from the best trial.")
    predictions = pd.read_parquet(run / "test_predictions.parquet", columns=["query_id", "example_id", "rank"])
    if predictions.duplicated("example_id").any():
        raise ValueError("Duplicate test prediction IDs.")
    reference = pd.read_parquet(bundle / "candidates.parquet", columns=["example_id", "split"])
    expected_ids = reference.loc[reference["split"].eq("test"), "example_id"]
    if set(predictions["example_id"]) != set(expected_ids):
        raise ValueError("Predictions do not cover the official test candidates.")
    for record in report["test"].values():
        if record["queries"] != predictions["query_id"].nunique():
            raise ValueError("Test query counts differ from saved predictions.")
    return report, len(predictions)


def make_training_package(bundle, archive):
    inputs = {
        "candidates.parquet": bundle / "candidates.parquet",
        "esci_bm25.py": Path("esci_bm25.py"),
        "train_reranker.py": Path("step-4/train_reranker.py"),
    }
    if checksum(inputs["candidates.parquet"]) != STEP2_HASHES["candidates.parquet"]:
        raise ValueError("Training candidates differ from Step 2.")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(suffix=".zip", dir=archive.parent, delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        with ZipFile(pending, "w", ZIP_DEFLATED) as package:
            for name, path in inputs.items():
                package.write(path, name)
        pending.replace(archive)
    finally:
        pending.unlink(missing_ok=True)
    return archive
