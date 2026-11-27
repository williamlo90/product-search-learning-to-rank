"""Local catalog search API with a shared retrieval head and resident CPU reranker."""

import argparse
from contextlib import asynccontextmanager
import os
from enum import Enum
from html import escape
import json
from pathlib import Path
import sqlite3
from threading import Lock
from time import perf_counter
import unicodedata
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import transformers
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

import catalog_retrieval as catalog
import esci_experiment as experiment
import esci_bm25 as bm25

ROOT = Path(__file__).resolve().parent
INDEX_ID = "c57cc8528033156884f70f2659c37bbb6e826f2aae1f893006d322574e4984b8"
CATALOG_RUN = "45e5f2a2ac57e0419330fb3627c200496cdc59ba3956628cf88e95b70be8f0f5"
DEPTH_RUN = "64f6f6fc096f370dc731b4a52d14c94b9c94912637819f3a60c00e45aaf2a702"
INDEX_DIR = ROOT / "artifacts/esci-catalog-index" / INDEX_ID
RUN_DIR = ROOT / "artifacts/esci-catalog-retrieval" / CATALOG_RUN
MODEL_DIR = ROOT / "artifacts/esci-reranker/colab-7cd47d6e149f"
BUNDLE_DIR = ROOT / "artifacts/esci-us-task1" / bm25.BUNDLE_ID
WEB_DIR = ROOT / "step-9/web"


class InputError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def validate_query(query):
    if not isinstance(query, str):
        raise InputError("INVALID_QUERY", "Enter a search query.")
    if len(query) > 256 or len(query.encode("utf-8")) > 1024:
        raise InputError("QUERY_TOO_LONG", "Use at most 256 characters and 1,024 UTF-8 bytes.")
    if any(unicodedata.category(char) == "Cc" for char in query):
        raise InputError("INVALID_QUERY", "Use a single-line query without control characters.")
    query = query.strip()
    if not query:
        raise InputError("EMPTY_QUERY", "Enter a search query.")
    if len(bm25.tokens(query)) > 32:
        raise InputError("TOO_MANY_TERMS", "Use at most 32 search terms.")
    return query


class Mode(str, Enum):
    compare = "compare"
    bm25 = "bm25"
    reranker = "reranker"


class SearchEngine:
    def __init__(self):
        started = perf_counter()
        # Hash verification precedes opening the immutable lookup and loading the checkpoint.
        self.index, retrieval_report = catalog.review(RUN_DIR, INDEX_DIR)
        catalog.require(self.index["index_id"] == INDEX_ID, "Unexpected catalog index.")
        catalog.require(self.index["implementation_sha256"] == bm25.checksum(ROOT / "catalog_retrieval.py"),
                        "Catalog implementation differs from the verified index.")
        self.reference, _ = experiment.verify_run(MODEL_DIR, BUNDLE_DIR, experiment.RUN_HASH)
        selection_path = ROOT / "artifacts/esci-depth-analysis" / DEPTH_RUN / "report.json"
        selection = json.loads(selection_path.read_bytes())
        canonical = {key: value for key, value in selection.items() if key != "run_id"}
        catalog.require(bm25.sha256(bm25.json_bytes(canonical)).hexdigest() == DEPTH_RUN,
                        "Depth selection report identity mismatch.")
        catalog.require(selection["selection"]["depth"] == 50 and selection["selection"]["epoch"] == 1,
                        "Expected validation-fixed epoch 1 and cap 50.")
        torch.set_num_threads(4)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR / "checkpoint", local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_DIR / "checkpoint", local_files_only=True, use_safetensors=True,
        ).to(dtype=torch.float32, device="cpu").eval()
        catalog.require(self.model.config.id2label == {0:"E", 1:"S", 2:"C", 3:"I"}, "Checkpoint label order differs.")
        self.weights = torch.tensor([1.0, 0.1, 0.01, 0.0], dtype=torch.float32)
        self.connection = sqlite3.connect(
            (INDEX_DIR / "catalog.sqlite").resolve().as_uri() + "?mode=ro&immutable=1",
            uri=True, check_same_thread=False,
        )
        self.connection.execute("PRAGMA query_only=ON")
        self.lock = Lock()
        qrels = pd.read_parquet(RUN_DIR / "qrels.parquet")
        coverage = pd.read_parquet(RUN_DIR / "query_coverage.parquet")
        self.query_references = {}
        self.judgments = {}
        for row in coverage.itertuples(index=False):
            self.query_references[row.query] = {"query_id": int(row.query_id), "split": row.split}
        for (split, query_id), rows in qrels.groupby(["split", "query_id"], sort=False):
            self.judgments[split, int(query_id)] = dict(zip(rows.product_id, rows.esci_label))
        self.identities = {
            "index_id": INDEX_ID,
            "index_database_sha256": self.index["database_sha256"],
            "catalog_run_id": CATALOG_RUN,
            "model_run_id": MODEL_DIR.name,
            "model_sha256": self.reference["sha256"]["checkpoint/model.safetensors"],
            "model_revision": self.reference["config"]["model_revision"],
            "model_metrics_sha256": experiment.RUN_HASH,
            "query_bundle_id": bm25.BUNDLE_ID,
            "depth_policy_run_id": DEPTH_RUN,
            "source_revision": self.index["source_revision"],
            "selected_epoch": 1, "candidate_cap": 50,
        }
        self.startup_ms = (perf_counter() - started) * 1000
        self.model_load_count = 1

    def close(self):
        self.connection.close()

    def search(self, query, mode):
        query = validate_query(query)
        mode = Mode(mode)
        started = perf_counter()
        with self.lock:
            queue_end = perf_counter()
            hits = catalog.retrieve(self.connection, query, self.index["policy"], k=50)
            retrieval_end = perf_counter()
            lookup = {}
            if hits:
                placeholders = ",".join("?" for _ in hits)
                rows = self.connection.execute(
                    f"SELECT docid,product_title FROM products WHERE docid IN ({placeholders})",
                    [docid for docid, _, _ in hits],
                )
                lookup = dict(rows)
                catalog.require(len(lookup) == len(hits), "Retrieved product title missing.")
            lookup_end = perf_counter()
            neural = None
            order = list(range(len(hits)))
            if hits and mode != Mode.bm25:
                with torch.inference_mode():
                    encoded = self.tokenizer(
                        [query] * len(hits), [lookup[docid] for docid, _, _ in hits],
                        truncation=True, padding="max_length", max_length=64, return_tensors="pt",
                    )
                    neural = (self.model(**encoded).logits.float().softmax(-1) @ self.weights).numpy()
                catalog.require(np.isfinite(neural).all(), "Non-finite reranker scores.")
                order = sorted(order, key=lambda index: (-float(neural[index]), index))
            rerank_end = perf_counter()
            reference = self.query_references.get(query)
            known = self.judgments.get((reference["split"], reference["query_id"]), {}) if reference else {}
            neural_ranks = {index: position for position, index in enumerate(order, start=1)} if neural is not None else {}
            products = []
            for index, (docid, product_id, score) in enumerate(hits):
                products.append({
                    "product_locale": "us", "product_id": product_id, "title": lookup[docid],
                    "bm25_rank": index + 1, "bm25_score": score,
                    "reranker_rank": neural_ranks.get(index),
                    "reranker_score": float(neural[index]) if neural is not None else None,
                    "rank_change": index + 1 - neural_ranks[index] if neural is not None else None,
                    "judgment": known.get(product_id),
                })
            results = {}
            if mode in (Mode.compare, Mode.bm25):
                results["bm25"] = products
            if mode in (Mode.compare, Mode.reranker):
                results["reranker"] = [products[index] for index in order]
            finished = perf_counter()
        return {
            "request_id": uuid4().hex, "query": query, "mode": mode.value,
            "candidate_count": len(hits), "identities": self.identities,
            "runtime": {"device":"CPU", "precision":"FP32", "torch":torch.__version__,
                        "transformers":transformers.__version__, "threads":4, "interop_threads":1,
                        "request_model_batch":len(hits) if mode != Mode.bm25 else 0, "max_length":64},
            "timing_ms": {
                "queue":(queue_end-started)*1000, "retrieval":(retrieval_end-queue_end)*1000,
                "lookup":(lookup_end-retrieval_end)*1000, "rerank":(rerank_end-lookup_end)*1000,
                "format":(finished-rerank_end)*1000, "server_total":(finished-started)*1000,
            },
            "timing_scope":"Measured service time including lock wait; excludes model/index loading, HTTP serialization and browser round trip.",
            "judgment_reference":reference,
            "judgment_scope":"Saved ESCI judgment only for an exact frozen query and product pair; otherwise unjudged.",
            "results":results,
        }


@asynccontextmanager
async def lifespan(app):
    app.state.engine = SearchEngine()
    try:
        yield
    finally:
        app.state.engine.close()


app = FastAPI(title="Product Search", version="1.0", lifespan=lifespan)


@app.exception_handler(InputError)
async def input_error(request, exc):
    return JSONResponse(status_code=422, content={"error":{"code":exc.code,"message":str(exc)}})


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse(status_code=422, content={"error":{"code":"INVALID_REQUEST","message":"Use mode compare, bm25, or reranker."}})


@app.exception_handler(Exception)
async def unexpected_error(request, exc):
    return JSONResponse(status_code=500, content={"error":{"code":"SEARCH_FAILED","message":"Search could not finish. Your query is preserved; try again."}})


@app.middleware("http")
async def response_headers(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.get("/api/health")
def health(request: Request):
    engine = request.app.state.engine
    return {"ready":True, "identities":engine.identities,
            "catalog_products":engine.index["statistics"]["products"],
            "model_load_count":engine.model_load_count, "startup_ms":engine.startup_ms,
            "runtime":{"device":"CPU","precision":"FP32","threads":4,"interop_threads":1}}


@app.get("/api/search")
def search(request: Request, q: str = "", mode: Mode = Mode.compare):
    if len(request.query_params.getlist("q")) > 1 or len(request.query_params.getlist("mode")) > 1:
        raise InputError("DUPLICATE_PARAMETER", "Supply one query and one mode.")
    return request.app.state.engine.search(q, mode)


@app.get("/api/examples")
def examples():
    path = ROOT / "step-9/examples.json"
    if not path.is_file():
        return {"examples":[]}
    return json.loads(path.read_text("utf-8"))


@app.get("/", response_class=HTMLResponse)
def home():
    return (WEB_DIR / "index.html").read_text("utf-8")


@app.get("/search", response_class=HTMLResponse)
def html_search(request: Request, q: str = ""):
    # Native GET fallback when client JavaScript is unavailable.
    form = ('<search><form action="/search" method="get"><label for="q">Find a product</label> '
            '<input id="q" name="q" type="search" required maxlength="256" value="'+escape(q, quote=True)+'"> '
            '<button type="submit">Compare rankings</button></form></search>')
    try:
        response = request.app.state.engine.search(q, Mode.compare)
    except InputError as exc:
        return HTMLResponse(
            '<!doctype html><html lang="en"><meta charset="utf-8"><title>Search input</title>'
            '<h1>Search input</h1><p role="alert">'+escape(str(exc))+'</p>'+form+'</html>',
            status_code=422,
        )
    sections = []
    for name, rows in response["results"].items():
        items = "".join("<li>"+escape(row["title"])+" <small>"+escape(row["product_id"])+"</small></li>" for row in rows)
        sections.append("<section><h2>"+escape(name)+"</h2><ol>"+items+"</ol></section>")
    return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Product search</title><h1>'+escape(q)+'</h1>'+form+''.join(sections)+'</html>'


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost"])
    parser.add_argument("--port", type=int, default=8761)
    args = parser.parse_args()
    os.chdir(ROOT)
    uvicorn.run(app, host=args.host, port=args.port, workers=1, access_log=False)


if __name__ == "__main__":
    main()
