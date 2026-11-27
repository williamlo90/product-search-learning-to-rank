"""Verify the ESCI snapshot, audit candidates, split queries, and export the bundle."""


from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REVISION = "7916cdf6ab75a462e77f20ab40428a10923998d5"
REPOSITORY = "https://github.com/amazon-science/esci-data"
MEDIA_URL = f"https://media.githubusercontent.com/media/amazon-science/esci-data/{REVISION}/shopping_queries_dataset"
LABELS = ("E", "S", "C", "I")
SPLITS = ("train", "validation", "test")
PRODUCT_KEY = ["product_locale", "product_id"]
CANDIDATE_KEY = ["product_locale", "query_id", "product_id"]
COLUMNS = {
    "examples": ["example_id", "query_id", "query", *PRODUCT_KEY, "esci_label", "small_version", "split"],
    "products": [*PRODUCT_KEY, "product_title"],
}
SNAPSHOT = {
    "examples": (2_621_288, "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a"),
    "products": (1_814_924, "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265"),
}
OFFICIAL = {"train": {"rows": 419_653, "queries": 20_888}, "test": {"rows": 181_701, "queries": 8_956}}
SALT = "esci-us-task1-validation-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_source(source_dir):
    receipt_path = source_dir / "source.json"
    require(
        receipt_path.is_file(),
        "Missing source.json. Stage the snapshot or set SOURCE_DIR to the staged input directory.",
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    require(isinstance(receipt, dict), "source.json must contain a JSON object.")
    require(
        receipt.get("revision") == REVISION and receipt.get("repository") == REPOSITORY
        and receipt.get("license") == "Apache-2.0",
        "source.json does not match the pinned repository, revision, or license.",
    )

    records = {}
    provenance = {}
    files = receipt.get("files")
    require(isinstance(files, dict), "source.json has no file metadata.")
    for name, columns in COLUMNS.items():
        rows, lfs_hash = SNAPSHOT[name]
        local = source_dir / f"{name}.parquet"
        entry = files.get(name)
        expected_url = f"{MEDIA_URL}/shopping_queries_dataset_{name}.parquet"
        require(
            isinstance(entry, dict) and entry.get("file") == local.name
            and entry.get("lfs_pointer_sha256") == lfs_hash and entry.get("url") == expected_url,
            f"source.json metadata for {name}.parquet does not match the pinned LFS pointer.",
        )
        require(local.is_file(), f"Missing source file: {local.name}")
        digest = file_sha256(local)
        require(digest == entry.get("projected_sha256"), f"SHA-256 does not match source.json: {local.name}")
        parquet = pq.ParquetFile(local)
        require(parquet.metadata.num_rows == rows, f"{local.name}: expected {rows:,} rows")
        schema = parquet.schema_arrow
        require(not set(columns).difference(schema.names), f"{local.name}: missing columns {sorted(set(columns) - set(schema.names))}")
        for field in columns:
            dtype = schema.field(field).type
            if field in {"example_id", "query_id", "small_version"}:
                compatible = pa.types.is_integer(dtype)
            else:
                compatible = pa.types.is_string(dtype) or pa.types.is_large_string(dtype)
            require(compatible, f"{local.name}: incompatible type for {field} ({dtype})")
        records[name] = parquet.read(columns=columns).to_pandas(types_mapper=pd.ArrowDtype)
        provenance[name] = {
            "file": local.name, "url": expected_url, "lfs_pointer_sha256": lfs_hash,
            "projected_sha256": digest, "rows": rows, "columns": columns,
        }
    return records["examples"], records["products"], provenance


def reject_rows(mask, frame, message, sample_columns):
    count = int(mask.sum())
    if count:
        sample = frame.loc[mask, sample_columns].head(3).astype(str)
        for column in sample:
            sample[column] = sample[column].str.slice(0, 90)
        raise ValueError(f"{message}: {count:,} rows. Examples with zero-based row indices: {sample.to_dict('index')}")
    return count


def blanks(series):
    return series.isna() | series.astype("string[pyarrow]").str.strip().eq("").fillna(False)


@contextmanager
def stage(name):
    try:
        yield
    except Exception as exc:
        print(f"{name} failed: {exc}")
        raise


def open_snapshot(source_dir, output_dir):
    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()
    require(
        source_dir != output_dir and source_dir not in output_dir.parents and output_dir not in source_dir.parents,
        "SOURCE_DIR and OUTPUT_DIR must be separate, non-nested directories.",
    )
    return read_source(source_dir)


def check_scope_fields(examples, products):
    reject_rows(blanks(examples["product_locale"]), examples, "Blank locale in examples.parquet", ["example_id"])
    reject_rows(blanks(products["product_locale"]), products, "Blank locale in products.parquet", PRODUCT_KEY)
    in_us = examples["product_locale"].eq("us")
    bad_flag = in_us & ~examples["small_version"].isin([0, 1])
    reject_rows(bad_flag, examples, "Invalid small_version flag on US candidates", ["example_id", "small_version"])


def scope_counts(examples, products, in_us, selected, candidates, us_products):
    return {
        "examples_before_scope": len(examples),
        "examples_excluded_other_locale": int((~in_us).sum()),
        "examples_excluded_us_outside_task1": int((in_us & ~selected).sum()),
        "candidates_before_join": len(candidates),
        "products_before_scope": len(products),
        "products_excluded_other_locale": len(products) - len(us_products),
        "products_us": len(us_products),
        "in_scope_candidates_excluded": 0,
    }


def split_summary(frame, column):
    counts = {}
    for split, group in frame.groupby(column, sort=True):
        labels = group["esci_label"].value_counts()
        counts[str(split)] = {
            "rows": len(group), "queries": int(group["query_id"].nunique()),
            "labels": {label: int(labels.get(label, 0)) for label in LABELS},
        }
    return counts


def audit_keys_and_labels(candidates, products):
    audit = {}
    for column in candidates.columns:
        audit[f"candidate_blank_{column}"] = reject_rows(
            blanks(candidates[column]), candidates, f"Blank candidate values in {column}",
            list(dict.fromkeys(["example_id", *CANDIDATE_KEY, column])),
        )
    for column in PRODUCT_KEY:
        audit[f"product_blank_{column}"] = reject_rows(
            blanks(products[column]), products, f"Blank values in US product lookup column {column}", PRODUCT_KEY
        )
    audit["invalid_labels"] = reject_rows(
        ~candidates["esci_label"].isin(LABELS), candidates, "Candidate labels outside E/S/C/I", [*CANDIDATE_KEY, "esci_label"]
    )
    audit["invalid_official_splits"] = reject_rows(
        ~candidates["official_split"].isin(OFFICIAL), candidates, "Unknown official split", [*CANDIDATE_KEY, "official_split"]
    )
    audit["candidate_duplicate_example_id_rows"] = reject_rows(
        candidates.duplicated("example_id", keep=False), candidates, "Duplicate example_id", ["example_id", *CANDIDATE_KEY]
    )
    audit["candidate_duplicate_key_rows"] = reject_rows(
        candidates.duplicated(CANDIDATE_KEY, keep=False), candidates, "Duplicate candidate keys", CANDIDATE_KEY
    )
    audit["product_duplicate_key_rows"] = reject_rows(
        products.duplicated(PRODUCT_KEY, keep=False), products, "Duplicate US product lookup keys", PRODUCT_KEY
    )
    same_id = candidates.groupby("query_id")["query"].transform("nunique")
    audit["query_id_multiple_text_rows"] = reject_rows(
        same_id.gt(1), candidates, "A query_id has multiple query texts", ["query_id", "query"]
    )
    official = split_summary(candidates, "official_split")
    observed = {split: {key: values[key] for key in ("rows", "queries")} for split, values in official.items()}
    require(observed == OFFICIAL, f"US Task 1 counts do not match the pinned snapshot: {observed}")
    return audit, official


def audit_titles(joined, candidates, products, audit):
    audit["unmatched_candidates"] = reject_rows(
        joined["_merge"].ne("both"), joined, "Candidates without a matching product locale and ID", ["example_id", *CANDIDATE_KEY]
    )
    audit["matched_candidate_blank_titles"] = reject_rows(
        blanks(joined["product_title"]), joined, "Blank product titles on matched candidates", ["example_id", *CANDIDATE_KEY]
    )
    audit["us_product_rows_with_blank_title"] = int(blanks(products["product_title"]).sum())
    require(len(joined) == len(candidates), "Candidate count changed during the join.")


def add_split(joined, audit):
    by_id = joined.groupby("query_id")["official_split"].transform("nunique")
    by_text = joined.groupby("query")["official_split"].transform("nunique")
    for field, counts in (("query_id", by_id), ("query", by_text)):
        audit[f"official_overlap_{field}_rows"] = reject_rows(
            counts.gt(1), joined, f"{field} overlap across official splits", ["query_id", "query", "official_split"]
        )
    train_groups = joined.loc[joined["official_split"].eq("train"), "query"].unique().tolist()
    require(len(train_groups) >= 2, "The official train split needs at least two query groups.")
    count = max(1, min(len(train_groups) - 1, (len(train_groups) + 5) // 10))

    def group_rank(query):
        return sha256(f"{SALT}\n{query}".encode("utf-8")).hexdigest(), query

    validation = set(sorted(train_groups, key=group_rank)[:count])
    joined["split"] = joined["official_split"].copy()
    joined.loc[joined["official_split"].eq("train") & joined["query"].isin(validation), "split"] = "validation"

    require(set(joined["split"].unique()) == set(SPLITS), "Train, validation, and test must each contain candidates.")
    official_test = joined["official_split"].eq("test")
    audit["changed_test_membership_rows"] = reject_rows(
        joined["split"].eq("test").ne(official_test), joined, "Official test membership changed", ["example_id", "query_id", "split"]
    )
    for field in ("query_id", "query"):
        counts = joined.groupby(field)["split"].transform("nunique")
        audit[f"final_overlap_{field}_rows"] = reject_rows(
            counts.gt(1), joined, f"{field} overlap across final splits", ["query_id", "query", "split"]
        )

    keys = ["product_locale", "query_id", "query", "official_split", "split"]
    assignment = joined.groupby(keys, sort=False).size().rename("candidate_count").reset_index()
    audit["validation_target_query_texts"] = count
    audit["official_train_distinct_query_texts"] = len(train_groups)
    require(len(assignment) == joined["query_id"].nunique(), "Expected one split assignment per query.")
    require(int(assignment["candidate_count"].sum()) == len(joined), "Candidate count does not match the split assignments.")
    return joined, assignment


def build_manifest(decisions, provenance, audit, official, final):
    return {
        "contract_version": 1,
        "source": {"repository": REPOSITORY, "revision": REVISION, "license": "Apache-2.0", "files": provenance},
        "scope": {"locale": "us", "small_version": 1, "selection": "all_official_us_task1_candidates"},
        "decisions": decisions,
        "audit": audit,
        "official_splits": official,
        "final_splits": final,
        "split_policy": {
            "test": "keep_all_official_test", "validation": "group_by_exact_query_text_then_rank_sha256",
            "validation_target_fraction": 0.1, "validation_count_rounding": "nearest_integer_half_up, clamped to [1, n-1]",
            "hash_input": "UTF-8 of salt + LF + exact query", "salt": SALT, "tie_break": "exact_query_text",
        },
        "writer": {"pandas": pd.__version__, "pyarrow": pa.__version__, "parquet": "2.6", "compression": "zstd"},
    }


def schema_of(fields):
    return pa.schema([pa.field(name, dtype, nullable=False) for name, dtype in fields])


CANDIDATE_SCHEMA = schema_of([
    ("example_id", pa.int64()), ("query_id", pa.int64()), ("query", pa.string()),
    ("product_locale", pa.string()), ("product_id", pa.string()), ("product_title", pa.string()),
    ("esci_label", pa.string()), ("official_split", pa.string()), ("split", pa.string()),
])
SPLIT_SCHEMA = schema_of([
    ("product_locale", pa.string()), ("query_id", pa.int64()), ("query", pa.string()),
    ("official_split", pa.string()), ("split", pa.string()), ("candidate_count", pa.int64()),
])


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def write_parquet(frame, schema, order, path):
    sorted_frame = frame.sort_values(order)[schema.names]
    table = pa.Table.from_pandas(sorted_frame, schema=schema, preserve_index=False).replace_schema_metadata(None)
    pq.write_table(table, path, compression="zstd", version="2.6", row_group_size=64_000)
    restored = pq.read_table(path)
    require(restored.equals(table, check_metadata=True), f"Parquet round-trip verification failed: {path.name}")
    return {
        "sha256": file_sha256(path), "rows": table.num_rows,
        "schema": [{"field": field.name, "type": str(field.type), "nullable": field.nullable} for field in schema],
    }


def verify_existing(bundle, manifest_bytes, files):
    require((bundle / "manifest.json").read_bytes() == manifest_bytes, f"Existing manifest differs for bundle {bundle.name}.")
    for name, entry in files.items():
        require(file_sha256(bundle / name) == entry["sha256"], f"Existing artifact failed SHA-256 verification: {name}")


def publish(joined, assignment, output_dir, manifest):
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".esci-prep-", dir=output_dir) as temporary:
        staged = Path(temporary) / "bundle"
        staged.mkdir()
        files = {
            "candidates.parquet": write_parquet(
                joined, CANDIDATE_SCHEMA, ["split", "query_id", "product_id", "example_id"], staged / "candidates.parquet"
            ),
            "query_splits.parquet": write_parquet(
                assignment, SPLIT_SCHEMA, ["split", "query_id"], staged / "query_splits.parquet"
            ),
        }
        manifest = {**manifest, "files": files}
        bundle_id = sha256(json_bytes(manifest)).hexdigest()
        manifest_bytes = json_bytes({**manifest, "bundle_id": bundle_id})
        (staged / "manifest.json").write_bytes(manifest_bytes)
        bundle = output_dir / bundle_id
        if not bundle.exists():
            try:
                staged.rename(bundle)
                return bundle, files, "created"
            except OSError:
                if not bundle.is_dir():
                    raise
        verify_existing(bundle, manifest_bytes, files)
        return bundle, files, "verified and reused"


def show_bundle(bundle, files, action):
    print(f"Bundle {bundle.name} ({action})")
    print(", ".join([*files, "manifest.json"]))
