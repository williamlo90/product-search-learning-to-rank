"""Read and validate ESCI candidate and product tables."""


import csv

import pandas as pd

LOOKUP_KEY = ["product_locale", "product_id"]
CANDIDATE_KEY = ["product_locale", "query_id", "product_id"]
CANDIDATE_FIELDS = [*CANDIDATE_KEY, "query", "esci_label"]
PRODUCT_FIELDS = [*LOOKUP_KEY, "product_title"]
LABELS = ("E", "S", "C", "I")
MAX_ISSUE_ROWS = 2


def visible(value, limit=90):
    """Keep identifiers and free text safe and short in the report."""
    if pd.isna(value):
        return "<null>"
    value = str(value)
    return repr(value[:limit] + ("…" if len(value) > limit else ""))


def check(status, name, detail, path=None, examples=()):
    return status, name, detail, path, examples


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        record = 0
        try:
            header = next(reader, [])
            if not header or any(not name.strip() for name in header):
                raise ValueError("The CSV header is empty or contains an empty column name.")
            repeated = sorted({name for name in header if header.count(name) > 1})
            if repeated:
                raise ValueError(f"Duplicate column names in the CSV header: {repeated}")
            indices = [(i, name) for i, name in enumerate(header) if name in fields]
            data = {name: [] for _, name in indices}
            for record, row in enumerate(reader, start=1):
                if len(row) != len(header):
                    raise ValueError(
                        f"record {record}, line {reader.line_num}: "
                        f"{len(row)} fields, expected {len(header)}"
                    )
                for i, name in indices:
                    data[name].append(row[i])
        except csv.Error as exc:
            raise ValueError(f"Malformed CSV after record {record}, line {reader.line_num}: {exc}") from exc
    return pd.DataFrame(data, index=pd.RangeIndex(record), dtype="string")


def read_input(path, required, optional=()):
    fields = [*required, *optional]
    try:
        if path.suffix.lower() == ".csv":
            frame = read_csv(path, fields)
        elif path.suffix.lower() == ".parquet":
            try:
                import pyarrow.parquet as parquet
            except ImportError as exc:
                raise ValueError("Parquet input requires pyarrow in the notebook environment.") from exc
            schema = parquet.read_schema(path)
            if len(set(schema.names)) != len(schema.names):
                raise ValueError("Duplicate column names in the Parquet schema.")
            present = [name for name in fields if name in schema.names]
            if present:
                frame = pd.read_parquet(path, columns=present, engine="pyarrow", dtype_backend="pyarrow")
                frame = frame.reset_index(drop=True).astype("string")
            else:
                count = parquet.ParquetFile(path).metadata.num_rows
                frame = pd.DataFrame(index=pd.RangeIndex(count))
        else:
            raise ValueError("Use a local .csv or .parquet file.")
    except (OSError, ValueError, TypeError, ImportError) as exc:
        detail = "File not found." if isinstance(exc, FileNotFoundError) else str(exc)
        detail = detail.replace(str(path), path.name).replace(path.as_posix(), path.name)
        return None, [check("INVALID", "Read input", detail[:220], path)]

    results = [check("OK", "Read input", f"{len(frame):,} rows", path)]
    missing = [name for name in required if name not in frame]
    if missing:
        results.append(check("INVALID", "Schema", f"Missing required columns: {', '.join(missing)}", path))
    else:
        results.append(check("OK", "Schema", "All required columns present", path))
    if len(frame) == 0:
        results.append(check("INVALID", "Rows", "Input has no rows.", path))
    return frame, results


def show_checks(checks, show_ok=True):
    for status, name, detail, path, examples in checks:
        if not show_ok and status == "OK":
            continue
        location = f" [{path.name}]" if path is not None else ""
        label = "WARNING" if status == "PERINGATAN" else status
        print(f"{label} · {name}{location} · {detail}")
        for example in examples:
            print(f"  {example}")


def usable(frame, fields):
    valid = pd.Series(True, index=frame.index)
    for field in fields:
        valid &= frame[field].fillna("").str.strip().ne("")
    return valid


def available(frame, fields):
    return frame is not None and all(field in frame for field in fields)


def row_details(frame, mask, fields):
    columns = list(dict.fromkeys([*fields, "example_id"]))
    columns = [field for field in columns if field in frame]
    details = []
    for index, row in frame.loc[mask, columns].head(MAX_ISSUE_ROWS).iterrows():
        values = ", ".join(f"{col}={visible(row[col])}" for col in columns)
        details.append(f"row {index + 1} | {values}")
    return details


def masked_check(name, frame, path, eligible, failed, fields, severity="INVALID"):
    checked = int(eligible.sum())
    issues = int(failed.sum())
    excluded = len(frame) - checked
    if not checked:
        return check("N/A", name, "No eligible rows", path)
    status = severity if issues else ("PERINGATAN" if excluded else "OK")
    detail = f"{issues:,} of {checked:,} rows flagged"
    if excluded:
        detail += f", {excluded:,} rows skipped"
    return check(status, name, detail, path, row_details(frame, failed, fields))


def no_check(name, path, reason="Required file or columns unavailable"):
    return check("N/A", name, reason, path)


def check_fields(frame, path, fields):
    results = []
    for field in fields:
        name = f"Blank values · {field}"
        if not available(frame, [field]):
            results.append(no_check(name, path))
            continue
        all_rows = pd.Series(True, index=frame.index)
        severity = "PERINGATAN" if field == "product_title" else "INVALID"
        results.append(masked_check(
            name, frame, path, all_rows, ~usable(frame, [field]), [*LOOKUP_KEY, "query_id", field], severity
        ))
    return results


def check_labels(frame, path):
    name = "Labels outside E/S/C/I"
    if not available(frame, ["esci_label"]):
        return no_check(name, path)
    eligible = usable(frame, ["esci_label"])
    invalid = eligible & ~frame["esci_label"].isin(LABELS)
    return masked_check(name, frame, path, eligible, invalid, [*CANDIDATE_KEY, "esci_label"])


def check_duplicates(frame, path, key, name):
    if not available(frame, key):
        return no_check(name, path)
    eligible = usable(frame, key)
    duplicate = eligible & frame.duplicated(subset=key, keep=False)
    return masked_check(name, frame, path, eligible, duplicate, [*key, "split"])


def check_overlap(frame, path, identity):
    name = f"Split overlap · {identity}"
    if frame is not None and "split" not in frame:
        return no_check(name, path, "No split column")
    fields = ["product_locale", identity, "split"]
    if not available(frame, fields):
        return no_check(name, path)
    eligible = usable(frame, fields)
    scope = frame.loc[eligible, fields]
    if not scope.groupby("product_locale")["split"].nunique().gt(1).any():
        return no_check(name, path, "No locale has two populated splits")
    counts = scope.groupby(["product_locale", identity])["split"].transform("nunique")
    overlap = counts.gt(1).reindex(frame.index, fill_value=False)
    return masked_check(name, frame, path, eligible, overlap, [*fields, "product_id"])


def check_unmatched(candidates, candidate_path, products):
    name = "Unmatched candidates (locale and product ID)"
    if not available(candidates, LOOKUP_KEY) or not available(products, LOOKUP_KEY):
        return no_check(name, candidate_path)
    eligible = usable(candidates, LOOKUP_KEY)
    product_keys = products.loc[usable(products, LOOKUP_KEY), LOOKUP_KEY]
    matched = pd.MultiIndex.from_frame(candidates[LOOKUP_KEY]).isin(
        pd.MultiIndex.from_frame(product_keys)
    )
    return masked_check(
        name, candidates, candidate_path, eligible, eligible & ~matched, CANDIDATE_KEY
    )


def show_counts(candidates):
    if candidates is None:
        return
    keys = ["product_locale", "query_id"]
    if available(candidates, keys):
        count = candidates.loc[usable(candidates, keys), keys].drop_duplicates().shape[0]
        print(f"{count:,} distinct queries by locale and ID")
    if "esci_label" in candidates:
        counts = candidates["esci_label"].value_counts()
        distribution = ", ".join(f"{label}={counts.get(label, 0):,}" for label in LABELS)
        other = int((~candidates["esci_label"].isin(LABELS)).sum())
        if other:
            distribution += f", other or blank={other:,}"
        print(f"Relevance labels: {distribution}")


def read_candidates(path, joined):
    required = CANDIDATE_FIELDS if not joined else [*CANDIDATE_FIELDS, "product_title"]
    return read_input(path, required, ("example_id", "split"))


def read_products(path):
    if path is None:
        return None, []
    return read_input(path, PRODUCT_FIELDS)


def check_candidates(frame, path, joined):
    fields = CANDIDATE_FIELDS if not joined else [*CANDIDATE_FIELDS, "product_title"]
    if available(frame, ["split"]):
        fields = [*fields, "split"]
    results = check_fields(frame, path, fields)
    results.extend([
        check_labels(frame, path),
        check_duplicates(frame, path, CANDIDATE_KEY, "Duplicate candidate keys"),
        check_overlap(frame, path, "query_id"),
        check_overlap(frame, path, "query"),
    ])
    return results


def check_products(candidates, candidate_path, products, product_path):
    if product_path is None:
        reason = "Prejoined input"
        return [no_check(name, None, reason) for name in ("Duplicate product keys", "Unmatched candidates")]
    results = check_fields(products, product_path, PRODUCT_FIELDS)
    results.append(check_duplicates(products, product_path, LOOKUP_KEY, "Duplicate product keys"))
    results.append(check_unmatched(candidates, candidate_path, products))
    return results


def show_candidates(candidates, limit):
    columns = ["query", "product_id", "product_title", "esci_label"]
    columns = [name for name in columns if name in candidates]
    if columns:
        print(candidates[columns].head(limit).to_string(index=False, max_colwidth=75))


def show_joined_example(candidates, products):
    if not available(candidates, CANDIDATE_FIELDS) or not available(products, PRODUCT_FIELDS):
        return
    eligible = usable(candidates, CANDIDATE_FIELDS) & candidates["esci_label"].isin(LABELS)
    sample = candidates.loc[eligible, CANDIDATE_FIELDS].head(1)
    if not sample.empty:
        row = sample.iloc[0]
        matches = products.loc[
            products["product_locale"].eq(row["product_locale"]) & products["product_id"].eq(row["product_id"]),
            "product_title",
        ]
        if len(matches) == 1:
            print(f"Matched example: {visible(row['query'], 55)} · {row['esci_label']} · {visible(matches.iloc[0], 75)}")


def show_audit(results, candidates, products):
    show_checks(results, show_ok=False)
    show_counts(candidates)
    show_joined_example(candidates, products)


def verdict(checks):
    statuses = {entry[0] for entry in checks}
    if "INVALID" in statuses:
        return "INVALID"
    if "PERINGATAN" in statuses:
        return "Valid with warnings"
    return "Passed automated checks"
