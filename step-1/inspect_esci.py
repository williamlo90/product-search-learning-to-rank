import io

import pyarrow.parquet as pq
import requests

REV = "7916cdf6ab75a462e77f20ab40428a10923998d5"
BASE = f"https://media.githubusercontent.com/media/amazon-science/esci-data/{REV}/shopping_queries_dataset"
SIZES = {"examples": 51286808, "products": 1108857465}


class RemoteParquet(io.RawIOBase):
    def __init__(self, table):
        super().__init__()
        self.size = SIZES[table]
        self.url = f"{BASE}/shopping_queries_dataset_{table}.parquet"
        self.pos = 0
        self.transferred = 0
        self.session = requests.Session()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, size=-1):
        start = self.pos
        end = self.size if size < 0 else min(start + size, self.size)
        if start >= end:
            return b""
        wanted = f"bytes {start}-{end - 1}/{self.size}"
        for attempt in range(3):
            try:
                with self.session.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"},
                    timeout=(10, 30),
                    stream=True,
                ) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != wanted:
                        raise OSError(f"Unexpected range response: {response.status_code} {response.headers.get('Content-Range')}, wanted {wanted}")
                    data = response.content
                if len(data) != end - start:
                    raise OSError(f"Incomplete range: {wanted}")
                self.pos = end
                self.transferred += len(data)
                return data
            except (OSError, requests.RequestException):
                if attempt == 2:
                    raise


EXAMPLE_COLUMNS = [
    "example_id", "query_id", "query", "product_id", "product_locale",
    "esci_label", "small_version", "split",
]
LABELS = ["E", "S", "C", "I"]


def read_examples():
    remote = RemoteParquet("examples")
    examples = pq.read_table(remote, columns=EXAMPLE_COLUMNS).to_pandas()
    selected = examples.loc[
        (examples["product_locale"] == "us") & (examples["small_version"] == 1)
    ].copy()
    assert not selected.duplicated(["query_id", "product_id", "product_locale"]).any()
    assert set(selected["esci_label"]) == set(LABELS)
    assert set(selected["split"]) == {"train", "test"}
    assert remote.transferred > 0
    print(f"Examples received: {remote.transferred:,} bytes", flush=True)
    print(selected.groupby("split").agg(rows=("example_id", "size"), queries=("query_id", "nunique")))
    print(selected.groupby(["split", "esci_label"]).size().unstack())
    split_groups = [part for _, part in selected.groupby("split")]
    for column in ("query_id", "query"):
        overlap = set(split_groups[0][column]) & set(split_groups[1][column])
        print(f"Split overlap on {column}: {len(overlap)}")
        assert not overlap
    return selected


def read_products():
    remote = RemoteParquet("products")
    names = ["product_id", "product_locale", "product_title"]
    products = pq.read_table(remote, columns=names).to_pandas()
    print(f"Products received: {remote.transferred:,} bytes", flush=True)
    return products


def build_sample(output):
    with ThreadPoolExecutor(max_workers=2) as pool:
        products_future = pool.submit(read_products)
        examples = read_examples()
        products = products_future.result()

    # Use the earliest query by ID in each split that has all four labels.
    label_counts = examples.groupby(["split", "query_id"])["esci_label"].nunique()
    sample_queries = (
        label_counts[label_counts == len(LABELS)]
        .reset_index()
        .sort_values(["split", "query_id"])
        .drop_duplicates("split")
    )
    sample = (
        examples.merge(sample_queries[["split", "query_id"]], on=["split", "query_id"])
        .sort_values(["split", "query_id", "example_id"])
        .drop_duplicates(["split", "query_id", "esci_label"])
    )
    sample = sample.merge(
        products, on=["product_locale", "product_id"], how="left", validate="many_to_one"
    )
    assert len(sample) == 8 and sample["product_title"].notna().all()
    sample = sample.assign(label_order=sample["esci_label"].map(LABELS.index))
    sample = sample.sort_values(["split", "label_order"]).drop(columns="label_order")
    sample.to_csv(output, columns=EXAMPLE_COLUMNS + ["product_title"], index=False, lineterminator="\n")
    print(sample[["split", "query_id", "query", "esci_label", "product_title"]].to_string(index=False))


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Inspect the pinned Amazon ESCI ranking inputs.")
    parser.add_argument("output", type=Path)
    build_sample(parser.parse_args().output)
