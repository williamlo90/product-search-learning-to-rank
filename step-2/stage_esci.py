"""Stage only the columns used by Step 2 from the pinned Amazon ESCI files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "step-1"))
from inspect_esci import REV, RemoteParquet

COLUMNS = {
    "examples": [
        "example_id", "query_id", "query", "product_locale", "product_id",
        "esci_label", "small_version", "split",
    ],
    "products": ["product_locale", "product_id", "product_title"],
}
LFS_SHA256 = {
    "examples": "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
    "products": "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265",
}


def stage_table(name, directory):
    source = RemoteParquet(name)
    with source, source.session:
        table = pq.ParquetFile(source).read(columns=COLUMNS[name])
    local = directory / f"{name}.parquet"
    pq.write_table(table, local, compression="zstd")
    with local.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    print(f"{local.name}: {table.num_rows:,} baris, {source.transferred:,} byte dari sumber", flush=True)
    return {
        "file": local.name,
        "url": source.url,
        "lfs_pointer_sha256": LFS_SHA256[name],
        "projected_sha256": digest,
        "rows": table.num_rows,
        "columns": COLUMNS[name],
        "received_bytes": source.transferred,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/esci-source"))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"{output} sudah ada. Gunakan direktori sumber baru untuk staging ulang.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".esci-staging-", dir=output.parent) as temporary:
        staged = Path(temporary) / "source"
        staged.mkdir()
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {name: pool.submit(stage_table, name, staged) for name in COLUMNS}
            files = {name: job.result() for name, job in jobs.items()}
        receipt = {
            "source": "Amazon Shopping Queries Dataset",
            "repository": "https://github.com/amazon-science/esci-data",
            "revision": REV,
            "license": "Apache-2.0",
            "acquisition": "HTTP Range pada URL Git LFS resmi yang dipatok ke commit, proyeksi kolom saja",
            "files": files,
        }
        (staged / "source.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        staged.rename(output)
    print(f"Sumber lokal siap: {output}")


if __name__ == "__main__":
    main()

