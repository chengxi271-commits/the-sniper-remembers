"""Range-read only Parquet row groups containing champion delta tokens."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import threading
import time
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
from requests.exceptions import RequestException


ROOT = Path(__file__).resolve().parents[1]
JUNE_START = 1_780_272_000
JULY_START = 1_782_864_000


class HTTPRangeReader(io.RawIOBase):
    def __init__(self, url: str) -> None:
        self.url = url
        self.position = 0
        self.session = requests.Session()
        response = self.session.head(url, timeout=20)
        response.raise_for_status()
        self.size = int(response.headers["Content-Length"])
        self.calls = 0
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError(f"Unknown whence {whence}")
        if position < 0:
            raise OSError("Negative seek")
        self.position = min(position, self.size)
        return self.position

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        requested_end = (
            self.size - 1
            if size is None or size < 0
            else min(self.size - 1, self.position + size - 1)
        )
        if requested_end < self.position:
            return b""
        chunks: list[bytes] = []
        # The provider closes some long 30+ MB responses early.  Bounded 4 MB
        # subranges are cheap to retry and still satisfy PyArrow's seek/read API.
        max_chunk = 4 * 1024 * 1024
        while self.position <= requested_end:
            chunk_end = min(requested_end, self.position + max_chunk - 1)
            expected = chunk_end - self.position + 1
            last_error: Exception | None = None
            for attempt in range(3):
                try:
                    response = self.session.get(
                        self.url,
                        headers={"Range": f"bytes={self.position}-{chunk_end}"},
                        timeout=(10, 90),
                    )
                    response.raise_for_status()
                    data = response.content
                    if response.status_code != 206 or len(data) != expected:
                        raise IOError(
                            f"Bad range response {response.status_code}; "
                            f"expected {expected}, got {len(data)}"
                        )
                    chunks.append(data)
                    self.position += len(data)
                    self.calls += 1
                    self.bytes_read += len(data)
                    break
                except (RequestException, IOError) as error:
                    last_error = error
                    if attempt == 2:
                        raise IOError(
                            f"Range {self.position}-{chunk_end} failed after retries"
                        ) from last_error
                    time.sleep(0.5 * (attempt + 1))
        return b"".join(chunks)


def qpath(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        type=Path,
        default=ROOT / "artifacts/models/selection_model/june_predictions.parquet",
    )
    parser.add_argument(
        "--existing",
        type=Path,
        nargs="+",
        default=ROOT / "data/supplements/selected_june_trades.parquet",
    )
    parser.add_argument(
        "--covered-predictions",
        type=Path,
        help=(
            "A completed prior selector whose union is treated as covered, "
            "including its already-confirmed provider-no-event tokens"
        ),
    )
    parser.add_argument(
        "--latency",
        type=Path,
        default=ROOT / "artifacts/part1/latency_matches.parquet",
    )
    parser.add_argument(
        "--row-groups",
        type=Path,
        default=ROOT / ".cache/champion_trade_row_groups.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/supplements/champion_selected_june_trades_delta.parquet",
    )
    parser.add_argument(
        "--fragment-dir",
        type=Path,
        default=ROOT / ".cache/champion_trade_fragments",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".range.part")
    if temp.exists():
        temp.unlink()
    args.fragment_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.fragment_dir / "checkpoint.json"

    contract = json.loads(args.row_groups.read_text(encoding="utf-8"))
    con = duckdb.connect()
    existing_paths = (
        args.existing if isinstance(args.existing, list) else [args.existing]
    )
    existing_sql = ", ".join(f"'{qpath(path)}'" for path in existing_paths)
    covered_ctes = [
        "SELECT DISTINCT token_address "
        f"FROM read_parquet([{existing_sql}], union_by_name=true)"
    ]
    if args.covered_predictions:
        covered_ctes.append(
            "SELECT token_address FROM ("
            "SELECT token_address, selected_online_threshold, "
            "row_number() OVER (ORDER BY probability DESC, token_address ASC) AS score_rank "
            f"FROM read_parquet('{qpath(args.covered_predictions)}')"
            ") WHERE selected_online_threshold OR score_rank <= 5077"
        )
    covered_sql = " UNION ".join(covered_ctes)
    delta = con.execute(
        f"""
        WITH ranked AS (
          SELECT token_address, label, probability, selected_online_threshold,
                 selected_top5077,
                 row_number() OVER (
                   ORDER BY probability DESC, token_address ASC
                 ) AS score_rank
          FROM read_parquet('{qpath(args.predictions)}')
        ), selected AS (
          SELECT * FROM ranked
          WHERE selected_online_threshold OR score_rank <= 5077
        ), covered AS (
          {covered_sql}
        )
        SELECT s.* FROM selected s ANTI JOIN covered USING (token_address)
        """
    ).fetch_df()
    if len(delta) != contract["delta_tokens"]:
        raise RuntimeError(f"Delta selector changed: {len(delta)}")
    wanted = delta["token_address"].tolist()
    wanted_array = pa.array(wanted, type=pa.string())

    replay_columns = [
        "token_address",
        "block_slot",
        "tx_index",
        "event_index",
        "tx_hash",
        "block_time",
        "side",
        "price_usd",
        "amount_usd",
        "base_amount",
        "deploy_block_time",
        "deploy_block_slot",
        "deploy_tx_index",
    ]

    matching_row_groups = [int(x) for x in contract["matching_row_groups"]]
    matching_set = set(matching_row_groups)
    completed: set[int] = set()
    output_rows = 0
    output_tokens: set[str] = set()
    previous_bytes = 0
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if (
            checkpoint.get("url") != contract["url"]
            or checkpoint.get("delta_selected_tokens") != len(wanted)
            or checkpoint.get("matching_row_groups")
            != contract["matching_row_groups"]
        ):
            raise RuntimeError(
                "Fragment checkpoint belongs to another selection contract"
            )
        previous_bytes = int(checkpoint.get("range_bytes_read", 0))
    # Recover any fragment atomically written just before a prior process was
    # interrupted, even if its checkpoint update did not run.
    for fragment in sorted(args.fragment_dir.glob("rg_*.parquet")):
        try:
            row_group = int(fragment.stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if row_group not in matching_set:
            continue
        table = pq.read_table(fragment, columns=["token_address"])
        completed.add(row_group)
        output_rows += table.num_rows
        output_tokens.update(table["token_address"].to_pylist())

    def write_checkpoint(range_bytes: int) -> None:
        payload = {
            "url": contract["url"],
            "delta_selected_tokens": len(wanted),
            "matching_row_groups": contract["matching_row_groups"],
            "completed_row_groups": sorted(completed),
            "rows": output_rows,
            "covered_tokens": len(output_tokens),
            "range_bytes_read": previous_bytes + range_bytes,
        }
        checkpoint_temp = checkpoint_path.with_suffix(".json.part")
        checkpoint_temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        checkpoint_temp.replace(checkpoint_path)

    thread_state = threading.local()

    def process_row_group(row_group: int) -> dict[str, Any]:
        context = getattr(thread_state, "context", None)
        if context is None:
            reader = HTTPRangeReader(contract["url"])
            context = (reader, pq.ParquetFile(reader))
            thread_state.context = context
        reader, parquet = context
        bytes_before = reader.bytes_read
        calls_before = reader.calls
        group_started = time.time()
        table = parquet.read_row_group(
            row_group, columns=replay_columns, use_threads=False
        )
        mask = pc.is_in(table["token_address"], value_set=wanted_array)
        table = table.filter(mask)
        if table.num_rows:
            time_mask = pc.and_(
                pc.greater_equal(table["block_time"], pa.scalar(JUNE_START)),
                pc.less(table["block_time"], pa.scalar(JULY_START)),
            )
            table = table.filter(time_mask)
        fragment = args.fragment_dir / f"rg_{row_group:04d}.parquet"
        fragment_temp = fragment.with_suffix(".parquet.part")
        pq.write_table(
            table,
            fragment_temp,
            compression="zstd",
            use_dictionary=True,
            row_group_size=100_000,
        )
        fragment_temp.replace(fragment)
        result = {
            "row_group": row_group,
            "rows": table.num_rows,
            "tokens": set(table["token_address"].to_pylist()),
            "bytes": reader.bytes_read - bytes_before,
            "calls": reader.calls - calls_before,
            "elapsed": time.time() - group_started,
        }
        return result

    pending = [row_group for row_group in matching_row_groups if row_group not in completed]
    range_bytes_this_run = 0
    range_calls_this_run = 0
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_row_group, row_group): row_group for row_group in pending}
        for completed_this_run, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            completed.add(int(result["row_group"]))
            output_rows += int(result["rows"])
            output_tokens.update(result["tokens"])
            range_bytes_this_run += int(result["bytes"])
            range_calls_this_run += int(result["calls"])
            write_checkpoint(range_bytes_this_run)
            if completed_this_run % 10 == 0 or completed_this_run == len(pending):
                print(
                    json.dumps(
                        {
                            "workers": args.workers,
                            "checkpointed_row_groups": len(completed),
                            "row_groups_total": len(matching_row_groups),
                            "output_rows": output_rows,
                            "covered_tokens": len(output_tokens),
                            "range_mb_this_run": round(range_bytes_this_run / 1e6, 1),
                            "last_row_group_seconds": round(result["elapsed"], 1),
                            "elapsed_seconds": round(time.time() - started, 1),
                        }
                    ),
                    flush=True,
                )
    if output_rows == 0:
        raise RuntimeError("Range extraction returned no trades")

    fragment_pattern = qpath(args.fragment_dir / "rg_*.parquet")
    con.execute("SET threads=8")
    con.execute("SET memory_limit='4GB'")
    con.execute(
        f"""
        COPY (
          SELECT * FROM read_parquet('{fragment_pattern}')
        ) TO '{qpath(temp)}'
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
        """
    )
    combined_stats = con.execute(
        f"""
        SELECT count(*), count(DISTINCT token_address)
        FROM read_parquet('{qpath(temp)}')
        """
    ).fetchone()
    if combined_stats != (output_rows, len(output_tokens)):
        raise RuntimeError(
            f"Fragment concat changed rows/token coverage: {combined_stats}"
        )
    temp.replace(args.output)

    missing = sorted(set(wanted) - output_tokens)
    summary = {
        "delta_selected_tokens": len(wanted),
        "covered_tokens": len(output_tokens),
        "provider_no_event_tokens": missing,
        "rows": output_rows,
        "matching_row_groups": len(contract["matching_row_groups"]),
        "workers": args.workers,
        "range_calls_this_run": range_calls_this_run,
        "bytes_read_this_run": range_bytes_this_run,
        "checkpointed_fragments": len(completed),
        "elapsed_seconds": round(time.time() - started, 3),
    }
    args.output.with_suffix(".range.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
