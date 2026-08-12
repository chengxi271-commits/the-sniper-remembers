"""Extract pre-decision deployment-transaction features from the core archive.

The organizer's tar is uncompressed and its large negative JSONL member is gzip
compressed.  This script streams that member through :mod:`gzip`, batches rows
to Parquet, and never stores the roughly 14 GB compressed source.  The positive
member can be processed from its already downloaded local gzip in the same run.

All columns are visible when the deployment transaction finishes.  No later
wallet action, candle, trade, or target label is inspected.  The feature ideas
are independently rewritten after reviewing Ivan's public "Zero-block DNA"
Kaggle notebook; improvements here include explicit missingness, robust creator
selection, address-table versus loaded-account counts, instruction-program and
log structure, direct system transfers, and decoded same-transaction buy args.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import gzip
import json
import math
import os
import pathlib
import struct
import tarfile
import time
import urllib.request
from collections import Counter
from typing import BinaryIO, Iterable, Iterator, TextIO
from urllib.parse import urlparse

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as error:  # pragma: no cover - exercised by CLI setup
    raise SystemExit("pyarrow is required (workspace uses .tools/analytics)") from error


DEFAULT_URL = "http://65.21.203.147:48102/half_year_dataset.tar"
NEGATIVE_MEMBER = "not_bought_deploy_txs.jsonl.gz"
PUMP_PROGRAM = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"
COMPUTE_BUDGET = "ComputeBudget111111111111111111111111111111"
SYSTEM_PROGRAM = "11111111111111111111111111111111"
TOKEN_2022 = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"
TOKEN_LEGACY = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
METADATA_DISCRIMINATOR = bytes.fromhex("1b72a94ddeeb6376")
BUY_DISCRIMINATORS = {
    bytes.fromhex("66063d1201daebea"): "buy",
    bytes.fromhex("38fc74089edfcd5f"): "buy_exact_sol_in",
    bytes.fromhex("c2ab1c46684d5b2f"): "buy_exact_quote_v2",
    bytes.fromhex("b817ee6167c5d33d"): "buy_v2",
}
BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
BASE58_MAP = {char: index for index, char in enumerate(BASE58_ALPHABET)}

# A fixed schema keeps row groups consistent and uses compact integer/float types.
SCHEMA = pa.schema(
    [
        pa.field("tx_hash", pa.string(), nullable=False),
        pa.field("token_address", pa.string(), nullable=False),
        pa.field("bonding_curve_address", pa.string(), nullable=False),
        pa.field("fee_payer_address", pa.string(), nullable=False),
        pa.field("create_user_address", pa.string(), nullable=False),
        pa.field("creator_address", pa.string(), nullable=False),
        pa.field("label", pa.int8(), nullable=False),
        pa.field("block_time", pa.int64(), nullable=False),
        pa.field("slot", pa.int64(), nullable=False),
        pa.field("transaction_index", pa.int32(), nullable=False),
        pa.field("tx_version", pa.string()),
        pa.field("fee_lamports", pa.int64()),
        pa.field("compute_units", pa.int64()),
        pa.field("cost_units", pa.int64()),
        pa.field("account_count", pa.int16()),
        pa.field("static_account_count", pa.int16()),
        pa.field("loaded_account_count", pa.int16()),
        pa.field("signer_count", pa.int8()),
        pa.field("writable_count", pa.int16()),
        pa.field("lookup_account_count", pa.int16()),
        pa.field("address_table_lookup_count", pa.int8()),
        pa.field("instruction_count", pa.int16()),
        pa.field("inner_group_count", pa.int16()),
        pa.field("inner_instruction_count", pa.int16()),
        pa.field("log_count", pa.int16()),
        pa.field("program_invoke_count", pa.int16()),
        pa.field("unique_program_count", pa.int16()),
        pa.field("compute_budget_instruction_count", pa.int8()),
        pa.field("system_instruction_count", pa.int8()),
        pa.field("pump_instruction_count", pa.int8()),
        pa.field("direct_system_transfer_count", pa.int8()),
        pa.field("direct_system_transfer_lamports", pa.int64()),
        pa.field("fee_payer_pre_balance_sol", pa.float64()),
        pa.field("fee_payer_post_balance_sol", pa.float64()),
        pa.field("fee_payer_balance_delta_sol", pa.float64()),
        pa.field("fee_payer_same_tx_spend_sol", pa.float64()),
        pa.field("create_user_pre_balance_sol", pa.float64()),
        pa.field("create_user_post_balance_sol", pa.float64()),
        pa.field("create_user_balance_delta_sol", pa.float64()),
        pa.field("create_user_same_tx_spend_sol", pa.float64()),
        pa.field("creator_pre_balance_sol", pa.float64()),
        pa.field("creator_post_balance_sol", pa.float64()),
        pa.field("creator_balance_delta_sol", pa.float64()),
        pa.field("creator_same_tx_spend_sol", pa.float64()),
        pa.field("create_user_is_fee_payer", pa.int8()),
        pa.field("creator_is_create_user", pa.int8()),
        pa.field("creator_is_fee_payer", pa.int8()),
        pa.field("creator_in_account_keys", pa.int8()),
        pa.field("creator_source", pa.string()),
        pa.field("token_is_signer", pa.int8()),
        pa.field("has_dev_buy", pa.int8()),
        pa.field("dev_buy_kind", pa.string()),
        # Pump instruction arguments are decoded as Rust u64.  Negative-class
        # launchers exercise values above signed int64 even though the positive
        # cohort does not, so preserve the on-chain type here.
        pa.field("dev_buy_arg0", pa.uint64()),
        pa.field("dev_buy_arg1", pa.uint64()),
        pa.field("dev_buy_max_sol", pa.float64()),
        pa.field("dev_buy_token_amount", pa.float64()),
        pa.field("dev_buy_args_decoded", pa.int8()),
        pa.field("name", pa.string()),
        pa.field("symbol", pa.string()),
        pa.field("uri", pa.string()),
        pa.field("metadata_decoded", pa.int8()),
        pa.field("metadata_discriminator_count", pa.int8()),
        pa.field("name_length", pa.int16()),
        pa.field("symbol_length", pa.int16()),
        pa.field("uri_length", pa.int16()),
        pa.field("name_byte_length", pa.int16()),
        pa.field("symbol_byte_length", pa.int16()),
        pa.field("name_digit_share", pa.float32()),
        pa.field("symbol_digit_share", pa.float32()),
        pa.field("name_upper_share", pa.float32()),
        pa.field("symbol_upper_share", pa.float32()),
        pa.field("name_space_count", pa.int16()),
        pa.field("symbol_non_alnum_count", pa.int16()),
        pa.field("name_equals_symbol", pa.int8()),
        pa.field("uri_scheme", pa.string()),
        pa.field("uri_host", pa.string()),
        pa.field("uri_host_registered", pa.string()),
        pa.field("uri_path_depth", pa.int16()),
        pa.field("uri_query_count", pa.int16()),
        pa.field("uri_is_https", pa.int8()),
        pa.field("uri_is_ipfs", pa.int8()),
        pa.field("uri_has_raw_ip", pa.int8()),
        pa.field("create_kind", pa.string()),
        pa.field("uses_token_2022", pa.int8()),
        pa.field("uses_legacy_token", pa.int8()),
        pa.field("transaction_error", pa.int8()),
    ]
)


def _pubkey(item: object) -> str:
    return str(item.get("pubkey", "")) if isinstance(item, dict) else str(item or "")


def _safe_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _base58_decode(value: str) -> bytes:
    number = 0
    for char in value:
        number = number * 58 + BASE58_MAP[char]
    body = number.to_bytes((number.bit_length() + 7) // 8, "big") if number else b""
    return b"\0" * (len(value) - len(value.lstrip("1"))) + body


def _base58_encode(value: bytes) -> str:
    leading = len(value) - len(value.lstrip(b"\0"))
    number = int.from_bytes(value, "big")
    encoded = ""
    while number:
        number, remainder = divmod(number, 58)
        encoded = BASE58_ALPHABET[remainder] + encoded
    return "1" * leading + encoded


def _rust_strings(payload: bytes, count: int = 3) -> list[str]:
    position = 8
    values: list[str] = []
    for _ in range(count):
        if position + 4 > len(payload):
            raise ValueError("missing Rust string length")
        (size,) = struct.unpack_from("<I", payload, position)
        position += 4
        if size > 4096 or position + size > len(payload):
            raise ValueError("invalid Rust string length")
        values.append(payload[position : position + size].decode("utf-8"))
        position += size
    return values


def _metadata(logs: Iterable[str]) -> tuple[str, str, str, int, str, str, str, str]:
    """Decode Pump's CreateEvent carried in the deployment logs.

    After the three Anchor/Rust strings, every observed schema version begins
    with four pubkeys: mint, bonding curve, submitting user, and provenance
    creator.  The last two are often equal but are deliberately kept separate:
    launch services can pay/sign for a user's transaction, and the creator
    field can identify an upstream origin that is absent from account keys.
    """

    discriminator_count = 0
    for line in logs:
        if not line.startswith("Program data: "):
            continue
        try:
            payload = base64.b64decode(line.split(": ", 1)[1], validate=True)
        except (ValueError, TypeError):
            continue
        if payload[:8] != METADATA_DISCRIMINATOR:
            continue
        discriminator_count += 1
        try:
            name, symbol, uri = _rust_strings(payload)
            position = 8
            for _ in range(3):
                (size,) = struct.unpack_from("<I", payload, position)
                position += 4 + size
            addresses = [
                _base58_encode(payload[position + 32 * index : position + 32 * (index + 1)])
                for index in range(4)
            ]
            if any(not value for value in addresses):
                raise ValueError("missing CreateEvent address")
            return name, symbol, uri, discriminator_count, *addresses
        except (ValueError, struct.error, UnicodeDecodeError):
            continue
    return "", "", "", discriminator_count, "", "", "", ""


def _all_instructions(message: dict, meta: dict) -> tuple[list[dict], list[dict]]:
    outer = [item for item in message.get("instructions") or [] if isinstance(item, dict)]
    inner = [
        item
        for group in meta.get("innerInstructions") or []
        if isinstance(group, dict)
        for item in group.get("instructions") or []
        if isinstance(item, dict)
    ]
    return outer, inner


def _create_instruction(outer: list[dict], inner: list[dict]) -> dict | None:
    # The plain deployment normally has a top-level Pump instruction.  Agent
    # launchers wrap CreateV2, so fall back to the first inner Pump instruction
    # with a full create-style account vector.
    for item in (*outer, *inner):
        if item.get("programId") == PUMP_PROGRAM and len(item.get("accounts") or []) >= 14:
            return item
    return None


def _deployment_identities(
    account_keys: list[object],
    create_instruction: dict | None,
    *,
    event_token: str,
    event_user: str,
    event_creator: str,
) -> tuple[str, str, str, str, str]:
    signers = [
        _pubkey(item)
        for item in account_keys
        if isinstance(item, dict) and bool(item.get("signer"))
    ]
    fee_payer = _pubkey(account_keys[0]) if account_keys else ""
    token = event_token
    create_user = event_user
    creator = event_creator
    source = "create_event" if event_creator else ""
    if create_instruction:
        accounts = [str(value) for value in create_instruction.get("accounts") or []]
        if accounts and not token:
            token = accounts[0]
        # CreateV2 has creator at 5; legacy Create has metadata at 5 and creator
        # at 7.  Prefer the first create account (after token) that is a signer,
        # scanning from the end to avoid the mint signer itself.
        signer_set = set(signers)
        matches = [value for value in accounts[1:] if value in signer_set]
        if matches and not create_user:
            create_user = matches[-1]
        if matches and not creator:
            creator = matches[-1]
            source = "create_instruction_signer_fallback"
    if not token:
        token = next((_pubkey(item) for item in account_keys if _pubkey(item).endswith("pump")), "")
    if not create_user and signers:
        create_user = signers[0]
    if not creator and create_user:
        creator = create_user
        source = "create_user_fallback"
    if not creator and account_keys:
        creator = fee_payer
        source = "fee_payer_fallback"
    return fee_payer, create_user, creator, token, source


def _registered_host(host: str) -> str:
    # Model uses full host categorically; this coarse suffix is deliberately
    # heuristic (not a public-suffix claim) and provides useful provider sharing.
    labels = [part for part in host.split(".") if part]
    if len(labels) <= 2:
        return host
    if labels[-2:] in (["co", "uk"], ["com", "au"], ["co", "jp"]):
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def _raw_ip(host: str) -> bool:
    candidate = host.rsplit(":", 1)[0].strip("[]")
    parts = candidate.split(".")
    return len(parts) == 4 and all(part.isdigit() and 0 <= int(part) <= 255 for part in parts)


def _buy_features(instructions: Iterable[dict], logs: list[str]) -> dict[str, object]:
    log_kind = next(
        (
            line.rsplit("Instruction: ", 1)[1]
            for line in logs
            if "Program log: Instruction: Buy" in line
        ),
        "",
    )
    candidates: list[tuple[str, int, int]] = []
    for instruction in instructions:
        if instruction.get("programId") != PUMP_PROGRAM or not instruction.get("data"):
            continue
        try:
            payload = _base58_decode(str(instruction["data"]))
        except (KeyError, ValueError):
            continue
        kind = BUY_DISCRIMINATORS.get(payload[:8])
        if kind and len(payload) >= 24:
            arg0, arg1 = struct.unpack_from("<QQ", payload, 8)
            # Instruction layouts sometimes append accounts/flags after the
            # two economic u64s, while a launcher may happen to share a buy
            # discriminator prefix in a longer opaque payload.  Retain the
            # raw unsigned values but only derive economic features for values
            # that fit the meaningful Pump amount range.
            candidates.append((kind, arg0, arg1))
    if not candidates:
        return {
            "has_dev_buy": int(bool(log_kind)),
            "dev_buy_kind": log_kind.casefold(),
            "dev_buy_arg0": None,
            "dev_buy_arg1": None,
            "dev_buy_max_sol": None,
            "dev_buy_token_amount": None,
            "dev_buy_args_decoded": 0,
        }
    kind, arg0, arg1 = candidates[0]
    # Pump Buy/BuyV2: arg0 is token amount, arg1 is maximum SOL cost.  Exact
    # SOL/quote variants: arg0 is SOL/quote input and arg1 is minimum tokens.
    if kind in {"buy", "buy_v2"}:
        token_amount = float(arg0) if arg0 <= 10**18 else None
        max_sol = arg1 / 1e9 if arg1 <= 10**15 else None
    elif kind == "buy_exact_sol_in":
        token_amount = float(arg1) if arg1 <= 10**18 else None
        max_sol = arg0 / 1e9 if arg0 <= 10**15 else None
    else:  # quote token may not be SOL, so leave unit-specific SOL null
        token_amount = float(arg1) if arg1 <= 10**18 else None
        max_sol = None
    return {
        "has_dev_buy": 1,
        "dev_buy_kind": kind,
        "dev_buy_arg0": arg0,
        "dev_buy_arg1": arg1,
        "dev_buy_max_sol": max_sol,
        "dev_buy_token_amount": token_amount,
        "dev_buy_args_decoded": 1,
    }


def transaction_features(record: dict, label: int) -> dict[str, object]:
    meta = record.get("meta") or {}
    envelope = record.get("transaction") or {}
    message = envelope.get("message") or {}
    account_keys = message.get("accountKeys") or []
    logs = [str(value) for value in meta.get("logMessages") or []]
    outer, inner = _all_instructions(message, meta)
    all_instructions = outer + inner
    create_instruction = _create_instruction(outer, inner)
    (
        name,
        symbol,
        uri,
        metadata_discriminator_count,
        event_token,
        event_bonding_curve,
        event_user,
        event_creator,
    ) = _metadata(logs)
    fee_payer, create_user, creator, token, creator_source = _deployment_identities(
        account_keys,
        create_instruction,
        event_token=event_token,
        event_user=event_user,
        event_creator=event_creator,
    )

    signatures = envelope.get("signatures") or [""]
    tx_hash = str(signatures[0]) if signatures else ""
    signer_positions = [
        index
        for index, item in enumerate(account_keys)
        if isinstance(item, dict) and bool(item.get("signer"))
    ]
    writable_count = sum(
        bool(item.get("writable")) for item in account_keys if isinstance(item, dict)
    )
    loaded_count = sum(
        isinstance(item, dict) and item.get("source") == "lookupTable" for item in account_keys
    )
    lookups = message.get("addressTableLookups") or []
    lookup_accounts = sum(
        len(item.get("writableIndexes") or []) + len(item.get("readonlyIndexes") or [])
        for item in lookups
        if isinstance(item, dict)
    )
    static_count = len(account_keys) - loaded_count
    pre = meta.get("preBalances") or []
    post = meta.get("postBalances") or []
    key_strings = [_pubkey(item) for item in account_keys]

    def balances(address: str) -> tuple[float | None, float | None, float | None, float | None]:
        index = key_strings.index(address) if address in key_strings else None
        before = _safe_int(pre[index]) if index is not None and index < len(pre) else None
        after = _safe_int(post[index]) if index is not None and index < len(post) else None
        before_sol = None if before is None else before / 1e9
        after_sol = None if after is None else after / 1e9
        delta_sol = None if before is None or after is None else (after - before) / 1e9
        spend_sol = None if delta_sol is None else max(-delta_sol, 0.0)
        return before_sol, after_sol, delta_sol, spend_sol

    fee_payer_balance = balances(fee_payer)
    create_user_balance = balances(create_user)
    creator_balance = balances(creator)

    direct_transfer_count = 0
    direct_transfer_lamports = 0
    for item in outer:
        parsed = item.get("parsed")
        if not isinstance(parsed, dict) or item.get("programId") != SYSTEM_PROGRAM:
            continue
        info = parsed.get("info") or {}
        if parsed.get("type") == "transfer" and str(info.get("source", "")) == create_user:
            lamports = _safe_int(info.get("lamports")) or 0
            direct_transfer_count += 1
            direct_transfer_lamports += lamports

    parsed_uri = urlparse(uri)
    host = (parsed_uri.hostname or parsed_uri.netloc or "").casefold()
    name_chars = max(len(name), 1)
    symbol_chars = max(len(symbol), 1)
    program_ids = [str(item.get("programId", "")) for item in all_instructions]
    create_kinds = [
        line.rsplit("Instruction: ", 1)[1]
        for line in logs
        if "Program log: Instruction: Create" in line
        and "CreateIdempot" not in line
        and "CreateAccount" not in line
    ]
    buy = _buy_features(all_instructions, logs)
    row = {
        "tx_hash": tx_hash,
        "token_address": token,
        "bonding_curve_address": event_bonding_curve,
        "fee_payer_address": fee_payer,
        "create_user_address": create_user,
        "creator_address": creator,
        "label": int(label),
        "block_time": int(record.get("blockTime") or 0),
        "slot": int(record.get("slot") or 0),
        "transaction_index": int(record.get("transactionIndex", -1)),
        "tx_version": str(record.get("version")) if record.get("version") is not None else None,
        "fee_lamports": _safe_int(meta.get("fee")),
        "compute_units": _safe_int(meta.get("computeUnitsConsumed")),
        "cost_units": _safe_int(meta.get("costUnits")),
        "account_count": len(account_keys),
        "static_account_count": static_count,
        "loaded_account_count": int(loaded_count),
        "signer_count": len(signer_positions),
        "writable_count": int(writable_count),
        "lookup_account_count": int(lookup_accounts),
        "address_table_lookup_count": len(lookups),
        "instruction_count": len(outer),
        "inner_group_count": len(meta.get("innerInstructions") or []),
        "inner_instruction_count": len(inner),
        "log_count": len(logs),
        "program_invoke_count": sum(" invoke [" in line and line.startswith("Program ") for line in logs),
        "unique_program_count": len({value for value in program_ids if value}),
        "compute_budget_instruction_count": program_ids.count(COMPUTE_BUDGET),
        "system_instruction_count": program_ids.count(SYSTEM_PROGRAM),
        "pump_instruction_count": program_ids.count(PUMP_PROGRAM),
        "direct_system_transfer_count": direct_transfer_count,
        "direct_system_transfer_lamports": direct_transfer_lamports,
        "fee_payer_pre_balance_sol": fee_payer_balance[0],
        "fee_payer_post_balance_sol": fee_payer_balance[1],
        "fee_payer_balance_delta_sol": fee_payer_balance[2],
        "fee_payer_same_tx_spend_sol": fee_payer_balance[3],
        "create_user_pre_balance_sol": create_user_balance[0],
        "create_user_post_balance_sol": create_user_balance[1],
        "create_user_balance_delta_sol": create_user_balance[2],
        "create_user_same_tx_spend_sol": create_user_balance[3],
        "creator_pre_balance_sol": creator_balance[0],
        "creator_post_balance_sol": creator_balance[1],
        "creator_balance_delta_sol": creator_balance[2],
        "creator_same_tx_spend_sol": creator_balance[3],
        "create_user_is_fee_payer": int(bool(create_user) and create_user == fee_payer),
        "creator_is_create_user": int(bool(creator) and creator == create_user),
        "creator_is_fee_payer": int(bool(creator) and creator == fee_payer),
        "creator_in_account_keys": int(bool(creator) and creator in key_strings),
        "creator_source": creator_source,
        "token_is_signer": int(token in {key_strings[index] for index in signer_positions}),
        **buy,
        "name": name,
        "symbol": symbol,
        "uri": uri,
        "metadata_decoded": int(bool(name or symbol or uri)),
        "metadata_discriminator_count": metadata_discriminator_count,
        "name_length": len(name),
        "symbol_length": len(symbol),
        "uri_length": len(uri),
        "name_byte_length": len(name.encode("utf-8")),
        "symbol_byte_length": len(symbol.encode("utf-8")),
        "name_digit_share": sum(char.isdigit() for char in name) / name_chars,
        "symbol_digit_share": sum(char.isdigit() for char in symbol) / symbol_chars,
        "name_upper_share": sum(char.isupper() for char in name) / name_chars,
        "symbol_upper_share": sum(char.isupper() for char in symbol) / symbol_chars,
        "name_space_count": sum(char.isspace() for char in name),
        "symbol_non_alnum_count": sum(not char.isalnum() for char in symbol),
        "name_equals_symbol": int(bool(name) and name.casefold() == symbol.casefold()),
        "uri_scheme": parsed_uri.scheme.casefold(),
        "uri_host": host,
        "uri_host_registered": _registered_host(host),
        "uri_path_depth": sum(bool(part) for part in parsed_uri.path.split("/")),
        "uri_query_count": 0 if not parsed_uri.query else len(parsed_uri.query.split("&")),
        "uri_is_https": int(parsed_uri.scheme.casefold() == "https"),
        "uri_is_ipfs": int("ipfs" in uri.casefold()),
        "uri_has_raw_ip": int(_raw_ip(host)),
        "create_kind": create_kinds[0].casefold() if create_kinds else "",
        "uses_token_2022": int(TOKEN_2022 in key_strings or TOKEN_2022 in program_ids),
        "uses_legacy_token": int(TOKEN_LEGACY in key_strings or TOKEN_LEGACY in program_ids),
        "transaction_error": int(meta.get("err") is not None),
    }
    return row


def iter_jsonl(source: TextIO, max_rows: int | None = None) -> Iterator[dict]:
    for line_number, line in enumerate(source, start=1):
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON at input line {line_number}") from error
        if max_rows is not None and line_number >= max_rows:
            return


def write_features(
    records: Iterable[dict],
    output: pathlib.Path,
    *,
    label: int,
    batch_rows: int,
    max_rows: int | None = None,
) -> dict[str, object]:
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".part")
    counts: Counter[str] = Counter()
    rows: list[dict[str, object]] = []
    writer: pq.ParquetWriter | None = None
    started = time.monotonic()
    try:
        writer = pq.ParquetWriter(
            partial,
            SCHEMA,
            compression="zstd",
            compression_level=3,
            use_dictionary=True,
            write_statistics=True,
        )
        for record in records:
            row = transaction_features(record, label)
            rows.append(row)
            counts["rows"] += 1
            counts["metadata_decoded"] += row["metadata_decoded"]
            counts["has_dev_buy"] += row["has_dev_buy"]
            counts["dev_buy_args_decoded"] += row["dev_buy_args_decoded"]
            counts["missing_token"] += not bool(row["token_address"])
            counts["missing_bonding_curve"] += not bool(row["bonding_curve_address"])
            counts["missing_fee_payer"] += not bool(row["fee_payer_address"])
            counts["missing_create_user"] += not bool(row["create_user_address"])
            counts["missing_creator"] += not bool(row["creator_address"])
            counts["creator_differs_from_user"] += not bool(row["creator_is_create_user"])
            counts["create_user_differs_from_fee_payer"] += not bool(
                row["create_user_is_fee_payer"]
            )
            if len(rows) >= batch_rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), row_group_size=batch_rows)
                rows.clear()
                elapsed = max(time.monotonic() - started, 1e-9)
                print(
                    f"features {output.name}: {counts['rows']:,} rows "
                    f"({counts['rows'] / elapsed:,.0f} rows/s)",
                    flush=True,
                )
            if max_rows is not None and counts["rows"] >= max_rows:
                break
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), row_group_size=batch_rows)
            rows.clear()
        writer.close()
        writer = None
        partial.replace(output)
    finally:
        if writer is not None:
            writer.close()
    elapsed = max(time.monotonic() - started, 1e-9)
    summary: dict[str, object] = dict(counts)
    summary.update(
        {
            "label": label,
            "output": str(output),
            "output_bytes": output.stat().st_size,
            "elapsed_seconds": elapsed,
            "rows_per_second": counts["rows"] / elapsed,
        }
    )
    return summary


def _local_gzip_records(path: pathlib.Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        yield from iter_jsonl(source)


def _remote_negative_records(url: str) -> Iterator[dict]:
    request = urllib.request.Request(url, headers={"User-Agent": "codex-intrinsic-features/1"})
    with urllib.request.urlopen(request, timeout=180) as response:
        with tarfile.open(fileobj=response, mode="r|") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                name = pathlib.PurePosixPath(member.name).name
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(f"could not open tar member {member.name}")
                if name != NEGATIVE_MEMBER:
                    print(f"scan through {name}: {member.size:,} bytes", flush=True)
                    while source.read(8 * 1024 * 1024):
                        pass
                    continue
                print(f"stream-extract {name}: {member.size:,} gzip bytes", flush=True)
                with gzip.GzipFile(fileobj=source, mode="rb") as decompressed:
                    with contextlib.closing(
                        __import__("io").TextIOWrapper(decompressed, encoding="utf-8")
                    ) as text:
                        yield from iter_jsonl(text)
                return
    raise FileNotFoundError(f"tar did not contain {NEGATIVE_MEMBER}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--positive-gzip", type=pathlib.Path, default=pathlib.Path("data/core/bought_deploy_txs.jsonl.gz"))
    parser.add_argument("--negative-source", choices=("none", "partial", "remote"), default="none")
    parser.add_argument("--negative-partial", type=pathlib.Path, default=pathlib.Path("data/core/not_bought_deploy_txs.jsonl.gz.part"))
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("data/features"))
    parser.add_argument("--batch-rows", type=int, default=50_000)
    parser.add_argument("--max-positive-rows", type=int)
    parser.add_argument("--max-negative-rows", type=int)
    parser.add_argument("--skip-positive", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_rows < 1:
        raise SystemExit("--batch-rows must be positive")
    summaries: dict[str, object] = {
        "feature_boundary": "deployment transaction only",
        "source_note": "independent rewrite after Ivan Zero-block DNA public notebook review",
        "schema_columns": len(SCHEMA),
    }
    if not args.skip_positive:
        summaries["positive"] = write_features(
            _local_gzip_records(args.positive_gzip),
            args.output_dir / "positive_intrinsic.parquet",
            label=1,
            batch_rows=args.batch_rows,
            max_rows=args.max_positive_rows,
        )
    if args.negative_source == "partial":
        records = _local_gzip_records(args.negative_partial)
    elif args.negative_source == "remote":
        records = _remote_negative_records(args.url)
    else:
        records = None
    if records is not None:
        summaries["negative"] = write_features(
            records,
            args.output_dir / "negative_intrinsic.parquet",
            label=0,
            batch_rows=args.batch_rows,
            max_rows=args.max_negative_rows,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "intrinsic_manifest.json"
    partial_manifest = manifest.with_name(manifest.name + ".part")
    partial_manifest.write_text(json.dumps(summaries, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(partial_manifest, manifest)
    print(json.dumps(summaries, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
