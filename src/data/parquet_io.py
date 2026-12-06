"""Atomic Parquet persistence with schema validation and one-generation backup."""

import os
import shutil
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from src.utils.logger import logger


def _backup_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".bak")


def _check_columns(columns: Sequence[str], required: Sequence[str], path: Path) -> None:
    missing = [c for c in required if c not in columns]
    if missing:
        raise ValueError(f"Schema validation failed for {path.name}: missing columns {missing}")


def write_parquet_atomic(df: pl.DataFrame, path: Path, required_columns: Sequence[str]) -> None:
    """Write df to path via tmp file + os.replace, keeping the previous file as `.bak`.

    The schema is validated before anything on disk changes, and the tmp file is
    re-read before it replaces the live file.
    """
    _check_columns(df.columns, required_columns, path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        df.write_parquet(tmp, compression="snappy")
        _check_columns(list(pl.read_parquet_schema(tmp)), required_columns, path)
        if path.exists():
            shutil.copy2(path, _backup_path(path))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _read_valid(path: Path, required: Sequence[str]) -> pl.DataFrame:
    _check_columns(list(pl.read_parquet_schema(path)), required, path)
    return pl.read_parquet(path)


def read_parquet_safe(path: Path, required_columns: Sequence[str]) -> pl.DataFrame:
    """Read path, falling back to its backup if unreadable or schema-invalid.

    A missing file yields an empty frame; an unusable file with no usable backup raises.
    """
    backup = _backup_path(path)
    if not path.exists() and not backup.exists():
        return pl.DataFrame()
    for candidate in (path, backup):
        if not candidate.exists():
            continue
        try:
            df = _read_valid(candidate, required_columns)
        except Exception as exc:
            logger.error(f"Cannot use {candidate}: {exc}")
            continue
        if candidate is backup:
            logger.warning(f"Recovered {path.name} from backup.")
        return df
    raise RuntimeError(f"{path} and its backup are both missing or corrupted.")
