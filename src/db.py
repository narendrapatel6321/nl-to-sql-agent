"""Read-only database engine layer for DuckDB and SQLite."""
from __future__ import annotations

import atexit
import errno
import hashlib
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Literal

import duckdb

from src.config import Settings, get_settings

Dialect = Literal["duckdb", "sqlite"]

SQLITE_SUFFIXES = frozenset({".sqlite", ".sqlite3", ".db"})
SQLITE_SYSTEM_TABLES = frozenset({
    "sqlite_master",
    "sqlite_schema",
    "sqlite_temp_master",
    "sqlite_temp_schema",
})
SQLITE_BLOCKED_FUNCTIONS = frozenset({
    "load_extension",
    "readfile",
    "writefile",
    "fts3_tokenizer",
    "edit",
    "sqlar_compress",
    "sqlar_uncompress",
})
_SQLITE_READONLY_PRAGMAS = frozenset({
    "table_info",
    "table_xinfo",
    "foreign_key_list",
    "index_list",
    "index_info",
})
_SQLITE_RECURSIVE = getattr(sqlite3, "SQLITE_RECURSIVE", 33)
_SQLITE_PROGRESS_INTERVAL = 10_000
_EXPORT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_DUCKDB_TEMP_DIR: Path | None = None
_DUCKDB_TEMP_LOCK = threading.Lock()
_SAFE_DUCKDB_TYPES = frozenset({
    "BOOLEAN", "TINYINT", "SMALLINT", "INTEGER", "INT", "BIGINT", "HUGEINT",
    "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT",
    "FLOAT", "DOUBLE", "VARCHAR", "TEXT", "BLOB", "DATE", "TIME",
    "TIMESTAMP", "TIMESTAMPTZ", "INTERVAL", "UUID",
})


class ExportError(ValueError):
    def __init__(self, message: str, error_type: str = "EXPORT_FAILED"):
        super().__init__(message)
        self.error_type = error_type


def detect_dialect(path: Path | None = None, dialect: str | None = None) -> Dialect:
    if dialect is not None:
        normalized = dialect.lower()
        if normalized not in ("duckdb", "sqlite"):
            raise ValueError(f"Unsupported dialect: {dialect!r} (expected 'duckdb' or 'sqlite')")
        return normalized  # type: ignore[return-value]
    if path is None:
        path = get_settings().db_file
    return "sqlite" if Path(path).suffix.lower() in SQLITE_SUFFIXES else "duckdb"


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _cleanup_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _duckdb_temp_dir() -> Path:
    """Per-process dedicated spill folder (mode 0700) inside the system temp directory.
    DuckDB still permits file access inside its temp_directory, so this folder
    holds nothing else and avoids writing `.tmp` into read-only DB directories."""
    global _DUCKDB_TEMP_DIR
    with _DUCKDB_TEMP_LOCK:
        if _DUCKDB_TEMP_DIR is None or not _DUCKDB_TEMP_DIR.exists():
            tmp = Path(tempfile.mkdtemp(prefix="nl2sql_tmp_"))
            os.chmod(tmp, 0o700)
            atexit.register(_cleanup_dir, tmp)
            _DUCKDB_TEMP_DIR = tmp
        return _DUCKDB_TEMP_DIR


def sanitize_sample_value(value: str, max_chars: int = 80) -> str:
    cleaned = _CONTROL_CHARS_RE.sub("", value)
    return cleaned[:max_chars]


def connect_readonly(
    path: Path | None = None, settings: Settings | None = None
) -> duckdb.DuckDBPyConnection:
    s = settings or get_settings()
    resolved = Path(path or s.db_file).resolve()
    con = duckdb.connect(
        str(resolved),
        read_only=True,
        config={
            "enable_external_access": False,
            "autoload_known_extensions": False,
            "autoinstall_known_extensions": False,
            "allow_community_extensions": False,
            "memory_limit": s.db_memory_limit,
            "threads": s.db_threads,
            "temp_directory": str(_duckdb_temp_dir()),
            "max_temp_directory_size": s.db_max_temp_size,
        },
    )
    con.execute("SET lock_configuration = true")  # must be last
    return con


def _sqlite_authorizer(*, allow_system_tables: bool = False):
    def authorize(action: int, arg1: str | None, arg2: str | None, db: str | None, src: str | None) -> int:
        if action in (sqlite3.SQLITE_SELECT, _SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            if not allow_system_tables and (arg1 or "").lower() in SQLITE_SYSTEM_TABLES:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            if (arg2 or "").lower() in SQLITE_BLOCKED_FUNCTIONS:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if allow_system_tables and action == sqlite3.SQLITE_PRAGMA:
            if (arg1 or "").lower() in _SQLITE_READONLY_PRAGMAS:
                return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return authorize


def connect_sqlite_readonly(
    path: Path | None = None,
    settings: Settings | None = None,
    *,
    allow_system_tables: bool = False,
) -> sqlite3.Connection:
    s = settings or get_settings()
    resolved = Path(path or s.db_file).resolve()
    uri = resolved.as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    # Must be executed before attaching the authorizer, which denies PRAGMA.
    con.execute("PRAGMA query_only = ON")
    con.set_authorizer(_sqlite_authorizer(allow_system_tables=allow_system_tables))
    return con


def list_tables(con: duckdb.DuckDBPyConnection | sqlite3.Connection, dialect: Dialect = "duckdb") -> frozenset[str]:
    if dialect == "sqlite" or isinstance(con, sqlite3.Connection):
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    else:
        rows = con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall()
    return frozenset(r[0].lower() for r in rows)


def _run_duckdb_query(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    timeout_s: float,
    max_rows: int,
) -> tuple[list[str], list[tuple], bool]:
    timed_out = threading.Event()

    def interrupt() -> None:
        timed_out.set()
        con.interrupt()

    timer = threading.Timer(timeout_s, interrupt)
    timer.start()
    try:
        cur = con.execute(sql)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(max_rows + 1) if columns else []
    except duckdb.InterruptException as e:
        if timed_out.is_set():
            raise TimeoutError(f"Query exceeded {timeout_s}s") from e
        raise
    finally:
        timer.cancel()
        timer.join()
    return columns, rows[:max_rows], len(rows) > max_rows


def _run_sqlite_query(
    con: sqlite3.Connection,
    sql: str,
    timeout_s: float,
    max_rows: int,
) -> tuple[list[str], list[tuple], bool]:
    deadline = time.monotonic() + timeout_s
    timed_out = False

    def handler() -> int:
        nonlocal timed_out
        if time.monotonic() >= deadline:
            timed_out = True
            return 1
        return 0

    con.set_progress_handler(handler, _SQLITE_PROGRESS_INTERVAL)
    try:
        cur = con.execute(sql)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(max_rows + 1) if columns else []
    except sqlite3.OperationalError as e:
        if timed_out and "interrupted" in str(e).lower():
            raise TimeoutError(f"Query exceeded {timeout_s}s") from e
        raise
    finally:
        con.set_progress_handler(None, 0)
    return columns, rows[:max_rows], len(rows) > max_rows


def run_query(
    con: duckdb.DuckDBPyConnection | sqlite3.Connection,
    sql: str,
    timeout_s: float | None = None,
    max_rows: int | None = None,
) -> tuple[list[str], list[tuple], bool]:
    """Return (columns, rows, truncated). One query per connection at a time.

    DuckDB timeouts use con.interrupt() (best-effort at engine checkpoints).
    SQLite timeouts use set_progress_handler() (checked periodically by the VM)."""
    s = get_settings()
    timeout_s = s.query_timeout_s if timeout_s is None else timeout_s
    max_rows = s.max_rows if max_rows is None else max_rows
    if isinstance(con, sqlite3.Connection):
        return _run_sqlite_query(con, sql, timeout_s, max_rows)
    return _run_duckdb_query(con, sql, timeout_s, max_rows)


def execute_readonly(
    sql: str,
    db_path: Path | None = None,
    timeout_s: float | None = None,
    max_rows: int | None = None,
    dialect: str | None = None,
    settings: Settings | None = None,
) -> tuple[list[str], list[tuple], bool]:
    resolved_dialect = detect_dialect(db_path, dialect)
    con = (
        connect_sqlite_readonly(db_path, settings=settings)
        if resolved_dialect == "sqlite"
        else connect_readonly(db_path, settings=settings)
    )
    try:
        return run_query(con, sql, timeout_s=timeout_s, max_rows=max_rows)
    finally:
        con.close()


def _estimate_value_bytes(val: Any) -> int:
    if val is None:
        return 1
    if isinstance(val, str):
        return len(val.encode("utf-8"))
    if isinstance(val, (bytes, bytearray, memoryview)):
        return len(val)
    if isinstance(val, (int, float, bool)):
        return 8
    return len(str(val).encode("utf-8"))


def _infer_col_types(
    description: Any,
    first_batch: list[tuple],
    dialect: Dialect,
) -> list[str]:
    n_cols = len(description)
    if dialect == "duckdb":
        types: list[str] = []
        for desc in description:
            raw = str(desc[1]).upper() if len(desc) > 1 and desc[1] is not None else ""
            if raw in _SAFE_DUCKDB_TYPES:
                types.append(raw)
            else:
                types.append("")
        if all(types):
            return types
    else:
        types = [""] * n_cols

    for idx in range(n_cols):
        if types[idx]:
            continue
        seen: set[str] = set()
        for row in first_batch:
            v = row[idx]
            if v is None:
                continue
            if isinstance(v, bool):
                seen.add("BOOLEAN")
            elif isinstance(v, int):
                seen.add("BIGINT")
            elif isinstance(v, float):
                seen.add("DOUBLE")
            elif isinstance(v, (bytes, bytearray, memoryview)):
                seen.add("BLOB")
            elif isinstance(v, str):
                seen.add("VARCHAR")
            else:
                seen.add("VARCHAR")
        if len(seen) == 1:
            types[idx] = next(iter(seen))
        elif seen == {"BIGINT", "DOUBLE"}:
            types[idx] = "DOUBLE"
        else:
            types[idx] = "VARCHAR"
    return types


def _coerce_row_for_types(row: tuple, col_types: list[str]) -> list[Any]:
    out: list[Any] = []
    for val, ctype in zip(row, col_types):
        if val is None:
            out.append(None)
        elif ctype == "VARCHAR" and not isinstance(val, str):
            out.append(str(val))
        elif ctype == "DOUBLE" and isinstance(val, int) and not isinstance(val, bool):
            out.append(float(val))
        elif ctype == "BLOB" and isinstance(val, (bytearray, memoryview)):
            out.append(bytes(val))
        else:
            out.append(val)
    return out


def _insert_batch(
    writer: duckdb.DuckDBPyConnection,
    columns: list[str],
    col_types: list[str],
    batch: list[tuple],
    deadline: float,
    timeout_s: float,
) -> None:
    if not batch:
        return
    quoted_cols = ", ".join(quote_ident(c) for c in columns)
    row_ph = "(" + ", ".join("?" for _ in columns) + ")"
    sub_size = max(1, min(500, 10_000 // max(1, len(columns))))
    for start in range(0, len(batch), sub_size):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Export exceeded {timeout_s}s")
        chunk = batch[start : start + sub_size]
        params: list[Any] = []
        for row in chunk:
            params.extend(_coerce_row_for_types(row, col_types))
        values_sql = ", ".join(row_ph for _ in chunk)
        timed_out = threading.Event()

        def _interrupt() -> None:
            timed_out.set()
            writer.interrupt()

        timer = threading.Timer(remaining, _interrupt)
        timer.start()
        try:
            writer.execute(f"INSERT INTO _export ({quoted_cols}) VALUES {values_sql}", params)
        except duckdb.InterruptException as e:
            if timed_out.is_set():
                raise TimeoutError(f"Export exceeded {timeout_s}s") from e
            raise
        finally:
            timer.cancel()
            timer.join()


def _create_export_writer(
    writer_tmp: Path,
    max_temp_size: str,
) -> duckdb.DuckDBPyConnection:
    writer_db = writer_tmp / "stage.duckdb"
    return duckdb.connect(
        str(writer_db),
        config={
            "memory_limit": "256MB",
            "threads": 1,
            "temp_directory": str(writer_tmp),
            "max_temp_directory_size": max_temp_size,
            "autoload_known_extensions": False,
            "autoinstall_known_extensions": False,
            "allow_community_extensions": False,
        },
    )


def _create_staging_table(
    writer: duckdb.DuckDBPyConnection,
    columns: list[str],
    col_types: list[str],
) -> None:
    col_defs = ", ".join(f"{quote_ident(c)} {t}" for c, t in zip(columns, col_types))
    writer.execute(f"CREATE TABLE _export ({col_defs})")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65_536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def export_sql_to_parquet_file(
    sql: str,
    export_root: Path,
    export_name: str,
    *,
    db_path: Path | None = None,
    dialect: str | None = None,
    settings: Settings | None = None,
    max_rows: int = 500_000,
    max_bytes: int = 104_857_600,
    max_uncompressed_bytes: int = 536_870_912,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Stream validated read-only SQL results into a bounded Parquet file under `export_root`."""
    if not isinstance(export_name, str) or not _EXPORT_NAME_RE.fullmatch(export_name):
        raise ExportError(
            "export_name must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$",
            error_type="INVALID_EXPORT_NAME",
        )
    if max_rows < 1 or max_bytes < 1 or max_uncompressed_bytes < 1 or timeout_s <= 0:
        raise ExportError(
            "Export bounds must be positive numbers",
            error_type="INVALID_ARGUMENT",
        )

    s = settings or get_settings()
    root = Path(export_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise ExportError("EXPORT_ROOT is not a directory", error_type="EXPORT_FAILED")

    dest_path = root / f"{export_name}.parquet"
    if dest_path.parent != root:
        raise ExportError("Export path escapes EXPORT_ROOT", error_type="INVALID_EXPORT_NAME")
    if os.path.islink(dest_path):
        raise ExportError(
            f"Refusing to overwrite existing symlink: {dest_path.name}",
            error_type="EXPORT_EXISTS",
        )
    if os.path.lexists(dest_path):
        raise ExportError(
            f"Export already exists: {dest_path.name}",
            error_type="EXPORT_EXISTS",
        )

    deadline = time.monotonic() + timeout_s
    resolved_dialect = detect_dialect(db_path, dialect)
    fd, tmp_name = tempfile.mkstemp(dir=root, prefix=f".{export_name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    writer_tmp = Path(tempfile.mkdtemp(prefix="nl2sql_export_tmp_"))
    os.chmod(writer_tmp, 0o700)

    src_con: duckdb.DuckDBPyConnection | sqlite3.Connection | None = None
    writer: duckdb.DuckDBPyConnection | None = None
    committed = False
    timed_out_flag = threading.Event()
    timer: threading.Timer | None = None

    try:
        if resolved_dialect == "sqlite":
            src_con = connect_sqlite_readonly(db_path, settings=s)

            def _progress() -> int:
                if time.monotonic() >= deadline:
                    timed_out_flag.set()
                    return 1
                return 0

            src_con.set_progress_handler(_progress, _SQLITE_PROGRESS_INTERVAL)
            try:
                cur = src_con.execute(sql)
            except sqlite3.OperationalError as e:
                if timed_out_flag.is_set() and "interrupted" in str(e).lower():
                    raise TimeoutError(f"Export exceeded {timeout_s}s") from e
                raise
        else:
            src_con = connect_readonly(db_path, settings=s)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Export exceeded {timeout_s}s")

            def _interrupt_src() -> None:
                timed_out_flag.set()
                if src_con is not None:
                    src_con.interrupt()

            timer = threading.Timer(remaining, _interrupt_src)
            timer.start()
            try:
                cur = src_con.execute(sql)
            except duckdb.InterruptException as e:
                if timed_out_flag.is_set():
                    raise TimeoutError(f"Export exceeded {timeout_s}s") from e
                raise

        description = cur.description
        if not description:
            raise ExportError("Query returned no columns", error_type="NO_COLUMNS")
        columns = [d[0] for d in description]
        col_types: list[str] | None = None

        row_count = 0
        uncompressed_bytes = 0
        chunk_size = 10_000 if max_uncompressed_bytes >= 1_048_576 else 100

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Export exceeded {timeout_s}s")
            try:
                fetched = cur.fetchmany(chunk_size)
            except sqlite3.OperationalError as e:
                if timed_out_flag.is_set() and "interrupted" in str(e).lower():
                    raise TimeoutError(f"Export exceeded {timeout_s}s") from e
                raise
            except duckdb.InterruptException as e:
                if timed_out_flag.is_set():
                    raise TimeoutError(f"Export exceeded {timeout_s}s") from e
                raise
            if not fetched:
                break

            batch: list[tuple] = []
            for row in fetched:
                if row_count + 1 > max_rows:
                    raise ExportError(
                        f"Export exceeds max_rows ({max_rows})",
                        error_type="OUTPUT_TOO_LARGE",
                    )
                row_bytes = sum(_estimate_value_bytes(v) for v in row)
                if uncompressed_bytes + row_bytes > max_uncompressed_bytes:
                    raise ExportError(
                        f"Export exceeds max_uncompressed_bytes ({max_uncompressed_bytes})",
                        error_type="OUTPUT_TOO_LARGE",
                    )
                row_count += 1
                uncompressed_bytes += row_bytes
                batch.append(row)

            if writer is None:
                writer = _create_export_writer(writer_tmp, s.db_max_temp_size)
                col_types = _infer_col_types(description, batch, resolved_dialect)
                _create_staging_table(writer, columns, col_types)
            assert col_types is not None
            _insert_batch(writer, columns, col_types, batch, deadline, timeout_s)

        if timer is not None:
            timer.cancel()
            timer.join()
            timer = None
        if isinstance(src_con, sqlite3.Connection):
            src_con.set_progress_handler(None, 0)

        if writer is None:
            writer = _create_export_writer(writer_tmp, s.db_max_temp_size)
            col_types = _infer_col_types(description, [], resolved_dialect)
            _create_staging_table(writer, columns, col_types)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Export exceeded {timeout_s}s")

        escaped_tmp = str(tmp_path).replace("'", "''")
        copy_timed_out = threading.Event()

        def _interrupt_copy() -> None:
            copy_timed_out.set()
            if writer is not None:
                writer.interrupt()

        copy_timer = threading.Timer(remaining, _interrupt_copy)
        copy_timer.start()
        try:
            writer.execute(f"COPY _export TO '{escaped_tmp}' (FORMAT PARQUET)")
        except duckdb.InterruptException as e:
            if copy_timed_out.is_set():
                raise TimeoutError(f"Export exceeded {timeout_s}s") from e
            raise
        finally:
            copy_timer.cancel()
            copy_timer.join()

        writer.close()
        writer = None

        if time.monotonic() >= deadline:
            raise TimeoutError(f"Export exceeded {timeout_s}s")

        size_bytes = tmp_path.stat().st_size
        if size_bytes > max_bytes:
            raise ExportError(
                f"Parquet file size ({size_bytes}) exceeds max_bytes ({max_bytes})",
                error_type="OUTPUT_TOO_LARGE",
            )

        sha256_hex = _sha256_file(tmp_path)

        if os.path.lexists(dest_path):
            raise ExportError(
                f"Export already exists: {dest_path.name}",
                error_type="EXPORT_EXISTS",
            )
        try:
            os.link(tmp_path, dest_path)
            tmp_path.unlink(missing_ok=True)
        except FileExistsError as e:
            raise ExportError(
                f"Export already exists: {dest_path.name}",
                error_type="EXPORT_EXISTS",
            ) from e
        except OSError as e:
            if e.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV, errno.EPERM):
                raise
            if os.path.lexists(dest_path):
                raise ExportError(
                    f"Export already exists: {dest_path.name}",
                    error_type="EXPORT_EXISTS",
                ) from e
            os.replace(tmp_path, dest_path)

        committed = True
        return {
            "export_name": export_name,
            "file_name": dest_path.name,
            "path": str(dest_path),
            "columns": columns,
            "row_count": row_count,
            "size_bytes": size_bytes,
            "uncompressed_bytes": uncompressed_bytes,
            "sha256": sha256_hex,
            "truncated": False,
        }
    finally:
        if timer is not None:
            timer.cancel()
            timer.join()
        if writer is not None:
            writer.close()
        if src_con is not None:
            if isinstance(src_con, sqlite3.Connection):
                src_con.set_progress_handler(None, 0)
            src_con.close()
        _cleanup_dir(writer_tmp)
        if not committed:
            tmp_path.unlink(missing_ok=True)


def _is_text_type(col_type: str, dialect: Dialect) -> bool:
    t = (col_type or "").upper()
    if dialect == "sqlite" and not t:
        return True
    return any(tok in t for tok in ("CHAR", "TEXT", "CLOB", "STRING", "VARCHAR"))


def _sample_column_values(
    con: duckdb.DuckDBPyConnection | sqlite3.Connection,
    table: str,
    column: str,
    limit: int,
) -> list[str]:
    qt, qc = quote_ident(table), quote_ident(column)
    sql = f"SELECT DISTINCT {qc} FROM {qt} WHERE {qc} IS NOT NULL LIMIT {int(limit)}"
    try:
        _, rows, _ = run_query(con, sql, timeout_s=2.0, max_rows=limit)
    except Exception:
        return []
    out: list[str] = []
    for (v,) in rows:
        if isinstance(v, str):
            cleaned = sanitize_sample_value(v, max_chars=80)
            if cleaned:
                out.append(cleaned)
    return out


def _inspect_duckdb(
    db_path: Path | None,
    sample_values: bool,
    sample_limit: int,
    settings: Settings | None = None,
) -> dict:
    con = connect_readonly(db_path, settings=settings)
    try:
        col_rows = con.execute(
            """SELECT table_name, column_name, data_type
               FROM information_schema.columns
               WHERE table_schema = 'main'
               ORDER BY table_name, ordinal_position"""
        ).fetchall()
        tables_map: dict[str, dict] = {}
        for tname, cname, dtype in col_rows:
            entry = tables_map.setdefault(
                tname, {"name": tname, "columns": [], "primary_key": [], "foreign_keys": []}
            )
            entry["columns"].append({"name": cname, "type": dtype, "pk": False})

        try:
            constraints = con.execute(
                """SELECT table_name, constraint_type, constraint_column_names, constraint_text
                   FROM duckdb_constraints()
                   WHERE schema_name = 'main'"""
            ).fetchall()
            for tname, ctype, ccols, ctext in constraints:
                if tname not in tables_map:
                    continue
                if ctype == "PRIMARY KEY" and ccols:
                    tables_map[tname]["primary_key"] = list(ccols)
                    pk_set = set(ccols)
                    for col in tables_map[tname]["columns"]:
                        if col["name"] in pk_set:
                            col["pk"] = True
                elif ctype == "FOREIGN KEY" and ctext:
                    tables_map[tname]["foreign_keys"].append({"definition": str(ctext)})
        except Exception:
            pass

        if sample_values:
            for entry in tables_map.values():
                for col in entry["columns"]:
                    if _is_text_type(col["type"], "duckdb"):
                        samples = _sample_column_values(con, entry["name"], col["name"], sample_limit)
                        if samples:
                            col["samples"] = samples
    finally:
        con.close()
    return {"dialect": "duckdb", "tables": list(tables_map.values())}


def _inspect_sqlite(
    db_path: Path | None,
    sample_values: bool,
    sample_limit: int,
    settings: Settings | None = None,
) -> dict:
    con = connect_sqlite_readonly(db_path, settings=settings, allow_system_tables=True)
    try:
        table_names = [
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        tables: list[dict] = []
        for tname in table_names:
            qt = quote_ident(tname)
            info_rows = con.execute(f"PRAGMA table_info({qt})").fetchall()
            columns = []
            pk_cols: list[tuple[int, str]] = []
            for _, cname, ctype, _, _, pk_pos in info_rows:
                is_pk = bool(pk_pos)
                if is_pk:
                    pk_cols.append((pk_pos, cname))
                col_entry: dict = {"name": cname, "type": ctype or "ANY", "pk": is_pk}
                if sample_values and _is_text_type(ctype, "sqlite"):
                    samples = _sample_column_values(con, tname, cname, sample_limit)
                    if samples:
                        col_entry["samples"] = samples
                columns.append(col_entry)
            pk_cols.sort()

            fks = []
            for fk_row in con.execute(f"PRAGMA foreign_key_list({qt})").fetchall():
                # (id, seq, table, from, to, on_update, on_delete, match)
                fks.append({"from": fk_row[3], "table": fk_row[2], "to": fk_row[4]})

            tables.append({
                "name": tname,
                "columns": columns,
                "primary_key": [c for _, c in pk_cols],
                "foreign_keys": fks,
            })
    finally:
        con.close()
    return {"dialect": "sqlite", "tables": tables}


def inspect_schema(
    db_path: Path | None = None,
    dialect: str | None = None,
    sample_values: bool = False,
    sample_limit: int = 3,
    settings: Settings | None = None,
) -> dict:
    resolved_dialect = detect_dialect(db_path, dialect)
    if resolved_dialect == "sqlite":
        return _inspect_sqlite(db_path, sample_values, sample_limit, settings=settings)
    return _inspect_duckdb(db_path, sample_values, sample_limit, settings=settings)


def format_schema(info: dict) -> str:
    lines: list[str] = []
    for table in info["tables"]:
        col_parts = []
        for col in table["columns"]:
            part = f"{col['name']} {col['type']}"
            if col.get("samples"):
                vals = ", ".join(repr(s) for s in col["samples"])
                part += f" [e.g. {vals}]"
            col_parts.append(part)
        line = f"{table['name']}({', '.join(col_parts)})"
        extras: list[str] = []
        if table.get("primary_key"):
            extras.append("PK: " + ", ".join(table["primary_key"]))
        fk_parts = []
        for fk in table.get("foreign_keys", []):
            if "definition" in fk:
                fk_parts.append(fk["definition"])
            else:
                fk_parts.append(f"{fk['from']} -> {fk['table']}.{fk['to']}")
        if fk_parts:
            extras.append("FK: " + "; ".join(fk_parts))
        if extras:
            line += "  -- " + " | ".join(extras)
        lines.append(line)
    return "\n".join(lines)
