"""CSV and JSON log loaders supporting file paths, text/bytes payloads, and streams."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import IO, Any, Optional, Union

from src.ingestion.exceptions import LogParseError, UnsupportedFormatError

LogSource = Union[str, Path, bytes, IO[str], IO[bytes]]

_JSON_WRAPPER_KEYS: tuple[str, ...] = ("logs", "events", "records", "data")


def _read_text_payload(source: LogSource) -> str:
    """Read raw UTF-8 text from a file path, string payload, bytes, or stream."""
    if isinstance(source, Path):
        if not source.exists() or not source.is_file():
            raise LogParseError(f"Log file not found: {source}")
        try:
            return source.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise LogParseError(f"Failed to read log file {source}: {exc}") from exc

    if isinstance(source, bytes):
        try:
            return source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise LogParseError(f"Failed to decode UTF-8 log bytes: {exc}") from exc

    if isinstance(source, str):
        # Treat single-line strings without raw JSON/CSV delimiters as file paths when applicable.
        if "\n" not in source and "\r" not in source:
            stripped = source.strip()
            looks_like_inline = stripped.startswith("{") or stripped.startswith("[")
            if not looks_like_inline:
                candidate_path = Path(source)
                if candidate_path.exists() and candidate_path.is_file():
                    try:
                        return candidate_path.read_text(encoding="utf-8-sig")
                    except (OSError, UnicodeDecodeError) as exc:
                        raise LogParseError(
                            f"Failed to read log file {candidate_path}: {exc}"
                        ) from exc
                if candidate_path.suffix.lower() in {".csv", ".json", ".jsonl", ".ndjson"}:
                    raise LogParseError(f"Log file not found: {source}")
        return source.lstrip("\ufeff")

    if hasattr(source, "read"):
        raw = source.read()
        if isinstance(raw, bytes):
            try:
                return raw.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise LogParseError(f"Failed to decode stream bytes as UTF-8: {exc}") from exc
        if isinstance(raw, str):
            return raw.lstrip("\ufeff")
        raise LogParseError(f"Stream read() returned unsupported type {type(raw).__name__}.")

    raise LogParseError(f"Unsupported log source type: {type(source).__name__}")


def detect_log_format(
    source: LogSource,
    explicit_format: Optional[str] = None,
) -> str:
    """Detect whether the input log source is 'csv' or 'json'."""
    if explicit_format is not None:
        normalized = explicit_format.strip().lower()
        if normalized in {"csv"}:
            return "csv"
        if normalized in {"json", "jsonl", "ndjson"}:
            return "json"
        raise UnsupportedFormatError(f"Unsupported log format: {explicit_format!r}")

    if isinstance(source, Path):
        suffix = source.suffix.lower()
        if suffix == ".csv":
            return "csv"
        if suffix in {".json", ".jsonl", ".ndjson"}:
            return "json"
        raise UnsupportedFormatError(
            f"Cannot infer log format from extension {suffix!r}; pass file_format explicitly."
        )

    if isinstance(source, str) and "\n" not in source and "\r" not in source:
        suffix = Path(source.strip()).suffix.lower()
        if suffix == ".csv":
            return "csv"
        if suffix in {".json", ".jsonl", ".ndjson"}:
            return "json"

    raise UnsupportedFormatError(
        "Unable to infer log format from non-path input; specify file_format='csv' or 'json'."
    )


def load_csv_logs(source: LogSource) -> list[dict[str, Any]]:
    """Load raw security log records from a CSV file, string, bytes, or stream."""
    text = _read_text_payload(source)
    if not text.strip():
        raise LogParseError("CSV input is empty.")

    try:
        reader = csv.reader(io.StringIO(text))
        rows = list(reader)
    except csv.Error as exc:
        raise LogParseError(f"Malformed CSV input: {exc}") from exc

    non_empty_rows = [row for row in rows if row]
    if not non_empty_rows:
        raise LogParseError("CSV input does not contain a header row.")

    headers = [col.strip() for col in non_empty_rows[0]]
    if not any(headers):
        raise LogParseError("CSV input does not contain valid column headers.")

    records: list[dict[str, Any]] = []
    for row_number, row in enumerate(non_empty_rows[1:], start=2):
        if len(row) != len(headers):
            raise LogParseError(
                f"Malformed CSV row {row_number}: expected {len(headers)} columns, got {len(row)}."
            )
        records.append(dict(zip(headers, row)))

    return records


def _extract_json_records(parsed: Any) -> list[dict[str, Any]]:
    """Normalize parsed JSON structures (list, wrapper dict, or single object) to records."""
    if isinstance(parsed, list):
        return parsed

    if isinstance(parsed, dict):
        for key in _JSON_WRAPPER_KEYS:
            if key in parsed and isinstance(parsed[key], list):
                return parsed[key]
        return [parsed]

    raise LogParseError(
        f"Unsupported top-level JSON structure {type(parsed).__name__}; expected object or array."
    )


def load_json_logs(source: LogSource) -> list[dict[str, Any]]:
    """Load raw security log records from JSON (array, object, wrapper) or NDJSON input."""
    text = _read_text_payload(source)
    stripped = text.strip()
    if not stripped:
        raise LogParseError("JSON input is empty.")

    try:
        parsed = json.loads(stripped)
        return _extract_json_records(parsed)
    except json.JSONDecodeError:
        # Fallback to NDJSON (one JSON object per line).
        records: list[dict[str, Any]] = []
        for line_number, line in enumerate(stripped.splitlines(), start=1):
            line_text = line.strip()
            if not line_text:
                continue
            try:
                item = json.loads(line_text)
            except json.JSONDecodeError as exc:
                raise LogParseError(
                    f"Malformed JSON on line {line_number}: {exc.msg}"
                ) from exc
            if not isinstance(item, dict):
                raise LogParseError(
                    f"NDJSON line {line_number} must be a JSON object, got {type(item).__name__}."
                )
            records.append(item)
        return records
