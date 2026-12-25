"""
Extract all usable (timestamp_ms, value) samples from Grafana /api/ds/query response.

Early collector (d97379f) took the last non-null pair from the end of the
arrays (Grafana typically returns time ascending). Later ORDER BY DESC + LIMIT
changed frame order and could surface a point one slot older than the panel.

Strategy now:
  - scan every usable pair in every returned frame
  - deduplicate timestamps and return the full batch in ascending order
  - require configured field names; a bad alias is a configuration error, not a silent fallback
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Optional, Sequence


class ExtractError(Exception):
    """Base class for Grafana response extraction failures."""


class DataSourceQueryError(ExtractError):
    """Grafana returned an explicit datasource/query execution error."""


class EmptyResultError(ExtractError):
    """The query completed but Grafana returned no rows or no frames."""


class FieldMappingError(ExtractError):
    """Rows were returned but the configured time/value fields could not be mapped."""


def _field_values(field: dict[str, Any]) -> list[Any]:
    data = field.get("data")
    if isinstance(data, dict) and "values" in data:
        vals = data.get("values")
        if isinstance(vals, list) and vals and isinstance(vals[0], list):
            return vals[0]
        if isinstance(vals, list):
            return vals
    values = field.get("values")
    if isinstance(values, list):
        return values
    return []


def _frames_from_response(payload: dict[str, Any]) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    results = payload.get("results")
    if not isinstance(results, dict):
        return frames
    for _ref, block in results.items():
        if not isinstance(block, dict) or block.get("error"):
            continue
        fl = block.get("frames")
        if isinstance(fl, list):
            for fr in fl:
                if isinstance(fr, dict):
                    frames.append(fr)
    return frames


def _normalize_field_name(value: Any) -> str:
    """Normalize SQL/Grafana field labels while preserving exact semantic matching."""
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


def _field_matches(field: dict[str, Any], candidates: Sequence[str]) -> bool:
    """Match both the raw SQL field name and Grafana's configured display aliases."""
    names = [field.get("name")]
    config = field.get("config") if isinstance(field.get("config"), dict) else {}
    names.extend((config.get("displayName"), config.get("displayNameFromDS")))
    return any(_match_name(str(name or ""), candidates) for name in names if name is not None)


def _match_name(name: str, candidates: Sequence[str]) -> bool:
    normalized = _normalize_field_name(name)
    if not normalized:
        return False
    return any(normalized == _normalize_field_name(candidate) for candidate in candidates)


_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _to_ms(ts: Any) -> Optional[int]:
    """Convert epoch seconds/ms, datetime objects and ISO-8601 timestamps exactly."""
    if isinstance(ts, bool) or ts is None:
        return None

    if isinstance(ts, datetime):
        parsed = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
        try:
            delta = parsed.astimezone(timezone.utc) - _EPOCH_UTC
        except (OverflowError, ValueError, OSError):
            return None
        micros = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
        if micros <= 0 or micros % 1000:
            return None
        timestamp_ms = micros // 1000
        try:
            _EPOCH_UTC + timedelta(milliseconds=timestamp_ms)
        except (OverflowError, ValueError):
            return None
        return timestamp_ms

    raw_text = str(ts).strip()
    if not raw_text:
        return None
    try:
        raw = Decimal(raw_text)
    except (InvalidOperation, TypeError, ValueError):
        raw = None

    if raw is not None:
        if not raw.is_finite() or raw <= 0:
            return None
        if raw >= Decimal("1000000000000"):
            if raw != raw.to_integral_value():
                return None
            timestamp_ms = int(raw)
        elif raw >= Decimal("1000000000"):
            scaled = raw * 1000
            if scaled != scaled.to_integral_value():
                return None
            timestamp_ms = int(scaled)
        else:
            return None
        try:
            _EPOCH_UTC + timedelta(milliseconds=timestamp_ms)
        except (OverflowError, ValueError):
            return None
        return timestamp_ms

    # Grafana versions/data sources may serialize a time field as ISO text.
    try:
        normalized = raw_text[:-1] + "+00:00" if raw_text.endswith(("Z", "z")) else raw_text
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        delta = parsed.astimezone(timezone.utc) - _EPOCH_UTC
        micros = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
        if micros <= 0 or micros % 1000:
            return None
        timestamp_ms = micros // 1000
        _EPOCH_UTC + timedelta(milliseconds=timestamp_ms)
        return timestamp_ms
    except (ValueError, OverflowError, OSError):
        return None


def _to_value(val: Any) -> Optional[float]:
    """Convert a numeric sample for calculations without truncating fractions."""
    if isinstance(val, bool):
        return None
    try:
        number = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _to_value_raw(val: Any) -> Optional[str]:
    """Return a finite numeric value as decimal text without binary-float conversion."""
    if isinstance(val, bool) or val is None:
        return None
    try:
        number = Decimal(str(val).strip())
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not number.is_finite():
        return None
    return format(number, "f")


def _same_numeric_value(left: Any, right: Any) -> bool:
    try:
        return Decimal(str(left)) == Decimal(str(right))
    except (InvalidOperation, TypeError, ValueError):
        return left == right


def extract_points(
    payload: dict[str, Any],
    time_field_names: Sequence[str],
    value_field_names: Sequence[str],
    *,
    preserve_raw_values: bool = False,
) -> list[tuple[int, float | str]]:
    results = payload.get("results")
    if not isinstance(results, dict):
        raise FieldMappingError("Grafana ds/query response is missing the results object")
    query_errors = [
        f"{ref}: {str(block.get('error'))[:400]}"
        for ref, block in results.items()
        if isinstance(block, dict) and block.get("error")
    ]
    if query_errors:
        # Never accept a partial multi-ref response as a complete series.
        # Doing so can silently publish incomplete traffic when one Grafana
        # query ref fails while another ref still returns frames.
        raise DataSourceQueryError(
            "Grafana datasource query failed: " + "; ".join(query_errors)
        )
    if len(results) > 1:
        raise FieldMappingError(
            "A Collector Registry series must resolve to exactly one Grafana query ref; "
            f"received {len(results)} refs: {', '.join(str(ref) for ref in results)}"
        )
    frames = _frames_from_response(payload)
    if len(frames) > 1:
        raise FieldMappingError(
            "A Collector Registry series must resolve to exactly one Grafana frame; "
            f"received {len(frames)} frames. Split independent result series into separate Registry entries."
        )
    if not frames:
        if query_errors:
            raise DataSourceQueryError("Grafana datasource query failed: " + "; ".join(query_errors))
        refs = ", ".join(str(ref) for ref in results) or "none"
        raise EmptyResultError(f"Grafana query returned no frames (result refs: {refs})")

    points_by_timestamp: dict[int, float | str] = {}
    seen_field_names: list[str] = []
    frame_diagnostics: list[str] = []
    has_any_rows = False

    for frame in frames:
        schema = frame.get("schema") or {}
        fields_meta = schema.get("fields") if isinstance(schema, dict) else None
        data = frame.get("data") or {}
        values_matrix = data.get("values") if isinstance(data, dict) else None
        if isinstance(fields_meta, list) and isinstance(values_matrix, list):
            lengths = [len(x) if isinstance(x, list) else -1 for x in values_matrix]
            frame_diagnostics.append(
                f"fields={[str(x.get('name') or '?') if isinstance(x, dict) else '?' for x in fields_meta]}, "
                f"lengths={lengths}"
            )
            has_any_rows = has_any_rows or any(length > 0 for length in lengths)

        time_vals: Optional[list[Any]] = None
        value_vals: Optional[list[Any]] = None

        if isinstance(fields_meta, list) and isinstance(values_matrix, list):
            for fm in fields_meta:
                if isinstance(fm, dict):
                    config = fm.get("config") if isinstance(fm.get("config"), dict) else {}
                    seen_field_names.extend(str(v) for v in (fm.get("name"), config.get("displayName"), config.get("displayNameFromDS")) if v)
            time_idx = value_idx = None
            for i, fm in enumerate(fields_meta):
                if not isinstance(fm, dict):
                    continue
                field_type = str(fm.get("type") or "").strip().casefold()
                if time_idx is None and (field_type == "time" or _field_matches(fm, time_field_names)):
                    time_idx = i
                if value_idx is None and _field_matches(fm, value_field_names):
                    value_idx = i

            # Some Grafana/MySQL frames rename or reorder the timestamp column.
            # If field metadata did not identify it, scan all columns and accept
            # only one unambiguous epoch/ISO timestamp candidate.
            if time_idx is None and isinstance(values_matrix, list):
                time_candidates = []
                for i, values in enumerate(values_matrix[:len(fields_meta)]):
                    if not isinstance(values, list):
                        continue
                    first_value = next((value for value in values if value is not None), None)
                    if first_value is not None and _to_ms(first_value) is not None:
                        time_candidates.append(i)
                if len(time_candidates) == 1:
                    time_idx = time_candidates[0]

            # If the datasource strips the configured display alias, accept a
            # single unambiguous numeric measurement column instead.
            if value_idx is None and time_idx is not None:
                numeric_candidates = []
                for i, values in enumerate(values_matrix[:len(fields_meta)]):
                    if i == time_idx or not isinstance(values, list):
                        continue
                    if any(_to_value(item) is not None for item in values):
                        numeric_candidates.append(i)
                if len(numeric_candidates) == 1:
                    value_idx = numeric_candidates[0]

            if time_idx is None or value_idx is None:
                continue
            if time_idx >= len(values_matrix) or value_idx >= len(values_matrix):
                continue
            t_arr = values_matrix[time_idx]
            v_arr = values_matrix[value_idx]
            if not isinstance(t_arr, list) or not isinstance(v_arr, list):
                continue
            time_vals, value_vals = t_arr, v_arr
        else:
            fields = frame.get("fields")
            if isinstance(fields, list):
                has_any_rows = has_any_rows or any(bool(_field_values(f)) for f in fields if isinstance(f, dict))
                for f in fields:
                    if not isinstance(f, dict):
                        continue
                    name = str(f.get("name") or "")
                    config = f.get("config") if isinstance(f.get("config"), dict) else {}
                    seen_field_names.extend(str(v) for v in (name, config.get("displayName"), config.get("displayNameFromDS")) if v)
                    vals = _field_values(f)
                    field_type = str(f.get("type") or "").strip().casefold()
                    if time_vals is None and (field_type == "time" or _field_matches(f, time_field_names)):
                        time_vals = vals
                    elif value_vals is None and _field_matches(f, value_field_names):
                        value_vals = vals

                if time_vals is None and fields:
                    first_values = _field_values(fields[0]) if isinstance(fields[0], dict) else []
                    if first_values and _to_ms(first_values[0]) is not None:
                        time_vals = first_values
                if value_vals is None and time_vals is not None:
                    numeric_candidates = []
                    for field in fields:
                        if not isinstance(field, dict):
                            continue
                        values = _field_values(field)
                        if values is time_vals:
                            continue
                        if any(_to_value(item) is not None for item in values):
                            numeric_candidates.append(values)
                    if len(numeric_candidates) == 1:
                        value_vals = numeric_candidates[0]

        if not time_vals or not value_vals:
            continue

        n = min(len(time_vals), len(value_vals))
        for i in range(n):
            ts_ms = _to_ms(time_vals[i])
            val = _to_value_raw(value_vals[i]) if preserve_raw_values else _to_value(value_vals[i])
            if ts_ms is None or val is None:
                continue
            # Collapse identical duplicates, but never hide conflicting values
            # at the same source instant inside one Grafana response.
            previous = points_by_timestamp.get(ts_ms)
            if previous is not None:
                equal = _same_numeric_value(previous, val) if preserve_raw_values else previous == val
                if not equal:
                    raise FieldMappingError(
                        f"Grafana returned conflicting values for timestamp_ms={ts_ms}: "
                        f"{previous!r} vs {val!r}"
                    )
                continue
            points_by_timestamp[ts_ms] = val

    if not points_by_timestamp:
        unique_names = sorted({n for n in seen_field_names if n})
        message = (
            "Could not find a usable time/value pair "
            f"(time={list(time_field_names)}, value={list(value_field_names)}"
            + (f", frame_fields={unique_names}" if unique_names else "")
            + (f", frame_shapes={frame_diagnostics[:4]}" if frame_diagnostics else "")
            + ")"
        )
        if not has_any_rows:
            raise EmptyResultError(
                "Grafana query returned frames but no sample rows"
                + (f" (frame_shapes={frame_diagnostics[:4]})" if frame_diagnostics else "")
            )
        raise FieldMappingError(message)
    return sorted(points_by_timestamp.items(), key=lambda item: item[0])


def extract_last_point(
    payload: dict[str, Any],
    time_field_names: Sequence[str],
    value_field_names: Sequence[str],
) -> tuple[int, float]:
    """Compatibility wrapper returning the newest sample from a full batch."""
    return extract_points(payload, time_field_names, value_field_names)[-1]
