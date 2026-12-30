from collector_v4.grid import (
    canonical_rows_by_time,
    feature_grid,
    model_slot,
    source_breaks,
)


def test_native_wan_samples_keep_source_time_and_map_to_interval_end():
    # Source observations arrive at irregular seconds, including two readings
    # in the same two-minute model bin.
    source_times = [144_000, 177_000, 337_000, 421_000, 618_000]
    values = [10.0, 11.0, 12.0, 13.0, 14.0]
    graph = {"max_sample_gap_seconds": 300}
    rows = [
        {
            "timestamp_ms": timestamp,
            "baseline_slot_timestamp_ms": model_slot(timestamp, graph),
            "max_sample_gap_seconds": 300,
            "value": value,
        }
        for timestamp, value in zip(source_times, values, strict=True)
    ]

    assert [model_slot(timestamp, graph) for timestamp in source_times] == [
        180_000, 180_000, 420_000, 540_000, 660_000
    ]

    selected = canonical_rows_by_time(rows, model_time=True)
    assert [row["timestamp_ms"] for row in selected] == [
        180_000, 420_000, 540_000, 660_000
    ]
    # The last reading wins within a bin, but the first receipt timestamp is
    # retained so gap checks still use the full source interval.
    assert selected[0]["value"] == 11.0
    assert selected[0]["source_timestamp_ms"] == 177_000
    assert selected[0]["first_source_timestamp_ms"] == 144_000

    breaks = source_breaks(selected, 300)
    grid, indices = feature_grid(
        [row["timestamp_ms"] for row in selected], 300, breaks
    )
    assert grid == [180_000, 300_000, 420_000, 540_000, 660_000]
    assert [grid[i] == selected[index]["timestamp_ms"] for i, index in enumerate(indices)] == [
        True, False, True, True, True
    ]
    # The grid only forward-fills an input slot; it never extends beyond the
    # newest actual source observation.
    assert grid[-1] == 660_000


def test_native_wan_gap_over_limit_breaks_the_feature_window():
    graph = {"max_sample_gap_seconds": 300}
    source_times = [177_000, 480_000]  # 303 seconds between actual readings.
    rows = [
        {
            "timestamp_ms": timestamp,
            "baseline_slot_timestamp_ms": model_slot(timestamp, graph),
            "max_sample_gap_seconds": 300,
            "value": float(index + 1),
        }
        for index, timestamp in enumerate(source_times)
    ]
    selected = canonical_rows_by_time(rows, model_time=True)

    assert source_breaks(selected, 300) == {540_000}
    grid, _ = feature_grid(
        [row["timestamp_ms"] for row in selected], 300, source_breaks(selected, 300)
    )
    assert grid == [180_000, 540_000]
