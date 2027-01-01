# Bugfix Tracker — Shad_Rubika_Traffic_Anomaly_AI

**Repository:** [hamedalinejad/Shad_Rubika_Traffic_Anomaly_AI](https://github.com/hamedalinejad/Shad_Rubika_Traffic_Anomaly_AI)  
**Branch:** `main`  
**Started:** 2027-01-01  
**Policy:** Each confirmed fix is committed and pushed to `main` independently. No drive-by refactors outside the scoped bug. Dependencies are preserved.

---

## Summary

| # | Title | Severity | Status | Commit |
|---|-------|----------|--------|--------|
| 1 | Incomplete analysis export (missing system log, worker status, full training failure text, dynamic graphs) | Critical | **Fixed** | see latest on main |
| 2 | BAT silent success / unclear server failure | Critical | Open | — |
| 3 | Collector repair summary only knows two graphs | Critical | Partially addressed in #1 | — |
| 4 | Internal paths remain in shareable files | Critical | Partially addressed in #1 (sanitize) | — |
| 5 | Traffic event reference unavailable for many hours | Critical | Open | — |
| 6 | Large observed changes not labelled when reference missing | Critical | Open | — |
| 7 | Traffic generation learning/calibration stalled | Critical | Open | — |
| 8 | Drift monitor shows Stable without reference data | Critical | Open | — |
| 9 | Incomplete features / insufficient evidence for live selection | Critical | Open | — |
| 10 | Repeated Sessions validation failure (eligible targets) | Critical | Open | — |

---

## Bug 1 — Incomplete analysis export

### Problem
`export_analysis.py` only packaged:
- `ai_diagnostics.jsonl`
- optional `walkforward_summary.json`
- `foundation_events.jsonl`
- `collector_repair.json` (hard-coded to two graphs)
- `range.json`

Full training failure text (from `log_event` / `auto_training_failed`) lives in the central system log and graph logs. Worker status, training progress, and a source manifest were absent. `diagnostics_status=ok` did not mean a complete system report.

### Root cause
Exporter was limited to the AI-engine and foundation paths only. No read of `data/logs/system.jsonl`, `data/logs/graphs/`, or worker status JSON files. Graph list was static.

### Solution
Rewrote `export_analysis.py` to:

1. Build **`manifest.json`** listing every included source, record counts, time range, and status.
2. Include **path-sanitized** `system.jsonl` for the requested window (captures full exception text from training failures).
3. Include per-graph logs under `graph_logs/`.
4. Include worker snapshots: `dual_worker_status.json`, `dual_worker_training_progress.json`, `report.json`, `worker_status.json`.
5. Load graph IDs dynamically from `collector_v4/registry.json` (includes WAN).
6. Keep existing AI diagnostics + anchors + foundation + repair + range behaviour so the existing unit test continues to pass.
7. Light path sanitization on exported JSON/JSONL (prepares for Bug 4 without changing runtime logs).

### Verification
- Syntax check passed.
- Import and `_load_graph_ids` return all three registry graphs.
- Dry-run export produces `manifest.json`, `collector_repair.json` with three graph keys, and compatible `ai_diagnostics.jsonl` / `range.json`.
- Existing test contract (`ai_diagnostics.jsonl` present and readable) preserved.

### Status
**Fixed and pushed to main.**

---

## Remaining bugs

(Details filled as each is fixed.)
