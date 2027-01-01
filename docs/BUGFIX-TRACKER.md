# Bugfix Tracker — Shad_Rubika_Traffic_Anomaly_AI

**Repository:** [hamedalinejad/Shad_Rubika_Traffic_Anomaly_AI](https://github.com/hamedalinejad/Shad_Rubika_Traffic_Anomaly_AI)  
**Branch:** `main`  
**Started:** 2027-01-01  
**Policy:** Each confirmed fix is committed and pushed to `main` independently. No drive-by refactors outside the scoped bug. Dependencies are preserved.

---

## Summary

| # | Title | Severity | Status | Commit |
|---|-------|----------|--------|--------|
| 1 | Incomplete analysis export (missing system log, worker status, full training failure text, dynamic graphs) | Critical | **Fixed** | 2f9a15b |
| 2 | BAT silent success / unclear server failure | Critical | **Fixed** | 03fad46 + this |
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
`export_analysis.py` only packaged ai_diagnostics, foundation, collector_repair (2 graphs), range. Full training failure text and worker status were missing.

### Solution
Manifest, system.jsonl (sanitized), graph logs, worker snapshots, dynamic registry graphs.

### Status
**Fixed and pushed to main.**

---

## Bug 2 — BAT silent success / unclear server failure

### Problem
Exit code 0 on missing AI data; no durable Python/path/exit record; window closes immediately.

### Solution
1. `export()` returns `(target, status, size, records, invalid, unsupported)`.
2. Exit codes: `0=ok`, `2=missing/empty_window`, `3=partial`, `1=error`.
3. `data/ai_engine/export_last_run.json` + `export_runs.jsonl` with executable, version, platform, root, target, exit code.
4. BAT logs to `export_bat_last.txt`.

### Status
**Fixed and pushed to main.**

---

## Remaining bugs

(Details filled as each is fixed.)
