# Shad/Rubika Traffic Anomaly AI — Bug-fix tracker

**Repository:** hamedalinejad/Shad_Rubika_Traffic_Anomaly_AI  
**Branch:** main  
**Evidence archive:** Data-Logs1011.zip (user supplied; 45 ZIP entries, 12 model-quality artifacts, 3 graph logs)  
**Status convention:** “Code fixed” means the change is committed and re-read from GitHub main. It does not claim that the user's Windows server has deployed or runtime-verified that code.

## Executive status

| # | Issue | Current disposition | Evidence / code change |
|---:|---|---|---|
| 1 | Incomplete analysis export | **Code fixed; 13 export/diagnostic regressions passed; runtime pending** | Exports actual training report/status/progress, graph logs, all profile-derived quality artifacts, collector V4 evidence and explicit completeness manifest. Supports graph selection; hot-only stores are handled without requiring a Cold DB. |
| 2 | BAT silent success / missing-input reporting | **Code fixed; launcher regression tests passed; Windows runtime pending** | Both worker and manual-training launchers preflight required files, keep persistent transcripts, report non-zero exit codes; duplicate worker launch exits 17 instead of falsely returning success. |
| 3 | Collector report omits WAN / irregular sampling | **Code fixed; WAN/export regressions passed; runtime pending** | Per-graph V4 store/run/chunk/repair/cadence summary. WAN's native cadence is not compared with the Shad/Rubika 120-second grid. |
| 4 | Sensitive/internal paths in shareable output | **Code fixed; sanitization regressions passed** | Recursive redaction covers absolute Windows/POSIX paths, file URIs, nested sensitive keys, bearer tokens, URL credentials and quoted JSON secrets (including api_token) in embedded text. |
| 5 | Traffic reference remains uncertain | **Algorithm updated; synthetic regression passed; live-data confirmation pending** | After 30 slots, try scale-invariant weekly shape using only the frozen pre-event prefix; accept only at >=3 matches, >=0.4 confidence and <=0.12 spread. Retain strict absolute-prefix fallback. This does not normalize the shift or permit River learning. |
| 6 | Large observed changes hidden when reference is unavailable | **Code fixed; regression passed** | Emits an operational observation from >=30-minute exact-lag changes even when the episode analyzer has no band event; labels it as reference-uncertain, not normal. |
| 7 | Traffic River learning appears stopped | **Root cause confirmed; guard regression passed; intentionally protected** | The archive shows zero Traffic River files/updates and latest eligibility guard; 574/615 Traffic diagnostic slots are protected and 488 are REFERENCE_UNCERTAIN. Do not force learning on unreferenced/anomalous samples. Expose block reasons and last-learn age. Resume only after eligible evidence returns. |
| 8 | Drift reports Stable without a usable reference | **Code fixed; drift regressions passed; runtime pending** | Null EWMA/reference now maps to insufficient_evidence in state and dashboard health, not Stable. |
| 9 | Missing features do not gate live selection | **Code fixed; feature-gate regressions passed; runtime pending** | Live model selection requires >=95% overall feature availability and >=75% weekly-pattern availability; feature health and gate reason are returned by the health API. |
| 10 | Repeated guarded validation/calibration failures | **Code fixed; training/backoff regressions passed; new training run pending** | Guarded series reserve 10% combined for validation/calibration (5% each) while preserving the 10% holdout and 60-eligible-row minimum. Failure logs include eligible/blocked counts, time window and label counts; sample-insufficiency retries back off for one hour. |

## Evidence from Data-Logs1011.zip

### Archive and export completeness

- 45 entries in the supplied archive.
- 3 graph logs: Shad/Rubika Traffic, Shad/Rubika Sessions and the WAN graph.
- 12 quality artifacts: four model families for each of the three registered graphs.
- The archive contains the training report, worker status, AI diagnostics, central logs and graph logs. The exporter now discovers quality targets from graph profiles rather than hard-coding only Traffic/Sessions.
- Missing required report, graph-log, collector or quality sources cause a partial archive and are listed in manifest.json; they are no longer silently treated as a complete export.

### Traffic reference and feature health

Latest supplied Traffic snapshot:

- Guard age: 392 two-minute slots.
- State: REFERENCE_UNCERTAIN; reference source: provisional.
- Weekly valid weeks: 2; accepted matches: 0; confidence: 0.
- Reference rejection reason: incompatible_weekly_prefix.
- Feature availability: 89.83% overall; weekly_pattern: 37.5% (5 of 8 features missing); six features missing in total.
- River files: absent for both tree candidates; persisted updates: 0; latest River eligibility: guard.
- The supplied snapshot's model-selection policy kept the incumbent because there was no eligible paired live evidence. The current code additionally blocks live selection when feature health is below threshold.

The reference change deliberately uses the pre-event anchor. It does not use the suspected post-change level to manufacture a new normal reference. A successful reference match changes the event state to POSSIBLE_INCIDENT, not NORMAL; the learning guard remains in force.

### Sessions and WAN

| Signal | Persisted River updates (CatBoost / LightGBM) | Latest evidence |
|---|---:|---|
| Shad/Rubika Sessions | 163 / 160 | 100% feature availability; weekly-pattern group 100%; River is active. |
| WAN | 450 / 454 | River is active; 98.41% feature availability. |

WAN has 445 observed points over approximately 20.53 hours. Its observed inter-point gaps are 2 minutes (286), 4 minutes (144) and 6 minutes (14). It must be described using its own observed cadence and configured maximum gap, not as a stream with synthetic missing 2-minute slots.

### Training and drift

- The central log contains 23 Sessions failures for fewer than 60 eligible validation targets and 9 WAN failures for insufficient eligible calibration targets. These are guard-eligibility failures, not evidence that the raw source contains fewer than 60 observations.
- The archived report used 2.5% validation + 2.5% calibration and a 10% holdout. Guarded training now uses a wider combined reserve while retaining chronological ordering and the untouched holdout.
- Traffic's archived drift EWMA and reference error are both null. That state is unknown/insufficient evidence, not Stable or proof of drift.
- Traffic River is stopped by the reference guard, not by an arbitrary disabled learner. Sessions and WAN provide controls showing River learning is active where samples are eligible.

## Fix and verification log

All changes below were pushed sequentially to main. “Re-read” means the resulting file content/commit was fetched from GitHub after the write. A GitHub Actions workflow now runs the targeted regressions on pushes to main. Run 6 (commit f4f03b7) completed successfully: 24 targeted tests passed. This is not a claim that the entire historical test suite or the user's Windows runtime is verified. An initial broad file-level run also exposed older failures in legacy diagnostic/River expectations; those are not included in this focused regression job and remain separate cleanup work.

| Issue | Main commits (short SHA) | Changed areas |
|---:|---|---|
| 1 | 4fafcd2, 0892d3b, 298bcbc, b50f8d8 | Export sources, sanitization, V4 collector summary, graph selection, quality completeness and hot-only store support. |
| 2 | 4b5ecae, d9b0f88, 9729455, 282add, e36db99 | Worker exit semantics, worker/training BAT preflight and transcript, portable training entry point. |
| 3 | 298bcbc, 3b18512, b50f8d8 | Per-graph V4 collection report and native WAN cadence semantics; hot-only DB handling. |
| 4 | 0892d3b, c17ff07, 928f6af, d5a42ad, c8afe57 | Recursive sanitization, path ordering, file URI and embedded JSON/api_token secret redaction. |
| 5 | bbf3752, 71806e0 | Independent reference-band health and frozen-prefix scale-invariant weekly reference fallback. |
| 6 | ed239b9 | Sustained-change operational observation while the reference is uncertain. |
| 7 | 082132b, fe2463d and existing River/guard diagnostics | Sample-insufficiency backoff; keep protected samples out of River; expose block reasons and last-learn age. |
| 8 | 511a3d6 | Explicit insufficient-evidence drift state in live health API. |
| 9 | 1ac2e00, 3243829 | Feature-health gate for live model selection and health output. |
| 10 | fe2463d, 082132b, afc4d20 | Wider guarded split, eligibility labels/counts, and retry cooldown. |



| Verification infrastructure | c78f0f0, dfda2d9, f4f03b7 | GitHub Actions targeted regression workflow; final run 53221258449 passed 24 tests (13 + 5 + 3 + 2 + 1). |
| Export follow-up tests | 12c9f48, 7ba9e05 | Better manifest diagnostics in fixture failures and correct JSONL newline fixture. |
| Security follow-up | c8afe57, 8f3e7c5 | Ensure api_token is redacted inside embedded JSON text. |

### Added/updated targeted tests

- Export: selected-graph behavior, required quality artifact completeness, V4 stores and irregular WAN cadence.
- Security: nested path/credential redaction, embedded JSON secrets and end-to-end AI-diagnostics archive sanitization.
- Worker/BAT: duplicate PID launch is a non-zero outcome; stale PID does not block a new worker.
- Reference: synthetic persistent level shift recovers a weekly reference from the frozen pre-event prefix without changing the event to normal.
- Operational change: sustained >=30-minute move is labelled even without an episode-band event.
- Training: guarded label filtering, wider validation/calibration reserve and longer retry cooldown.
- Drift and feature-selection tests already exist for insufficient evidence and missing-feature gating.

## Deployment verification still required

The repository source is updated, but GitHub cannot prove what is currently running on the Windows server. After copying/pulling the new main version and restarting the worker:

1. Run one fresh analysis export and confirm the manifest reports all required sources as ok, including 12 quality artifacts.
2. Confirm the Traffic guard reports a weekly reference result and per-week rejection reasons. If it still has fewer than 3 shape matches, keep it uncertain; do not force a reference.
3. Confirm River remains blocked while the Traffic guard is uncertain, then resumes only after eligible one-step, non-impulse samples are available.
4. Confirm Traffic feature gate is blocked below 95% overall / 75% weekly-pattern availability, and Sessions/WAN remain eligible.
5. Confirm drift says insufficient_evidence when either EWMA or its reference is null.
6. Confirm the next guarded training attempt records eligible/blocked counts and does not loop every 15 minutes.
7. Run the worker and training BATs once with a deliberately missing required file in a disposable copy; both must log the error and return a non-zero exit code.

## Safety constraints

- Never lower the 60-eligible-target minimum just to make training pass.
- Never update River on impulses, uncertain-reference samples, non-one-step forecasts or a target already acknowledged in the persisted watermark.
- A provisional/candidate level is not a normal baseline.
- Missing reference or metric means **unknown / insufficient evidence**, not Stable.
- WAN cadence is native and irregular; do not force it into the two-minute Shad/Rubika grid.
- Shareable archives must not contain raw source databases or unredacted internal paths.
