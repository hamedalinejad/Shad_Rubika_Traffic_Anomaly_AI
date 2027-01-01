# Shad/Rubika Traffic Anomaly AI — Bug-fix tracker

**Repository:** `hamedalinejad/Shad_Rubika_Traffic_Anomaly_AI`  
**Branch:** `main`  
**Evidence archive:** `data-logs1011.zip` (user supplied; 45 ZIP entries, 12 model-quality artifacts, 3 graph logs)  
**Policy:** Each confirmed defect is handled in a scoped change, committed and pushed to `main`, then the resulting commit and changed source are re-read from GitHub. No fix is marked runtime-verified unless the deployed server is checked.

## Executive status

| # | Issue | Status | Evidence / next action |
|---:|---|---|---|
| 0 | Accidental deletion of the live dual worker | **Restored** | Commit `7bfd95e`; restored the 83,104-character implementation from parent commit `1948db3`. Verified `DualAIWorker` and `main()` exist on `main`. |
| 1 | Incomplete analysis export | **Code updated; tests pending** | Commit `4fafcd2`; now exports the actual `dual_training_report.json`, both worker/manual progress files, selected graphs, and profile-derived quality files; missing required sources make the archive partial. |
| 2 | BAT silent success / missing-input reporting | **Partially fixed** | Existing export path has non-zero exit codes and durable run logs (`b809655`); worker/training BAT launchers still need preflight checks and persistent logs. |
| 3 | Collector report omits WAN / irregular sampling | **Partially fixed** | Registry and repair code already enumerate WAN and mark it native-irregular; exported collector summary still needs per-graph cadence, gaps, latest collection and repair state. |
| 4 | Sensitive/internal paths in shareable output | **Open** | System and graph logs are sanitized, but AI diagnostics, foundation events and observed-change JSONL are still copied without recursive sanitization; POSIX paths also need coverage. |
| 5 | Traffic reference remains uncertain | **Root cause identified; algorithm open** | Traffic guard is `REFERENCE_UNCERTAIN`; weekly prefix rejects historical weeks when fewer than 5/7 recent slots agree and the final two must agree. Only 2 historical weeks remain valid, below the 3-week reference quorum. Do not silently relax the guard. |
| 6 | Large observed changes hidden when reference is unavailable | **Fixed in source; deployment unverified** | Current `diagnostic_log.py` emits `needs_review=large_change_uncertain_reference` for changes of at least 10% without a reliable reference (commit `0aa468f`). Supplied archive predates this change and lacks the flag. |
| 7 | Traffic River learning appears stopped | **Root cause identified; diagnostics open** | Traffic has no River files and zero updates; both candidate learners report `river_gain=0`. Current samples are blocked by the uncertain-reference guard. Exactly-once watermarking and anomaly exclusion already exist; expose aggregate block reasons and last-learn age without weakening safety. |
| 8 | Drift reports Stable without a usable reference | **Open** | Traffic has null `ewma_abs_error` and `reference_abs_error`, but worker serializes `drift_detected=false`; dashboard only exposes the boolean. Add an explicit insufficient-evidence state. |
| 9 | Missing features do not gate live selection | **Open** | Traffic live feature availability is 89.83%; `weekly_pattern` availability is 37.5% (5/8 missing). `_active_model_decision` does not receive or check feature health. Add a feature-evidence gate and expose it in health output. |
| 10 | Repeated guarded validation/calibration failures | **Open** | Archive has 23 Sessions validation failures and 9 WAN calibration failures. The fixed chronological validation/calibration windows can contain fewer than 60 eligible labels; current error messages do not report eligible/blocked counts. Preserve the 60-sample safety minimum, report counts/windows, and evaluate a wider reserved window/backoff. |

## Evidence from `data-logs1011.zip`

### Worker and River

| Signal | River updates persisted | Last eligible state |
|---|---:|---|
| Shad/Rubika Traffic | CatBoost 0; LightGBM 0 | Both report `guard` |
| Shad/Rubika Sessions | CatBoost 163; LightGBM 160 | Current state `model_exit` |
| WAN | CatBoost 450; LightGBM 454 | Both report `learned` |

Traffic guard snapshot: age 392 slots, `event_reference_available=false`, reason `incompatible_weekly_prefix`, 2 valid historical weeks, 0 weekly matches. The live feature snapshot reports 89.83% overall availability and 37.5% availability in `weekly_pattern`.

### Collector cadence

The WAN graph has 445 observed slots across approximately 20.53 hours. Its observed gaps are 2 minutes (286), 4 minutes (144), and 6 minutes (14). Traffic and Sessions are effectively 2-minute series in this archive. WAN must be reported using its native irregular cadence, not as a missing 2-minute grid.

### Training failures

The central log contains 23 `auto_training_failed` events for Sessions with `fewer than 60 eligible validation targets`, and 9 WAN failures with `insufficient eligible WAN calibration targets`. These are eligibility failures, not proof that the source has fewer than 60 raw observations. The training report currently records total validation rows but not the eligible/blocked split.

## Verification log

| Commit | Change | Verification |
|---|---|---|
| `7bfd95e7e4646bd1eb1e292263835f2f8b3b876e` | Restore `ai_engine/dual_worker.py` | Re-fetched `main`; 83,104 characters; class and entry point present; no placeholder. |
| `4fafcd2e07fd474e7aa104740e9c69875db0af5b` | Complete analysis export inputs and graph selection | Re-fetched `main`; report, quality-target discovery, graph selector and required-source completeness logic present. Targeted tests are being added. No CI workflow/status checks are configured in the repository. |

## Engineering constraints

- Never lower the 60-eligible-target minimum merely to make training pass.
- Never update River on impulses, uncertain-reference samples, non-one-step forecasts, or a target already acknowledged in the persisted watermark.
- Keep old reference and candidate/provisional level separate; a persistent shift must not be silently relabelled normal.
- A missing metric/reference means **unknown / insufficient evidence**, not Stable.
- WAN cadence is native and irregular; do not force it into the two-minute Shad/Rubika grid.
- Shareable archives must not contain source databases or unredacted internal paths.
