"""Canonical source columns, before per-estimator selection."""
WEEKLY_LOOKBACK = 6

# Stable feature layout used by training, live inference and diagnostic logging.
# Keep this metadata synchronized with _feature_vector; it does not alter values.
FEATURE_NAMES = (
    "target_minute_sin", "target_minute_cos", "target_weekday_sin", "target_weekday_cos",
    "lag_1", "lag_2", "lag_3", "lag_5", "lag_10", "lag_15", "lag_30", "lag_60",
    "mean_5", "std_5", "mean_15", "std_15", "mean_30", "std_30", "mean_60", "std_60",
    "delta_median_7", "delta_mad_7", "delta_mean_5", "delta_mean_15", "delta_max_15", "delta_min_15",
    *(f"lag_exact_slot_{week}w" for week in range(1,WEEKLY_LOOKBACK+1)),
    "weekly_weighted_mean", "weekly_weighted_abs_dev", "weekly_median", "weekly_mad",
    "weekly_valid_count", "current_minus_weekly_weighted_mean",
    "weekly_step_median", "weekly_step_mad", "weekly_change_10m",
    "latest_innovation", "prior_step_scale",
    "weekly_scaled_expected", "weekly_growth_10m", "weekly_growth_20m", "weekly_growth_30m",
    "weekly_growth_60m", "weekly_direction_agreement", "weekly_pattern_similarity", "weekly_confidence",
    "live_slope_10m", "live_slope_30m", "live_acceleration", "level_scale_ratio",
    "guard_age", "recovery_state", "raw_guard_deviation", "guarded_anchor",
)
FEATURE_INDEX = {name: index for index, name in enumerate(FEATURE_NAMES)}
_GROUP_STARTS = {
    "time_of_week_cyclic": "target_minute_sin",
    "recent_lags": "lag_1",
    "rolling_mean_std": "mean_5",
    "short_term_trend": "delta_median_7",
    "exact_weekly_lags": "lag_exact_slot_1w",
    "weekly_robust_summaries": "weekly_weighted_mean",
    "weekly_motion": "weekly_step_median",
    "weekly_pattern": "weekly_scaled_expected",
    "live_trend": "live_slope_10m",
    "guard_and_anchor": "guard_age",
}
_BOUNDARIES = [FEATURE_INDEX[name] for name in _GROUP_STARTS.values()] + [len(FEATURE_NAMES)]
if (len(FEATURE_INDEX) != len(FEATURE_NAMES) or _BOUNDARIES[0] != 0
        or any(a >= b for a, b in zip(_BOUNDARIES, _BOUNDARIES[1:]))):
    raise ValueError("Invalid feature names or group order")
FEATURE_GROUPS = dict(zip(_GROUP_STARTS, zip(_BOUNDARIES, _BOUNDARIES[1:]), strict=True))

# Extra columns follow (and never renumber) the regular estimator layout.
NATIVE_FEATURES = ("sample_age_seconds", "previous_sample_interval_seconds",
                   "observed_bins_30m", "log_change_per_minute")
NATIVE_NAMES = FEATURE_NAMES + NATIVE_FEATURES
FEATURE_INDEX.update({name: len(FEATURE_NAMES) + i for i, name in enumerate(NATIVE_FEATURES)})


def feature_groups(names):
    if any(n in names for n in NATIVE_FEATURES):
        return {**FEATURE_GROUPS, "native_sampling": (len(FEATURE_NAMES), len(NATIVE_NAMES))}
    return FEATURE_GROUPS
