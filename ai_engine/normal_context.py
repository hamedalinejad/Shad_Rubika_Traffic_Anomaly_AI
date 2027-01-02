"""Causal inputs, frozen incident references and separate delayed learning labels."""
from collections import deque
from dataclasses import dataclass, field
from functools import cached_property
from math import expm1, isfinite, log1p
from statistics import median

from collector_v4.grid import STEP_MS as STEP, SHORT_EVENT_SLOTS
from ai_engine.weekly import historical_pattern, pattern, recurring_level


WEIGHT = dict(NORMAL=1., EXPECTED_TREND=1., RECOVERY=1., SUSTAINED_CHANGE=.70,
              SUSPECTED_SHOCK=.25, SHORT_SPIKE=.05, POSSIBLE_INCIDENT=.02,
              REFERENCE_UNCERTAIN=.02, DATA_GAP=0.)

# An instantaneous level cannot stand in for an hour of diurnal movement.
# Expiring that level never by itself confirms recovery or permits learning.
REFERENCE_TTL = 30
# The local drift projection stops after eight steps. A flat continuation
# beyond that point is not independent evidence of the next normal level.
DRIFT_STEPS = 8
CONFIRM_SLOTS = 5
DEFER_SLOTS = 8


@dataclass(frozen=True, slots=True)
class Decision:
    state: str = "NORMAL"
    start: int | None = None
    age: int = 0
    reference: float | None = None
    reason: str = "within_noise"
    release: str | None = None
    support: int = 0
    local_reference: float | None = None

    @property
    def protected(self):
        return self.reference is not None or self.state in ("REFERENCE_UNCERTAIN", "DATA_GAP")


NORMAL = Decision()


def _candidate_band_health(raw: dict[int, float], timestamp: int) -> dict:
    """Describe a recent observed plateau without promoting it to a normal reference."""
    window_times = list(range(timestamp-59*STEP, timestamp+STEP, STEP))
    values = [raw[t] for t in window_times if t in raw]
    if len(values) != 60:
        return {
            "status": "insufficient_samples",
            "sample_count": len(values),
            "required_samples": 60,
            "classification_reference": False,
        }
    center = median(values)
    mad = median(abs(value-center) for value in values)
    spread = max(.002, 1.4826*mad)
    slope_per_slot = (values[-1]-values[0]) / 59
    slope_per_hour = slope_per_slot * 30
    previous_times = range(timestamp-779*STEP, timestamp-59*STEP, STEP)
    previous_values = [raw[t] for t in previous_times if t in raw]
    previous_center = median(previous_values) if len(previous_values) >= 60 else None
    shift_pct = 100*expm1(center-previous_center) if previous_center is not None else None
    stable = spread <= .025 and abs(slope_per_hour) <= .01
    return {
        "status": "stable_candidate" if stable else "unstable",
        "sample_count": len(values),
        "required_samples": 60,
        "center_value": expm1(center),
        "lower_value_2robust_sigma": max(0.0, expm1(center-2*spread)),
        "upper_value_2robust_sigma": expm1(center+2*spread),
        "robust_spread_log": spread,
        "robust_spread_pct": 100*expm1(spread),
        "slope_pct_per_hour": 100*expm1(slope_per_hour),
        "shift_pct_vs_previous_24h_median": shift_pct,
        "classification_reference": False,
    }


@dataclass
class Context:
    raw: dict[int, float] = field(default_factory=dict)
    clean: list[float] = field(default_factory=list)
    decisions: dict[int, Decision] = field(default_factory=dict)
    blocked: set[int] = field(default_factory=set)
    # Labels can mature after the forecast. They are never feature inputs.
    labels: dict[int, tuple[int, str]] = field(default_factory=dict)
    pending: set[int] = field(default_factory=set)
    source_times: dict[int, int] = field(default_factory=dict)
    interruptions: tuple[int, ...] = ()

    @cached_property
    def weekly_arrays(self):
        """Built only after build_context has finished inserting in time order."""
        import numpy as np
        return (np.fromiter(self.raw, dtype=np.int64, count=len(self.raw)),
                np.fromiter(self.raw.values(), dtype=np.float64, count=len(self.raw)))

    def decision(self, t):
        return self.decisions.get(t, NORMAL)

    def label(self, t, cutoff):
        if t in self.labels:
            at, state = self.labels[t]
            if at <= cutoff:
                return state
        return self.decision(t).state

    def weight(self, t, cutoff):
        return WEIGHT[self.label(t, cutoff)]

    def weekly(self, origin, target=None):
        # Recursive forecasts may change the lag vector, never the observed scale.
        observed = min(origin, next(reversed(self.raw)))
        d = self.decision(observed)
        anchor = d.start-STEP if d.protected and d.start is not None else observed
        target = target or origin+STEP
        # A later confirmation can release samples for subsequent estimates.
        # Reconstructing an earlier forecast must not see the later label.
        excluded = {t for t in range(anchor-15*STEP, anchor+STEP, STEP)
                    if t in self.blocked and self.label(t, observed) != "EXPECTED_TREND"}
        if d.protected and d.start is not None and target-d.start >= REFERENCE_TTL*STEP:
            # The frozen pre-event prefix is independent of the suspected new level.
            # First try the scale-invariant weekly shape matcher against that prefix.
            # This can recover a trustworthy old-level reference after a persistent
            # shift without learning the shift as normal or using post-event samples.
            scaled = pattern(self.raw, origin, target, anchor=anchor, excluded=excluded)
            if (scaled.matches >= 3 and scaled.confidence >= .4
                    and isfinite(scaled.expected) and scaled.spread <= .12):
                return scaled
            # Conservative absolute-level fallback remains unchanged.
            return historical_pattern(self.raw, origin, target, anchor, match_prefix=True)
        p = pattern(self.raw, origin, target, anchor=anchor, excluded=excluded)
        if p.matches < 2:
            fallback = historical_pattern(self.raw, origin, target, anchor, match_prefix=d.protected)
            if fallback.matches >= 3 and fallback.confidence >= .4:
                return fallback
        return p

    def describe(self, t):
        if t != next(reversed(self.raw)):
            raise ValueError("Guard diagnostics require the most recent observation")
        d = self.decision(t)
        p = self.weekly(t)
        slope = ((self.raw[t]-self.raw[t-5*STEP])/5
                 if all(t-i*STEP in self.raw for i in range(6)) else None)
        value = expm1(self.raw[t])
        clean = self.clean[-1]
        state = d.state
        source, reference = "model", None
        reference_reason = None
        minimum = 3 if d.age+1 >= REFERENCE_TTL else 2
        if p.source == "historical_median":
            minimum = 3
        if d.protected:
            source = "provisional"
            if d.age+1 >= REFERENCE_TTL and (p.matches < minimum or p.confidence < .4):
                rejected = getattr(p, "rejected_weeks", ()) or ()
                if rejected:
                    reasons = {}
                    for _, reason in rejected:
                        reasons[reason] = reasons.get(reason, 0) + 1
                    top = ",".join(f"{k}:{v}" for k, v in sorted(reasons.items(), key=lambda x: -x[1])[:4])
                    reference_reason = f"incompatible_weekly_prefix|{top}"
                else:
                    reference_reason = "incompatible_weekly_prefix"
            if (state not in ("REFERENCE_UNCERTAIN", "DATA_GAP")
                    and p.matches >= minimum and p.confidence >= .4 and isfinite(p.expected)):
                source, reference = p.source, p.expected
            elif d.local_reference is not None and reference_reason is None:
                source, reference = "pre_shock", d.local_reference
        if (state == "NORMAL" and slope is not None and p.confidence >= .6
                and abs(slope) > .001 and p.growth[0]*slope > 0 and p.agreement >= .6
                and abs(self.raw[t]-p.expected) < .06):
            state = "EXPECTED_TREND"
        matured = [{"slot_ms":stamp, "label":self.labels[stamp][1], "weight":self.weight(stamp, t)}
                   for stamp in range(max(d.start or t, t-SHORT_EVENT_SLOTS*STEP), t, STEP)
                   if stamp in self.labels and self.labels[stamp][0] == t]
        weekly_reference_ok = p.matches >= minimum and p.confidence >= .4 and isfinite(p.expected)
        rejection_counts = {}
        for _, reason in (getattr(p, "rejected_weeks", ()) or ()):
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        weekly_reference_status = (
            "guard_state_blocks_reference"
            if weekly_reference_ok and state in ("REFERENCE_UNCERTAIN", "DATA_GAP")
            else "available" if weekly_reference_ok else "insufficient_evidence"
        )
        reference_band_health = {
            "event_reference_status": "available" if source != "provisional" else "uncertain",
            "event_reference_source": source,
            "weekly_reference_status": weekly_reference_status,
            "weekly_required_matches": minimum,
            "weekly_match_count": p.matches,
            "weekly_valid_weeks": p.valid_weeks,
            "weekly_confidence": p.confidence,
            "weekly_spread_log": p.spread if isfinite(p.spread) else None,
            "weekly_rejection_counts": dict(sorted(rejection_counts.items())),
            "candidate_band": _candidate_band_health(self.raw, t),
        }
        return dict(guard_state=state, guard_start_ms=d.start, guard_age_slots=d.age,
                    reference_band_health=reference_band_health,
                    guard_revision="bounded-spike-v2",
                    historical_support=d.support, confirmation_required=CONFIRM_SLOTS,
                    protected_current=d.protected,
                    event_reference_available=source != "provisional",
                    event_reference_source=source,
                    event_reference_reason=reference_reason,
                    event_reference_log=reference,
                    guard_deviation_pct=100*expm1(self.raw[t]-d.reference) if d.reference is not None else None,
                    guard_reason="weekly_match" if state == "EXPECTED_TREND" else d.reason,
                    guard_reference=expm1(d.reference) if d.reference is not None else None,
                    reference_expired=d.age >= REFERENCE_TTL, weekly_source=p.source,
                    guard_release_reason=d.release, matured_labels=matured,
                    recovery_detected=state == "RECOVERY", training_sample_weight=self.weight(t, t),
                    weekly_target_ms=t+STEP, weekly_confidence=p.confidence, weekly_match_count=p.matches,
                    weekly_valid_weeks=p.valid_weeks, weekly_spread_log=p.spread,
                    weekly_direction_agreement=p.agreement, weekly_pattern_similarity=p.similarity,
                    weekly_scale_factor=p.scale if isfinite(p.scale) else None,
                    weekly_expected=expm1(p.expected) if isfinite(p.expected) else None,
                    weekly_rejected_weeks=list(getattr(p, "rejected_weeks", ()) or ()),
                    reference_uncertain_slots=d.age if (source == "provisional" or state == "REFERENCE_UNCERTAIN") else 0,
                    prolonged_reference_gap=(
                        (source == "provisional" or state == "REFERENCE_UNCERTAIN")
                        and d.age + 1 >= REFERENCE_TTL * 2
                    ),
                    live_slope=slope, historical_slope=p.growth[0]/5 if isfinite(p.growth[0]) else None,
                    raw_guard_difference_pct=100*(value-clean)/value if value else None,
                    persistence_error=expm1(self.raw[t-STEP])-value if t-STEP in self.raw else None)


@dataclass
class Shock:
    start: int
    base: float
    jump: float
    drift: float
    noise: float
    severe: bool
    compatible: int = 0
    support_mask: int = 0
    quiet: int = 0
    historical_seen: bool = False
    crossed_base: bool = False
    return_count: int = 0


def _detect(t, x, history):
    diff = x-history[-1]
    severe = diff <= log1p(-.10) or diff >= log1p(.20)
    if len(history) < 8:
        return Shock(t, history[-1], diff, 0., .002, severe) if abs(diff) >= .055 else None
    if abs(diff) < .038 and abs(x-history[-4]) < .09:
        return None
    changes = [b-a for a, b in zip(history, list(history)[1:])]
    drift = median(changes)
    noise = max(.002, 1.4826*median(abs(v-drift) for v in changes))
    if (severe or abs(diff-drift) >= min(.135, max(.039, 4.8*noise))
            or abs(x-history[-4]-4*drift) >= max(.09, 6*noise)):
        jump = diff if abs(diff) >= .038 else x-history[-4]
        return Shock(t, history[-1], jump, max(-.008, min(.008, drift)), noise, severe)
    return None


def _advance(ctx, shock, t, x):
    age = (t-shock.start)//STEP
    base = shock.base
    delta = x-base
    tol = min(.05, max(.012, 2.5*shock.noise))
    stamps = reversed(ctx.raw)
    next(stamps)
    prior = next(stamps)
    previous_raw = ctx.raw[prior]
    p = ctx.weekly(prior, t)
    reference = max(0., base+shock.drift*min(age+1, DRIFT_STEPS))
    reliable = p.matches >= 2 and p.confidence >= .4
    if reliable:
        shock.historical_seen = True
        reference = p.expected
    short = age <= SHORT_EVENT_SLOTS and abs(delta) <= max(tol, min(.06, .25*abs(shock.jump)))
    if 0 < age <= SHORT_EVENT_SLOTS:
        shock.crossed_base |= delta*shock.jump < 0
        near = (shock.crossed_base and delta*shock.jump > 0 and x > 0
                and abs(delta) <= .05 and p.source == "scaled_shape"
                and p.matches >= 3 and p.confidence >= .6 and abs(x-p.expected) <= .055)
        shock.return_count = shock.return_count+1 if near else 0
        adjacent = t-STEP in ctx.raw
        short = short or (shock.return_count >= 2 and adjacent
                          and abs(x-ctx.raw[t-STEP]) <= .02)
    if age and x > 0 and (short or (age < REFERENCE_TTL and abs(delta) <= tol) or
                (5 < age < REFERENCE_TTL and not shock.severe and reliable
                 and abs(x-reference) <= tol and p.confidence >= .6)):
        reason = "SHORT_SPIKE" if short else "return_to_reference"
        if short:
            for stamp in range(shock.start, t, STEP):
                if stamp in ctx.raw:
                    ctx.labels[stamp] = (t, "SHORT_SPIKE")
        return Decision("RECOVERY", shock.start, age, reason=reason, release="returned"), x, None

    change = x-previous_raw
    shock.severe |= change <= log1p(-.10) or change >= log1p(.20)
    quiet = prior == t-STEP and abs(change) <= min(.045, max(.018, 4*shock.noise))
    shock.quiet = shock.quiet+1 if quiet else 0
    if age >= 15:
        absolute = historical_pattern(ctx.raw, t-STEP, t, shock.start-STEP)
        supported = (quiet and x > 0 and absolute.matches >= 3 and absolute.confidence >= .4
                     and absolute.spread <= .12
                     and abs(x-absolute.expected) <= min(.10, max(.04, 2*absolute.spread)))
        if abs(change) >= .10 or x <= 0:
            shock.support_mask = 0
        shock.support_mask = ((shock.support_mask << 1) | int(supported)) & ((1 << (CONFIRM_SLOTS+2))-1)
        votes = shock.support_mask.bit_count()
        if votes >= CONFIRM_SLOTS and (shock.support_mask & 3) == 3:
            return Decision("RECOVERY", shock.start, age, reason="historical_level",
                            release="independent_weekly_confirmation", support=votes), x, None
    if age >= REFERENCE_TTL:
        if shock.quiet >= 2 and recurring_level(ctx.raw, t, shock.start-STEP):
            return Decision("RECOVERY", shock.start, age, reason="recurring_level",
                            release="independent_weekly_confirmation"), x, None
        if reliable and p.matches >= 3 and p.spread <= .12:
            return Decision("POSSIBLE_INCIDENT", shock.start, age, reference,
                            "confirming_recovery" if supported else "historical_deviation",
                            support=votes), x, shock
        return Decision("REFERENCE_UNCERTAIN", shock.start, age,
                        reason="incompatible_weekly_prefix", support=votes), x, shock
    close = max(.025, min(.085, 2*p.spread+tol))
    matches = sum(move*delta > 0 and abs(move-delta) <= close for move in p.moves)
    compatible = (not shock.severe and p.confidence >= .4 and matches >= 2
                  and abs(x-reference) <= close and delta*shock.jump > 0)
    shock.compatible = shock.compatible+1 if compatible else 0
    wait = 1 if p.confidence >= .8 else 3 if p.confidence >= .6 else 5 if p.confidence >= .4 else 8
    if age >= wait and shock.compatible >= 2:
        for stamp in range(max(shock.start, t-min(DEFER_SLOTS, shock.compatible-1)*STEP), t, STEP):
            ctx.labels[stamp] = (t, "EXPECTED_TREND")
        return Decision("EXPECTED_TREND", shock.start, age, reason="weekly_match",
                        release="confirmed_trend"), x, None

    severe = shock.severe or x-reference < -.12 or x-reference > .20
    if severe:
        state, reason = "POSSIBLE_INCIDENT", "extreme_change"
    elif age >= max(5, wait):
        state, reason = "SUSTAINED_CHANGE", "persistent_shift"
    else:
        state, reason = "SUSPECTED_SHOCK", "awaiting_confirmation"
    delay = 1 if compatible else max(2, min(3, wait))
    hold = severe or shock.jump >= log1p(.15)
    if hold:
        delay = SHORT_EVENT_SLOTS
    blend = min(1., max(0., (age-delay+1)/3))
    live = max(0., reference + blend*(x-reference))
    local = (max(0., base+shock.drift*min(age+2, DRIFT_STEPS))
             if not shock.historical_seen and (age+2 <= DRIFT_STEPS or
                 (hold and age < SHORT_EVENT_SLOTS)) else None)
    return Decision(state, shock.start, age, reference, reason,
                    support=shock.support_mask.bit_count(), local_reference=local), live, shock


def build_context(times, values, *, breaks=None, observations=None):
    ctx = Context()
    if breaks is not None:
        ctx.interruptions = tuple(sorted(breaks))
        if observations is not None:
            ctx.source_times = {int(r["timestamp_ms"]): int(r.get("source_timestamp_ms", r["timestamp_ms"]))
                                for r in observations}
    history = deque(maxlen=30)
    shock = previous = None
    for stamp, value in zip(times, values, strict=True):
        t, value = int(stamp), float(value)
        if previous is not None and t <= previous:
            raise ValueError("Expected strictly ordered, unique observations")
        gap = previous is not None and (t-previous != STEP or (breaks is not None and t in breaks))
        small_hole = previous is not None and 0 < t-previous <= 5*STEP
        explicit_break = breaks is not None and t in breaks
        previous = t
        if gap and not explicit_break and small_hole and isfinite(value) and value >= 0:
            if shock is None:
                history.clear()
        elif gap or not isfinite(value) or value < 0:
            history.clear()
            shock = None
            ctx.decisions[t] = Decision("DATA_GAP", reason="missing_or_invalid")
            ctx.blocked.add(t)
            if not isfinite(value) or value < 0:
                ctx.clean.append(float("nan"))
                continue
        x = ctx.raw[t] = log1p(value)
        if shock is None and history:
            shock = _detect(t, x, history)
        if shock is not None:
            d, live, shock = _advance(ctx, shock, t, x)
            ctx.decisions[t] = d
            if d.protected:
                ctx.blocked.add(t)
            if d.release:
                history.clear()
                if d.release == "returned" and d.start is not None:
                    clean = []
                    stamp = d.start-STEP
                    while len(clean) < history.maxlen and stamp in ctx.raw and stamp not in ctx.blocked:
                        clean.append(ctx.raw[stamp])
                        stamp -= STEP
                    history.extend(reversed(clean))
                elif d.release == "independent_weekly_confirmation":
                    history.extend(ctx.raw[t-i*STEP] for i in range(4, 0, -1)
                                   if t-i*STEP in ctx.raw)
            if live != x:
                value = expm1(live)
            x = live
        history.append(x)
        ctx.clean.append(value)
    if shock is not None and not shock.severe and previous-shock.start <= DEFER_SLOTS*STEP:
        ctx.pending.update(range(shock.start, previous+STEP, STEP))
    return ctx


def normal_context(times, values):
    ctx = build_context(times, values)
    return ctx.clean, ctx.blocked
