"""One independent event stream per model and signal. Weekly values are descriptive."""
from math import isfinite
from statistics import median

from ai_engine import band_evidence
from ai_engine.graph_config import config
from collector_v4.observed_events import detect
from ai_engine.weekly import WEEKS, weekly_values
from collector_v4.grid import DAY_MS as DAY, STEP_MS as STEP, source_breaks  # noqa: F401 - API exports

LOOKBACK = WEEKS * 7
WARM = 180 * STEP


def _pct(value, base):
    return round(100 * (value/base-1), 2) if base and base > 0 else None


def _classify(band, value, count, gap):
    """Keep side and episode history intact; classify only with as-issued evidence."""
    if gap:
        return "DATA_GAP", "missing_previous_slot"
    info = band.get("origin_context", {})
    side = band["side"]
    expected = info.get("weekly_expected")
    weekly = (expected is not None and info.get("weekly_confidence", 0) >= .6
              and info.get("weekly_match_count", 0) >= 2
              and info.get("weekly_direction_agreement", 0) >= .6
              and info.get("guard_state") in ("NORMAL", "EXPECTED_TREND")
              and abs(value-expected) <= .045*max(1., expected)
              and (info.get("historical_slope") or 0)*(info.get("live_slope") or 0) > 0
              and abs(info.get("live_slope") or 0) >= .001)
    if not side:
        return ("EXPECTED_TREND", "weekly_match") if weekly else ("NORMAL", "inside_band")
    center = band["normal"]
    distance = abs(value-center)/max(1., center)
    guard = info.get("guard_state")
    guarded_excursion = guard in ("POSSIBLE_INCIDENT", "SUSPECTED_SHOCK", "SUSTAINED_CHANGE")
    if distance >= .10 or guard == "POSSIBLE_INCIDENT" or (guarded_excursion and distance >= .05):
        return ("ABNORMAL_INCREASE" if side > 0 else "ABNORMAL_DROP"), "severe_deviation"
    if weekly and (info["live_slope"]*side > 0) and distance < .06:
        return "EXPECTED_TREND", "weekly_match_outside_band"
    if count >= 3:
        return ("ABNORMAL_INCREASE" if side > 0 else "ABNORMAL_DROP"), "persistent_exit"
    return ("WATCH", "first_exit") if count == 1 else ("UNEXPECTED_CHANGE", "repeated_exit")


def analyze(rows, start, end, *, root, sid):
    data = {int(r['timestamp_ms']): float(r['value']) for r in rows
            if int(r['timestamp_ms']) <= end and isfinite(float(r['value'])) and float(r['value']) >= 0}
    evidence, failures, pending = band_evidence.load(root, sid, rows, start-WARM, end)
    tolerance = config.profile(sid).max_sample_gap_seconds
    breaks = source_breaks(rows, tolerance)
    changes = detect(data, start, end, breaks=breaks if tolerance else None)
    points, events, active = [], [], {}
    previous = None

    def close(name, reason, at):
        event = active.pop(name, None)
        if event is not None:
            event.update(status=reason, end=at)

    for t in sorted(k for k in data if k >= start-WARM):
        gap = previous is not None and (t in breaks if tolerance else t-previous != STEP)
        if gap:
            for name in list(active):
                close(name, 'gap', previous)
        previous = t
        value = data[t]
        bands = evidence.get(t, {})
        for name in config.profile(sid).models:
            band = bands.get(name)
            if band is None or 'side' not in band:
                close(name, 'unknown', t-STEP)
                continue
            sign = band['side']
            source = band.get("origin_context", {}).get("reference_source")
            if name in active and active[name]["reference_source"] != source:
                close(name, "reference_change", t-STEP)
            length = active[name]['count'] if name in active and active[name]['direction'] == sign else 0
            band["classification"], band["anomaly_reason"] = _classify(band, value, length+1, gap)
            if sign == 0:
                band['returned'] = name in active
                close(name, 'resolved', t)
                continue
            if name in active and active[name]['direction'] != sign:
                close(name, 'reversal', t-STEP)
            edge = band['upper'] if sign > 0 else band['lower']
            distance = abs(value-band['normal']) / max(1e-12, abs(edge-band['normal']))
            if name not in active:
                event = dict(model=name, start=t, end=None, direction=sign, status='open', reference_source=source,
                             peak=t, peakRatio=0., count=0, last=t, warm=band['n'] < band_evidence.WARM_SAMPLES)
                events.append(event)
                active[name] = event
            event = active[name]
            event['last'] = t
            event['count'] += 1
            if distance > event['peakRatio']:
                event.update(peak=t, peakRatio=round(distance, 5), peakValue=value,
                             peakExpected=band['normal'], peakPct=_pct(value, band['normal']), edge=edge)

        if t >= start:
            weekly = list(weekly_values(data, t))
            valid = [v for v in weekly if v is not None]
            points.append(dict(t=t, value=value, gap=gap, change=changes.get(t), bands=bands, lastWeek=weekly[0],
                               weekPct=_pct(value, weekly[0]), weeks=len(valid),
                               weeklyMedian=median(valid) if valid else None))
    return dict(points=points, events=[e for e in events if e['last'] >= start or
                                       (e['status']=='resolved' and e['end'] >= start)],
                unavailable=failures, pending=pending)
