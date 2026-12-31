"""One-step monitoring intervals, frozen when an individual model issues its forecast."""
from collections import defaultdict
from contextlib import closing
from datetime import datetime
import math
import json
import sqlite3
import time

import numpy as np
from collector_v4.grid import STEP_MS as STEP, DAY_MS as DAY, source_breaks
from ai_engine.weekly import slot
from ai_engine.normal_context import REFERENCE_TTL

from ai_engine.contracts import ALL_MODELS as FAMILIES, REFERENCE_POLICY  # noqa: F401 - public model list
from ai_engine.graph_config import config
TARGET = .99
TRAIL = 28 * DAY
WARM_SAMPLES = 360
INITIAL_FACTOR = 2.01  # Gaussian q.995 / q.90, a starting estimate only.


def path_for(root, sid, name):
    return root / 'data' / 'quality' / sid / name / 'issued.sqlite'


def _receipt(row):
    try:
        stamp = datetime.fromisoformat(row['collected_at_utc'])
        if stamp.tzinfo is not None:
            return int(stamp.timestamp() * 1000)
    except (ValueError, OverflowError, KeyError, TypeError):
        pass
    return None


def _regime(origin, context, profile):
    day, minute = slot(origin+STEP)
    slope = profile["live_slope"] or 0.
    direction = 0 if abs(slope) < .001 else (1 if slope > 0 else -1)
    raw = context.raw
    changes = [raw[t]-raw[t-STEP] for t in range(origin-14*STEP, origin+STEP, STEP)
               if t in raw and t-STEP in raw]
    volatility = float(np.median(np.abs(changes))) if changes else 0.
    return f"{day}:{minute//120}:{direction}:{int(abs(slope)>.006)}:{int(volatility>.01)}:{int(profile['weekly_confidence']>=.6)}"


def _limits(db, origin, issued, band, observations, sid=None, *, context, regime, normal):
    # The current target is not in this window. Each timestamp contributes
    # at most one as-issued interval, even across a restart or model switch.
    lower = origin - TRAIL + STEP
    seen = {int(p['timestamp_ms']): p for p in observations
            if lower <= int(p['timestamp_ms']) <= origin}
    protected = context.blocked
    pairs = {}
    for t, sent, m, group, policy in db.execute('''
            SELECT b.target,b.issued,c.normal,c.regime,c.policy FROM bands b
            JOIN limits e USING(target,issued)
            JOIN monitoring c USING(target,issued)
            WHERE b.target BETWEEN ? AND ? AND b.target-b.origin=?
            ORDER BY b.target,b.issued''', (lower, origin, STEP)):
        row = seen.get(t)
        if policy != REFERENCE_POLICY or row is None or (t in protected and context.label(t, origin) != "EXPECTED_TREND"):
            continue
        received = _receipt(row)
        if received is None or not t-STEP <= sent < received <= min(issued, t+10*60000):
            continue
        value = float(row['value'])
        if math.isfinite(value) and value >= 0:
            pairs[t] = (m, value, group)

    # Anchor range to *realized errors*, not an unconditional multiple of
    # q10/q90. A poor q90 can otherwise make a severe spike invisible.
    lo, _, mid, _, hi = band
    n = len(pairs)
    # Robust short-term scale from contiguous previous samples only.
    recent = sorted(seen)[-181:]
    moves = [math.log1p(float(seen[t]['value']))-math.log1p(float(seen[p]['value']))
             for p,t in zip(recent,recent[1:]) if t-p==STEP and t not in protected and p not in protected]
    if len(moves)>=12:
        moves = np.asarray(moves, dtype=np.float64)
        recent_noise = 1.4826*float(np.median(np.abs(moves-np.median(moves))))
        bootstrap = min(1., max(.008, 3.1*recent_noise))
    else:
        bootstrap = .06
    center_log = math.log1p(mid)
    initial = [max(.65*bootstrap, min(1.5*bootstrap,INITIAL_FACTOR*abs(math.log1p(v)-center_log)))
               for v in (lo,hi)]
    widths = initial
    if n>=60:
        ordered = sorted(pairs)
        errors = np.array([math.log1p(pairs[t][1])-math.log1p(pairs[t][0]) for t in ordered])
        def radius(residuals):
            values = np.abs(residuals)
            q90 = float(np.quantile(values,.90))
            rank = min(len(values), math.ceil((len(values)+1)*TARGET))-1
            # A few very large misses must not determine the regular Shad/Rubika
            # monitoring envelope. Keep this bounded robust cap for both traffic
            # and sessions; irregular WAN behavior stays unchanged.
            limit = 2.25*q90
            if sid in ('SHAD_RUBIKA_TRAFFIC', 'SHAD_RUBIKA_SESSIONS'):
                limit = min(1.55*q90, 3.35*float(np.median(values)))
                limit = max(limit,q90)
            return max(.003, min(float(np.partition(values,rank)[rank]), limit))
        long = radius(errors)
        local = radius(errors[-180:])
        typical = .6*long+.4*local
        # Shrink sparse weekday/time buckets toward the pooled error scale.
        # Regimes are assigned at issue, before the target can change the slope.
        for offset, strength in ((2, .35), (1, .40), (0, .45)):
            suffix = regime.split(":", offset)[-1]
            similar = errors[[pairs[t][2].split(":", offset)[-1] == suffix for t in ordered]]
            if len(similar) >= 60:
                alpha = strength*len(similar)/(len(similar)+180)
                typical += alpha*(radius(similar)-typical)
        mix = min(1., n/WARM_SAMPLES)
        widths = []
        for sign, seed in zip((-1,1),initial):
            directional = errors*sign
            side = directional[directional>0]
            target = typical
            if len(side)>=120:
                target = .65*typical+.35*min(1.6*typical,radius(side))
            widths.append(min(1., (1-mix)*seed+mix*target))
    center_log = math.log1p(normal)
    low = max(0.,math.expm1(center_log-widths[0]))
    high = math.expm1(center_log+widths[1])
    return low, high, n, (high-low)/max(1e-8,hi-lo)




def record(root, sid, name, origin, version, band, observations, *, context=None, shadow=None,
           residual_shadow=None, following=()):
    """Call only after the actual model ledger has committed this prediction."""
    try:
        path = path_for(root, sid, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        band = tuple(map(float, band))
        lo, l, mid, u, hi = band
        if not (0 <= lo <= l <= mid <= u <= hi and math.isfinite(hi)):
            return
        if context is None:
            from ai_engine.normal_context import build_context
            data = {int(r["timestamp_ms"]): r["value"] for r in observations if r["timestamp_ms"] <= origin}
            stamps = sorted(data)
            context = build_context(stamps, (data[t] for t in stamps))
        profile = context.describe(origin)
        regime = _regime(origin, context, profile)
        normal = mid
        reference_source = profile["event_reference_source"]
        ref = profile["event_reference_log"]
        if ref is not None:
            # Only retain a bounded model-specific trend during a suspected incident.
            trend = math.log1p(mid)-math.log1p(context.clean[-1])
            normal = math.expm1(max(0., ref+.25*max(-.02, min(.02, trend))))
        # Full guard diagnostics are logged once per signal. Keep the four
        # parallel evidence streams compact for large dashboard queries.
        fields = ("guard_state", "guard_age_slots", "guard_reason", "guard_release_reason",
                  "historical_support", "guard_deviation_pct", "weekly_spread_log",
                  "weekly_source", "weekly_expected", "weekly_match_count",
                  "weekly_confidence", "weekly_direction_agreement", "live_slope", "historical_slope")
        metadata = {k:profile[k] for k in fields}
        metadata.update(reference_policy=REFERENCE_POLICY, reference_source=reference_source,
                        reference_reason=profile.get("event_reference_reason"),
                        shadow_mid=shadow, residual_shadow=residual_shadow,
                        persistence=math.expm1(context.raw[origin]))
        with closing(sqlite3.connect(path, timeout=2)) as db, db:
            db.execute('''CREATE TABLE IF NOT EXISTS bands(
              target INTEGER,origin INTEGER,issued INTEGER,version TEXT,lo REAL,l REAL,mid REAL,u REAL,hi REAL,
              PRIMARY KEY(target,issued))''')
            db.execute('''CREATE TABLE IF NOT EXISTS limits(
              target INTEGER,issued INTEGER,lower REAL,upper REAL,n INTEGER,factor REAL,
              PRIMARY KEY(target,issued))''')
            db.execute('''CREATE TABLE IF NOT EXISTS monitoring(
              target INTEGER,issued INTEGER,normal REAL,regime TEXT,metadata TEXT,
              policy INTEGER, PRIMARY KEY(target,issued))''')
            if "policy" not in {row[1] for row in db.execute("PRAGMA table_info(monitoring)")}:
                db.execute("ALTER TABLE monitoring ADD COLUMN policy INTEGER")
            # One writer owns this signal/model ledger. Avoid holding a write
            # lock during the receipt scan and conditional quantile calculation.
            bounds = None
            if reference_source != "provisional":
                bounds = _limits(db, origin, int(time.time()*1000), band, observations, sid,
                                 context=context, regime=regime, normal=normal)
            # Freeze the real later horizons at issue time. Keep them separate
            # from the two-minute residuals used to fit monitoring widths.
            gap = config.profile(sid).max_sample_gap_seconds
            if gap and bounds is not None:
                extra = {}
                for h, values in enumerate(following[:(gap*1000-1)//STEP], 2):
                    quantiles = list(map(float, values))
                    if (len(quantiles) != 5 or quantiles != sorted(quantiles)
                            or quantiles[0] < 0 or not all(map(math.isfinite, quantiles))):
                        continue
                    center = normal if ref is not None else quantiles[2]
                    scale = (1+center)/(1+normal)
                    extra[str(h)] = [*quantiles, max(0., (1+bounds[0])*scale-1),
                                     (1+bounds[1])*scale-1, center]
                metadata["following"] = extra
            metadata = json.dumps(metadata, allow_nan=False, separators=(",", ":"))
            db.execute('BEGIN IMMEDIATE')
            # A restart or a second inference pass for the same origin
            # cannot replace an already issued forecast or its event evidence.
            if db.execute("SELECT 1 FROM bands WHERE target=? AND origin=? LIMIT 1",
                          (origin+STEP, origin)).fetchone():
                return
            for table in ('bands', 'limits', 'monitoring'):
                db.execute(f'DELETE FROM {table} WHERE target<?', (origin-106*DAY,))
            issued = int(time.time()*1000)
            db.execute('INSERT OR IGNORE INTO bands VALUES(?,?,?,?,?,?,?,?,?)',
                       (origin+STEP, origin, issued, str(version), *band))
            if bounds is not None:
                db.execute('INSERT OR IGNORE INTO limits VALUES(?,?,?,?,?,?)',
                           (origin+STEP, issued, *bounds))
            db.execute('''INSERT OR IGNORE INTO monitoring
                          (target,issued,normal,regime,metadata,policy) VALUES(?,?,?,?,?,?)''',
                       (origin+STEP, issued, normal, regime, metadata,
                        REFERENCE_POLICY if reference_source != "provisional" else 0))
    except (OSError, ValueError, TypeError, KeyError, OverflowError, sqlite3.Error) as exc:
        print("Band archive unavailable", sid, name, type(exc).__name__, flush=True)


def revision(root, sid):
    stamp = []
    for name in config.profile(sid).models:
        path = path_for(root, sid, name)
        for file in (path, path.with_name("quality.sqlite")):
            try:
                st = file.stat()
                stamp.append((st.st_mtime_ns, st.st_size))
            except OSError:
                stamp.append(None)
    return tuple(stamp)


def _records(path, start, end):
    cutoff = end + 1
    if path.is_file():
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=.5)) as db:
            cutoff = db.execute("SELECT MIN(target) FROM bands").fetchone()[0] or cutoff
            has_limits = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='limits'").fetchone()
            fields = "e.lower,e.upper,e.n" if has_limits else "NULL,NULL,NULL"
            join = "LEFT JOIN limits e USING(target,issued)" if has_limits else ""
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='monitoring'").fetchone():
                fields += ",COALESCE(c.normal,b.mid),c.metadata"
                join += " LEFT JOIN monitoring c USING(target,issued)"
            else:
                fields += ",b.mid,NULL"
            for row in db.execute(f'''SELECT b.target,b.issued,b.lo,b.l,b.mid,b.u,b.hi,{fields}
                FROM bands b {join} WHERE b.target BETWEEN ? AND ? AND b.target-b.origin=?
                ORDER BY b.target,b.issued''', (start, end, STEP)):
                yield row, True
    # Do not retroactively label older predictions with a newly fitted interval.
    old = path.with_name('quality.sqlite')
    if start < cutoff and old.is_file():
        with closing(sqlite3.connect(old.resolve().as_uri()+'?mode=ro', uri=True, timeout=.5)) as db:
            for row in db.execute('''SELECT target,issued,lo,l,m,u,hi,NULL,NULL,NULL,m,NULL FROM history
                WHERE h=1 AND target BETWEEN ? AND ? AND target-origin=? ORDER BY target,issued''',
                (start, min(end, cutoff-1), STEP)):
                yield row, False


def load(root, sid, rows, start, end):
    gap = config.profile(sid).max_sample_gap_seconds
    next_slot = {}
    if gap:
        breaks = source_breaks(rows, gap)
        stamps = sorted(int(p["timestamp_ms"]) for p in rows)
        next_slot = {a:b for a,b in zip(stamps, stamps[1:]) if b not in breaks and b <= end}
    actual = {int(p['timestamp_ms']): p for p in rows if start <= int(p['timestamp_ms']) <= end}
    received = {t: _receipt(p) for t, p in actual.items()}
    points = defaultdict(dict)
    errors, pending = [], {}
    for name in config.profile(sid).models:
        try:
            for (t, issued, lo, l, mid, u, hi, lower, upper, n, normal, metadata), published in _records(
                    path_for(root, sid, name), start-gap*1000, end+STEP):
                if issued < t-STEP or not (0 <= lo <= l <= mid <= u <= hi and math.isfinite(hi)):
                    continue
                info = json.loads(metadata) if metadata else {}
                following = info.pop("following", {})
                origin = t-STEP
                if gap and t <= end and t not in actual:
                    target = next_slot.get(origin)
                    if target is None or target < start or (target-origin) % STEP:
                        continue
                    h = (target-origin)//STEP
                    if str(h) not in following:
                        continue
                    lo,l,mid,u,hi,lower,upper,normal = following[str(h)]
                    t = target
                    info.update(forecast_horizon_steps=h, forecast_origin_ms=origin)
                    for key in ("weekly_expected", "shadow_mid", "residual_shadow"):
                        info.pop(key, None)
                valid = (published and lower is not None and upper is not None
                         and 0 <= lower <= normal <= upper and math.isfinite(upper))
                # Preserve the original forecast and bounds for inspection. Do
                # not let a legacy stuck reference drive new alarms or scoring.
                unverified_level = (info.get("reference_source") == "historical_median"
                                    and (info.get("reference_policy") or 0) < 5)
                expired = unverified_level or (not info.get("reference_policy") and
                           info.get("guard_age_slots", 0) + 1 >= REFERENCE_TTL and
                           info.get("guard_state") in ("POSSIBLE_INCIDENT", "SUSTAINED_CHANGE"))
                provisional = info.get("reference_source") == "provisional"
                future = t == end+STEP
                if future and (not published or end not in actual):
                    continue
                if not future and (not received.get(t) or issued >= received[t]):
                    continue
                item = dict(published=published, mid=mid, lo=lo, hi=hi, l=l, u=u, issued_ms=issued)
                if info:
                    item["origin_context"] = info
                if expired or provisional:
                    item.update(classification="REFERENCE_UNCERTAIN",
                                anomaly_reason="legacy_reference" if expired else
                                info.get("reference_reason") or ("insufficient_reference"
                                if info.get("reference_policy", 0) >= 4 else "expired_without_consensus"))
                    if expired and valid:
                        item["archived_bounds"] = [lower, upper]
                elif valid:
                    item.update(normal=normal, lower=lower, upper=upper, n=n)
                if future:
                    pending.setdefault(name, dict(item, t=t, pending=True))
                    continue
                item["received_ms"] = received[t]
                if "lower" in item:
                    value = float(actual[t]['value'])
                    item["side"] = 1 if value > upper else -1 if value < lower else 0
                points[t].setdefault(name, item)
        except (sqlite3.Error, OSError, ValueError, TypeError, KeyError):
            errors.append(name)
    return points, errors, pending
