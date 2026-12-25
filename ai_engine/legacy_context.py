"""Frozen 1.3.6 input policy for shadow comparisons only."""
from collections import deque
from math import log1p, expm1
from statistics import median
from collector_v4.grid import STEP_MS as STEP
from ai_engine.weekly import WEEK, WEEKS, slot


def normal_context(times, values):
    """Return a separate series and timestamps unsuitable for immediate learning."""
    clean, blocked, excursions = [], set(), {}
    history = deque(maxlen=30)
    active = None
    prev = None
    for stamp, value in zip(times, values):
        t, value = int(stamp), float(value)
        x = log1p(max(0.,value))
        if prev is None or t-prev != STEP:
            history.clear()
            active = None
        prev = t
        if active is None and len(history)>=8:
            diff = x-history[-1]
            if abs(diff) >= .038 or abs(x-history[-4]) >= .09:
                steps = [b-a for a,b in zip(history,list(history)[1:])]
                drift = median(steps)
                noise = max(.002,1.4826*median(abs(d-drift) for d in steps))
                if (abs(diff-drift)>=min(.135,max(.039,4.8*noise)) or
                    abs(x-history[-4]-4*drift)>=max(.09,6*noise)):
                    active = (t,median(list(history)[-3:]),max(-.004,min(.004,drift)),min(.055,max(.018,2.5*noise)))
        if active is not None:
            start,base,slope,tol = active
            age = (t-start)//STEP
            expected = max(0.,base+slope*min(age+1,8))
            delta = x-expected
            if abs(delta)<=tol or age>=60:
                active = None
            else:
                # Credit prior excursions only at the same minute and with
                # similar direction and scale. A sustained incident counts once per week.
                matches = []
                for w in range(1,WEEKS+1):
                    old = t-w*WEEK
                    d = excursions.get(old)
                    if d is not None and slot(t)==slot(old) and .65<=d/delta<=1.45:
                        matches.append(d)
                excursions[t] = delta
                trust = (0.,.20,.60,1.)[min(3,len(matches))]
                reference = expected + trust*(median(matches) if matches else 0.)
                # One hour of protection, followed by a one-hour transition.
                blend = max(0.,(age-30)/30)
                if trust < 1:
                    blocked.add(t)
                    x = max(0.,reference*(1-blend)+x*blend)
                    value = expm1(x)
        history.append(x)
        clean.append(value)
    return clean,blocked
