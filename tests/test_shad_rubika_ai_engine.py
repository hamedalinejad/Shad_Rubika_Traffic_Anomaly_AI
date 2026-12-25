import numpy as np
from src.session_spike import compute_short_term_impulse_signal, compute_session_spike_signal


def test_generic_impulse_preserves_sessions_compatibility():
    ts = np.arange(100, dtype=np.int64) * 120_000 + 60_000
    values = np.full(100, 1_000.0)
    values[80:] = 1_300.0
    generic = compute_short_term_impulse_signal(ts, values)
    legacy = compute_session_spike_signal(ts, values)
    assert np.array_equal(generic['spike_detected'], legacy['spike_detected'])
    assert generic['spike_direction'][80] == 'UP'


def test_impulse_resets_across_missing_grid_slot():
    ts = np.arange(100, dtype=np.int64) * 120_000 + 60_000
    ts[80:] += 120_000
    values = np.full(100, 1_000.0)
    values[80:] = 1_300.0
    result = compute_short_term_impulse_signal(ts, values)
    assert not result['spike_detected'][80]
