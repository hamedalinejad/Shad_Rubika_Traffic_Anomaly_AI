import json
import time
from pathlib import Path
import pytest
from ai_engine.dual_worker import DualAIWorker
from ai_engine.dual_models import MODEL_VERSION
from ai_engine.dual_worker import FEATURE_VERSION
from collector_v4.grid import DAY_MS, STEP_MS, due_slot


def test_daily_refresh_boundary(tmp_path, monkeypatch):
    worker = DualAIWorker.__new__(DualAIWorker)
    worker.report_path = tmp_path/'report.json'
    worker.retrain_ms = DAY_MS
    worker._read_worker_status = lambda: {}
    worker.selected_state = type('State', (), {'status':lambda self: {'models':[]}})()
    now = 1800000000000
    monkeypatch.setattr(time, 'time', lambda: now/1000)
    for age, reason in [(DAY_MS-1,None),(DAY_MS,'scheduled_24h_refresh'),(DAY_MS+1,'scheduled_24h_refresh')]:
        worker.report_path.write_text(json.dumps(dict(engine_version=6,model_version=MODEL_VERSION,
            feature_version=FEATURE_VERSION,status='ready_for_shadow',trained_at_ms=now-age)))
        assert worker._training_reason() == reason
        assert worker._need_training() == bool(reason)


def test_foundation_gaps_and_future():
    pytest.importorskip('torch')
    from run_foundation import prepare
    now = 1800000000000
    end = due_slot(now)
    rows = [dict(timestamp_ms=end-i*STEP_MS,value=100+i) for i in range(-2,1800) if i!=55]
    origin, x, windows = prepare(rows, now)
    assert origin == end and x[0,-1] == 100 and x.isnan().sum() == 1
    assert windows.isfinite().all() and windows.min()>155
    with pytest.raises(ValueError):
        prepare(rows[5:],now)


@pytest.mark.parametrize('name',['toto','chronos'])
def test_head_fit_and_reload(name,tmp_path):
    from offline import WEIGHTS as root
    if not (root/'amazon'/'chronos-3-mini'/'model.safetensors').exists():
        pytest.skip('Run setup_foundation.py first')
    torch = pytest.importorskip('torch')
    from run_foundation import Family, process, CONTEXT, H
    torch.set_num_threads(2)
    family = Family(name,root)
    now = 1800000000000
    x = torch.arange(CONTEXT+H).float().sin()+20
    args = (due_slot(now),x[:CONTEXT][None], x.repeat(16,1))
    first = process(family,tmp_path,args,now)
    second = process(family,tmp_path,args,now+DAY_MS-1)
    assert first['future']==second['future']
    assert len(first['future'])==10 and all(sorted(p)==p for p in first['future'])
    assert first['info']['trained']==second['info']['trained']
    assert process(family,tmp_path,args,now+DAY_MS)['info']['trained']==now+DAY_MS
