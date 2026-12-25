import json
import numpy as np
from ai_engine.model import build_feature_rows,FEATURE_NAMES
from ai_engine.dual_models import live_feature_dict
from ai_engine.compact_metrics import score
from ai_engine.diagnostic_log import DiagnosticLog,MAX_BYTES


def test_own_series_only():
    # Keep six prior weekly lookups after the Unix epoch on Windows.
    ts=1_800_000_000_000+np.arange(900)*120000+60000
    own=100+np.sin(ts)
    assert len(FEATURE_NAMES)==44 and not any('peer' in k for k in FEATURE_NAMES)
    with_peer=build_feature_rows(ts,own,ts,np.ones(900)*999999)
    without=build_feature_rows(ts,own)
    for a,b in zip(with_peer,without):
        np.testing.assert_equal(a,b)
    assert without[0].shape[1] == len(FEATURE_NAMES)
    np.testing.assert_equal(live_feature_dict(ts,own,[],[]),live_feature_dict(ts,own,ts,own[::-1]))


def test_correct_scores():
    result=score({120000:[70,75,80,85,90]}, {0:95,120000:100})
    assert result['wape']==20 and result['bias']==-20 and result['naive']==5
    assert result['above']==1 and result['score80']==120 and result['width80']==20


def test_jsonl_size(tmp_path):
    log=DiagnosticLog(tmp_path)
    log.training_completed(dict(series=[dict(models={'test':dict(metrics={'large':[1]*100000})})]))
    status={'series':{'x':{'candidate_forecasts':{'lightgbm':{'horizon_points':[0]*10000}}}}}
    assert log.snapshot(status) and not log.snapshot(status)
    records=list(map(json.loads,log.path.read_text().splitlines()))
    assert 'formula_config' in {r['kind'] for r in records}
    assert 'training_complete' in {r['kind'] for r in records}
    assert len(json.dumps(records[-1]))<3000 and 'horizon_points' not in str(records)
    for i in range(2400):
        log._append(dict(kind='test',i=i,data='x'*1000))
    assert log.path.stat().st_size<=MAX_BYTES
    records=list(map(json.loads,log.path.read_text().splitlines()))
    assert records[-1]['i']==2399 and any(r['kind']=='training_complete' for r in records)


def test_missing_series_diagnostics_and_paired(tmp_path,monkeypatch):
    import math,sqlite3
    from ai_engine.dual_train import _source_diagnostics
    from ai_engine.compact_metrics import recent
    from collector_v4 import baseline_source as src
    assert _source_diagnostics([])['rows']==0
    output=tmp_path/'data/ai_engine'
    output.mkdir(parents=True)
    monkeypatch.setattr(src,'load_v4_registry',lambda root:{'traffic':{}})
    monkeypatch.setattr(src,'read_graph_points',lambda *a,**kw:([{'timestamp_ms':60000,'value':90},{'timestamp_ms':180000,'value':100}],{}))
    with sqlite3.connect(output/'dual_comparison_v5.sqlite') as db:
        db.execute('CREATE TABLE candidate_forecasts(series_id,model_key,target_timestamp_ms,forecast_origin_ms,lower_80_log,lower_50_log,expected_log,upper_50_log,upper_80_log)')
        for key in ['lightgbm','catboost']:
            db.execute('INSERT INTO candidate_forecasts VALUES(?,?,?,?,?,?,?,?,?)',('traffic',key,180000,60000,*map(math.log1p,[80,90,100,110,120])))
    for model in ['toto','chronos']:
        path=output.parent/'foundation/traffic'/model
        path.mkdir(parents=True)
        (path/'status.json').write_text('{"status":"ready"}')
        with sqlite3.connect(path/'history.db') as db:
            db.execute('CREATE TABLE forecasts(t,lo,l,m,u,hi)')
            db.execute('INSERT INTO forecasts VALUES(180000,80,90,95,110,120)')
    stats=recent(output,'traffic',180000)
    assert stats['paired_n']==1 and stats['paired_wape']==dict(lightgbm=0,catboost=0,toto=5,chronos=5)
