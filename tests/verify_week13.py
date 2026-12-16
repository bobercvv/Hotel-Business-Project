"""Check the two dated coursework experiments against local history. No publication."""
from pathlib import Path
import sys
import json
from math import isclose

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src'))
from daily_history import prepare_daily
from eda_pipeline import forecast_features
from forecasting.models import OCC, ADR, REV, fit, predict, month_split, last_complete
from forecasting.explanations import group_of
from forecasting.mart import evaluation_split, validate
from src.decision_support.insights import analyze
from src.decision_support.backtest_analysis import prepare, summarize
from src.decision_support.scenarios import grid


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check(ok, label):
    if not ok:
        raise ValueError(label)


def experiment(daily, rid, expected_n, expected_mae):
    folder = ROOT/'data/mart/snapshots'/rid
    info = read(folder/'manifest.json')
    validate(folder, info)
    facts = pd.read_csv(folder/'facts.csv',parse_dates=['date'])
    history = daily.loc[daily.date.le(pd.Timestamp(info['end']))].copy()
    pd.testing.assert_frame_equal(history[facts.columns].reset_index(drop=True),facts,check_dtype=False)
    tables = {name:pd.read_csv(folder/(name+'.csv'),parse_dates=['origin_date','target_date']
                              if name!='metrics' else []) for name in ['backtest','metrics','forecast']}
    config = read(ROOT/'config/decision_support.json')
    etas = read(ROOT/'config/synthetic_hotel.json')['eta_scenarios']
    week, decisions, _ = analyze(facts,tables,info,config,etas)
    scenarios = grid(week,etas)
    check(len(scenarios)==105,'scenario count')
    check(all(r['decision'].change==0 for r in decisions.values()),'dated decisions')
    for day,row in week.iterrows():
        for eta in etas:
            check(isclose(scenarios[day,0,eta].revpar,row[REV]),'zero change')
    for target,expected in zip([OCC,ADR,REV],expected_mae):
        rows = prepare(tables['backtest'],facts,target)
        scores = summarize(rows[rows.model_id.eq(info['selected'][target])])
        check(scores['n']==expected_n and round(scores['mae'],2)==expected, target)
    print(info['end'],expected_n,expected_mae,'105 scenarios OK')
    if expected_n != 700:
        return
    triplet = [round(scenarios[pd.Timestamp('2026-12-14'),5,e].delta,2) for e in etas]
    check(triplet==[268.15,69.82,-139.33],'table 4.2')
    features,_ = forecast_features(history)
    split = evaluation_split(features)
    train,cal = month_split(split['train'],last_complete(split['train']))
    test = split['validation']
    check(train.target_date.max()<=cal.origin_date.min() and cal.target_date.max()<=test.origin_date.min(),
          'temporal leakage')
    cols = [c for c in info['features'] if group_of(c) not in ('weather','economy')]
    check(len(cols)==34,'feature groups')
    values = {}
    for t in (OCC, ADR):
        models = fit(train,cols,t,'ridge',info['parameters'][t]['ridge'])
        values[t] = predict(models,test,cols,t,history.set_index('date'))
    values[REV] = values[OCC]*values[ADR]/100
    errors = [round(float((test['target_'+t]-y).abs().groupby(test.horizon).mean().mean()),2)
              for t,y in values.items()]
    print('Reduced Ridge',errors,'price +5%',triplet)
    check(errors==[2.32,415.41,298.59],'reduced Ridge')


if __name__ == '__main__':
    history,_ = prepare_daily(ROOT,update=False)
    experiment(history,'6c582ab0559ee1489de41dc0',700,[2.63,409.49,333.05])
    experiment(history,'04e9dd23c001e4ddbc1d734f',728,[2.65,418.64,348.30])
