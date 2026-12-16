"""Separate calibration for every series, including the selected RevPAR pair."""
import math
import json

from .explanations import explain

import joblib
import numpy as np
import pandas as pd

from .models import ADR, GRID, H, KEYS, OCC, REV, bounded, fit, last_complete, month_split, predict, tune

LEVEL = .90


def radius(actual, predicted):
    errors = np.abs(np.asarray(actual) - np.asarray(predicted))
    n = len(errors)
    if n < 20 or not np.isfinite(errors).all():
        raise ValueError(f'Требуется минимум 20 конечных ошибок калибровки, получено {n}')
    return float(np.sort(errors)[math.ceil((n+1)*LEVEL)-1])


def intervals(cal, evaluation, target, name, cal_values, values):
    out = evaluation[KEYS].copy()
    out['target'], out['model_id'] = target, name
    out['prediction'], out['interval_level'] = values, LEVEL
    stats = []
    for h in H:
        mask = cal.horizon.eq(h)
        r = radius(cal.loc[mask, 'target_'+target], cal_values[mask])
        stats.append(dict(target=target, model_id=name, horizon=h, n=int(mask.sum()), radius=r))
    width = out.horizon.map({s['horizon']: s['radius'] for s in stats})
    out['lower'] = (values-width).clip(lower=0)
    out['upper'] = (values+width).clip(upper=100 if target == OCC else None)
    if 'target_'+target in evaluation:
        out['actual'] = evaluation['target_'+target]
    return out, stats


def errors(actual, predicted):
    e = np.asarray(actual)-np.asarray(predicted)
    return np.abs(e).mean(), np.sqrt(np.mean(e**2))


def metrics(backtest):
    result = []
    for (stage, t, name), table in backtest.groupby(['stage', 'target', 'model_id']):
        rows = []
        for h, g in table.groupby('horizon'):
            mae, rmse = errors(g.actual, g.prediction)
            rows.append(dict(stage=stage, target=t, model_id=name, horizon=h, n=len(g),
                             mae=mae, rmse=rmse, coverage=g.actual.between(g.lower, g.upper).mean(),
                             mean_width=(g.upper-g.lower).mean()))
        if {r['horizon'] for r in rows} != set(H):
            raise ValueError('Неполный набор горизонтов')
        # 0 denotes the unweighted mean of the seven scores, n remains a count.
        avg = {k: np.mean([r[k] for r in rows]) for k in ('mae','rmse','coverage','mean_width')}
        result.extend(rows)
        result.append(dict(stage=stage, target=t, model_id=name, horizon=0, n=len(table), **avg))
    result = pd.DataFrame(result)
    keys = ['stage', 'target', 'horizon']
    baseline = result.loc[result.model_id.eq('naive'), keys+['mae']].rename(columns={'mae':'base_mae'})
    result = result.merge(baseline, on=keys, how='left', validate='many_to_one')
    result['improvement_pct'] = 100*(1-result.mae/result.base_mae.replace(0, np.nan))
    return result


def evaluate_stage(frame, evaluation, history, config, folder, working=False, explanations=None):
    month = last_complete(frame)
    proper, cal = month_split(frame, month)
    if cal.target_date.max() > evaluation.origin_date.min():
        raise ValueError('Калибровка пересекается с проверкой')
    folder.mkdir()
    selected, cols = config['selected'], config['features']
    tables, calibration, pair = [], [], {}
    for t in (OCC, ADR):
        for name, params in config['parameters'][t].items():
            if working and name != selected[t]:
                continue
            models = fit(proper, cols, t, name, params)
            if models:
                joblib.dump(models, folder/f'{t}_{name}.joblib', compress=3)
            c = predict(models, cal, cols, t, history)
            y = predict(models, evaluation, cols, t, history)
            if working and explanations is not None:
                explanations.extend(explain(evaluation, cols, models, t, name, history))
            table, stats = intervals(cal, evaluation, t, name, c, y)
            tables.append(table)
            calibration.extend(stats)
            if name == selected[t]:
                pair[t] = (c, y)
    product = [bounded(x*y/100, REV) for x,y in zip(pair[OCC], pair[ADR])]
    table, stats = intervals(cal, evaluation, REV, selected[REV], *product)
    tables.append(table)
    pd.DataFrame(calibration + stats).to_csv(folder/'calibration.csv', index=False)
    dates = dict(fit_start=str(proper.target_date.min().date()), fit_end=str(proper.target_date.max().date()),
                 calibration_start=str(cal.target_date.min().date()), calibration_end=str(cal.target_date.max().date()),
                 evaluation_start=str(evaluation.target_date.min().date()), evaluation_end=str(evaluation.target_date.max().date()))
    return pd.concat(tables, ignore_index=True), dates


def run(folder, run_id, daily, features, dictionary, split, future):
    cols = dictionary.loc[dictionary.role.eq('feature') & dictionary.feature.ne('horizon'), 'feature'].tolist()
    history = daily.set_index('date')
    config = tune(split['train'], cols, history)
    print('CV:', config['selected'], flush=True)
    bt, config['holdout'] = evaluate_stage(split['train'], split['validation'], history, config, folder/'holdout')
    bt['stage'] = 'holdout'
    bt.to_csv(folder/'backtest.csv', index=False)
    metrics(bt).to_csv(folder/'metrics.csv', index=False)
    detail = dict(run_id=run_id, records=[])
    fc, config['working'] = evaluate_stage(features, future, history, config, folder/'working',
                                           working=True, explanations=detail['records'])
    (folder/'explanations.json').write_text(json.dumps(detail, allow_nan=False), encoding='utf-8')
    fc['run_id'] = run_id
    fc.to_csv(folder/'forecast.csv', index=False)
    config.update(origin_date=str(daily.date.max().date()), split=split['summary'],
                  interval=dict(level=LEVEL, rank='ceil((n+1)*level)', minimum_n=20,
                                method='absolute error per target/model/horizon, RevPAR calibrated on product'))
    return config

