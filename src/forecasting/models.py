"""Direct daily forecasts. All split boundaries refer to target dates."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eda_pipeline import TARGETS, temporal_split

OCC, ADR, REV = TARGETS
KEYS = ['origin_date', 'target_date', 'horizon']
H = range(1, 8)
FIXED = dict(early_stopping=False, random_state=42, learning_rate=.05,
             max_iter=200, min_samples_leaf=20)
GRID = {
    'naive': [{}],
    'ridge': [dict(alpha=a) for a in (.1, 1, 10, 100)],
    'boost': [dict(max_leaf_nodes=l, l2_regularization=r)
              for l, r in product((7, 15), (0, 1))],
}


def month_split(frame, month):
    end = month.end_time.normalize()
    if frame.target_date.max() < end:
        raise ValueError(f'Неполный месяц для проверки: {month}')
    split = temporal_split(frame[frame.target_date <= end], month.start_time)
    return split['train'], split['validation']


def last_complete(frame):
    end = frame.target_date.max()
    return end.to_period('M') - int(not end.is_month_end)


def estimator(name, params):
    if name == 'ridge':
        return make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                             StandardScaler(), Ridge(**params))
    if name == 'boost':
        return HistGradientBoostingRegressor(**FIXED, **params)
    raise ValueError(name)


def bounded(y, target):
    y = np.asarray(y, dtype=float)
    if not np.isfinite(y).all() or (target == ADR and (y <= 0).any()):
        raise ValueError(f'Некорректный прогноз {target}')
    return y.clip(0, 100 if target == OCC else None)


def fit(train, columns, target, name, params):
    if name == 'naive':
        return {}
    models = {}
    for h, rows in train.groupby('horizon'):
        y = rows['target_'+target].to_numpy()
        models[int(h)] = estimator(name, params).fit(
            rows[columns], np.log(y) if target == ADR else y)
    return models


def predict(models, rows, columns, target, history):
    if not models:
        # h=7 uses the observation at the origin itself.
        dates = rows.target_date - pd.Timedelta(days=7)
        if (dates > rows.origin_date).any():
            raise ValueError('Недоступная дата сезонного прогноза')
        return bounded(dates.map(history[target]), target)
    values = np.empty(len(rows))
    for h, positions in rows.groupby('horizon').indices.items():
        values[positions] = models[h].predict(rows.iloc[positions][columns])
    return bounded(np.exp(values) if target == ADR else values, target)


def tune(train, columns, history):
    calibration = last_complete(train)
    months = [calibration-i for i in (3, 2, 1)]
    folds = [month_split(train, m) for m in months]

    def evaluate(candidate):
        target, name, params = candidate
        errors = []
        for proper, check in folds:
            models = fit(proper, columns, target, name, params)
            y = predict(models, check, columns, target, history)
            errors.append((check['target_'+target]-y).abs().groupby(check.horizon).mean().tolist())
        return dict(target=target, model_id=name, params=params,
                    fold_mae_by_horizon=errors, mae=float(np.mean(errors)))

    candidates = [(t, name, p) for t in (OCC, ADR) for name in GRID for p in GRID[name]]
    # The CLI limits native thread pools before importing numpy and sklearn.
    with ThreadPoolExecutor(max_workers=4) as pool:
        scores = list(pool.map(evaluate, candidates))
    params, winners = {}, {}
    for t in (OCC, ADR):
        ranked = sorted((s for s in scores if s['target'] == t), key=lambda s: s['mae'])
        params[t] = {m: next(s['params'] for s in ranked if s['model_id'] == m) for m in GRID}
        winners[t] = ranked[0]['model_id']
    winners[REV] = winners[OCC]+' × '+winners[ADR]
    return dict(cv_months=list(map(str, months)), cv=scores, parameters=params,
                selected=winners, fixed_boost=FIXED, features=columns)

