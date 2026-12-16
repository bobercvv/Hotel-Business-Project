"""Exact local decomposition of working Ridge predictions, before target transforms."""
from math import exp, fsum, isclose, isfinite

import pandas as pd

from eda_pipeline import CALENDAR, ECONOMIC, TARGETS, WEATHER

OCC, ADR, REV = TARGETS


def group_of(feature):
    key = feature.removeprefix('missingindicator_')
    if key.startswith(OCC + '_'):
        return 'occupancy'
    if key.startswith(ADR + '_') or key == 'log_adr_last':
        return 'price'
    if key.startswith(tuple(WEATHER)) or key == 'log1p_precipitation_last':
        return 'weather'
    if key.startswith(tuple(ECONOMIC)):
        return 'economy'
    if key.startswith('target_month'):
        return 'season'
    if key in CALENDAR or key.startswith('target_day_of_week'):
        return 'calendar'
    raise ValueError(f'Нет группы для признака {feature}')


def decompose(pipe, inputs):
    # The imputer can drop empty columns and append missingness indicators.
    names = pipe[0].get_feature_names_out()
    z = pipe[:-1].transform(inputs)[0]
    terms = [dict(feature=str(key), group=group_of(str(key)), z=float(x), coefficient=float(b))
             for key, x, b in zip(names, z, pipe[-1].coef_, strict=True)]
    return dict(intercept=float(pipe[-1].intercept_), terms=terms)


def grouped(record):
    groups = {}
    for term in record['terms']:
        groups.setdefault(term['group'], []).append(term['z'] * term['coefficient'])
    return {key: fsum(values) for key, values in groups.items()}


def explain(rows, columns, models, target, name, history):
    result = []
    for i, row in rows.reset_index(drop=True).iterrows():
        item = dict(target=target, model=name, horizon=int(row.horizon),
                    date=row.target_date.date().isoformat())
        if name == 'ridge':
            item.update(decompose(models[row.horizon], rows.iloc[[i]][columns]))
        elif name == 'naive':
            previous = row.target_date - pd.Timedelta(days=7)
            item.update(previous=previous.date().isoformat(), value=float(history.at[previous, target]))
        elif name != 'boost':
            raise ValueError(f'Неизвестная модель {name}')
        result.append(item)
    return result


def validate_explanations(data, manifest, forecast, facts):
    def check(ok):
        if not ok:
            raise ValueError('Объяснения не согласуются с прогнозом')

    check(data['run_id'] == manifest['run_id'] and len(data['records']) == 14)
    lookup = forecast.set_index(['target', 'horizon'])
    history = facts.set_index('date')
    seen = set()
    for item in data['records']:
        t, h, model = item['target'], item['horizon'], item['model']
        check(t in (OCC, ADR) and h in range(1, 8) and (t, h) not in seen)
        seen.add((t, h))
        row = lookup.loc[(t, h)]
        check(row.model_id == model and item['date'] == row.target_date.date().isoformat())
        if model == 'boost':
            check('terms' not in item)
            continue
        if model == 'naive':
            previous = row.target_date - pd.Timedelta(days=7)
            check(item['previous'] == previous.date().isoformat()
                  and isclose(item['value'], history.at[previous, t]))
            value = item['value']
        else:
            check(model == 'ridge' and item['terms'])
            names = set()
            for term in item['terms']:
                key = term['feature']
                check(key not in names and key.removeprefix('missingindicator_') in manifest['features']
                      and term['group'] == group_of(key))
                names.add(key)
            raw = item['intercept'] + fsum(grouped(item).values())
            check(isfinite(raw))
            value = exp(raw) if t == ADR else min(100., max(0., raw))
        check(isclose(value, row.prediction, rel_tol=1e-10, abs_tol=1e-9))
