"""Read-only statistics on the published holdout. All dates are local calendar dates."""
import numpy as np
import pandas as pd

DAY_TYPES = {'Рабочие': 'is_workday', 'Нерабочие': 'is_day_off',
             'Праздничные': 'is_holiday', 'Сокращённые': 'is_short_day'}
MIN_DATES = 10
SCORES = ['mae', 'rmse', 'bias', 'coverage', 'mean_width']


def prepare(backtest, facts, target):
    rows = backtest.loc[backtest.target.eq(target) & backtest.stage.eq('holdout')].copy()
    if rows.empty:
        raise ValueError('Нет контрольных прогнозов для этого показателя.')
    if (rows.duplicated(['model_id', 'target_date', 'horizon']).any()
            or not rows.horizon.isin(range(1, 8)).all()
            or not (rows.target_date - rows.origin_date).eq(pd.to_timedelta(rows.horizon, unit='D')).all()):
        raise ValueError('Даты или горизонты контрольных прогнозов некорректны.')
    flags = list(DAY_TYPES.values())
    rows = rows.join(facts.set_index('date')[[target] + flags], on='target_date', validate='many_to_one')
    if (not rows[flags].isin([0, 1]).all().all()
            or not np.isfinite(rows[['actual', 'prediction', 'lower', 'upper', target]]).all().all()
            or not np.allclose(rows.actual, rows[target], rtol=1e-9, atol=1e-8)
            or not rows.prediction.between(rows.lower, rows.upper).all()):
        raise ValueError('Проверьте факты, календарь и границы интервалов в снимке.')
    rows['error'] = rows.prediction - rows.actual
    rows['absolute'] = rows.error.abs()
    rows['squared'] = rows.error ** 2
    rows['covered'] = rows.actual.between(rows.lower, rows.upper)
    rows['width'] = rows.upper - rows.lower
    return rows.drop(columns=target).sort_values(['target_date', 'horizon'])


def period(rows, start, end):
    return rows.loc[rows.target_date.between(pd.Timestamp(start), pd.Timestamp(end))]


def by_horizon(rows):
    scores = rows.groupby('horizon').agg(n=('actual', 'size'), mae=('absolute', 'mean'),
                                         rmse=('squared', 'mean'), bias=('error', 'mean'),
                                         coverage=('covered', 'mean'), mean_width=('width', 'mean'))
    scores['rmse'] = scores.rmse ** .5
    return scores


def summarize(rows):
    # Match forecasting.evaluation.metrics: average scores, including RMSE, not raw errors.
    scores = by_horizon(rows)
    return dict(n=len(rows), dates=rows.target_date.nunique(), horizons=len(scores),
                **scores[SCORES].mean().to_dict())


def compare(rows):
    scores = pd.DataFrame([dict(model_id=name, **summarize(group))
                           for name, group in rows.groupby('model_id')])
    if not scores.empty and 'naive' in scores.model_id.values:
        base = scores.loc[scores.model_id.eq('naive'), 'mae'].iat[0]
        scores['improvement_pct'] = 100 * (1 - scores.mae / base) if base else np.nan
    return scores


def calendar_scores(rows):
    return pd.DataFrame([dict(category=label, **summarize(rows[rows[flag].eq(1)]))
                         for label, flag in DAY_TYPES.items()])


def monthly_scores(rows):
    return pd.DataFrame([dict(month=str(month), **summarize(group))
                         for month, group in rows.groupby(rows.target_date.dt.to_period('M'))])


def issuance(rows, origin):
    return rows.loc[rows.origin_date.eq(pd.Timestamp(origin))].sort_values('horizon')
