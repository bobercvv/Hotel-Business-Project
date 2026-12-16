"""Manager summaries from a single snapshot, without fitting or network calls."""
import math

import numpy as np
import pandas as pd

from .scenarios import OCC, ADR, REV, STEPS, simulate, forecast_week
from .recommendations import choose

NAMES = {OCC:'Загрузка', ADR:'ADR', REV:'RevPAR'}


def aggregate(frame):
    sold = frame[OCC].sum()
    return {OCC:frame[OCC].mean(), REV:frame[REV].mean(),
            ADR:(frame[ADR] * frame[OCC]).sum() / sold if sold else None}


def history(facts, end):
    d = facts.set_index('date').sort_index()
    if (d.empty or d.index.max() != pd.Timestamp(end) or d.index.has_duplicates
            or not d.index[-8:].equals(pd.date_range(end=end, periods=8))):
        raise ValueError('Нужно восемь последовательных дней до даты прогноза.')
    if (not np.isfinite(d[list(NAMES)]).all().all() or not d[OCC].between(0,100).all()
            or d[ADR].le(0).any() or not np.allclose(d[OCC]*d[ADR]/100, d[REV])):
        raise ValueError('Проверьте значения гостиничных показателей.')
    return d


def quality(metrics, selected):
    result = {}
    for key in NAMES:
        part = metrics[(metrics.stage == 'holdout') & metrics.target.eq(key)
                       & metrics.model_id.eq(selected[key])].set_index('horizon')
        if (sorted(part.index) != list(range(8)) or not part.coverage.between(0,1).all()
                or not np.isfinite(part[['mae','mean_width','n']]).all().all()
                or part.n.le(0).any() or part.mae.lt(0).any() or part.mean_width.lt(0).any()):
            raise ValueError('Недостаточно данных проверки моделей.')
        result[key] = part
    return result


def freshness(origin, today, status):
    if status == 'error':
        return 'Последнее обновление завершилось ошибкой.'
    if pd.Timestamp(origin) + pd.Timedelta(days=1) != pd.Timestamp(today):
        return 'Прогноз не соответствует сегодняшней дате по Москве.'
    return ''


def analyze(facts, tables, info, settings, etas):
    origin = info['origin_date']
    d = history(facts, origin)
    fc = tables['forecast']
    week = forecast_week(fc, info['run_id'], origin)
    scores = quality(tables['metrics'], info['selected'])
    if (not fc.model_id.eq(fc.target.map(info['selected'])).all()
            or not np.isfinite(fc[['lower','upper']]).all().all()
            or not fc.prediction.between(fc.lower, fc.upper).all() or fc.lower.lt(0).any()
            or not fc.loc[fc.target.eq(OCC), 'upper'].le(100).all()):
        raise ValueError('Модели или границы прогноза не согласованы.')
    pct = settings['low_percentile']
    needed = settings['minimum_comparable_days']
    wide = settings['wide_revpar_pct']
    if not (0 < pct < 100 and needed >= 1 and math.isfinite(wide) and wide > 0):
        raise ValueError('Проверьте пороги анализа.')
    bounds = fc.set_index(['target_date','target'])
    results = {}
    for h, (day, row) in enumerate(week.iterrows(), 1):
        # Same weekday in the forecast month or either neighbouring month, across years.
        months = (d.index.month - day.month) % 12
        peers = d[(d.index.weekday == day.weekday()) & months.isin([0,1,11])]
        risks = []
        if len(peers) >= needed:
            for key, unit in [(OCC,'%'),(REV,'₽')]:
                cutoff = peers[key].quantile(pct / 100)
                if row[key] < cutoff:
                    risks.append(f'{NAMES[key]} ниже P{pct:g} ({cutoff:.2f} {unit})')
        previous = d.loc[day-pd.Timedelta(days=7)]
        if row[OCC] < previous[OCC] and row[ADR] < previous[ADR]:
            risks.append('Загрузка и ADR ниже прошлой недели')
        occ, rev = bounds.loc[(day,OCC)], bounds.loc[(day,REV)]
        width = 100*(rev.upper-rev.lower)/row[REV] if row[REV] else None
        if width is None or width >= wide:
            risks.append('Широкий интервал RevPAR' if width is not None else 'Нулевой RevPAR')
        decision = choose(row[OCC], row[ADR], etas, occ.lower, occ.upper, settings['minimum_gain_pct'])
        sensitive = []
        for change in STEPS:
            gains = [simulate(row[OCC], row[ADR], change, e).delta for e in etas]
            if min(gains) < 0 < max(gains):
                sensitive.append(f'{change:+d}%')
        if len(peers) < needed:
            decision = None
            risks.append('Мало сопоставимых дней')
        coverage = scores[REV].at[h,'coverage']
        results[day] = dict(decision=decision, risks=risks, sensitive=sensitive, peers=len(peers), coverage=coverage,
                            lower=occ.lower, upper=occ.upper, width=width)
    return week, results, scores
