"""Static price scenarios conditional on a single saved forecast."""
from dataclasses import dataclass
from math import isclose, isfinite

import pandas as pd

OCC, ADR, REV = 'occupancy_pct', 'avg_room_price_rub', 'revpar_rub'
STEPS = (-10, -5, 0, 5, 10)


@dataclass(frozen=True)
class Scenario:
    occupancy: float
    adr: float
    revpar: float
    delta: float
    delta_pct: float | None
    threshold: float


def simulate(occupancy, adr, change, eta):
    """Occupancy, change and threshold use percentages. Money is in rubles."""
    if not all(map(isfinite, (occupancy, adr, change, eta))):
        raise ValueError('Ожидаются конечные числа.')
    if not (0 <= occupancy <= 100 and adr > 0 and change > -100 and 0 < eta <= 20):
        raise ValueError('Проверьте загрузку, цену, изменение тарифа и чувствительность.')
    k = 1 + change / 100
    q = occupancy / 100
    base = adr * q
    if change == 0:
        return Scenario(occupancy, adr, base, 0., 0. if base else None, occupancy)
    share = q / (q + (1 - q) * k ** eta)
    price = adr * k
    revenue = price * share
    delta = revenue - base
    return Scenario(100 * share, price, revenue, delta,
                    100 * delta / base if base else None, occupancy / k)


def forecast_week(frame, run_id, origin):
    """Reject mixed snapshots, incomplete dates and inconsistent base revenue."""
    required = {'origin_date', 'target_date', 'target', 'prediction', 'run_id'}
    if (not required.issubset(frame) or len(frame) != 21
            or not frame.run_id.eq(run_id).fillna(False).all()
            or not frame.origin_date.eq(pd.Timestamp(origin)).fillna(False).all()
            or frame.duplicated(['target_date', 'target']).any()):
        raise ValueError('Нужен единый прогноз трёх показателей на семь дней.')
    week = frame.pivot(index='target_date', columns='target', values='prediction').astype(float)
    expected = pd.date_range(pd.Timestamp(origin) + pd.Timedelta(days=1), periods=7)
    if set(week.columns) != {OCC, ADR, REV} or not week.index.equals(expected):
        raise ValueError('Проверьте даты и состав прогноза.')
    for occ, price, rev in week[[OCC, ADR, REV]].itertuples(index=False, name=None):
        base = simulate(occ, price, 0, 4)
        if not isclose(base.revpar, rev, abs_tol=1e-8):
            raise ValueError('Базовый RevPAR не согласуется с загрузкой и ADR.')
    return week


def grid(week, etas, changes=STEPS):
    return {(day, change, eta): simulate(row[OCC], row[ADR], change, eta)
            for day, row in week.iterrows() for change in changes for eta in etas}


def outcome(deltas):
    """Compare at kopeck precision, only after all scenario calculations."""
    values = [round(x, 2) for x in deltas]
    low, high = min(values), max(values)
    if low > 0:
        return 'Рост при всех η'
    if high < 0:
        return 'Снижение при всех η'
    if low == high == 0:
        return 'Без изменений'
    if low < 0 < high:
        return 'Знак меняется'
    return 'Рост или без изменений' if high > 0 else 'Снижение или без изменений'
