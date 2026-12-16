"""Evaluate the worst modeled outcome. No real tariff is changed."""
from dataclasses import dataclass
from math import isfinite

from .scenarios import STEPS, simulate


@dataclass(frozen=True)
class Decision:
    change: int
    low: float
    high: float
    worst_pct: float | None
    threshold: float
    verdict: str
    reason: str


def assess(occ, price, change, etas, lower, upper, minimum):
    if (not isfinite(minimum) or minimum < 0 or len(set(etas)) < 2
            or not 0 <= lower <= occ <= upper <= 100):
        raise ValueError('Недостаточно данных для оценки устойчивости.')
    cases = [simulate(occ, price, change, e) for e in etas]
    low, high = min(s.delta for s in cases), max(s.delta for s in cases)
    threshold = cases[0].threshold

    def result(verdict, reason, worst=None):
        return Decision(change, low, high, worst, threshold, verdict, reason)

    if not occ:
        return result('Нет оценки', 'При нулевой загрузке относительный выигрыш не определён.')
    if not change:
        return result('Сохранить тариф', 'Выбран базовый вариант.', 0.)
    if threshold > 100:
        return result('Отклонить', 'Даже полная загрузка не компенсирует скидку.')
    if high < 0:
        return result('Отклонить', 'RevPAR снижается при всех проверенных η.')
    if low <= 0:
        return result('Сохранить тариф', 'Рост зависит от реакции гостей. Нужны данные о темпе бронирований.')
    if min(s.delta_pct for s in cases) < minimum:
        return result('Сохранить тариф', f'При части η прирост ниже порога {minimum:g} %.')
    if not lower:
        return result('Нет оценки', 'Нижняя граница загрузки равна нулю.')
    # The relative revenue ratio k/(q+(1-q)*k**eta) is monotone in q for fixed k and eta.
    worst = min(simulate(q, price, change, e).delta_pct for q in (lower, upper) for e in etas)
    if worst <= 0 or worst < minimum:
        return result('Сохранить тариф', 'На границе интервала загрузки рост недостаточно устойчив.', worst)
    return result('Рассмотреть', f'Даже на границах загрузки прирост от {worst:.2f} %.', worst)


def choose(occ, price, etas, lower, upper, minimum):
    options = [assess(occ, price, x, etas, lower, upper, minimum) for x in STEPS if x]
    eligible = [d for d in options if d.verdict == 'Рассмотреть']
    if eligible:
        return max(eligible, key=lambda d: (d.worst_pct, -abs(d.change)))
    if not occ or not lower:
        return Decision(0, 0, 0, None, occ, 'Нет оценки', 'Недостаточно данных о положительной загрузке.')
    best = max(options, key=lambda d: d.low)
    return Decision(0, 0, 0, 0., occ, 'Сохранить тариф',
                    f'При шаге {best.change:+d} % минимум {best.low:+.2f} ₽. {best.reason}')
