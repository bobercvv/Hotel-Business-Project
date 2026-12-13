"""Pure, offline synthetic demand/price model. No file or network side effects."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = '2.1.0'
TARGET_COLUMNS = ['date', 'occupancy_pct', 'avg_room_price_rub', 'revpar_rub']


@dataclass
class Simulation:
    history: pd.DataFrame
    features: pd.DataFrame
    diagnostics: pd.DataFrame
    calibration: dict


def load_config(root: Path, config_path: Path | str | None = None) -> dict:
    default = json.loads((root / 'config/synthetic_hotel.json').read_text(encoding='utf-8'))
    if config_path is not None:
        override = json.loads(Path(config_path).read_text(encoding='utf-8'))
        if not isinstance(override, dict) or set(override) - set(default):
            raise ValueError('Configuration must be an object with known parameter names')
        default.update(override)
    validate_config(default)
    return default


def validate_config(config: dict) -> None:
    if config['calibration_year'] != 2024:
        raise ValueError('This reference edition supports calibration_year=2024 only')
    numeric = [k for k in config if k not in ('eta_scenarios', 'gift_certificate_pattern')]
    if any(isinstance(config[k], bool) or not isinstance(config[k], (int, float)) or not np.isfinite(config[k]) for k in numeric):
        raise ValueError('All numeric parameters must be finite numbers')
    if not 0 < config['eta'] <= 20 or not abs(config['demand_phi']) < 1:
        raise ValueError('eta must be in (0,20], abs(demand_phi) must be <1')
    if any(not 0 <= config[k] <= 1 for k in ('demand_noise_std', 'price_noise_std')):
        raise ValueError('Noise standard deviations must be between 0 and 1')
    if not isinstance(config['inflation_lag_months'], int) or config['inflation_lag_months'] < 2:
        raise ValueError('Inflation availability approximation must use at least two months')
    if config['max_event_duration_days'] <= 0 or not isinstance(config['gift_certificate_pattern'], str):
        raise ValueError('Invalid event filtering parameters')
    scenarios = config['eta_scenarios']
    if not isinstance(scenarios, list) or not scenarios or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x) or not 0 < x <= 20 for x in scenarios):
        raise ValueError('Invalid eta_scenarios')
    for k in numeric:
        if k.endswith('_effect') and abs(config[k]) > 2:
            raise ValueError(f'Excessive effect {k}: use an explicit bounded scenario')
    if not 0 <= config['price_demand_response'] <= 1:
        raise ValueError('price_demand_response must be between 0 and 1')
    for key in ('usd_smoothing_days', 'macro_smoothing_span'):
        if not isinstance(config[key], int) or not 1 <= config[key] <= 365:
            raise ValueError(f'{key} must be an integer between 1 and 365')
    if not isinstance(config['rate_extra_lag_days'], int) or not 0 <= config['rate_extra_lag_days'] <= 365:
        raise ValueError('rate_extra_lag_days must be between 0 and 365')
    if config['usd_change_unit'] <= 0 or config['rate_change_unit_pp'] <= 0:
        raise ValueError('Economic change units must be positive')
    if not 0 <= config['inflation_effect'] <= 1 or not 0 <= config['macro_price_response'] <= 1:
        raise ValueError('Inflation pass-through and macro price response must be in [0,1]')
    import re
    re.compile(config['gift_certificate_pattern'])


def sigmoid(value):
    x = np.asarray(value, dtype=float)
    return np.exp(-np.logaddexp(0.0, -x))


def expected_occupancy(demand_index, price, reference_price, eta: float):
    price, reference_price = np.asarray(price), np.asarray(reference_price)
    if (not np.isfinite(price).all() or not np.isfinite(reference_price).all()
            or np.any(price <= 0) or np.any(reference_price <= 0)):
        raise ValueError('Prices must be finite and positive')
    return sigmoid(np.asarray(demand_index) - eta * np.log(price / reference_price))


def seasonal_profile(dates: pd.Series, values: list[float], logarithm: bool = False) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    if vals.shape != (12,) or not np.isfinite(vals).all():
        raise ValueError('Expected twelve finite seasonal reference values')
    if logarithm:
        if np.any(vals <= 0): raise ValueError('Seasonal prices must be positive')
        vals = np.log(vals)
    else:
        if np.any((vals <= 0) | (vals >= 100)): raise ValueError('Seasonal occupancy must be between 0 and 100')
        vals = np.log(vals / (100 - vals))
    ref_months = pd.date_range('2024-01-01', periods=12, freq='MS')
    centers = (ref_months.dayofyear.to_numpy() - 1 + ref_months.days_in_month.to_numpy() / 2) / 366
    phase = (dates.dt.dayofyear.to_numpy() - 0.5) / np.where(dates.dt.is_leap_year, 366, 365)
    return np.interp(phase, np.r_[centers[-1] - 1, centers, centers[0] + 1], np.r_[vals[-1], vals, vals[0]])


def _standardize(series: pd.Series, train: np.ndarray, name: str, stats: dict) -> np.ndarray:
    x = pd.to_numeric(series, errors='raise').to_numpy(dtype=float)
    known = np.isfinite(x[train])
    mean = float(x[train][known].mean()) if known.any() else 0.0
    scale = float(x[train][known].std()) if known.any() else 0.0
    stats[name] = {'mean': mean, 'std': scale, 'constant_or_unknown': scale < 1e-12}
    return (np.where(np.isfinite(x), x, mean) - mean) / (scale if scale >= 1e-12 else 1.0)


def economic_background(features: pd.DataFrame, config: dict, train: np.ndarray, stats: dict) -> dict:
    """Scenario effects from available observations; no backward fill or later-year fitting."""
    def series(name, effect):
        value = pd.to_numeric(features.get(name, pd.Series(np.nan, index=features.index)), errors='raise')
        if effect and not np.isfinite(value.to_numpy()[train]).any():
            raise ValueError(f'Missing calibration observations for active economic factor: {name}')
        if np.isinf(value.to_numpy()).any():
            raise ValueError(f'Nonfinite economic observations: {name}')
        return value

    usd = series('usd_rub', config['usd_effect'])
    rate = series('key_rate_pct', config['rate_effect'])
    inflation = series('inflation_yoy_pct', config['inflation_effect'])
    if (usd.dropna() <= 0).any() or (rate.dropna() < 0).any() or (inflation.dropna() <= -100).any():
        raise ValueError('Invalid exchange rate, interest rate or inflation')
    usd_smooth = usd.rolling(config['usd_smoothing_days'], min_periods=1).mean()
    rate_lagged = rate.shift(config['rate_extra_lag_days'])
    usd_base = float(usd_smooth[train].mean()) if usd_smooth[train].notna().any() else 1.0
    rate_base = float(rate_lagged[train].mean()) if rate_lagged[train].notna().any() else 0.0
    usd_index = (np.log(usd_smooth / usd_base) / np.log1p(config['usd_change_unit'])).fillna(0)
    rate_index = ((rate_lagged - rate_base) / config['rate_change_unit_pp']).fillna(0)
    demand = (config['usd_effect'] * usd_index + config['rate_effect'] * rate_index)
    demand = demand.ewm(span=config['macro_smoothing_span'], adjust=False).mean()
    # Annual YoY inflation is not monthly CPI. This is only a causal scenario proxy.
    days = np.where(features.date.dt.is_leap_year, 366.0, 365.0)
    cumulative = (np.log1p(inflation / 100).fillna(0) / days).cumsum()
    inflation_center = float(cumulative[train].mean())
    inflation_price = config['inflation_effect'] * (cumulative - inflation_center)
    price = inflation_price + config['macro_price_response'] * demand
    stats['economic'] = {'usd_reference_rub': usd_base, 'rate_reference_pct': rate_base,
                         'usd_change_unit': config['usd_change_unit'],
                         'rate_change_unit_pp': config['rate_change_unit_pp'],
                         'inflation_log_reference': inflation_center,
                         'interpretation': 'Scenario coefficients, not empirical causal estimates; YoY inflation accumulation is not observed CPI.'}
    return {'usd_rub_trailing_mean': usd_smooth, 'key_rate_lagged_pct': rate_lagged,
            'usd_background_index': usd_index, 'rate_background_index': rate_index,
            'inflation_log_level_proxy': cumulative, 'inflation_price_effect': inflation_price,
            'economic_demand_effect': demand, 'economic_price_effect': price}


def simulate(features: pd.DataFrame, config: dict, reference: dict, seed: int = 42) -> Simulation:
    validate_config(config)
    f = features.copy().reset_index(drop=True)
    f['date'] = pd.to_datetime(f.date)
    expected_dates = pd.Series(pd.date_range(f.date.min(), f.date.max()))
    if not f.date.equals(expected_dates):
        raise ValueError('Simulation requires a contiguous sorted daily calendar')
    train = f.date.dt.year.eq(2024).to_numpy()
    if not f.loc[train, 'date'].reset_index(drop=True).equals(pd.Series(pd.date_range('2024-01-01', '2024-12-31'))):
        raise ValueError('A complete calibration year 2024 is required')
    if reference['calibration_year'] != 2024:
        raise ValueError('Reference year mismatch')
    target_q = float(reference['target_occupancy_pct']) / 100
    target_p = float(reference['target_weighted_adr_rub'])
    if not 0 < target_q < 1 or not np.isfinite(target_p) or target_p <= 0:
        raise ValueError('Invalid reference targets')
    required = ['events_count', 'temperature_max', 'temperature_min', 'precipitation_sum', 'is_weekend', 'is_holiday']
    if not np.isfinite(f[required].to_numpy(dtype=float)).all() or (f.events_count < 0).any():
        raise ValueError('Required daily features must be finite; event counts must be nonnegative')
    stats = {}
    f['month'] = f.date.dt.month
    f['day_of_week'] = f.date.dt.dayofweek
    event_log = np.log1p(f.events_count)
    monthly_means = event_log[train].groupby(f.loc[train, 'month']).mean()
    centered = event_log - f.month.map(monthly_means)
    event_std = float(centered[train].std(ddof=0))
    f['events_index'] = centered / (event_std if event_std >= 1e-12 else 1)
    stats['events'] = {'monthly_log_means': {str(k): float(v) for k, v in monthly_means.items()}, 'std': event_std}
    stress = (np.maximum(f.temperature_max - 30, 0) / 10
              + np.maximum(-15 - f.temperature_min, 0) / 10
              + np.maximum(f.precipitation_sum - 10, 0) / 10)
    f['weather_stress_index'] = _standardize(stress, train, 'weather_stress', stats)
    seasonal = reference['seasonality_source']
    occ_profile = seasonal_profile(f.date, seasonal['monthly_occupancy_pct'])
    price_profile = seasonal_profile(f.date, seasonal['monthly_adr_rub'], logarithm=True)
    f['seasonal_occupancy_index'] = occ_profile - occ_profile[train].mean()
    f['seasonal_price_index'] = price_profile - price_profile[train].mean()
    economic = economic_background(f, config, train, stats)
    for name, values in economic.items():
        f[name] = values
    known_effect = (f.seasonal_occupancy_index.to_numpy()
                    + config['weekend_effect'] * f.is_weekend.to_numpy()
                    + config['holiday_effect'] * f.is_holiday.to_numpy()
                    + config['events_effect'] * f.events_index.to_numpy()
                    + config['weather_effect'] * f.weather_stress_index.to_numpy()
                    + f.economic_demand_effect.to_numpy())
    streams = np.random.SeedSequence(seed).spawn(2)
    innovations = np.random.default_rng(streams[0]).normal(0, config['demand_noise_std'], len(f))
    price_noise = np.random.default_rng(streams[1]).normal(0, config['price_noise_std'], len(f))
    demand_noise = np.empty(len(f))
    previous = 0.0
    for i, innovation in enumerate(innovations):
        previous = config['demand_phi'] * previous + innovation
        demand_noise[i] = previous
    price_response = config['price_demand_response'] * (known_effect - known_effect[train].mean())
    relative_log_price = price_response + price_noise
    demand_without_intercept = known_effect + demand_noise
    lo, hi = -40.0, 40.0
    for _ in range(100):
        mid = (lo + hi) / 2
        q = sigmoid(mid + demand_without_intercept[train] - config['eta'] * relative_log_price[train])
        if q.mean() < target_q: lo = mid
        else: hi = mid
    demand_intercept = (lo + hi) / 2
    q = sigmoid(demand_intercept + demand_without_intercept - config['eta'] * relative_log_price)
    reference_relative = np.exp(f.seasonal_price_index.to_numpy() + f.economic_price_effect.to_numpy())
    relative_price = reference_relative * np.exp(relative_log_price)
    scale = target_p / np.average(relative_price[train], weights=q[train])
    reference_price = scale * reference_relative
    price = scale * relative_price
    history = pd.DataFrame({'date': f.date.dt.strftime('%Y-%m-%d'), 'occupancy_pct': q * 100,
                            'avg_room_price_rub': price, 'revpar_rub': price * q})
    diagnostics = pd.DataFrame({'date': history.date, 'latent_demand_index': demand_intercept + demand_without_intercept,
                                'demand_noise': demand_noise, 'price_noise': price_noise,
                                'reference_price_rub': reference_price, 'expected_occupancy_pct': q * 100,
                                'economic_demand_effect': f.economic_demand_effect,
                                'economic_price_effect': f.economic_price_effect,
                                'inflation_price_effect': f.inflation_price_effect})
    for eta in config['eta_scenarios']:
        diagnostics[f'occupancy_eta_{eta:g}_pct'] = 100 * expected_occupancy(diagnostics.latent_demand_index, price, reference_price, eta)
    calibration = {'year': 2024, 'training_days': int(train.sum()), 'demand_intercept': demand_intercept,
                   'price_scale_rub': float(scale), 'target_occupancy_pct': target_q * 100,
                   'actual_occupancy_pct': float(q[train].mean() * 100),
                   'target_weighted_adr_rub': target_p,
                   'actual_weighted_adr_rub': float(np.average(price[train], weights=q[train])),
                   'normalization': stats, 'status': 'passed',
                   'interpretation': 'Synthetic retrospective calibration; no later-year market targets used. Coefficients are assumptions.'}
    validate_history(history)
    if abs(calibration['actual_occupancy_pct'] - target_q * 100) > 0.5 or abs(calibration['actual_weighted_adr_rub'] / target_p - 1) > 0.01:
        raise ValueError('Calibration failed acceptance tolerances')
    return Simulation(history, f, diagnostics, calibration)


def validate_history(history: pd.DataFrame) -> None:
    if list(history.columns) != TARGET_COLUMNS or history.empty:
        raise ValueError('Invalid hotel history schema')
    dates = pd.to_datetime(history.date, errors='raise')
    if not dates.reset_index(drop=True).equals(pd.Series(pd.date_range(dates.min(), dates.max()))):
        raise ValueError('History must contain every date once, in order')
    numeric = history[TARGET_COLUMNS[1:]].to_numpy()
    if not np.isfinite(numeric).all() or not history.occupancy_pct.between(0, 100, inclusive='neither').all() or not history.avg_room_price_rub.gt(0).all():
        raise ValueError('Invalid hotel values')
    if not np.allclose(history.revpar_rub, history.avg_room_price_rub * history.occupancy_pct / 100, rtol=1e-12, atol=1e-9):
        raise ValueError('RevPAR identity violated')

