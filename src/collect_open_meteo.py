"""Reliable monthly Open-Meteo historical daily weather collection for Moscow.

Usage (from project root): python src/collectors.py open-meteo
Each completed month is cached separately so an interrupted download can resume.
"""
from __future__ import annotations

import json
import time
from calendar import monthrange
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from common import (
    SETTINGS, RAW_DIR, PROJECT_ROOT, atomic_write, commit_csv, http_get,
    log_run, month_iter, result, update_state, valid_cached_csv,
)

URL = 'https://archive-api.open-meteo.com/v1/archive'
REQUIRED = [
    'date', 'temperature_mean', 'temperature_max', 'temperature_min',
    'precipitation_sum', 'wind_speed_max',
]
DAILY_VARS = ','.join([
    'temperature_2m_mean', 'temperature_2m_max', 'temperature_2m_min',
    'precipitation_sum', 'wind_speed_10m_max',
])


def _validate_exact_dates(frame: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Check completeness, duplicates, and numeric fields; return date-sorted data."""
    if not set(REQUIRED).issubset(frame.columns):
        missing_cols = sorted(set(REQUIRED) - set(frame.columns))
        raise ValueError(f'Open-Meteo: missing columns {missing_cols}')

    dates = pd.to_datetime(frame['date'], errors='coerce')
    if dates.isna().any():
        raise ValueError(f'Open-Meteo: invalid dates: {int(dates.isna().sum())}')
    if dates.duplicated().any():
        duplicates = dates[dates.duplicated()].dt.strftime('%Y-%m-%d').tolist()
        raise ValueError(f'Open-Meteo: duplicate dates: {duplicates[:5]}')

    actual = pd.DatetimeIndex(dates)
    expected = pd.date_range(start, end, freq='D')
    missing = expected.difference(actual)
    extra = actual.difference(expected)
    if len(missing) or len(extra):
        def preview(values):
            return [str(v.date()) for v in values[:5]]
        raise ValueError(
            f'Open-Meteo: period {start}..{end}, expected {len(expected)} days, '
            f'received {len(actual)}; missing {len(missing)} {preview(missing)}; '
            f'extra {len(extra)} {preview(extra)}'
        )

    numeric = REQUIRED[1:]
    frame = frame.copy()
    for col in numeric:
        frame[col] = pd.to_numeric(frame[col], errors='coerce')
    nulls = frame[numeric].isna().sum()
    nulls = nulls[nulls > 0]
    if not nulls.empty:
        raise ValueError(f'Open-Meteo: missing/non-numeric weather values {nulls.to_dict()} '
                         f'for {start}..{end}')

    frame['date'] = dates.dt.strftime('%Y-%m-%d')
    return frame.sort_values('date').reset_index(drop=True)[REQUIRED]


def _fetch_month(start: date, end: date):
    params = {
        'latitude': 55.7558,
        'longitude': 37.6173,
        'start_date': str(start),
        'end_date': str(end),
        'timezone': 'Europe/Moscow',
        'daily': DAILY_VARS,
    }
    response = http_get('open_meteo', URL, params, timeout=120)
    payload = response.json()
    daily = payload.get('daily')
    if not isinstance(daily, dict):
        raise ValueError(f'Open-Meteo: daily data missing for {start}..{end}; '
                         f'response: {str(payload)[:300]}')
    try:
        frame = pd.DataFrame({
            'date': daily['time'],
            'temperature_mean': daily['temperature_2m_mean'],
            'temperature_max': daily['temperature_2m_max'],
            'temperature_min': daily['temperature_2m_min'],
            'precipitation_sum': daily['precipitation_sum'],
            'wind_speed_max': daily['wind_speed_10m_max'],
        })
    except (KeyError, ValueError) as exc:
        raise ValueError(f'Open-Meteo: unexpected daily fields for {start}..{end}: {exc}') from exc
    return _validate_exact_dates(frame, start, end), response.content


def collect_open_meteo(force: bool = False) -> dict:
    source = 'open_meteo'
    started = datetime.now().isoformat(timespec='seconds')
    start, end = SETTINGS.start_date, SETTINGS.end_date
    output_dir = RAW_DIR / source
    output = output_dir / 'moscow_weather_daily.csv'
    try:
        if valid_cached_csv(output, start, end, REQUIRED, force=force, exact_daily=True):
            rows = len(pd.read_csv(output))
            log_run(source, 'cached', rows, started)
            return result(source, 'cached', rows, file=str(output.relative_to(PROJECT_ROOT)))

        frames = []
        downloaded, cached = 0, 0
        for year, month in month_iter(start, end):
            month_start = max(start, date(year, month, 1))
            month_end = min(end, date(year, month, monthrange(year, month)[1]))
            month_file = output_dir / 'months' / f'moscow_{year}_{month:02d}.csv'
            if valid_cached_csv(month_file, month_start, month_end, REQUIRED,
                                force=force, exact_daily=True):
                frame = pd.read_csv(month_file)
                cached += 1
                method = 'cached'
            else:
                frame, raw_json = _fetch_month(month_start, month_end)
                # Persist validated month before proceeding; failed later months won't erase it.
                raw_file = month_file.with_suffix('.json')
                atomic_write(raw_file, raw_json)
                commit_csv(month_file, frame, month_start, month_end, exact_daily=True)
                downloaded += 1
                method = 'saved'
                time.sleep(SETTINGS.sleep_seconds)
            frames.append(frame)
            print(f'Open-Meteo {year}-{month:02d}: {len(frame)} days ({method})')

        combined = _validate_exact_dates(pd.concat(frames, ignore_index=True), start, end)
        commit_csv(output, combined, start, end, exact_daily=True)
        update_state(source, {
            'last_success': datetime.now().isoformat(timespec='seconds'),
            'period': [str(start), str(end)],
            'rows': len(combined),
        })
        log_run(source, 'success', len(combined), started,
                f'monthly_saved={downloaded}; monthly_cached={cached}')
        return result(source, 'success', len(combined),
                      months_downloaded=downloaded, months_cached=cached,
                      file=str(output.relative_to(PROJECT_ROOT)))
    except Exception as exc:
        log_run(source, 'error', None, started, str(exc))
        return result(source, 'error', error=str(exc))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    print(json.dumps(collect_open_meteo(force=args.force), ensure_ascii=False, indent=2))
