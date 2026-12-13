"""Offline normalization and coverage checks. Never changes raw source files."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup


@dataclass
class InputBundle:
    features: pd.DataFrame
    files: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    coverage: dict = field(default_factory=dict)

    def report(self) -> dict:
        return {'status': 'ready' if not self.errors else 'incomplete',
                'errors': self.errors, 'notes': self.notes, 'coverage': self.coverage,
                'input_sha256': self.files, 'days': len(self.features)}


def fingerprint(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _track(bundle: InputBundle, path: Path, root: Path) -> None:
    bundle.files[str(path.relative_to(root)).replace('\\', '/')] = fingerprint(path)


def calendar_frame(html: bytes, year: int) -> pd.DataFrame:
    # Decode explicitly: charset guessing can corrupt Russian headings.
    soup = BeautifulSoup(html.decode('utf-8'), 'html.parser')
    title = soup.title.get_text(' ', strip=True) if soup.title else ''
    if not re.search(rf'\b{year}\b', title):
        raise ValueError(f'Calendar title does not identify requested year {year}')
    tables = soup.select('table.cal')
    if len(tables) != 12:
        raise ValueError(f'Calendar {year}: expected 12 month tables, got {len(tables)}')
    rows = []
    for month, table in enumerate(tables, 1):
        for cell in table.select('tbody td'):
            classes = set(cell.get('class', []))
            text = cell.get_text(strip=True)
            if 'inactively' in classes:
                continue
            match = re.fullmatch(r'(\d{1,2})\*?', text)
            if not match:
                raise ValueError(f'Calendar {year}-{month:02}: invalid day {text!r}')
            day = pd.Timestamp(year, month, int(match[1]))
            off = 'weekend' in classes or 'holiday' in classes
            rows.append({'date': day, 'is_weekend': int(day.dayofweek >= 5),
                         'is_holiday': int('holiday' in classes), 'is_day_off': int(off),
                         'is_workday': int(not off), 'is_short_day': int('preholiday' in classes)})
    frame = pd.DataFrame(rows).sort_values('date').reset_index(drop=True)
    expected = pd.date_range(f'{year}-01-01', f'{year}-12-31')
    if not frame.date.equals(pd.Series(expected)):
        raise ValueError(f'Calendar {year}: missing or duplicated days')
    return frame


def _calendar(bundle: InputBundle, root: Path) -> pd.DataFrame:
    folder = root / 'data/raw/consultant_calendar'
    frames = []
    for year in sorted(bundle.features.date.dt.year.unique()):
        matches = []
        for path in sorted(folder.glob('*.html')):
            html = path.read_bytes()
            title = re.search(rb'<title[^>]*>(.*?)</title>', html, re.S | re.I)
            if not title or not re.search(rb'\b' + str(year).encode() + rb'\b', title[1]):
                continue
            try:
                frame = calendar_frame(html, int(year))
                matches.append(frame)
                _track(bundle, path, root)
            except Exception as exc:
                bundle.errors.append(f'{path.name}: {exc}')
        if not matches:
            bundle.errors.append(f'Calendar HTML missing for year {year}')
        elif any(not matches[0].equals(f) for f in matches[1:]):
            bundle.errors.append(f'Conflicting calendars for year {year}')
        else:
            frames.append(matches[0])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=['date'])


def _events(bundle: InputBundle, root: Path, config: dict) -> pd.DataFrame:
    result = bundle.features[['date']].copy()
    result['events_count'] = 0
    all_ids: set[str] = set()
    excluded = 0
    for period in pd.period_range(result.date.min(), result.date.max(), freq='M'):
        key = str(period).replace('-', '_')
        path = root / 'data/raw/timepad' / f'timepad_moscow_{key}.csv'
        meta_path = path.with_suffix('.meta.json')
        month = str(period)
        try:
            if not path.exists() or not meta_path.exists():
                raise ValueError('complete CSV/metadata pair missing')
            _track(bundle, path, root); _track(bundle, meta_path, root)
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            df = pd.read_csv(path, dtype={'id': 'string'})
            required = {'id', 'name', 'starts_at', 'ends_at', 'city'}
            if not required.issubset(df):
                raise ValueError(f'missing columns {sorted(required - set(df))}')
            if (meta.get('complete') is not True or meta.get('month') != month
                    or meta.get('rows') != len(df) or meta.get('expected_total') != len(df)
                    or meta.get('requested_start') != str(period.start_time.date())
                    or meta.get('requested_end') != str(period.end_time.date())):
                raise ValueError('metadata does not confirm full month')
            if df.id.isna().any() or df.id.duplicated().any() or all_ids.intersection(df.id):
                raise ValueError('missing or duplicated event IDs')
            starts = pd.to_datetime(df.starts_at, utc=True, format='mixed', errors='raise')
            if starts.isna().any():
                raise ValueError('missing event start date')
            dates = starts.dt.tz_convert('Europe/Moscow').dt.tz_localize(None).dt.normalize()
            if not dates.between(period.start_time, period.end_time).all():
                raise ValueError('event start outside requested Moscow month')
            if not df.city.fillna('').eq('Москва').all():
                raise ValueError('non-Moscow events')
            ends = pd.to_datetime(df.ends_at, utc=True, format='mixed', errors='raise')
            if ((ends - starts).dropna() < pd.Timedelta(0)).any():
                raise ValueError('event ends before it starts')
            gift = df.name.fillna('').str.contains(config['gift_certificate_pattern'], case=False, regex=True)
            long = (ends - starts) > pd.Timedelta(days=config['max_event_duration_days'])
            keep = ~(gift | long)
            excluded += int((~keep).sum())
            counts = dates[keep].value_counts()
            mask = result.date.dt.to_period('M').eq(period)
            result.loc[mask, 'events_count'] = result.loc[mask, 'date'].map(counts).fillna(0).astype(int)
            all_ids.update(df.id)
            bundle.coverage[f'timepad_{month}'] = {'status': 'complete', 'raw_rows': len(df), 'used_rows': int(keep.sum())}
        except Exception as exc:
            bundle.errors.append(f'Timepad {month}: {exc}')
            bundle.coverage[f'timepad_{month}'] = {'status': 'missing_or_invalid'}
    bundle.notes.append(f'Timepad excluded cards: {excluded}; counts are cards, not visitors. Announcement dates are unavailable.')
    return result


def _weather(bundle: InputBundle, root: Path) -> pd.DataFrame:
    path = root / 'data/raw/open_meteo/moscow_weather_daily.csv'
    required = ['temperature_mean', 'temperature_max', 'temperature_min', 'precipitation_sum', 'wind_speed_max']
    try:
        _track(bundle, path, root)
        frame = pd.read_csv(path, parse_dates=['date'])
        if not set(['date'] + required).issubset(frame) or frame.date.duplicated().any():
            raise ValueError('missing columns or duplicated dates')
        frame = bundle.features[['date']].merge(frame[['date'] + required], on='date', how='left', validate='one_to_one')
        for col in required:
            frame[col] = pd.to_numeric(frame[col], errors='raise')
        if not np.isfinite(frame[required].to_numpy()).all():
            raise ValueError('missing dates or nonfinite weather values')
        if (frame.precipitation_sum < 0).any() or (frame.temperature_min > frame.temperature_max).any():
            raise ValueError('invalid precipitation or temperature range')
        return frame
    except Exception as exc:
        bundle.errors.append(f'Open-Meteo: {exc}')
        return pd.DataFrame(columns=['date'])


def _economic(bundle: InputBundle, root: Path, config: dict) -> pd.DataFrame:
    result = bundle.features[['date']].copy()
    for file, col, lag in [('key_rate.csv', 'key_rate_pct', 'daily'), ('usd_rub.csv', 'usd_rub', 'daily'),
                           ('inflation_monthly.csv', 'inflation_yoy_pct', 'monthly')]:
        path = root / 'data/raw/cbr' / file
        try:
            _track(bundle, path, root)
            df = pd.read_csv(path, parse_dates=['date'])[['date', col]]
            df[col] = pd.to_numeric(df[col], errors='raise')
            if df.date.isna().any() or df.date.duplicated().any() or not np.isfinite(df[col]).all():
                raise ValueError('invalid dates or numbers')
            if ((col == 'usd_rub' and (df[col] <= 0).any())
                    or (col == 'key_rate_pct' and (df[col] < 0).any())
                    or (col == 'inflation_yoy_pct' and (df[col] <= -100).any())):
                raise ValueError('invalid economic value range')
            if lag == 'monthly':
                if not df.date.dt.day.eq(1).all():
                    raise ValueError('Inflation dates must identify the first day of the observation month')
                df['available_date'] = df.date + pd.DateOffset(months=config['inflation_lag_months'])
            else:
                # Conservative next-day observation availability; not announcement timestamps.
                df['available_date'] = df.date + pd.Timedelta(days=1)
            df = df.rename(columns={'date': f'{col}_observation_date'})
            df = df.rename(columns={'available_date': f'{col}_available_date'})
            result = pd.merge_asof(result.sort_values('date'), df.sort_values(f'{col}_available_date'),
                                   left_on='date', right_on=f'{col}_available_date', direction='backward')
            result[f'{col}_known'] = result[col].notna().astype(int)
        except Exception as exc:
            # Required when the corresponding economic effect is active.
            effect = config[{'usd_rub': 'usd_effect', 'key_rate_pct': 'rate_effect', 'inflation_yoy_pct': 'inflation_effect'}[col]]
            (bundle.errors if effect else bundle.notes).append(f'CBR {file}: {exc}')
            result[col] = np.nan
            result[f'{col}_known'] = 0
    bundle.notes.append('CBR availability: daily observations +1 day; monthly inflation +2 months by default, an assumption, not verified publication timestamps.')
    return result


def load_inputs(root: Path, start: str, end: str, config: dict) -> InputBundle:
    bundle = InputBundle(pd.DataFrame({'date': pd.date_range(start, end)}))
    if bundle.features.empty:
        bundle.errors.append('Empty generation period')
        return bundle
    calibration = pd.date_range('2024-01-01', '2024-12-31')
    if not calibration.isin(bundle.features.date).all():
        bundle.errors.append('Generation period must include the complete calibration year 2024')
    for loader in (_calendar, _weather):
        frame = loader(bundle, root)
        bundle.features = bundle.features.merge(frame, on='date', how='left', validate='one_to_one')
    bundle.features = bundle.features.merge(_events(bundle, root, config), on='date', how='left', validate='one_to_one')
    bundle.features = bundle.features.merge(_economic(bundle, root, config), on='date', how='left', validate='one_to_one')
    return bundle
