"""Fetch only completed Moscow dates. Daily caches never masquerade as full months."""
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from collect_timepad import _get_page, _normalize_event, _validate_rows
from collect_open_meteo import DAILY_VARS, REQUIRED, _validate_exact_dates
from collect_cbr import SERIES
from common import http_get
from synthetic_inputs import fingerprint


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.'+uuid4().hex+'.tmp')
    tmp.write_bytes(content)
    tmp.replace(path)


def timepad_page(day, offset, token):
    # Windows' native TLS stack can reach Timepad even when OpenSSL times out.
    if os.name == 'nt':
        shell = shutil.which('pwsh.exe') or 'powershell.exe'
        script = Path(__file__).with_name('timepad_windows.ps1')
        for attempt in range(3):
            try:
                call = subprocess.run([shell, '-NoProfile', '-NonInteractive', '-File', str(script),
                                       '-Day', str(day), '-Offset', str(offset)],
                                      input=token+'\n', text=True, encoding='utf-8', capture_output=True,
                                      timeout=55, creationflags=subprocess.CREATE_NO_WINDOW)
                if not call.returncode:
                    data = json.loads(call.stdout)
                    return data['values'], int(data['total'])
            except subprocess.TimeoutExpired:
                pass
            if attempt < 2:
                time.sleep(5*(attempt+1))
        raise RuntimeError(f'Timepad не ответил за {day} (страница {offset//100+1})')
    return _get_page(day.strftime('%Y-%m'), day, offset, token, start=day)


def event_count(root, day, config, *, force=False):
    path = root/'data/raw/daily/timepad'/f'{day}.json'
    cached = path.is_file() and not force
    if cached:
        data = json.loads(path.read_text(encoding='utf-8'))
    else:
        token = os.getenv('TIMEPAD_TOKEN', '').strip()
        if not token:
            raise ValueError('Для досбора событий нужен TIMEPAD_TOKEN в .env')
        delay = float(os.getenv('TIMEPAD_REQUEST_INTERVAL','1.1'))
        if not math.isfinite(delay) or delay < 0:
            raise ValueError('Некорректный интервал запросов Timepad')
        records, total = [], None
        while total is None or len(records)<total:
            values, n = timepad_page(day, len(records), token)
            if not values or (total is not None and n != total) or len(records)+len(values)>n:
                raise ValueError(f'Timepad: неполный или изменившийся ответ за {day}')
            total = n
            records.extend(_normalize_event(item) for item in values)
            time.sleep(max(0.1, delay))
        data = dict(date=str(day), total=total, records=records)
    frame = pd.DataFrame(data['records'])
    if data['date'] != str(day) or len(frame) != data['total'] or frame.empty:
        raise ValueError(f'Timepad: некорректный архив за {day}')
    _validate_rows(frame, day, day)
    starts = pd.to_datetime(frame.starts_at, utc=True, format='mixed')
    ends = pd.to_datetime(frame.ends_at, utc=True, format='mixed')
    # Timepad can include online-only listings even under the Moscow filter.
    online = frame.city.fillna('').eq('Онлайн')
    bad_city = ~frame.city.fillna('').eq('Москва') & ~online
    bad_time = ends < starts
    if bad_city.any() or bad_time.any() or online.all():
        save(root/'data/raw/daily/review'/f'{day}.json', json.dumps(data,ensure_ascii=False).encode())
        raise ValueError(f'Timepad {day}: неверный город {bad_city.sum()}, неверное время {bad_time.sum()}')
    gift = frame.name.fillna('').str.contains(config['gift_certificate_pattern'], case=False, regex=True)
    long = (ends-starts)>pd.Timedelta(days=config['max_event_duration_days'])
    if not cached:
        save(path, json.dumps(data,ensure_ascii=False).encode())
    return dict(events_count=int((~(gift|long|online)).sum()), raw_events=len(frame),
                excluded_online=int(online.sum()),
                timepad_sha256=fingerprint(path))


def weather(root, start, end):
    """Use recent Open-Meteo estimates only for elapsed days, archive for long gaps."""
    from collect_open_meteo import URL as archive
    path = root/'data/raw/daily/weather'/f'{start}_{end}.json'
    if path.exists():
        payload = json.loads(path.read_text(encoding='utf-8'))
    else:
        today = datetime.now(ZoneInfo('Europe/Moscow')).date()
        url = archive if (today-end).days > 10 else 'https://api.open-meteo.com/v1/forecast'
        response = http_get('daily_weather', url, dict(latitude=55.7558, longitude=37.6173,
                            start_date=str(start), end_date=str(end), timezone='Europe/Moscow', daily=DAILY_VARS))
        payload = dict(source=url, daily=response.json()['daily'])
    fields = ['time',*DAILY_VARS.split(',')]
    df = pd.DataFrame({col:payload['daily'][field] for col,field in zip(REQUIRED,fields)})
    df = _validate_exact_dates(df,start,end)
    if not np.isfinite(df[REQUIRED[1:]]).all().all():
        raise ValueError('Некорректная погода Open-Meteo')
    if not path.exists():
        save(path,json.dumps(payload).encode())
    df['date'] = pd.to_datetime(df.date)
    return df, path


def economics(root, dates, config):
    """Use the latest observable CBR release, never a later observation."""
    frame = pd.DataFrame({'date':dates.astype('datetime64[us]')})
    paths = []
    for kind,(filename,cols,fetch) in SERIES.items():
        name = cols[1]
        monthly = kind=='inflation'
        lag = pd.DateOffset(months=config['inflation_lag_months']) if monthly else pd.Timedelta(days=1)
        first = dates.min() - lag
        end = dates.max() - lag
        start = (first.to_period('M')-1).start_time if monthly else first-pd.Timedelta(days=21)
        if monthly:
            end = end.to_period('M').start_time
        base = root/'data/raw/cbr'/filename
        paths.append(base)
        past = pd.read_csv(base,parse_dates=['date'])[cols]
        if end > past.date.max():
            cache = root/'data/raw/daily/cbr'/f'{kind}_{start.date()}_{end.date()}.csv'
            if cache.exists():
                extra = pd.read_csv(cache,parse_dates=['date'])
            else:
                extra = fetch(start.date(),end.date())[0].copy()
                extra['date'] = pd.to_datetime(extra.date)
            if extra.empty or extra.date.duplicated().any() or not extra.date.between(start,end).all():
                raise ValueError(f'Некорректные даты ЦБ: {kind}')
            if not np.isfinite(extra[name]).all() or (extra.date.max()<end-pd.Timedelta(days=15)):
                raise ValueError(f'ЦБ: устаревшие или неполные данные {kind}')
            if not cache.exists():
                save(cache,extra.to_csv(index=False).encode())
            paths.append(cache)
            past = pd.concat([past,extra[extra.date>past.date.max()]],ignore_index=True)
        obs,available = name+'_observation_date',name+'_available_date'
        past = past.rename(columns={'date':obs})
        past[available] = (past[obs]+lag).astype('datetime64[us]')
        frame = pd.merge_asof(frame,past.sort_values(available),left_on='date',right_on=available)
        frame[name+'_known'] = frame[name].notna().astype(int)
        if frame[name].isna().any() or (frame.date-frame[available]).dt.days.gt(35 if monthly else 15).any():
            raise ValueError(f'Нет актуальных наблюдений ЦБ для {name}')
    return frame, paths
