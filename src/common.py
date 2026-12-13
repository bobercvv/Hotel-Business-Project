"""Shared storage, HTTP, logging and settings. No provider-specific logic."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv

from file_access import inherit_project_access

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / '.env')
RAW_DIR = PROJECT_ROOT / 'data' / 'raw'
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'
LOG_DIR = PROJECT_ROOT / 'logs'
STATE_PATH = PROJECT_ROOT / 'state' / 'ingestion_state.json'
for directory in (RAW_DIR, PROCESSED_DIR, LOG_DIR, STATE_PATH.parent):
    directory.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger('hotel_collectors')
logger.setLevel(logging.INFO)
if not logger.handlers:
    formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
    for handler in (logging.StreamHandler(), logging.FileHandler(LOG_DIR / 'collector.log', encoding='utf-8')):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def last_completed_month_end(today: date | None = None) -> date:
    today = today or datetime.now(ZoneInfo('Europe/Moscow')).date()
    return today.replace(day=1) - timedelta(days=1)


@dataclass(frozen=True)
class Settings:
    start_date: date
    end_date: date
    timeout: int = 45
    sleep_seconds: float = 0.2

    @classmethod
    def from_env(cls) -> 'Settings':
        start = date.fromisoformat(os.getenv('PROJECT_START', '2024-01-01'))
        completed_end = last_completed_month_end()
        configured_end = os.getenv('PROJECT_END', 'auto').strip()
        end = (completed_end if configured_end.lower() in ('', 'auto')
               else date.fromisoformat(configured_end))
        # Only fully completed months are used in the historical dataset.
        end = min(end, completed_end)
        if start > end:
            raise ValueError(f'Invalid project period: {start} > {end}')
        return cls(start, end, int(os.getenv('REQUEST_TIMEOUT', '45')),
                   float(os.getenv('REQUEST_SLEEP', '0.2')))


SETTINGS = Settings.from_env()
SESSION = requests.Session()
SESSION.headers.update({'User-Agent': 'Mozilla/5.0 Hotel-Business-Analytics/1.0',
                        'Accept-Language': 'ru-RU,ru;q=0.9,en;q=0.7'})


def month_iter(start: date, end: date) -> Iterator[tuple[int, int]]:
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield year, month
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(content)
    temporary.replace(path)
    inherit_project_access(path, refresh=True)


def save_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    frame.to_csv(temporary, index=False, encoding='utf-8')
    temporary.replace(path)
    inherit_project_access(path, refresh=True)


def save_raw(source: str, response: requests.Response, url: str,
             params: dict | None = None, suffix: str = '.html', *, force: bool = False) -> Path:
    payload = json.dumps({'url': url, 'params': params or {}}, sort_keys=True, ensure_ascii=False)
    name = hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16] + suffix
    path = RAW_DIR / source / name
    if not path.exists() or force:
        atomic_write(path, response.content)
    return path


def load_state() -> dict[str, Any]:
    if not STATE_PATH.exists():
        return {}
    state = json.loads(STATE_PATH.read_text(encoding='utf-8'))
    if not isinstance(state, dict):
        raise ValueError('State must be an object')
    return state


def update_state(source: str, value: dict[str, Any]) -> None:
    state = load_state()
    state[source] = value  # preserve entries written by previous project version
    atomic_write(STATE_PATH, json.dumps(state, indent=2, ensure_ascii=False).encode('utf-8'))


def log_run(source: str, status: str, rows: int | None, started_at: str,
            details: str = '') -> None:
    file = LOG_DIR / 'ingestion_runs.csv'
    with file.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            'started_at', 'finished_at', 'source', 'status', 'rows', 'details'
        ])
        if file.stat().st_size == 0:
            writer.writeheader()
        writer.writerow({'started_at': started_at, 'finished_at': datetime.now().isoformat(timespec='seconds'),
                         'source': source, 'status': status, 'rows': rows, 'details': details})
    inherit_project_access(file)


def _retry_after(value: str | None, default: float) -> float:
    if not value:
        return default
    try:
        return max(0, float(value))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value)
            return max(0, (parsed - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return default


def http_get(source: str, url: str, params: dict | None = None, *,
             headers: dict | None = None, retries: int = 4,
             timeout: int | None = None) -> requests.Response:
    error: Exception | None = None
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, params=params, headers=headers,
                               timeout=timeout or SETTINGS.timeout)
            logger.info('source=%s http=%s attempt=%d', source, resp.status_code, attempt + 1)
            if resp.status_code == 429:
                wait = _retry_after(resp.headers.get('Retry-After'), min(60, 2 ** (attempt + 1)))
                error = requests.HTTPError(f'HTTP 429 for {source}')
            elif resp.status_code in (500, 502, 503, 504, 520, 521, 522, 524):
                error = requests.HTTPError(f'HTTP {resp.status_code} for {source}')
                wait = min(60, 2 ** attempt)
            else:
                resp.raise_for_status()  # 4xx authentication/validation should fail immediately
                return resp
        except requests.RequestException as exc:
            error = exc
            if isinstance(exc, requests.HTTPError) and exc.response is not None and 400 <= exc.response.status_code < 500 and exc.response.status_code != 429:
                raise
            wait = min(60, 2 ** attempt)
        if attempt + 1 < retries:
            logger.warning('source=%s retry in %.1fs: %s', source, wait, error)
            time.sleep(wait)
    raise RuntimeError(f'{source}: request failed after {retries} attempts: {error}') from error


def valid_cached_csv(path: Path, start: date, end: date, columns: list[str],
                     *, force: bool = False, exact_daily: bool = False) -> bool:
    if force or not path.exists():
        return False
    meta_file = path.with_suffix('.meta.json')
    if not meta_file.exists():
        return False
    try:
        meta = json.loads(meta_file.read_text(encoding='utf-8'))
        if meta.get('requested_start') != str(start) or meta.get('requested_end') != str(end):
            return False
        frame = pd.read_csv(path)
        if frame.empty or not set(columns).issubset(frame.columns):
            return False
        if frame[columns].isna().any().any() or len(frame) != meta.get('rows'):
            return False
        dates = pd.to_datetime(frame['date'], errors='raise')
        if dates.isna().any() or dates.duplicated().any():
            return False
        if (dates.min().date() < start or dates.max().date() > end):
            return False
        if exact_daily:
            expected = pd.date_range(start, end)
            # pandas 3 can infer us from CSV strings but s from date arguments.
            # Compare timestamp values, not Series.equals' storage-unit equality.
            return (len(dates) == len(expected)
                    and bool((dates.to_numpy() == expected.to_numpy()).all()))
        return True
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, pd.errors.ParserError):
        return False


def commit_csv(path: Path, frame: pd.DataFrame, start: date, end: date,
               *, exact_daily: bool = False) -> None:
    save_csv(path, frame)
    meta = {'requested_start': str(start), 'requested_end': str(end),
            'first_date': str(frame['date'].min()), 'last_date': str(frame['date'].max()),
            'rows': len(frame), 'calendar_daily': exact_daily,
            'saved_at': datetime.now().isoformat(timespec='seconds')}
    atomic_write(path.with_suffix('.meta.json'), json.dumps(meta, ensure_ascii=False, indent=2).encode('utf-8'))


def result(source: str, status: str, rows: int | None = None, **details: Any) -> dict[str, Any]:
    return {'source': source, 'status': status, 'rows': rows, **details}
