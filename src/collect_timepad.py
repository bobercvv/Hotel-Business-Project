"""Resumable Timepad Moscow event archive collection (2024+).

Usage (from project root):
    python src/collectors.py timepad
    python src/collectors.py timepad --month 2024-04
    python src/collectors.py timepad --force --month 2024-04

An explicit current month uses daily caches through yesterday in Moscow.
Each complete month has a CSV and .meta.json. New checkpoints store immutable
pages plus a small atomic state file; legacy .partial.csv checkpoints still resume.
Requires TIMEPAD_TOKEN in the project root .env file (never commit it).
"""
from __future__ import annotations

import calendar
import hashlib
import json
import os
import re
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from common import (
    PROJECT_ROOT, RAW_DIR, SETTINGS, atomic_write, http_get, log_run,
    month_iter, result, save_csv, update_state,
)
from file_access import inherit_project_access

URL = "https://api.timepad.ru/v1/events.json"
LIMIT = 100  # The API rejects values above 100 (HTTP 422).
COLUMNS = ["id", "name", "starts_at", "ends_at", "city", "address", "categories", "url"]
SOURCE = "timepad"
MOSCOW_TZ = ZoneInfo("Europe/Moscow")
OUTPUT_DIR = RAW_DIR / SOURCE


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def _paths(year: int, month: int) -> tuple[Path, Path, Path, Path]:
    final = OUTPUT_DIR / f"timepad_moscow_{year}_{month:02d}.csv"
    partial = OUTPUT_DIR / f"timepad_moscow_{year}_{month:02d}.partial.csv"
    return (final, final.with_suffix(".meta.json"),
            partial, partial.with_suffix(".meta.json"))


def _local_date(value: str) -> date:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return (parsed.astimezone(MOSCOW_TZ) if parsed.tzinfo else parsed).date()


def _normalize_event(item: dict) -> dict:
    if not isinstance(item, dict):
        raise ValueError("Timepad event must be an object")
    loc = item.get("location") or {}
    if not isinstance(loc, dict):
        loc = {}
    city = loc.get("city") or ""
    if isinstance(city, dict):
        city = city.get("name") or ""
    categories = item.get("categories") or []
    if not isinstance(categories, list):
        categories = []
    return {
        "id": item.get("id"), "name": item.get("name"),
        "starts_at": item.get("starts_at"), "ends_at": item.get("ends_at"),
        "city": city, "address": loc.get("address") or "",
        "categories": ", ".join(str(x.get("name", "")) if isinstance(x, dict) else str(x)
                                for x in categories),
        "url": item.get("url") or "",
    }


def _validate_rows(frame: pd.DataFrame, start: date, end: date) -> None:
    if not set(COLUMNS).issubset(frame.columns):
        raise ValueError("Timepad CSV lacks required columns")
    if frame["id"].isna().any() or frame["id"].astype(str).duplicated().any():
        raise ValueError("Timepad event IDs are missing or duplicated")
    if frame["starts_at"].isna().any():
        raise ValueError("Timepad event start date is missing")
    try:
        out_of_range = ~frame["starts_at"].map(lambda x: start <= _local_date(x) <= end)
    except (TypeError, ValueError) as exc:
        raise ValueError("Timepad event contains an invalid start date") from exc
    if out_of_range.any():
        examples = frame.loc[out_of_range, "starts_at"].head(3).tolist()
        raise ValueError(f"Timepad events outside requested interval {start}..{end}: {examples}")


def _json_meta(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Invalid metadata in {path}")
    return obj


def _valid_complete(final: Path, meta_path: Path, month_key: str,
                    start: date, end: date) -> int | None:
    if not final.is_file() or not meta_path.is_file():
        return None
    try:
        meta = _json_meta(meta_path)
        df = pd.read_csv(final)
        if (meta.get("complete") is not True or meta.get("month") != month_key
            or meta.get("rows") != len(df)
            or meta.get("expected_total") != len(df)
            or meta.get("requested_start") != str(start)
            or meta.get("requested_end") != str(end)):
            return None
        _validate_rows(df, start, end)
        return len(df)
    except (OSError, KeyError, TypeError, ValueError, pd.errors.ParserError):
        return None


def _valid_partial(partial: Path, meta_path: Path, month_key: str,
                   start: date, end: date) -> tuple[list[dict], int] | None:
    if not partial.is_file() or not meta_path.is_file():
        return None
    try:
        meta = _json_meta(meta_path)
        frame = pd.read_csv(partial)
        if (meta.get("month") != month_key or meta.get("complete") is not False
            or meta.get("requested_start") != str(start)
            or meta.get("requested_end") != str(end)
            or not isinstance(meta.get("expected_total"), int)
            or meta["expected_total"] <= 0 or frame.empty
            or len(frame) != meta.get("offset")
            or len(frame) > meta["expected_total"]):
            return None
        _validate_rows(frame, start, end)
        # Keep IDs/columns as strings if CSV loaded them that way; uniqueness is enough.
        return frame[COLUMNS].astype(object).where(pd.notna(frame[COLUMNS]), None).to_dict("records"), meta["expected_total"]
    except (OSError, KeyError, TypeError, ValueError, pd.errors.ParserError):
        return None


def _get_page(month_key: str, end: date, offset: int, token: str, *,
              start: date | None = None) -> tuple[list[dict], int]:
    params = {
        "cities": "Москва",
        "starts_at_min": f"{start or month_key+'-01'}T00:00:00",
        "starts_at_max": f"{end}T23:59:59",
        "limit": LIMIT, "skip": offset,
        "fields": "location,ends_at",
    }
    response = http_get(SOURCE, URL, params, headers={"Authorization": f"Bearer {token}"},
                        timeout=45)
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("values"), list):
        raise ValueError("Timepad response must contain values[]")
    total = payload.get("total")
    if isinstance(total, bool):
        raise ValueError("Invalid Timepad total")
    total = int(total)
    if total < 0:
        raise ValueError("Negative Timepad total")
    return payload["values"], total


def _checkpoint_write(path: Path, content: bytes) -> None:
    """New files inherit the prepared directory ACL; no per-page icacls calls."""
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(content)
    temporary.replace(path)


class _PageCheckpoint:
    """O(new page) writes and validation; O(month) load/final CSV assembly.

    The state commits a page only after its file was replaced successfully.
    Uncommitted files are ignored and overwritten on retry. A fixed-size hash
    chain verifies every committed page on resume without a growing manifest.
    """

    def __init__(self, directory: Path, month: str, start: date, end: date,
                 total: int, run_id: str | None = None):
        self.directory, self.month = directory, month
        self.start, self.end, self.total = start, end, total
        self.run_id = run_id or uuid.uuid4().hex
        self.records: list[dict] = []
        self.ids: set[str] = set()
        self.page_count = 0
        self.digest = ''

    @property
    def run_dir(self) -> Path:
        return self.directory / self.run_id

    @property
    def state_path(self) -> Path:
        return self.directory / 'state.json'

    def _checked_ids(self, page: list[dict]) -> set[str]:
        if not page or not all(isinstance(row, dict) for row in page):
            raise ValueError('Timepad checkpoint page is empty or invalid')
        _validate_rows(pd.DataFrame(page), self.start, self.end)
        ids = {str(row['id']) for row in page}
        if self.ids.intersection(ids):
            raise ValueError('Timepad page repeats previously saved event IDs')
        if len(self.records) + len(page) > self.total:
            raise ValueError('Timepad checkpoint exceeds expected total')
        return ids

    def append(self, page: list[dict]) -> None:
        ids = self._checked_ids(page)
        # Prepare directories only once, before the first page of this run.
        if self.page_count == 0:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            inherit_project_access(self.run_dir)
        content = json.dumps(page, ensure_ascii=False, allow_nan=False,
                             separators=(',', ':')).encode('utf-8')
        digest = hashlib.sha256(self.digest.encode('ascii') + content).hexdigest()
        state = {'version': 1, 'month': self.month, 'complete': False,
                 'requested_start': str(self.start), 'requested_end': str(self.end),
                 'expected_total': self.total, 'offset': len(self.records) + len(page),
                 'page_count': self.page_count + 1, 'run_id': self.run_id,
                 'sha256_chain': digest, 'saved_at': datetime.now().isoformat(timespec='seconds')}
        _checkpoint_write(self.run_dir / f'{self.page_count:08d}.json', content)
        _checkpoint_write(self.state_path, json.dumps(state, ensure_ascii=False).encode('utf-8'))
        # Advance memory only after committing state, so failed writes can retry.
        self.records.extend(page)
        self.ids.update(ids)
        self.page_count += 1
        self.digest = digest

    @classmethod
    def load(cls, directory: Path, month: str, start: date, end: date):
        state_path = directory / 'state.json'
        if not state_path.exists():
            return None
        try:
            state = _json_meta(state_path)
            if (state.get('version') != 1 or state.get('complete') is not False
                    or state.get('month') != month or state.get('requested_start') != str(start)
                    or state.get('requested_end') != str(end)
                    or not re.fullmatch(r'[0-9a-f]{32}', str(state.get('run_id', '')))):
                raise ValueError('invalid checkpoint identity')
            total, offset, count = (state.get(k) for k in ('expected_total', 'offset', 'page_count'))
            if (any(type(x) is not int for x in (total, offset, count))
                    or not 1 <= count <= offset <= total):
                raise ValueError('invalid checkpoint counts')
            checkpoint = cls(directory, month, start, end, total, state['run_id'])
            for i in range(count):
                content = (checkpoint.run_dir / f'{i:08d}.json').read_bytes()
                page = json.loads(content)
                if not isinstance(page, list):
                    raise ValueError('invalid page format')
                ids = checkpoint._checked_ids(page)
                checkpoint.records.extend(page)
                checkpoint.ids.update(ids)
                checkpoint.digest = hashlib.sha256(checkpoint.digest.encode('ascii') + content).hexdigest()
                checkpoint.page_count += 1
            if len(checkpoint.records) != offset or checkpoint.digest != state.get('sha256_chain'):
                raise ValueError('checkpoint checksum or offset mismatch')
            return checkpoint
        except (OSError, KeyError, TypeError, ValueError, pd.errors.ParserError) as exc:
            raise ValueError(f'Timepad {month}: invalid page checkpoint; files preserved: {exc}') from exc

    def cleanup(self) -> None:
        # Remove only this committed run; never recursively delete other runs.
        self.state_path.unlink(missing_ok=True)
        for i in range(self.page_count):
            (self.run_dir / f'{i:08d}.json').unlink(missing_ok=True)
        for folder in (self.run_dir, self.directory):
            try:
                folder.rmdir()
            except OSError:
                pass  # Preserve older runs and uncommitted pages for inspection.


def _download_month(year: int, month: int, token: str, *, force: bool = False,
                    interval_seconds: float = 1.1) -> tuple[str, int]:
    month_key = f"{year}-{month:02d}"
    month_start, month_end = _month_bounds(year, month)
    start, end = max(month_start, SETTINGS.start_date), min(month_end, SETTINGS.end_date)
    if start != month_start or end != month_end:
        # Dates in this project currently cover full months only. Fail explicitly
        # rather than silently fetching events beyond the configured interval.
        raise ValueError("Timepad requires PROJECT_START and PROJECT_END at full-month boundaries")
    final, final_meta, partial, partial_meta = _paths(year, month)
    if not force:
        cached_rows = _valid_complete(final, final_meta, month_key, start, end)
        if cached_rows is not None:
            print(f"{month_key}: готово, {cached_rows} записей (без запроса)", flush=True)
            return "cached", cached_rows

    page_dir = OUTPUT_DIR / f'timepad_moscow_{year}_{month:02d}.pages'
    checkpoint = None if force else _PageCheckpoint.load(page_dir, month_key, start, end)
    legacy = (None if force or checkpoint is not None
              else _valid_partial(partial, partial_meta, month_key, start, end))
    records = checkpoint.records if checkpoint is not None else (legacy[0] if legacy else [])
    expected = checkpoint.total if checkpoint is not None else (legacy[1] if legacy else None)
    offset = len(records)
    if records:
        print(f"{month_key}: найдено {offset} из {expected}, проверяю возможность продолжения", flush=True)
    elif not force and (final.exists() or partial.exists()):
        print(f"{month_key}: обнаружен файл без подтверждённой полноты; месяц будет загружен заново", flush=True)

    # First page validates the response and verifies that resume did not shift.
    first, current_total = _get_page(month_key, end, 0, token)
    if not first or current_total == 0:
        raise ValueError(f"{month_key}: Timepad returned no events; not marking month complete")
    first_records = [_normalize_event(x) for x in first]
    if records:
        known_first_ids = [str(x["id"]) for x in records[:len(first_records)]]
        server_first_ids = [str(x["id"]) for x in first_records[:len(known_first_ids)]]
        if current_total != expected or known_first_ids != server_first_ids:
            print(f"{month_key}: список мероприятий изменился; заново загружаю этот месяц", flush=True)
            records, expected, offset, checkpoint = [], None, 0, None

    if not records:
        expected = current_total
        checkpoint = _PageCheckpoint(page_dir, month_key, start, end, expected)
        checkpoint.append(first_records)
        records = checkpoint.records
        offset = len(records)
        print(f"{month_key}: {offset}/{expected} (контрольная точка)", flush=True)
    elif checkpoint is None:
        # Migrate a validated legacy CSV once, keeping the originals until success.
        checkpoint = _PageCheckpoint(page_dir, month_key, start, end, expected)
        checkpoint.append(records)
        records = checkpoint.records

    while offset < expected:
        time.sleep(max(0.0, interval_seconds))
        values, new_total = _get_page(month_key, end, offset, token)
        if new_total != expected:
            raise ValueError(f"{month_key}: Timepad changed total {expected} -> {new_total}; "
                             "progress saved, retry later")
        if not values:
            raise ValueError(f"{month_key}: empty page at {offset}/{expected}; progress saved")
        page = [_normalize_event(x) for x in values]
        # In case of unusual API response, never advance over the expected end.
        if offset + len(page) > expected:
            raise ValueError(f"{month_key}: page exceeds total; progress saved")
        checkpoint.append(page)
        offset = len(records)
        print(f"{month_key}: {offset}/{expected}", flush=True)

    if len(records) != expected:
        raise ValueError(f"{month_key}: {len(records)} != {expected}")
    completed = pd.DataFrame(records, columns=COLUMNS)
    _validate_rows(completed, start, end)
    # Never replace a previously completed month until the new snapshot validated.
    save_csv(final, completed)
    final_meta_data = {
        "month": month_key, "complete": True, "expected_total": expected,
        "rows": len(completed), "requested_start": str(start),
        "requested_end": str(end), "saved_at": datetime.now().isoformat(timespec="seconds")
    }
    atomic_write(final_meta, json.dumps(final_meta_data, ensure_ascii=False, indent=2).encode("utf-8"))
    partial.unlink(missing_ok=True)
    partial_meta.unlink(missing_ok=True)
    checkpoint.cleanup()
    update_state(SOURCE, {"last_success": datetime.now().isoformat(timespec="seconds"),
                          "last_month": month_key, "rows": len(completed)})
    print(f"{month_key}: полностью сохранён, {len(completed)} записей", flush=True)
    return "success", len(completed)


def _moscow_today() -> date:
    return datetime.now(MOSCOW_TZ).date()


def _current_month(today: date, force: bool, started: str) -> dict:
    """Keep the live month separate from the complete-month archive."""
    from daily_sources import event_count
    from synthetic_model import load_config

    month = today.strftime('%Y-%m')
    day = today.replace(day=1)
    checked = downloaded = raw = used = 0
    status = 'cached'
    details = {}
    try:
        config = load_config(PROJECT_ROOT)
        while day < today:
            path = PROJECT_ROOT/'data/raw/daily/timepad'/f'{day}.json'
            cached = path.is_file() and not force
            info = event_count(PROJECT_ROOT, day, config, force=force)
            raw += info['raw_events']
            used += info['events_count']
            downloaded += int(not cached)
            checked += 1
            label = 'кэш' if cached else 'загружено'
            print(f"{day} | {label} | всего {info['raw_events']} | после фильтрации {info['events_count']}",
                  flush=True)
            day += timedelta(days=1)
        if not checked:
            print(f'{month} | нет завершённых дней по Москве')
        status = 'success' if downloaded else 'cached'
    except (KeyboardInterrupt, Exception) as exc:
        status = 'partial'
        details = dict(failed_day=str(day), error=str(exc) or 'Прервано пользователем')
    log_run(SOURCE, status, raw, started, f'daily month={month}, days={checked}, downloaded={downloaded}')
    return result(SOURCE, status, raw, mode='daily', month=month,
                  through=str(day-timedelta(days=1)) if checked else None,
                  days_checked=checked, days_downloaded=downloaded, used_rows=used, **details)


def collect_timepad(month: str | None = None, force: bool = False) -> dict:
    """Collect all missing months from Jan 2024 (or only the requested month).

    Each complete month is checked *from the beginning*, so holes in historical
    data are never skipped even if later months were downloaded earlier.
    """
    started = datetime.now().isoformat(timespec="seconds")
    if month is not None:
        if not re.fullmatch(r"(?!0000)\d{4}-(0[1-9]|1[0-2])", month):
            return result(SOURCE, 'error', error='Укажите месяц в формате YYYY-MM')
        year, mm = map(int, month.split("-"))
        today = _moscow_today()
        first = date(year, mm, 1)
        if first > today:
            return result(SOURCE, 'error', error=f'{month} — будущий месяц по Москве')
        if first == today.replace(day=1) and first >= SETTINGS.start_date:
            return _current_month(today, force, started)
        if not SETTINGS.start_date <= first <= SETTINGS.end_date:
            return result(SOURCE, 'error', error=f'{month} вне периода {SETTINGS.start_date} — {SETTINGS.end_date}')
        months = [(year, mm)]
    else:
        months = list(month_iter(SETTINGS.start_date, SETTINGS.end_date))

    checked = 0
    downloaded = 0
    total_rows = 0
    current = None
    try:
        # No token needed when all months are already cached.
        token = os.getenv("TIMEPAD_TOKEN", "").strip()
        interval = float(os.getenv("TIMEPAD_REQUEST_INTERVAL", "1.1"))
        for year, mm in months:
            current = f"{year}-{mm:02d}"
            final, meta, _, _ = _paths(year, mm)
            start, end = _month_bounds(year, mm)
            if not force:
                count = _valid_complete(final, meta, current, start, end)
                if count is not None:
                    print(f"{current}: готово, {count} записей (без запроса)", flush=True)
                    checked += 1
                    total_rows += count
                    continue
            if not token:
                raise ValueError("TIMEPAD_TOKEN missing: add it to project root .env")
            status, count = _download_month(year, mm, token, force=force,
                                            interval_seconds=interval)
            checked += 1
            total_rows += count
            if status == "success":
                downloaded += 1
            # A small delay also separates distinct months.
            time.sleep(max(0.0, interval))
        status = "success" if downloaded else "cached"
        log_run(SOURCE, status, total_rows, started,
                f"months={checked}, downloaded={downloaded}, period={SETTINGS.start_date}..{SETTINGS.end_date}")
        return result(SOURCE, status, total_rows, months_checked=checked,
                      months_downloaded=downloaded, next_month=None)
    except (KeyboardInterrupt, Exception) as exc:
        # On Ctrl+C, persisted partial checkpoints remain recoverable.
        log_run(SOURCE, "partial", total_rows, started, f"month={current}: {exc}")
        if isinstance(exc, KeyboardInterrupt):
            print("\nОстановлено пользователем; скачанные страницы сохранены.", flush=True)
        return result(SOURCE, "partial", total_rows, months_checked=checked,
                      months_downloaded=downloaded, next_month=current,
                      error=str(exc) if not isinstance(exc, KeyboardInterrupt) else "interrupted")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Timepad event archive with resume")
    parser.add_argument("--month", default=None, help="YYYY-MM, current month through yesterday in Moscow")
    parser.add_argument("--force", action="store_true", help="Refetch even if cached")
    args = parser.parse_args()
    answer = collect_timepad(month=args.month, force=args.force)
    print(json.dumps(answer, ensure_ascii=False, indent=2))
    if answer["status"] in ("partial", "error"):
        raise SystemExit(1)
