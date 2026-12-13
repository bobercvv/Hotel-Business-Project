"""Consultant.ru: annual production-calendar HTML and original monthly tables."""
from __future__ import annotations

import io
import json
from datetime import datetime

import pandas as pd
from bs4 import BeautifulSoup

from common import SETTINGS, RAW_DIR, http_get, log_run, save_raw, save_csv, update_state, result

URL = 'https://www.consultant.ru/law/ref/calendar/proizvodstvennye/{year}/'


def has_calendar(folder, year):
    from synthetic_inputs import calendar_frame
    for path in folder.glob('*.html'):
        try:
            calendar_frame(path.read_bytes(), year)
        except ValueError:
            continue
        return True
    return False


def collect_consultant_calendar(force: bool = False, year: int | None = None) -> dict:
    source = 'consultant_calendar'
    started = datetime.now().isoformat(timespec='seconds')
    rows = 0
    cached_years = 0
    try:
        from synthetic_inputs import calendar_frame
        years = [year] if year is not None else range(SETTINGS.start_date.year, SETTINGS.end_date.year + 1)
        period = ([f'{year}-01-01', f'{year}-12-31'] if year is not None
                  else [str(SETTINGS.start_date), str(SETTINGS.end_date)])
        for year in years:
            folder = RAW_DIR / source
            # 12 month tables are present in previously collected files.
            months = [folder / f'calendar_{year}_table_{i:02d}.csv' for i in range(1, 13)]
            if (not force and all(p.exists() and p.stat().st_size > 0 for p in months)
                    and has_calendar(folder, year)):
                cached_years += 1
                continue
            # Consultant moved the 2024 calendar; /2024/ redirects to the wrong year.
            url = URL.format(year='2024b' if year == 2024 else year)
            response = http_get(source, url)
            title = BeautifulSoup(response.text, 'html.parser').title
            if title is None or str(year) not in title.get_text():
                raise ValueError(f'Calendar response does not identify year {year}')
            tables = pd.read_html(io.StringIO(response.text))
            if len(tables) < 13:
                raise ValueError(f'{year}: expected >=13 HTML calendar tables, got {len(tables)}')
            calendar_frame(response.content, year)
            save_raw(source, response, url, suffix='.html', force=force)
            for i, table in enumerate(tables):
                path = folder / f'calendar_{year}_table_{i:02d}.csv'
                if force or not path.exists() or path.stat().st_size == 0:
                    save_csv(path, table)
                rows += len(table)
        update_state(source, {'last_success': datetime.now().isoformat(timespec='seconds'),
                              'period': period})
        status = 'cached' if cached_years == len(years) else 'success'
        log_run(source, status, rows, started, json.dumps({'cached_years': cached_years}))
        return result(source, status, rows, cached_years=cached_years)
    except Exception as exc:
        log_run(source, 'error', rows, started, str(exc))
        return result(source, 'error', rows, error=str(exc))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--force', action='store_true')
    p.add_argument('--year', type=int)
    a = p.parse_args()
    print(json.dumps(collect_consultant_calendar(force=a.force, year=a.year), ensure_ascii=False, indent=2))
