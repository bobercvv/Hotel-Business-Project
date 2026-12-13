"""Bank of Russia: policy rate, USD/RUB historical fixing, monthly YoY inflation."""
from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
from datetime import date, datetime
from typing import Callable

import pandas as pd
import requests

from common import (SETTINGS, RAW_DIR, PROJECT_ROOT, http_get, log_run,
                    atomic_write, valid_cached_csv, commit_csv, update_state, result)

KEY_RATE_URL = 'https://www.cbr.ru/hd_base/KeyRate/'
INFLATION_URL = 'https://www.cbr.ru/hd_base/infl/'
USD_URL = 'https://www.cbr.ru/scripts/XML_dynamic.asp'


def numeric(value: object) -> float:
    if pd.isna(value):
        raise ValueError('Missing numeric value')
    text = re.sub(r'[\s\u00a0\u202f%]', '', str(value)).replace(',', '.')
    return float(text)


def parse_html_table(response: requests.Response, kind: str) -> pd.DataFrame:
    for table in pd.read_html(io.StringIO(response.text), decimal=',', thousands=' '):
        cols = [str(c).lower() for c in table.columns]
        dates_idx = next((i for i, c in enumerate(cols) if 'дата' in c), None)
        if kind == 'key_rate':
            value_idx = next((i for i, c in enumerate(cols) if 'ставка' in c and i != dates_idx), None)
            format_str, column = '%d.%m.%Y', 'key_rate_pct'
        else:
            value_idx = next((i for i, c in enumerate(cols) if 'инфляц' in c and 'цель' not in c), None)
            format_str, column = '%m.%Y', 'inflation_yoy_pct'
        if dates_idx is None or value_idx is None:
            continue
        frame = table.iloc[:, [dates_idx, value_idx]].copy()
        frame.columns = ['date', column]
        dt = pd.to_datetime(frame['date'].astype(str).str.strip(), format=format_str, errors='coerce')
        frame = frame.loc[dt.notna()].copy()
        if frame.empty:
            continue
        frame['date'] = dt.loc[dt.notna()].dt.strftime('%Y-%m-%d')
        frame[column] = frame[column].map(numeric)
        return frame[['date', column]]
    raise ValueError(f'CBR {kind}: data table absent or unexpected HTML')


def fetch_key_rate(start: date, end: date) -> tuple[pd.DataFrame, bytes, str]:
    params = {'UniDbQuery.Posted': 'True', 'UniDbQuery.From': start.strftime('%d.%m.%Y'),
              'UniDbQuery.To': end.strftime('%d.%m.%Y')}
    resp = http_get('cbr_key_rate', KEY_RATE_URL, params)
    df = parse_html_table(resp, 'key_rate')
    return df[(df.date >= str(start)) & (df.date <= str(end))], resp.content, '.html'


def fetch_inflation(start: date, end: date) -> tuple[pd.DataFrame, bytes, str]:
    params = {'UniDbQuery.Posted': 'True', 'UniDbQuery.From': start.strftime('%d.%m.%Y'),
              'UniDbQuery.To': end.strftime('%d.%m.%Y')}
    resp = http_get('cbr_inflation', INFLATION_URL, params)
    df = parse_html_table(resp, 'inflation')
    return df[(df.date >= start.replace(day=1).isoformat()) & (df.date <= str(end))], resp.content, '.html'


def fetch_usd(start: date, end: date) -> tuple[pd.DataFrame, bytes, str]:
    params = {'date_req1': start.strftime('%d/%m/%Y'), 'date_req2': end.strftime('%d/%m/%Y'),
              'VAL_NM_RQ': 'R01235'}
    resp = http_get('cbr_usd_rub', USD_URL, params)
    records = []
    for row in ET.fromstring(resp.content).findall('.//Record'):
        day = datetime.strptime(row.attrib['Date'], '%d.%m.%Y').date()
        records.append({'date': str(day),
                        'usd_rub': numeric(row.findtext('Value')) / numeric(row.findtext('Nominal'))})
    frame = pd.DataFrame(records, columns=['date', 'usd_rub'])
    return frame[(frame.date >= str(start)) & (frame.date <= str(end))], resp.content, '.xml'


SERIES: dict[str, tuple[str, list[str], Callable]] = {
    'key_rate': ('key_rate.csv', ['date', 'key_rate_pct'], fetch_key_rate),
    'usd_rub': ('usd_rub.csv', ['date', 'usd_rub'], fetch_usd),
    'inflation': ('inflation_monthly.csv', ['date', 'inflation_yoy_pct'], fetch_inflation),
}


def collect_cbr(force: bool = False) -> dict:
    source = 'cbr'
    started = datetime.now().isoformat(timespec='seconds')
    start, end = SETTINGS.start_date, SETTINGS.end_date
    folder = RAW_DIR / 'cbr'
    results = {}
    for key, (filename, required, fetch) in SERIES.items():
        path = folder / filename
        try:
            if valid_cached_csv(path, start, end, required, force=force):
                df = pd.read_csv(path)
                results[key] = {'status': 'cached', 'rows': len(df),
                                'latest_observation': str(df.date.max())}
                continue
            df, original, suffix = fetch(start, end)
            if df.empty or df[required].isna().any().any():
                raise ValueError(f'{key}: no valid published observations')
            df = df.sort_values('date').drop_duplicates('date', keep='last').reset_index(drop=True)
            dates = pd.to_datetime(df.date, errors='raise')
            if dates.isna().any() or dates.min().date() < start or dates.max().date() > end:
                raise ValueError(f'{key}: invalid observation dates')
            # CBR series are naturally sparse: no observations on some days;
            # the latest inflation month may not be published yet.
            atomic_write(folder / (path.stem + '_response' + suffix), original)
            commit_csv(path, df, start, end)
            results[key] = {'status': 'success', 'rows': len(df),
                            'latest_observation': str(df.date.max())}
        except Exception as exc:
            results[key] = {'status': 'error', 'error': str(exc)}
    done = {k: value for k, value in results.items() if value['status'] in ('success', 'cached')}
    if done:
        update_state(source, {'last_success': datetime.now().isoformat(timespec='seconds'),
                              'period': [str(start), str(end)],
                              'series': {k: v['rows'] for k, v in done.items()}})
    status = ('cached' if len(done) == len(SERIES) and all(v['status'] == 'cached' for v in done.values())
              else 'success' if len(done) == len(SERIES) else 'partial' if done else 'error')
    rows = sum(v['rows'] for v in done.values())
    log_run(source, status, rows, started, json.dumps(results, ensure_ascii=False))
    return result(source, status, rows, results=results)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    print(json.dumps(collect_cbr(force=args.force), ensure_ascii=False, indent=2))
