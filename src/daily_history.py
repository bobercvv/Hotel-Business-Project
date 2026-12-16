"""An append-only daily continuation of the verified monthly simulation."""
from datetime import datetime, timedelta
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from eda_pipeline import TARGETS, prepare, validate_daily
from synthetic_inputs import InputBundle, _calendar, fingerprint
from synthetic_model import VERSION, load_config, simulate, validate_history
from daily_sources import economics, event_count, save, weather

HISTORY = Path('data/processed/daily/hotel_history.csv')
BASE = Path('data/raw/synthetic_hotel/hotel_history.csv')
REFERENCE = Path('config/synthetic_market_reference.json')
MOSCOW = ZoneInfo('Europe/Moscow')


def yesterday(instant=None):
    return (instant or datetime.now(MOSCOW)).astimezone(MOSCOW).date()-timedelta(days=1)


def calendar_for_period(root, dates):
    from collect_consultant import collect_consultant_calendar, has_calendar
    for year in sorted(set(dates.year)):
        if not has_calendar(root/'data/raw/consultant_calendar',year):
            response = collect_consultant_calendar(year=int(year))
            if response['status']=='error':
                raise ValueError(f'Нет производственного календаря на {year}: '+response['error'])
    bundle = InputBundle(pd.DataFrame({'date':dates}))
    frame = _calendar(bundle,root)
    if bundle.errors:
        raise ValueError('; '.join(bundle.errors))
    return frame[frame.date.isin(dates)].copy()


def check_history(table):
    issues = validate_daily(table)
    if issues:
        raise ValueError('; '.join(issues))
    validate_history(table[['date']+TARGETS])


def extend(previous, extra, config, reference, seed):
    """Replay the deterministic generator, reject drift, keep existing bytes."""
    if extra.empty or extra.date.min()!=previous.date.max()+pd.Timedelta(days=1):
        raise ValueError('Продолжение истории должно начинаться со следующего дня')
    features = pd.concat([previous.drop(columns=TARGETS),extra],ignore_index=True)
    generated = simulate(features,config,reference,seed).history
    if not np.allclose(generated[TARGETS].iloc[:len(previous)],previous[TARGETS],rtol=1e-12,atol=1e-9):
        raise ValueError('Изменились старые факты. Проверьте конфигурацию, исходные данные и seed.')
    result = features.copy()
    result[TARGETS] = generated[TARGETS]
    result.loc[:len(previous)-1,TARGETS] = previous[TARGETS].to_numpy()
    check_history(result)
    return result


def read_history(path):
    table = pd.read_csv(path,float_precision='round_trip')
    for col in table:
        if col=='date' or col.endswith('_date'):
            table[col] = pd.to_datetime(table[col])
    return table


def load_base(root, config):
    path = root/BASE
    meta_path = path.with_suffix('.meta.json')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if (meta['status']!='complete' or meta['generator_version']!=VERSION or meta['parameters']!=config
            or fingerprint(path)!=meta['artifact_sha256'][BASE.as_posix()]
            or fingerprint(root/REFERENCE)!=meta['reference_file_sha256']):
        raise ValueError('Исходная история или параметры не совпадают с метаданными генератора')
    base, report = prepare(root,*meta['period'],write_reports=False)
    report['input_sha256'][meta_path.relative_to(root).as_posix()] = fingerprint(meta_path)
    report['input_sha256'][REFERENCE.as_posix()] = fingerprint(root/REFERENCE)
    return base,report,meta['seed']


def load_previous(path, base):
    if not path.exists():
        return base
    table = read_history(path)
    if list(table.columns)!=list(base.columns):
        raise ValueError('Не совпадает состав полей суточной истории')
    check_history(table[base.columns])
    if len(table)<len(base) or not table.date.iloc[:len(base)].equals(base.date):
        raise ValueError('Не совпадает период исходной и суточной истории')
    pd.testing.assert_frame_equal(table[base.columns].iloc[:len(base)],base,check_dtype=False,
                                  check_exact=False,rtol=1e-12,atol=1e-9)
    return table


def observations(root, dates, config, calendar):
    meteo, meteo_path = weather(root,dates.min().date(),dates.max().date())
    rates, rate_paths = economics(root,dates,config)
    sources = {p.relative_to(root).as_posix():fingerprint(p) for p in [meteo_path,*rate_paths]}
    extra = calendar.merge(meteo,on='date',validate='one_to_one').merge(rates,on='date',validate='one_to_one')
    if extra.date.tolist()!=list(dates):
        raise ValueError('Не все суточные источники получены')
    counts, excluded = [], {}
    for stamp in dates:
        event = event_count(root,stamp.date(),config)
        counts.append(event['events_count'])
        if event['excluded_online']:
            excluded[str(stamp.date())] = event['excluded_online']
        sources[f'data/raw/daily/timepad/{stamp.date()}.json'] = event['timepad_sha256']
        print(f'{stamp.date()} · Timepad {counts[-1]}',flush=True)
    extra['events_count'] = counts
    batch = root/'data/raw/daily/batches'/f'{dates.min().date()}_{dates.max().date()}.json'
    save(batch,json.dumps(dict(input_sha256=sources,excluded_online=excluded),indent=2).encode())
    return extra


def prepare_daily(root, *, update, instant=None):
    """Catch up all missing days. Offline callers only consume verified history."""
    config = load_config(root)
    base, report, seed = load_base(root,config)
    path = root/HISTORY
    daily = load_previous(path,base)
    cutoff = yesterday(instant)
    if daily.date.max().date()>cutoff:
        raise ValueError('Суточная история содержит незавершённый или будущий день')
    if update:
        start = daily.date.max().date()+timedelta(days=1)
        calendar = calendar_for_period(root,pd.date_range(start,cutoff+timedelta(days=7)))
        reference = json.loads((root/REFERENCE).read_text(encoding='utf-8'))
        # Cache completed requests and limit the date range of each API call.
        while start<=cutoff:
            end = min(cutoff,start+timedelta(days=27))
            dates = pd.date_range(start,end,unit='us')
            new = observations(root,dates,config,calendar)
            daily = extend(daily,new,config,reference,seed)
            start = end+timedelta(days=1)
        if daily.date.max().date()!=cutoff:
            raise ValueError('Не удалось получить все завершённые дни')
        content = daily.to_csv(index=False,date_format='%Y-%m-%d',lineterminator='\n').encode()
        old = path.read_bytes() if path.exists() else b''
        if not content.startswith(old):
            raise ValueError('Отказ от изменения сохранённых строк гостиницы')
        if content!=old:
            save(path,content)
    report['input_sha256'][HISTORY.as_posix()] = fingerprint(path)
    report['days'] = len(daily)
    report['daily_update'] = dict(base_end=str(base.date.max().date()), appended_days=len(daily)-len(base),
                                  seed=seed, timezone='Europe/Moscow', generator=VERSION,
                                  weather='Open-Meteo recent estimates or archive', events='Timepad')
    report['coverage']['daily'] = report['daily_update']
    return daily,report
