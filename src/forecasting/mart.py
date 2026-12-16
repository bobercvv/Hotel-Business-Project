"""Local snapshot construction. Only current.json is replaced in place."""
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import tempfile
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from eda_pipeline import (CALENDAR, TARGETS, anomaly_flags, correlations, forecast_features,
                          future_features, missing_table, prepare, temporal_split)
from synthetic_inputs import InputBundle, _calendar, fingerprint


def now():
    return datetime.now(ZoneInfo('Europe/Moscow')).isoformat(timespec='seconds')


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def calendar_for_week(root, origin):
    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=7)
    bundle = InputBundle(pd.DataFrame({'date': dates}))
    calendar = _calendar(bundle, root)
    if bundle.errors:
        raise ValueError(f'Проверьте календарь Consultant. python src/collectors.py consultant '
                         f'--year {dates[-1].year}. ' + ', '.join(bundle.errors))
    return calendar, bundle.files


def records(frame):
    return json.loads(frame.to_json(orient='records'))


def write_facts(folder, daily, report):
    daily[['date']+TARGETS+CALENDAR].to_csv(folder/'facts.csv', index=False)
    flags = anomaly_flags(daily).drop(columns='date')
    profiles = {}
    for key, group in [('weekday', daily.date.dt.dayofweek), ('month', daily.date.dt.month)]:
        grouped = daily.groupby(group.rename(key))
        averages = grouped[TARGETS].mean()
        averages['n'] = grouped.size()
        profiles[key] = records(averages.reset_index())
    summary = dict(days=len(daily), coverage=report['coverage'], missing=records(missing_table(daily)),
                   flags={c: dict(n=int(flags[c].count()), flagged=int(flags[c].sum())) for c in flags},
                   profiles=profiles, correlations=records(correlations(daily)), notes=report['notes'])
    save_json(folder/'eda_summary.json', summary)


def provenance(root, mode, daily, report):
    packages = ['numpy','pandas','scikit-learn','scipy','joblib','threadpoolctl','streamlit',
                'plotly','beautifulsoup4','tzdata']
    code = [root/'src'/p for p in ('run_analytics.py','eda_pipeline.py','synthetic_inputs.py','common.py')]
    code.extend(sorted((root/'src/forecasting').glob('*.py')))
    if 'daily_update' in report:
        code.extend(root/'src'/p for p in ('daily_history.py', 'daily_sources.py', 'synthetic_model.py',
                                          'collect_timepad.py', 'collect_cbr.py', 'collect_open_meteo.py',
                                          'timepad_windows.ps1', 'collect_consultant.py'))
    return dict(mode=mode, start=str(daily.date.min().date()), end=str(daily.date.max().date()),
                **({'daily_update':report['daily_update']} if 'daily_update' in report else {}),
                synthetic=True, python=platform.python_version(),
                packages={p:version(p) for p in packages},
                code_sha256={p.relative_to(root).as_posix():fingerprint(p) for p in code},
                input_sha256={k.replace(chr(92),'/'): v for k,v in report['input_sha256'].items()})


def identity(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:24]


def require(condition, reason):
    if not condition:
        raise ValueError('Некорректный снимок: '+reason)


def validate(folder, manifest):
    files = manifest['files']
    for name, digest in files.items():
        require(fingerprint(folder/name) == digest, name)
    require({'facts.csv','eda_summary.json'} <= files.keys(), 'нет фактов или EDA')
    d = pd.read_csv(folder/'facts.csv', parse_dates=['date'])
    eda = read_json(folder/'eda_summary.json')
    require(d.date.tolist() == list(pd.date_range(manifest['start'], manifest['end'])), 'даты')
    require(np.isfinite(d[TARGETS+CALENDAR]).all().all() and d.occupancy_pct.between(0,100).all()
            and d.avg_room_price_rub.gt(0).all() and d[CALENDAR].isin([0,1]).all().all()
            and np.allclose(d.revpar_rub, d.occupancy_pct*d.avg_room_price_rub/100), 'факты')
    require(eda['days'] == len(d) and eda['flags'] and eda['correlations'] and eda['missing']
            and all(sum(r['n'] for r in eda['profiles'][p]) == len(d) for p in ('month','weekday')), 'EDA')
    if manifest['mode'] == 'mart':
        return
    from .evaluation import LEVEL, metrics
    from .models import GRID, H, KEYS, REV
    require({'forecast.csv','metrics.csv','backtest.csv'} <= files.keys(), 'нет прогноза')
    selected = manifest['selected']
    for stage, filename in [('holdout','backtest.csv'), ('working','forecast.csv')]:
        table = pd.read_csv(folder/filename, parse_dates=KEYS[:2])
        start, end = [pd.Timestamp(manifest[stage][s]) for s in ('evaluation_start','evaluation_end')]
        working = stage == 'working'
        if working:
            if 'src/forecasting/explanations.py' in manifest.get('code_sha256', {}):
                from .explanations import validate_explanations
                require('explanations.json' in files, 'нет объяснений')
                validate_explanations(read_json(folder/'explanations.json'), manifest, table, d)
            require(table.run_id.eq(manifest['run_id']).all() and start == d.date.max()+pd.Timedelta(days=1)
                    and end == start+pd.Timedelta(days=6) and table.origin_date.eq(d.date.max()).all(), 'будущие даты')
        else:
            require(table.stage.eq(stage).all() and end == d.date.max(), 'этап оценки')
        expected = {(t,m) for t in TARGETS for m in ([selected[t]] if working or t == REV else GRID)}
        group = table.groupby(['target','model_id'])
        require(set(group.groups) == expected and not table.isna().any().any(), 'набор моделей')
        require(not table.duplicated(KEYS+['target','model_id']).any()
                and (table.target_date-table.origin_date).dt.days.eq(table.horizon).all(), 'ключи')
        require(np.isfinite(table[['prediction','lower','upper']]).all().all()
                and table.prediction.between(table.lower,table.upper).all() and table.lower.ge(0).all()
                and table.loc[table.target.eq(TARGETS[0]),'upper'].le(100).all()
                and table.interval_level.eq(LEVEL).all(), 'границы интервалов')
        values = {}
        for (t,m), rows in group:
            require(set(rows.horizon)==set(H), 'горизонты')
            for h, sub in rows.groupby('horizon'):
                first = start+pd.Timedelta(days=h-1)
                require(sorted(sub.target_date) == list(pd.date_range(first, first if working else end)), 'общие даты')
            if not working:
                require(np.allclose(rows.actual, rows.target_date.map(d.set_index('date')[t])), 'факт проверки')
            if m == selected[t]:
                values[t] = rows.set_index(KEYS).prediction.sort_index()
            if t != REV and m != 'naive':
                require(f'{stage}/{t}_{m}.joblib' in files, 'оценщик')
        require(np.allclose(values[REV], values[TARGETS[0]]*values[TARGETS[1]]/100), 'RevPAR')
        cal = pd.read_csv(folder/stage/'calibration.csv')
        require(len(cal)==len(expected)*7 and cal.n.ge(20).all() and np.isfinite(cal.radius).all()
                and cal.radius.ge(0).all() and set(zip(cal.target,cal.model_id,cal.horizon))
                == {(t,m,h) for t,m in expected for h in H}, 'калибровка')
        if not working:
            pd.testing.assert_frame_equal(metrics(table), pd.read_csv(folder/'metrics.csv'),
                                          check_dtype=False, atol=1e-8, rtol=1e-9)


def evaluation_split(features):
    """Include three complete months plus any elapsed days of the next month."""
    from .models import last_complete
    end = features.target_date.max()
    if end.is_month_end:
        return temporal_split(features)
    return temporal_split(features, validation_start=(last_complete(features)-2).start_time)


def build(root, mode):
    from daily_history import HISTORY, prepare_daily
    if mode == 'daily' or (root/HISTORY).exists():
        daily, report = prepare_daily(root, update=mode=='daily')
        if mode == 'daily':
            mode = 'refresh'
    else:
        daily, report = prepare(root, write_reports=False)
    if mode == 'refresh':
        calendar, hashes = calendar_for_week(root, daily.date.max())
        report['input_sha256'].update(hashes)
    metadata = provenance(root, mode, daily, report)
    run_id = identity(metadata)
    snapshots = root/'data/mart/snapshots'
    snapshots.mkdir(parents=True, exist_ok=True)
    dest = snapshots/run_id
    if dest.exists():
        manifest = read_json(dest/'manifest.json')
        require(manifest['run_id']==run_id and all(manifest[k]==v for k,v in metadata.items()), 'версия')
        validate(dest, manifest)
        return run_id, 'cached'
    with tempfile.TemporaryDirectory(dir=snapshots, prefix='.build-') as tmp:
        folder = Path(tmp)/'snapshot'
        folder.mkdir()
        write_facts(folder, daily, report)
        manifest = dict(metadata, run_id=run_id)
        if mode == 'refresh':
            from .evaluation import run
            features, dictionary = forecast_features(daily)
            split = evaluation_split(features)
            manifest.update(run(folder, run_id, daily, features, dictionary, split, future_features(daily, calendar)))
        manifest['files'] = {p.relative_to(folder).as_posix(): fingerprint(p)
                             for p in sorted(folder.rglob('*')) if p.is_file()}
        manifest['published_at'] = now()
        save_json(folder/'manifest.json', manifest)
        validate(folder, read_json(folder/'manifest.json'))
        require(all(fingerprint(root/p)==v for p,v in metadata['input_sha256'].items()), 'входы изменились')
        folder.rename(dest)
    return run_id, 'published'


def publish(root, mode):
    """Prevent competing CLI runs from replacing a newer daily publication."""
    lock = root/'state/analytics.lock'
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a+b') as handle:
        handle.seek(0)
        try:
            if platform.system() == 'Windows':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Обновление витрины уже выполняется') from exc
        return _publish(root,mode)


def _publish(root, mode):
    pointer = root/'data/mart/current.json'
    pointer.parent.mkdir(parents=True, exist_ok=True)
    temp = pointer.with_suffix('.'+uuid4().hex+'.tmp')
    try:
        run_id, status = build(root, mode)
        state = dict(run_id=run_id, status=status, updated_at=now())
    except Exception as exc:
        previous = read_json(pointer).get('run_id') if pointer.exists() else None
        save_json(temp, dict(run_id=previous, status='error', updated_at=now(), error=str(exc)[:500]))
        temp.replace(pointer)
        raise
    save_json(temp, state)
    temp.replace(pointer)
    return state
