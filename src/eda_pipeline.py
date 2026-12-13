"""Offline EDA and origin-based features. Raw inputs are never modified."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from synthetic_inputs import load_inputs, fingerprint

TARGETS = ['occupancy_pct', 'avg_room_price_rub', 'revpar_rub']
WEATHER = ['temperature_mean', 'temperature_max', 'temperature_min', 'precipitation_sum', 'wind_speed_max']
CALENDAR = ['is_weekend', 'is_holiday', 'is_day_off', 'is_workday', 'is_short_day']
ECONOMIC = ['key_rate_pct', 'usd_rub', 'inflation_yoy_pct']


def missing_table(df):
    rows = []
    for col in df:
        s = df[col]
        first = s.first_valid_index()
        initial = len(s) if first is None else int(df.index.get_loc(first))
        rows.append(dict(column=col, rows=len(s), missing=int(s.isna().sum()),
                         missing_pct=100*s.isna().mean(), initial_missing=initial,
                         internal_missing=int(s.isna().sum())-initial))
    return pd.DataFrame(rows)


def validate_daily(d):
    errors = []
    if d.date.isna().any() or d.date.duplicated().any():
        errors.append('Invalid or duplicate daily dates')
    if not d.date.reset_index(drop=True).equals(pd.Series(pd.date_range(d.date.min(), d.date.max()))):
        errors.append('Daily grid is not continuous and ordered')
    if d[TARGETS + WEATHER + CALENDAR + ['events_count']].isna().any().any():
        errors.append('Missing required daily values')
    numeric = d.select_dtypes(include='number')
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        errors.append('Infinite numeric values')
    checks = {
        'occupancy outside [0,100]': ~d.occupancy_pct.between(0,100),
        'nonpositive ADR': d.avg_room_price_rub <= 0,
        'RevPAR mismatch': ~np.isclose(d.revpar_rub, d.avg_room_price_rub*d.occupancy_pct/100, rtol=1e-7, atol=1e-5),
        'negative precipitation': d.precipitation_sum < 0,
        'negative wind': d.wind_speed_max < 0,
        'temperature ordering': (d.temperature_min > d.temperature_mean) | (d.temperature_mean > d.temperature_max),
        'invalid event count': (d.events_count < 0) | (d.events_count % 1 != 0),
    }
    for col in CALENDAR:
        checks[f'invalid {col}'] = ~d[col].isin([0,1])
    checks['calendar complement'] = d.is_workday + d.is_day_off != 1
    for col in ECONOMIC:
        checks[f'{col} availability'] = d[f'{col}_available_date'] > d.date
    for name, mask in checks.items():
        if mask.any(): errors.append(f'{name}: {int(mask.sum())} rows')
    return errors


def prepare(root, start=None, end=None, *, write_reports=True):
    """Use collector settings unless an explicit reproducible period is supplied."""
    if start is None or end is None:
        from common import Settings
        settings = Settings.from_env()
        start = str(settings.start_date) if start is None else start
        end = str(settings.end_date) if end is None else end
    root = Path(root)
    report_dir = root/'reports/eda'
    # A failed run must not leave a previous forecast export looking current.
    marker = report_dir/'audit.json'
    if write_reports:
        report_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({'status':'running'}, indent=2), encoding='utf-8')
    config = json.loads((root/'config/synthetic_hotel.json').read_text('utf-8'))
    bundle = load_inputs(root, start, end, config)
    report = bundle.report()
    report['input_sha256']['config/synthetic_hotel.json'] = fingerprint(root/'config/synthetic_hotel.json')
    try:
        hotel_path = root/'data/raw/synthetic_hotel/hotel_history.csv'
        hotel = pd.read_csv(hotel_path, parse_dates=['date'])
        report['input_sha256'][str(hotel_path.relative_to(root))] = fingerprint(hotel_path)
        if hotel.date.isna().any() or hotel.date.duplicated().any():
            raise ValueError('Hotel dates missing or duplicated')
        for c in TARGETS: hotel[c] = pd.to_numeric(hotel[c], errors='raise')
        report['hotel_rows_outside_period'] = int((~hotel.date.between(pd.Timestamp(start),pd.Timestamp(end))).sum())
        d = bundle.features.merge(hotel[['date']+TARGETS], on='date', how='left', validate='one_to_one')
        report['errors'].extend(validate_daily(d))
        report['status'] = 'ready' if not report['errors'] else 'incomplete'
        if write_reports:
            missing_table(d).to_csv(report_dir/'daily_missing.csv', index=False)
    except Exception as exc:
        report['errors'].append(str(exc)); report['status'] = 'incomplete'
    if write_reports:
        marker.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if report['errors'] and write_reports:
        for name in ['forecast_features.csv', 'train.csv', 'validation.csv']:
            stale = root/'data/processed/eda'/name
            if stale.exists(): stale.unlink()
    if report['errors']:
        raise ValueError('Critical quality errors: '+str(report['errors']))
    return d, report


def anomaly_flags(d):
    out = d[['date']].copy()
    for c in TARGETS + WEATHER + ['events_count']:
        s = d[c]; q1,q3 = s.quantile([.25,.75]); iqr=q3-q1
        out[c+'_iqr'] = (s < q1-1.5*iqr) | (s > q3+1.5*iqr)
        # Each window has its own median and MAD; diagnostic only, never a model feature.
        def score(a):
            med=np.median(a); mad=np.median(np.abs(a-med))
            return float(abs(a[-1]-med)>3*1.4826*mad) if mad>0 else float(a[-1]!=med)
        out[c+'_mad28'] = s.rolling(28, min_periods=28).apply(score,raw=True).astype('boolean')
    return out


def correlations(d):
    rows=[]
    for target in TARGETS[:2]:
        for factor in WEATHER+ECONOMIC+['events_count']:
            for lag in [0,1,7,14]:
                for mode in ['levels','weekly_difference']:
                    y=d[target] if mode=='levels' else d[target].diff(7)
                    x=d[factor] if mode=='levels' else d[factor].diff(7)
                    pair=pd.concat([y,x.shift(lag)],axis=1).dropna()
                    a,b=pair.iloc[:,0],pair.iloc[:,1]
                    rows.append(dict(target=target,factor=factor,lag=lag,mode=mode,n=len(pair),
                                     pearson=a.corr(b),spearman=a.rank().corr(b.rank())))
    return pd.DataFrame(rows)


def _inputs(d, future_calendar=None):
    """Origin t is end-of-day. No fitted transforms or future observations."""
    d=d.sort_values('date').reset_index(drop=True)
    if validate_daily(d): raise ValueError('Invalid daily input')
    base=pd.DataFrame({'origin_date':d.date})
    dictionary=[]
    def add(name, values, formula, availability='Не позднее конца origin_date'):
        base[name]=values
        dictionary.append(dict(feature=name,formula=formula,availability=availability,role='feature'))
    for c in TARGETS[:2]+WEATHER:
        add(c+'_last',d[c],f'{c}[t]')
        for lag in [1,7,14,28]: add(f'{c}_lag{lag}',d[c].shift(lag),f'{c}[t-{lag}]')
        for w in [7,14,28]:
            add(f'{c}_mean{w}',d[c].rolling(w,min_periods=w).mean(),f'mean({c}[t-{w-1}:t])')
            add(f'{c}_std{w}',d[c].rolling(w,min_periods=w).std(),f'std({c}[t-{w-1}:t], ddof=1)')
    for c in ECONOMIC:
        for suffix in ['', '_known', '_observation_date', '_available_date']:
            add(c+suffix,d[c+suffix],'Последнее наблюдение ЦБ с available_date <= t')
            if suffix in ['_observation_date','_available_date']:
                dictionary[-1]['role']='audit'
        add(c+'_missing',d[c].isna().astype(int),'1, если доступное наблюдение отсутствует')
    # Pointwise transforms require no full-sample fitting.
    add('log_adr_last',np.log(d.avg_room_price_rub),'log(ADR[t])')
    add('log1p_precipitation_last',np.log1p(d.precipitation_sum),'log(1+precipitation[t])')
    tables=[]
    if future_calendar is not None:
        base = base.tail(1)
    calendar = (d if future_calendar is None else future_calendar)[['date']+CALENDAR]
    calendar = calendar.rename(columns={'date':'target_date'})
    for h in range(1,8):
        f=base.copy();f['horizon']=h;f['target_date']=f.origin_date+pd.Timedelta(days=h)
        if future_calendar is None:
            f=f[f.target_date<=d.date.max()]
        f=f.merge(calendar,on='target_date',how='left',validate='many_to_one')
        if not f[CALENDAR].isin([0,1]).all().all() or (f.is_day_off+f.is_workday != 1).any():
            raise ValueError(f'Нет корректного календаря Consultant для горизонта {h}')
        f['target_day_of_week']=f.target_date.dt.dayofweek
        f['target_month']=f.target_date.dt.month
        for name,period,offset in [('target_day_of_week',7,0),('target_month',12,1)]:
            for trig in ['sin','cos']: f[name+'_'+trig]=getattr(np,trig)(2*np.pi*(f[name]-offset)/period)
        tables.append(f)
    result=pd.concat(tables,ignore_index=True).sort_values(['origin_date','horizon']).reset_index(drop=True)
    for c in CALENDAR+['target_day_of_week','target_month','target_day_of_week_sin','target_day_of_week_cos','target_month_sin','target_month_cos','horizon']:
        dictionary.append(dict(feature=c,formula='Календарь target_date' if c!='horizon' else '(target_date-origin_date).days',availability='Известен заранее',role='feature'))
    for c in ['origin_date','target_date']:
        dictionary.append(dict(feature=c,formula='Дата',availability='Известна заранее',role='key'))
    return result, dictionary


def future_features(d, calendar):
    """Only calendar columns from after the final origin may enter this frame."""
    return _inputs(d, calendar)[0]


def forecast_features(d):
    result, dictionary = _inputs(d)
    labels = d.set_index('date')
    # Keep the original export order for notebook and CSV consumers.
    pos = result.columns.get_loc('target_day_of_week')
    for i, c in enumerate(TARGETS):
        result.insert(pos+i, 'target_'+c, result.target_date.map(labels[c]))
        dictionary.append(dict(feature='target_'+c, formula='Факт на target_date',
                               availability='После целевого дня', role='label'))
    return result, pd.DataFrame(dictionary)


def temporal_split(features, validation_start=None, validation_months=3):
    """Hold out recent target months; train labels must be known at first origin.

    For a validation target period starting on S, the first forecast is issued
    at the end of S-1. Train contains only targets <= S-1. Validation origins
    are >= S-1, so each day's 1..7-day predictions use already observed history.
    Older origins with targets crossing the boundary are explicitly excluded.
    Missing predictor values are preserved for train-only preprocessing later.
    """
    if features.empty or not {'origin_date', 'target_date', 'horizon'}.issubset(features):
        raise ValueError('Temporal split requires nonempty origin_date, target_date, horizon')
    f = features.copy()
    for col in ['origin_date', 'target_date']:
        f[col] = pd.to_datetime(f[col], errors='raise')
        if (f[col].isna().any() or f[col].dt.tz is not None
                or not f[col].eq(f[col].dt.normalize()).all()):
            raise ValueError('Temporal split requires valid naive calendar dates')
    if (f.duplicated(['origin_date', 'horizon']).any()
            or not f.horizon.isin(range(1, 8)).all()
            or not (f.target_date - f.origin_date).dt.days.eq(f.horizon).all()):
        raise ValueError('Duplicate forecast keys or inconsistent horizons')
    automatic = validation_start is None
    if automatic:
        if type(validation_months) is not int or validation_months < 1:
            raise ValueError('validation_months must be a positive integer')
        validation_start = (f.target_date.max().to_period('M') - (validation_months - 1)).start_time
    start = pd.Timestamp(validation_start)
    if pd.isna(start) or start.tzinfo is not None or start != start.normalize():
        raise ValueError('validation_start must be a naive calendar date')
    cutoff = start - pd.Timedelta(days=1)
    train_mask = f.target_date.le(cutoff)
    validation_mask = f.origin_date.ge(cutoff) & f.target_date.ge(start)
    partitions = {'train': f.loc[train_mask], 'validation': f.loc[validation_mask],
                  'excluded': f.loc[~(train_mask | validation_mask)]}
    for name in partitions:
        partitions[name] = partitions[name].sort_values(['origin_date', 'horizon']).reset_index(drop=True)
    train, validation = partitions['train'], partitions['validation']
    if train.empty or validation.empty:
        raise ValueError('Not enough history for nonempty training and validation periods')
    for name in ['train', 'validation']:
        if set(partitions[name].horizon) != set(range(1, 8)):
            raise ValueError(f'{name} must contain all seven horizons; choose a wider period')
    if (train.origin_date.max() >= validation.origin_date.min()
            or train.target_date.max() > validation.origin_date.min()
            or train.target_date.max() >= validation.target_date.min()):
        raise ValueError('Temporal split leaks future labels across the boundary')
    if set(train.origin_date).intersection(validation.origin_date):
        raise ValueError('A forecast origin cannot belong to both partitions')
    summary = {'validation_start': str(start.date()), 'train_target_cutoff': str(cutoff.date()),
               'validation_months': validation_months if automatic else None,
               'rule': 'train.target_date <= cutoff; validation.origin_date >= cutoff; cutoff = validation_start - 1 day',
               'evaluation': 'Daily rolling origins; fixed training set, observed history through each origin',
               'missing_value_policy': 'Preserved; fit imputation/scaling on train only before modeling',
               'partitions': {}}
    for name, part in partitions.items():
        summary['partitions'][name] = {'rows': len(part), 'origins': int(part.origin_date.nunique()),
            'origin_start': str(part.origin_date.min().date()) if len(part) else None,
            'origin_end': str(part.origin_date.max().date()) if len(part) else None,
            'target_start': str(part.target_date.min().date()) if len(part) else None,
            'target_end': str(part.target_date.max().date()) if len(part) else None,
            'rows_with_missing_values': int(part.isna().any(axis=1).sum()),
            'horizon_rows': {str(h): int(part.horizon.eq(h).sum()) for h in range(1, 8)}}
    partitions['summary'] = summary
    return partitions


def export(root,d,flags,features,dictionary, validation_start=None):
    split = temporal_split(features, validation_start=validation_start)
    root=Path(root);out=root/'data/processed/eda';out.mkdir(parents=True,exist_ok=True)
    for name,frame in [('daily_analysis',d),('forecast_features',features),('feature_dictionary',dictionary),
                       ('train',split['train']),('validation',split['validation'])]:
        frame.to_csv(out/(name+'.csv'),index=False,float_format='%.10g',date_format='%Y-%m-%d')
    flags.to_csv(root/'reports/eda/anomaly_flags.csv',index=False)
    missing_table(features).to_csv(root/'reports/eda/forecast_missing.csv',index=False)
    split['excluded'].to_csv(root/'reports/eda/split_excluded.csv',index=False,float_format='%.10g',date_format='%Y-%m-%d')
    (root/'reports/eda/temporal_split.json').write_text(
        json.dumps(split['summary'], ensure_ascii=False, indent=2), encoding='utf-8')
