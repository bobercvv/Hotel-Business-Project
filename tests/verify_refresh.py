"""Independently refit the published experiment without touching the pointer."""
import os
from pathlib import Path
import sys
import tempfile

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from eda_pipeline import forecast_features, future_features, prepare
from daily_history import prepare_daily
from forecasting.evaluation import run
from forecasting.mart import calendar_for_week, identity, provenance, read_json, validate, evaluation_split
from synthetic_inputs import fingerprint


def verify():
    mart = ROOT/'data/mart'
    run_id = read_json(mart/'current.json')['run_id']
    folder = mart/'snapshots'/run_id
    manifest = read_json(folder/'manifest.json')
    validate(folder,manifest)
    daily, audit = (prepare_daily(ROOT,update=False) if 'daily_update' in manifest
                    else prepare(ROOT, write_reports=False))
    calendar, hashes = calendar_for_week(ROOT,daily.date.max())
    audit['input_sha256'].update(hashes)
    if run_id != identity(provenance(ROOT,'refresh',daily,audit)):
        raise ValueError('Сначала опубликуйте актуальный refresh')
    features, dictionary = forecast_features(daily)
    split = evaluation_split(features)
    with tempfile.TemporaryDirectory() as tmp:
        other = Path(tmp)
        config = run(other,run_id,daily,features,dictionary,split,future_features(daily,calendar))
        for key in ('parameters','selected','cv','holdout','working'):
            if config[key] != manifest[key]:
                raise AssertionError(key)
        for name in ('forecast.csv','metrics.csv','backtest.csv','explanations.json','working/calibration.csv','holdout/calibration.csv'):
            digest = fingerprint(other/name)
            if digest != manifest['files'][name]:
                raise AssertionError(name)
            print(name, digest, 'OK')


if __name__ == '__main__':
    verify()
