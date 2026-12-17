"""Check a published demo without training, credentials, or raw data."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import pandas as pd
from forecasting.mart import validate
from src.decision_support.insights import analyze
from src.decision_support.scenarios import grid


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify():
    mart = ROOT/'data/mart'
    pointer = read(mart/'current.json')
    folder = mart/'snapshots'/pointer['run_id']
    info = read(folder/'manifest.json')
    if info['run_id'] != pointer['run_id'] or info['mode'] != 'refresh':
        raise ValueError('Нужен снимок с прогнозом для текущей версии витрины.')
    validate(folder, info)
    facts = pd.read_csv(folder/'facts.csv', parse_dates=['date'])
    tables = {'forecast':pd.read_csv(folder/'forecast.csv', parse_dates=['origin_date','target_date']),
              'metrics':pd.read_csv(folder/'metrics.csv')}
    settings = read(ROOT/'config/decision_support.json')
    config = read(ROOT/'config/synthetic_hotel.json')
    etas = sorted(set(config['eta_scenarios']) | {config['eta']})
    week, results, scores = analyze(facts, tables, info, settings, etas)
    variants = grid(week, etas)
    if len(variants) != 7*5*len(etas) or len(results) != 7:
        raise ValueError('Неполная сетка сценариев')
    print(f"OK {info['run_id']} | {len(facts)} days | {len(variants)} scenarios")
    for t, score in scores.items():
        print(f"{t}: n={int(score.at[0,'n'])}, MAE={score.at[0,'mae']:.2f}")


if __name__ == '__main__':
    verify()
