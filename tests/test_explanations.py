import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from forecasting.explanations import decompose, explain, grouped, group_of, validate_explanations
from forecasting.models import OCC, ADR, REV, estimator


class ExplanationTests(unittest.TestCase):
    def test_missing_indicator_and_scaling(self):
        x = pd.DataFrame({'temperature_mean_last':[2., np.nan, 7., 8.], 'is_workday':[1, 0, 0, 1]})
        model = estimator('ridge', {'alpha':1}).fit(x, [80., 30., 76., 89.])
        for i in range(len(x)):
            row = x.iloc[[i]]
            record = decompose(model, row)
            self.assertEqual(len(record['terms']), 3)
            self.assertEqual(record['terms'][-1]['group'], 'weather')
            self.assertTrue(record['terms'][-1]['feature'].startswith('missingindicator_'))
            self.assertAlmostEqual(record['intercept'] + sum(grouped(record).values()), model.predict(row)[0])

    def test_mapping(self):
        for name, group in [('target_month_sin','season'), ('target_day_of_week_cos','calendar'),
                            ('log_adr_last','price'), ('log1p_precipitation_last','weather'),
                            ('inflation_yoy_pct_missing','economy'), ('occupancy_pct_std7','occupancy')]:
            self.assertEqual(group_of(name), group)
        with self.assertRaises(ValueError):
            group_of('events_count')

    def test_alternative_models(self):
        days = pd.date_range('2026-01-01', periods=14)
        rows = pd.DataFrame(dict(target_date=days[7:], horizon=range(1,8)))
        history = pd.DataFrame({OCC:range(70,77)},index=days[:7])
        records = explain(rows, [], {}, OCC, 'naive', history)
        self.assertEqual([r['value'] for r in records],list(range(70,77)))
        self.assertEqual(records[-1]['previous'],'2026-01-07')
        boost = explain(rows, [], {}, ADR, 'boost', history)
        self.assertTrue(all('terms' not in r and r['model']=='boost' for r in boost))


class SnapshotExplanationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mart = ROOT/'data/mart'
        if not (mart/'current.json').exists():
            raise unittest.SkipTest('No snapshot')
        folder = mart/'snapshots'/(json.loads((mart/'current.json').read_text())['run_id'] or '')
        if not (folder/'explanations.json').exists():
            raise unittest.SkipTest('Run refresh to generate explanations')
        cls.folder = folder
        cls.info = json.loads((folder/'manifest.json').read_text('utf8'))
        cls.fc = pd.read_csv(folder/'forecast.csv',parse_dates=['target_date'])
        cls.facts = pd.read_csv(folder/'facts.csv',parse_dates=['date'])

    def test_reconstruct_and_reject_mismatch(self):
        data = json.loads((self.folder/'explanations.json').read_text())
        validate_explanations(data, self.info, self.fc, self.facts)
        for r in data['records']:
            if r['model'] != 'ridge':
                continue
            self.assertEqual(set(grouped(r)), {'weather','economy','calendar','season','occupancy','price'})
            pred = self.fc.loc[self.fc.target.eq(r['target']) & self.fc.horizon.eq(r['horizon']), 'prediction'].item()
            if r['target'] == ADR:
                value = math.exp(r['intercept']) * math.prod(math.exp(x) for x in grouped(r).values())
            else:
                value = np.clip(r['intercept'] + sum(grouped(r).values()),0,100)
            self.assertAlmostEqual(value,pred,places=8)
        data['records'][0]['date'] = '1999-01-01'
        with self.assertRaises(ValueError):
            validate_explanations(data, self.info, self.fc, self.facts)

    def test_dashboard(self):
        app = AppTest.from_file(str(ROOT/'dashboard/app.py'),default_timeout=20).run()
        app.get('segmented_control')[0].set_value('Аналитика спроса').run()
        self.assertEqual(len(app.selectbox[-1].options), 7)
        for i, t in enumerate([OCC, ADR, REV]):
            app.selectbox[0].select(t).run()
            app.selectbox[-1].select(app.selectbox[-1].options[-1-i]).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            targets = (OCC, ADR) if t == REV else (t,)
            self.assertEqual(len(app.metric), 3*sum(self.info['selected'][k]=='ridge' for k in targets))
            if t == REV:
                self.assertTrue(any('RevPAR' in x.value and 'до округления' in x.value for x in app.markdown))
