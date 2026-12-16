import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.decision_support.insights import aggregate, analyze, freshness, history
from src.decision_support.recommendations import assess, choose
from src.decision_support.scenarios import OCC, ADR, REV

ROOT = Path(__file__).resolve().parents[1]
ETAS = [2, 4, 6]


class Rules(unittest.TestCase):
    def test_raise_or_reduce(self):
        for occ, expected in [(99, 10), (10, -10)]:
            d = choose(occ,10000,ETAS,occ-1,occ+1,1)
            self.assertEqual(d.verdict, 'Рассмотреть')
            self.assertEqual(d.change, expected)
            self.assertGreaterEqual(d.worst_pct, 1)
            # Direct independent check on a dense grid of loading and price sensitivities.
            k = 1 + d.change / 100
            gains = [100*(k/(q+(1-q)*k**eta)-1) for q in [i/1000 for i in range(10*occ-10,10*occ+11)]
                     for eta in [i/10 for i in range(20,61)]]
            self.assertAlmostEqual(d.worst_pct, min(gains))

    def test_mixed_sign_and_rejection(self):
        s = assess(80.50406372104959,11318.432422526059,5,ETAS,74.11,86.9,1)
        self.assertAlmostEqual(s.low,-139.33,2)
        self.assertAlmostEqual(s.high,268.15,2)
        self.assertEqual(s.verdict,'Сохранить тариф')
        self.assertEqual(choose(80,10000,ETAS,74,86,1).change,0)
        self.assertEqual(assess(95,10000,-10,ETAS,90,100,1).verdict,'Отклонить')
        mixed = assess(65,10000,20,ETAS,60,70,1)
        self.assertTrue(mixed.low < 0 < mixed.high)
        self.assertEqual(mixed.verdict,'Сохранить тариф')
        self.assertEqual(assess(40,10000,20,ETAS,35,45,1).verdict,'Отклонить')

    def test_threshold_and_uncertainty(self):
        self.assertEqual(assess(99,10000,5,ETAS,98,100,6).verdict,'Сохранить тариф')
        self.assertEqual(assess(99,10000,5,ETAS,70,100,1).verdict,'Сохранить тариф')
        self.assertEqual(assess(99,10000,0,ETAS,90,100,1).change,0)
        self.assertEqual(choose(0,10000,ETAS,0,7,1).verdict,'Нет оценки')
        with self.assertRaises(ValueError):
            assess(80,10000,5,ETAS,90,95,1)

    def test_status(self):
        self.assertFalse(freshness('2026-12-31','2027-01-01','cached'))
        self.assertTrue(freshness('2026-12-31','2027-01-01','error'))
        self.assertTrue(freshness('2026-12-31','2027-01-02','published'))

    def test_weighted_adr(self):
        frame = pd.DataFrame({OCC:[25,75], ADR:[8000,12000], REV:[2000,9000]})
        self.assertEqual(aggregate(frame),{OCC:50,ADR:11000,REV:5500})
        self.assertIsNone(aggregate(frame.assign(occupancy_pct=0))[ADR])
        with self.assertRaises(ValueError):
            history(frame.assign(date=pd.date_range('2026-01-01',periods=2)), '2026-01-02')


class SnapshotRules(unittest.TestCase):
    def setUp(self):
        mart = ROOT/'data/mart'
        if not (mart/'current.json').exists():
            self.skipTest('No snapshot')
        folder = mart/'snapshots'/(json.loads((mart/'current.json').read_text())['run_id'] or '')
        if not (folder/'forecast.csv').exists():
            self.skipTest('No forecast')
        self.info = json.loads((folder/'manifest.json').read_text('utf8'))
        self.settings = json.loads((ROOT/'config/decision_support.json').read_text('utf8'))
        self.facts = pd.read_csv(folder/'facts.csv',parse_dates=['date'])
        self.tables = dict(forecast=pd.read_csv(folder/'forecast.csv',parse_dates=['origin_date','target_date']),
                           metrics=pd.read_csv(folder/'metrics.csv'))

    def test_risk_and_peers(self):
        facts = self.facts.copy()
        facts[OCC], facts[ADR], facts[REV] = 100., 50000., 50000.
        week, r, _ = analyze(facts,self.tables,self.info,self.settings,ETAS)
        self.assertEqual(len(r),7)
        for day in week.index:
            if week.at[day,REV] < 50000:
                self.assertTrue(any('RevPAR ниже' in s for s in r[day]['risks']))
        _, sparse, _ = analyze(facts.tail(8),self.tables,self.info,self.settings,ETAS)
        self.assertTrue(all(x['decision'] is None for x in sparse.values()))

    def test_bad_metrics_and_intervals(self):
        for key in ('forecast','metrics'):
            with self.assertRaises(ValueError):
                bad = dict(self.tables)
                bad[key] = bad[key].assign(**{'lower' if key=='forecast' else 'coverage':float('nan')})
                analyze(self.facts,bad,self.info,self.settings,ETAS)

    def test_dashboard_live_and_stale(self):
        app = AppTest.from_file(str(ROOT/'dashboard/app.py'),default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.table),2)
        with patch('dashboard.manager_view.freshness',return_value=''):
            app.get('segmented_control')[0].set_value('Ценовые сценарии').run()
            self.assertFalse(app.exception)
            self.assertIn('Рекомендация',app.dataframe[-1].value)
            self.assertEqual(len(app.dataframe[-1].value),7)
            app.slider[0].set_value(0).run()
            self.assertTrue(any('Сохранить тариф' in s.value for s in app.markdown))
        with patch('dashboard.manager_view.freshness',return_value='Снимок устарел.'):
            app.run()
            self.assertFalse(app.exception)
            self.assertIn('Оценка',app.dataframe[-1].value)
            self.assertTrue(any('отключены' in s.value for s in app.warning))
