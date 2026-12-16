import json
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.decision_support import backtest_analysis as bt

ROOT = Path(__file__).resolve().parents[1]
MART = ROOT / 'data/mart'


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.facts = pd.DataFrame(dict(date=pd.date_range('2026-01-01', periods=2), y=[10., 20.],
                                       is_workday=[0, 1], is_day_off=[1, 0],
                                       is_short_day=[0, 0], is_holiday=[1, 0]))
        self.frame = pd.DataFrame(dict(target_date=self.facts.date.iloc[[0,1,1]].to_list(),
                                       horizon=[1,1,2], actual=[10.,20.,20.], prediction=[8.,22.,26.],
                                       lower=[6.,20.,25.], upper=[10.,24.,27.],
                                       stage='holdout', model_id='ridge', target='y'))
        self.frame['origin_date'] = self.frame.target_date - pd.to_timedelta(self.frame.horizon, unit='D')
        self.rows = bt.prepare(self.frame, self.facts, 'y')

    def test_equal_weights_and_boundary_coverage(self):
        s = bt.summarize(self.rows)
        self.assertEqual((s['n'],s['dates'],s['horizons']), (3,2,2))
        self.assertEqual([s[k] for k in bt.SCORES], [4.,4.,3.,.5,3.])
        self.assertEqual(bt.summarize(self.rows.iloc[:1])['bias'], -2.)

    def test_dates_and_flags(self):
        sample = bt.period(self.rows, '2026-01-02', '2026-01-02')
        self.assertEqual(len(sample), 2)
        self.assertEqual(len(bt.issuance(self.rows, '2025-12-31')), 2)
        cal = bt.calendar_scores(self.rows).set_index('category')
        self.assertEqual(cal.loc['Рабочие','n'], 2)
        self.assertEqual(cal.loc['Праздничные','bias'], -2.)
        self.assertTrue(pd.isna(cal.loc['Сокращённые','mae']))
        self.assertEqual(cal.loc['Сокращённые','n'], 0)

    def test_reject_inconsistent(self):
        for frame in [pd.concat([self.frame]*2), self.frame.assign(horizon=0),
                      self.frame.assign(actual=0), self.frame.assign(lower=100),
                      self.frame.assign(prediction=float('nan'))]:
            with self.assertRaises(ValueError):
                bt.prepare(frame, self.facts, 'y')

    def test_zero_baseline(self):
        base = self.rows.assign(model_id='naive', absolute=0.)
        scores = bt.compare(pd.concat([self.rows, base]))
        self.assertTrue(scores.improvement_pct.isna().all())


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pointer = MART/'current.json'
        if not pointer.exists():
            raise unittest.SkipTest('Publish a full snapshot first')
        folder = MART/'snapshots'/(json.loads(pointer.read_text())['run_id'] or '')
        if not (folder/'backtest.csv').exists():
            raise unittest.SkipTest('No backtest')
        cls.frame = pd.read_csv(folder/'backtest.csv', parse_dates=['origin_date','target_date'])
        cls.facts = pd.read_csv(folder/'facts.csv', parse_dates=['date'])
        cls.metrics = pd.read_csv(folder/'metrics.csv')

    def test_all_published_scores(self):
        for target in self.metrics.target.unique():
            rows = bt.prepare(self.frame, self.facts, target)
            for h in range(8):
                table = bt.compare(rows[rows.horizon.eq(h)] if h else rows).set_index('model_id')
                expected = self.metrics[self.metrics.target.eq(target) & self.metrics.horizon.eq(h)]
                self.assertEqual(len(table), len(expected))
                for row in expected.itertuples():
                    for field in ('n','mae','rmse','coverage','mean_width','improvement_pct'):
                        if pd.notna(getattr(row, field)):
                            self.assertAlmostEqual(table.loc[row.model_id,field], getattr(row,field), places=9)

    def test_dashboard_dates(self):
        app = AppTest.from_file(str(ROOT/'dashboard/app.py'),default_timeout=20).run()
        app.get('segmented_control')[0].set_value('Качество прогноза').run()
        self.assertFalse(app.exception)
        first = self.frame.target_date.min().date()
        app.date_input[0].set_value((first,first)).run()
        self.assertFalse(app.exception)
        self.assertTrue((app.dataframe[0].value['Прогнозов'] == 1).all())
        app.selectbox[1].select(7).run()
        self.assertFalse(app.exception)
        self.assertTrue(any('нет прогнозов' in msg.value for msg in app.warning))
        app.selectbox[-1].select(app.selectbox[-1].options[-1]).run()
        self.assertEqual(len(app.dataframe[-1].value), 1)
        app.selectbox[-1].select(app.selectbox[-1].options[0]).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[-1].value), 7)
        app.selectbox[1].select(1).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[-1].value), 7)
