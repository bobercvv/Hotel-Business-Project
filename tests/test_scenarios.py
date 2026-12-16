import math
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.decision_support.scenarios import OCC, ADR, REV, forecast_week, grid, outcome, simulate

ROOT = Path(__file__).resolve().parents[1]
O, P = 80.50406372104959, 11318.432422526059


class ScenarioTests(unittest.TestCase):
    def test_coursework(self):
        for eta, expected, occ in [(2, 268.15, 78.93), (4, 69.82, 77.26), (6, -139.33, 75.50)]:
            s = simulate(O, P, 5, eta)
            self.assertAlmostEqual(s.delta, expected, places=2)
            self.assertAlmostEqual(s.occupancy, occ, places=2)
            self.assertAlmostEqual(s.threshold, 76.67, places=2)
            self.assertAlmostEqual(s.adr, 11884.35, places=2)
            self.assertAlmostEqual(s.revpar, s.adr * s.occupancy / 100)
            self.assertAlmostEqual(s.delta_pct, s.delta / (O * P / 100) * 100)

    def test_boundaries(self):
        for occ in (0, O, 100):
            base = simulate(occ, P, 0, 4)
            self.assertEqual((base.occupancy, base.adr, base.delta), (occ, P, 0))
            for change in (-20, 20):
                s = simulate(occ, P, change, 4)
                self.assertAlmostEqual(s.threshold * s.adr, occ * P)
                if occ in (0, 100):
                    self.assertEqual(s.occupancy, occ)
        self.assertIsNone(simulate(0, P, 5, 6).delta_pct)
        self.assertGreater(simulate(95, P, -10, 4).threshold, 100)

    def test_generator_equivalence(self):
        from src.synthetic_model import expected_occupancy
        demand = math.log(O / (100 - O))
        for eta in (2, 4, 6):
            last = 100
            for change in range(-20, 21):
                s = simulate(O, P, change, eta)
                self.assertLess(s.occupancy, last)
                last = s.occupancy
                self.assertAlmostEqual(100 * expected_occupancy(demand, s.adr, P, eta), last)

    def test_invalid(self):
        for i, bad in enumerate(([-1, 101], [0, -1], [-100, -110], [-1, 0, 21])):
            for value in bad + [math.nan, math.inf]:
                args = [O, P, 5, 4]
                args[i] = value
                with self.assertRaises(ValueError):
                    simulate(*args)

    def test_outcome(self):
        for values, expected in [([1, 2], 'Рост при всех η'), ([-1, -2], 'Снижение при всех η'),
                                 ([0, 0], 'Без изменений'), ([-1, 2], 'Знак меняется'),
                                 ([0, 2], 'Рост или без изменений')]:
            self.assertEqual(outcome(iter(values)), expected)

    def test_week_integrity(self):
        origin = pd.Timestamp('2026-12-29')
        frame = pd.DataFrame([dict(run_id='x', origin_date=origin, target_date=origin+pd.Timedelta(days=h),
                                   target=t, prediction=v)
                              for h in range(1, 8) for t, v in [(OCC, O), (ADR, P), (REV, O*P/100)]])
        week = forecast_week(frame.iloc[::-1], 'x', origin)
        self.assertEqual(len(grid(week, [2, 4, 6])), 105)
        with self.assertRaises(ValueError):
            forecast_week(frame.iloc[1:], 'x', origin)
        for col, value in [('run_id', 'y'), ('target_date', origin), ('origin_date', origin-pd.Timedelta(days=1)),
                           ('prediction', 50.), ('prediction', math.nan), ('target', ADR)]:
            broken = frame.copy()
            broken.loc[0, col] = value
            with self.assertRaises(ValueError):
                forecast_week(broken, 'x', origin)

    def test_dashboard(self):
        if not (ROOT/'data/mart/current.json').exists():
            self.skipTest('No snapshot')
        app = AppTest.from_file(str(ROOT/'dashboard/app.py'), default_timeout=20).run()
        app.get('segmented_control')[0].set_value('Ценовые сценарии').run()
        self.assertFalse(app.exception)
        if any('не рассчитан' in x.value for x in app.info):
            self.skipTest('No forecast')
        self.assertEqual(len(app.selectbox[0].options), 7)
        self.assertEqual(len(app.get('plotly_chart')), 3)
        self.assertEqual([len(x.value) for x in app.dataframe], [3, 7, 7, 105, 7])
        app.selectbox[0].select(app.selectbox[0].options[1]).run()
        app.selectbox[1].select(6.).run()
        app.slider[0].set_value(-7).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[3].value), 126)
        self.assertEqual(app.dataframe[0].value.iloc[2]['RevPAR, ₽'],
                         app.dataframe[2].value.iloc[1]['RevPAR, ₽'])
        app.slider[0].set_value(0).run()
        self.assertFalse(app.exception)
        self.assertTrue((app.dataframe[2].value['Δ RevPAR, ₽'] == 0).all())
        app.get('segmented_control')[0].set_value('Обзор').run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 3)
