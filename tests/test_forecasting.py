"""Offline checks for temporal isolation, scores and snapshot publication."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from eda_pipeline import CALENDAR, TARGETS, forecast_features, future_features, temporal_split
from forecasting import mart
from forecasting.models import ADR, OCC, REV, H, KEYS, bounded, fit, month_split, predict, last_complete
from forecasting.evaluation import errors, intervals, metrics, radius
from test_eda import fixture


class ModelTests(unittest.TestCase):
    def test_future_and_calendar(self):
        d = fixture()
        calendar = d.iloc[75:82][['date']+CALENDAR]
        future = future_features(d.iloc[:75], calendar)
        f, dictionary = forecast_features(d)
        labels = dictionary.query('role == "label"').feature.tolist()
        expected = f[f.origin_date.eq(d.date[74])].drop(columns=labels)
        assert_frame_equal(future, expected.reset_index(drop=True))
        self.assertEqual(list(future.horizon), list(H))
        self.assertFalse(set(labels).intersection(future))
        with self.assertRaisesRegex(ValueError, 'Consultant'):
            future_features(d.iloc[:75], calendar.iloc[:-1])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, '--year 2027'):
                mart.calendar_for_week(Path(tmp), pd.Timestamp('2026-12-31'))

    def test_no_future_information_in_predictions(self):
        daily = fixture()
        changed = daily.copy()
        changed.loc[76:, OCC] = 15
        changed.loc[76:, ADR] = 20_000
        changed[REV] = changed[OCC]*changed[ADR]/100
        changed.loc[76:, 'temperature_mean'] = 14
        a, dic = forecast_features(daily)
        b, _ = forecast_features(changed)
        cols = dic.loc[dic.role.eq('feature') & dic.feature.ne('horizon'), 'feature'].tolist()
        origin = daily.date[75]
        train = a[a.target_date <= origin]
        x, y = [f[f.origin_date.eq(origin)] for f in (a, b)]
        for t in (OCC, ADR):
            for m in ['ridge','naive']:
                models = fit(train,cols,t,m,{})
                before = predict(models,x,cols,t,daily.set_index('date'))
                after = predict(models,y,cols,t,changed.set_index('date'))
                np.testing.assert_array_equal(before,after)
                if m=='naive':
                    np.testing.assert_array_equal(before, daily[t].iloc[69:76])
                    self.assertNotEqual(before[-1],x['target_'+t].iloc[-1])

    def test_expanding_boundaries(self):
        d = fixture()
        d = pd.concat([d]*4,ignore_index=True)
        d.date = pd.date_range('2024-01-01',periods=len(d))
        f,_ = forecast_features(d)
        parts = temporal_split(f)
        train, hold = parts['train'], parts['validation']
        final = last_complete(train)
        self.assertEqual(str(last_complete(f)), '2025-01')
        for data, month in [(train, final-i) for i in (0,1,2,3)]+[(f,last_complete(f))]:
            proper, check = month_split(data, month)
            self.assertEqual(proper.target_date.max(), check.origin_date.min())
            self.assertEqual(check.target_date.min(), month.start_time)
            self.assertEqual(check.target_date.max(), month.end_time.normalize())
            self.assertFalse(set(proper.origin_date) & set(check.origin_date))
        self.assertEqual(train.target_date.max(),hold.origin_date.min())

    def test_ridge_preprocessing_fitted_on_train(self):
        d = pd.DataFrame({'x':[1., np.nan, 3.], 'target_'+OCC:[30,31,32], 'horizon':1})
        model = fit(d,['x'],OCC,'ridge',{})[1]
        model.predict(pd.DataFrame({'x':[10000.]}))
        self.assertEqual(model[0].statistics_[0], 2.)
        np.testing.assert_allclose(model[1].mean_,[2.,1/3])
        np.testing.assert_allclose(model[1].var_,[2/3,2/9])

    def test_metrics_and_zero_baseline(self):
        mae, rmse = errors([2,4],[2,2])
        self.assertEqual(mae, 1)
        self.assertAlmostEqual(rmse, np.sqrt(2))
        data = pd.DataFrame([dict(target=OCC, stage='holdout', model_id=m, horizon=h, actual=30,
                                  prediction=30 if m=='naive' else 30+h, lower=20, upper=40)
                             for m in ('naive','ridge') for h in H for _ in range(h)])
        scores = metrics(data)
        self.assertTrue(scores.improvement_pct.isna().all())
        row = scores.query("model_id=='ridge' and horizon==0").iloc[0]
        self.assertEqual((row.n,row.mae,row.rmse,row.coverage,row.mean_width),(28,4,4,1,20))

    def test_empirical_interval(self):
        self.assertEqual(radius(np.arange(20), np.zeros(20)),18)
        with self.assertRaisesRegex(ValueError,'20'):
            radius(np.arange(19),np.zeros(19))
        with self.assertRaises(ValueError):
            bounded([np.inf], OCC)
        np.testing.assert_array_equal(bounded([-5,80,120], OCC),[0,80,100])
        f,_ = forecast_features(fixture())
        c, test = f[f.target_date<'2024-03-01'], f[f.origin_date>='2024-03-01'].copy()
        for t, val in [(OCC,99.), (ADR,1.), (REV,1.)]:
            def calculate():
                return intervals(c,test,t,'sample',np.zeros(len(c)),np.full(len(test),val))[0]
            table = calculate()
            test['target_'+t] = 99999
            assert_frame_equal(table.drop(columns='actual'),calculate().drop(columns='actual'))
            self.assertTrue(table.prediction.between(table.lower,table.upper).all())
            self.assertTrue(table.lower.ge(0).all())
            if t==OCC:
                self.assertTrue(table.upper.le(100).all())


class SnapshotTests(unittest.TestCase):
    def test_explicit_consultant_year_uses_checked_html_offline(self):
        import collect_consultant as collector
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'consultant_calendar'
            folder.mkdir()
            year = 2027
            for i in range(1,13):
                (folder/f'calendar_{year}_table_{i:02d}.csv').write_text('cache')
            old = folder/'verified.html'
            old.write_text('<title>2026</title>')
            self.assertFalse(collector.has_calendar(folder,year))
            with (patch.object(collector,'RAW_DIR',root),
                  patch.object(collector,'has_calendar',return_value=True) as checked,
                  patch.object(collector,'http_get') as get,
                  patch.object(collector,'update_state'), patch.object(collector,'log_run')):
                response = collector.collect_consultant_calendar(year=year)
                self.assertEqual(response['status'],'cached')
                checked.assert_called_once_with(folder,year)
                get.assert_not_called()
                self.assertEqual(old.read_text(),'<title>2026</title>')

    def test_failed_publication_keeps_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(mart, 'build', return_value=('first','published')):
                mart.publish(root,'mart')
            with patch.object(mart,'build',side_effect=ValueError('bad data')):
                with self.assertRaises(ValueError):
                    mart.publish(root,'refresh')
            pointer = mart.read_json(root/'data/mart/current.json')
            self.assertEqual(pointer['run_id'],'first')
            self.assertEqual(pointer['status'],'error')
            self.assertIn('bad data',pointer['error'])
            with self.assertRaises(ValueError):
                mart.validate(root,dict(files={}))

    def test_all_published_tables_and_common_keys(self):
        pointer = ROOT/'data/mart/current.json'
        if not pointer.exists():
            self.skipTest('No local snapshot')
        folder = ROOT/'data/mart/snapshots'/mart.read_json(pointer)['run_id']
        manifest = mart.read_json(folder/'manifest.json')
        mart.validate(folder,manifest)
        if manifest['mode']=='refresh':
            forecast = pd.read_csv(folder/'forecast.csv')
            self.assertEqual(len(forecast),21)
            self.assertEqual(set(forecast.target),set(TARGETS))
            self.assertEqual(len(manifest['cv']),18)
            self.assertNotIn('horizon',manifest['features'])
            bt = pd.read_csv(folder/'backtest.csv')
            self.assertTrue(bt.groupby(KEYS).size().eq(7).all())
            for stage in ('holdout','working'):
                d = manifest[stage]
                self.assertLess(d['fit_end'],d['calibration_start'])
                self.assertLess(d['calibration_end'],d['evaluation_start'])

