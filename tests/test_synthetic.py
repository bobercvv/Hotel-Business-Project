"""Offline behavior tests using small artificial source archives."""
from pathlib import Path
import copy
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from synthetic_model import load_config, simulate, expected_occupancy, validate_history
from synthetic_inputs import load_inputs, calendar_frame, fingerprint
from generate_synthetic_hotel import generate_synthetic_hotel_history, InputCoverageError, _commit


def model_features(end='2025-12-31'):
    dates = pd.date_range('2024-01-01', end)
    i = np.arange(len(dates))
    return pd.DataFrame({'date': dates, 'events_count': 30 + i % 17,
                         'temperature_max': 25 + 10 * np.sin(i / 30),
                         'temperature_min': -10 + 10 * np.cos(i / 27),
                         'precipitation_sum': i % 20,
                         'is_weekend': (dates.dayofweek >= 5).astype(int),
                         'is_holiday': ((dates.month == 1) & (dates.day <= 8)).astype(int),
                         'usd_rub': 90 + i / 100, 'key_rate_pct': 16.0,
                         'inflation_yoy_pct': 7.5})


def write_fixture(root):
    (root / 'config').mkdir()
    for filename in ['synthetic_hotel.json', 'synthetic_market_reference.json']:
        (root / 'config' / filename).write_bytes((ROOT / 'config' / filename).read_bytes())
    raw = root / 'data/raw'
    for folder in ['consultant_calendar', 'open_meteo', 'timepad', 'cbr']:
        (raw / folder).mkdir(parents=True)
    tables = []
    for month in range(1, 13):
        dates = pd.date_range(f'2024-{month:02}-01', periods=pd.Timestamp(2024, month, 1).days_in_month)
        cells = []
        for d in dates:
            classes = 'holiday weekend' if month == 1 and d.day <= 8 else ('weekend' if d.dayofweek >= 5 else '')
            if d == pd.Timestamp('2024-11-02'): classes = 'preholiday'
            cells.append(f'<td class="{classes}">{d.day}</td>')
        tables.append('<table class="cal"><tbody><tr>' + ''.join(cells) + '</tr></tbody></table>')
        path = raw / 'timepad' / f'timepad_moscow_2024_{month:02}.csv'
        pd.DataFrame([{'id': str(month), 'name': 'Конференция', 'starts_at': f'2024-{month:02}-01T10:00:00+03:00',
                       'ends_at': f'2024-{month:02}-01T18:00:00+03:00', 'city': 'Москва'}]).to_csv(path, index=False)
        path.with_suffix('.meta.json').write_text(json.dumps({'month': f'2024-{month:02}', 'complete': True,
            'rows': 1, 'expected_total': 1, 'requested_start': str(dates[0].date()),
            'requested_end': str(dates[-1].date())}), encoding='utf-8')
    (raw / 'consultant_calendar/cal.html').write_text('<title>Производственный календарь 2024</title>' + ''.join(tables), encoding='utf-8')
    weather = model_features('2024-12-31')[['date', 'temperature_min', 'temperature_max', 'precipitation_sum']]
    weather['temperature_mean'] = (weather.temperature_min + weather.temperature_max) / 2
    weather['wind_speed_max'] = 12.0
    weather.to_csv(raw / 'open_meteo/moscow_weather_daily.csv', index=False)
    for filename, col, dates in [('key_rate.csv', 'key_rate_pct', ['2024-01-03', '2024-01-10']),
                                 ('usd_rub.csv', 'usd_rub', ['2024-01-10', '2024-02-01']),
                                 ('inflation_monthly.csv', 'inflation_yoy_pct', ['2024-01-01', '2024-02-01'])]:
        pd.DataFrame({'date': dates, col: [7.0, 8.0]}).to_csv(raw / 'cbr' / filename, index=False)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(ROOT)
        cls.reference = json.loads((ROOT / 'config/synthetic_market_reference.json').read_text(encoding='utf-8'))

    def test_calibration_reproducibility_and_accounting(self):
        a = simulate(model_features(), self.config, self.reference)
        b = simulate(model_features(), self.config, self.reference)
        pd.testing.assert_frame_equal(a.history, b.history)
        validate_history(a.history)
        self.assertAlmostEqual(a.calibration['actual_occupancy_pct'], 81, places=8)
        self.assertAlmostEqual(a.calibration['actual_weighted_adr_rub'], 8700, places=8)
        self.assertEqual(int(a.history.avg_room_price_rub.eq(3500).sum()), 0)
        self.assertNotIn('latent_demand_index', a.features)

    def test_later_data_and_validation_targets_cannot_tune_2024(self):
        features = model_features()
        a = simulate(features, self.config, self.reference)
        features.loc[features.date.dt.year.eq(2025), 'events_count'] *= 10
        features.loc[features.date.dt.year.eq(2025), 'temperature_max'] += 20
        ref = copy.deepcopy(self.reference)
        ref['validation_only'] = {'made_up_2025_target': 999999}
        b = simulate(features, self.config, ref)
        pd.testing.assert_frame_equal(a.history.iloc[:366], b.history.iloc[:366])
        self.assertEqual(a.calibration, b.calibration)
        short = simulate(model_features('2024-12-31'), self.config, self.reference)
        pd.testing.assert_frame_equal(a.history.iloc[:366], short.history)

    def test_price_response_with_conditions_fixed(self):
        q = expected_occupancy(1.4, [7000, 8700, 11000], 8700, 4)
        self.assertTrue(np.all(np.diff(q) < 0))
        self.assertTrue(np.all((q > 0) & (q < 1)))

    def test_external_factors_change_later_outcomes(self):
        base = model_features()
        a = simulate(base, self.config, self.reference)
        later = base.date.dt.year.eq(2025)
        for col, amount in [('events_count', 100), ('temperature_max', 20), ('is_holiday', 1)]:
            changed = base.copy(); changed.loc[later, col] += amount
            b = simulate(changed, self.config, self.reference)
            self.assertGreater(float(np.abs(a.history.loc[later, 'occupancy_pct'] - b.history.loc[later, 'occupancy_pct']).max()), .001)


    def test_economic_inputs_cannot_change_earlier_results_or_calibration(self):
        features = model_features()
        a = simulate(features, self.config, self.reference)
        for col, amount in [('usd_rub', 30), ('key_rate_pct', 10), ('inflation_yoy_pct', 5)]:
            changed = features.copy()
            changed.loc[changed.date >= '2025-07-01', col] += amount
            b = simulate(changed, self.config, self.reference)
            before = features.date < '2025-07-01'
            pd.testing.assert_frame_equal(a.history.loc[before], b.history.loc[before])
            self.assertEqual(a.calibration, b.calibration)
            self.assertGreater(np.abs(a.history.loc[~before, 'avg_room_price_rub'] - b.history.loc[~before, 'avg_room_price_rub']).max(), 1)

    def test_interest_rate_delay_and_downward_response(self):
        features = model_features()
        a = simulate(features, self.config, self.reference)
        features.loc[features.date >= '2025-01-01', 'key_rate_pct'] += 20
        b = simulate(features, self.config, self.reference)
        before = features.date < pd.Timestamp('2025-01-01') + pd.Timedelta(days=self.config['rate_extra_lag_days'])
        pd.testing.assert_frame_equal(a.history.loc[before], b.history.loc[before])
        self.assertLess(b.history.occupancy_pct.iloc[-1], a.history.occupancy_pct.iloc[-1])
        self.assertLess(b.history.avg_room_price_rub.iloc[-1], a.history.avg_room_price_rub.iloc[-1])

    def test_declining_positive_inflation_still_increases_price_level_proxy(self):
        features = model_features()
        features.loc[features.date.dt.year.eq(2025), 'inflation_yoy_pct'] = 3
        result = simulate(features, self.config, self.reference)
        self.assertTrue((result.features.inflation_log_level_proxy.diff().dropna() > 0).all())
        early = result.features.inflation_log_level_proxy.diff().iloc[1:366].mean()
        late = result.features.inflation_log_level_proxy.diff().iloc[366:].mean()
        self.assertLess(late, early)

    def test_unknown_macro_values_are_not_filled_from_future(self):
        features = model_features()
        for col in ('usd_rub', 'key_rate_pct', 'inflation_yoy_pct'):
            features.loc[:59, col] = np.nan
        result = simulate(features, self.config, self.reference)
        self.assertTrue(result.features.usd_rub_trailing_mean.iloc[:60].isna().all())
        self.assertTrue(result.features.key_rate_lagged_pct.iloc[:90].isna().all())
        self.assertTrue(result.features.economic_demand_effect.iloc[:60].eq(0).all())
        self.assertTrue(result.features.inflation_log_level_proxy.iloc[:60].eq(0).all())

    def test_economic_pressure_can_outweigh_positive_inflation(self):
        features = model_features()
        features['usd_rub'] = 90.0
        features.loc[features.date.dt.year.eq(2025), 'key_rate_pct'] = 56.0
        result = simulate(features, self.config, self.reference)
        tail = result.features.iloc[-1]
        self.assertGreater(tail.inflation_price_effect, 0)
        self.assertLess(tail.economic_price_effect, 0)

class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='synthetic_fixture_', dir=ROOT / 'tests')
        self.root = Path(self.temp.name)
        self.assertTrue(self.root.resolve().is_relative_to(ROOT.resolve()))
        write_fixture(self.root)
        self.config = load_config(self.root)

    def tearDown(self): self.temp.cleanup()

    def bundle(self): return load_inputs(self.root, '2024-01-01', '2024-12-31', self.config)

    def generate(self, **kwargs):
        return generate_synthetic_hotel_history(project_root=self.root, start='2024-01-01', end='2024-12-31', **kwargs)

    def test_calendar_transfer_and_macro_availability(self):
        bundle = self.bundle(); self.assertEqual(bundle.errors, [])
        f = bundle.features.set_index('date')
        self.assertEqual(f.loc['2024-11-02', 'is_weekend'], 1)
        self.assertEqual(f.loc['2024-11-02', 'is_workday'], 1)
        self.assertEqual(f.loc['2024-11-02', 'is_short_day'], 1)
        self.assertTrue(pd.isna(f.loc['2024-01-09', 'usd_rub']))
        self.assertEqual(f.loc['2024-01-11', 'usd_rub'], 7)
        self.assertTrue(pd.isna(f.loc['2024-02-29', 'inflation_yoy_pct']))
        self.assertEqual(f.loc['2024-03-01', 'inflation_yoy_pct'], 7)

    def test_wrong_calendar_year_and_weather_gaps(self):
        p = self.root / 'data/raw/consultant_calendar/cal.html'
        p.write_text(p.read_text(encoding='utf-8').replace('календарь 2024', 'календарь 2025'), encoding='utf-8')
        w = self.root / 'data/raw/open_meteo/moscow_weather_daily.csv'
        pd.read_csv(w).iloc[1:].to_csv(w, index=False)
        errors = self.bundle().errors
        self.assertTrue(any('year 2024' in e for e in errors))
        self.assertTrue(any('Open-Meteo' in e for e in errors))

    def test_incomplete_month_preserves_legacy_even_with_force(self):
        p = self.root / 'data/raw/timepad/timepad_moscow_2024_05.meta.json'
        meta = json.loads(p.read_text()); meta['complete'] = False; p.write_text(json.dumps(meta))
        old = self.root / 'data/raw/synthetic_hotel/hotel_history.csv'
        old.parent.mkdir(); old.write_bytes(b'legacy history must survive')
        with self.assertRaises(InputCoverageError): self.generate(force=True)
        self.assertEqual(old.read_bytes(), b'legacy history must survive')

    def test_duplicate_ids_and_moscow_date_bounds(self):
        p = self.root / 'data/raw/timepad/timepad_moscow_2024_01.csv'
        df = pd.read_csv(p); df['starts_at'] = '2024-01-31T22:30:00Z'; df.to_csv(p, index=False)
        self.assertTrue(any('outside requested Moscow month' in e for e in self.bundle().errors))
        df['starts_at'] = '2024-01-01T10:00:00+03:00'
        df = pd.concat([df, df]); df.to_csv(p, index=False)
        mp = p.with_suffix('.meta.json'); meta = json.loads(mp.read_text()); meta.update(rows=2, expected_total=2); mp.write_text(json.dumps(meta))
        self.assertTrue(any('duplicated event IDs' in e for e in self.bundle().errors))

    def test_exclusions_and_true_zero_event_days(self):
        p = self.root / 'data/raw/timepad/timepad_moscow_2024_01.csv'
        df = pd.read_csv(p); df['name'] = 'Подарочный сертификат'; df.to_csv(p, index=False)
        f = self.bundle().features.set_index('date')
        self.assertEqual(f.loc['2024-01-01', 'events_count'], 0)
        self.assertEqual(f.loc['2024-02-01', 'events_count'], 1)
        self.assertEqual(f.loc['2024-02-02', 'events_count'], 0)

    def test_cache_backup_and_changed_inputs(self):
        p = self.generate()
        digest = fingerprint(p); modified = p.stat().st_mtime_ns
        self.assertEqual(self.generate(), p)
        self.assertEqual(p.stat().st_mtime_ns, modified)
        meta = json.loads(p.with_suffix('.meta.json').read_text(encoding='utf-8'))
        self.assertNotIn('validation_only', meta['reference'])
        self.assertEqual(len(meta['artifact_sha256']), 3)
        self.assertFalse((self.root / 'reports').exists())
        self.generate(seed=10, force=True)
        meta = json.loads(p.with_suffix('.meta.json').read_text(encoding='utf-8'))
        backup = self.root / meta['backup_directory'] / 'data/raw/synthetic_hotel/hotel_history.csv'
        self.assertEqual(fingerprint(backup), digest)
        with self.assertRaises(FileExistsError): self.generate(seed=11)
        weather = self.root / 'data/raw/open_meteo/moscow_weather_daily.csv'
        df = pd.read_csv(weather); df.loc[0, 'temperature_max'] += 1; df.to_csv(weather, index=False)
        with self.assertRaises(FileExistsError): self.generate(seed=10)

    def test_missing_active_cbr_series_preserves_existing_history(self):
        p = self.generate()
        old = p.read_bytes()
        (self.root / 'data/raw/cbr/key_rate.csv').unlink()
        with self.assertRaises(InputCoverageError):
            self.generate(force=True)
        self.assertEqual(p.read_bytes(), old)

    def test_transaction_rolls_back(self):
        a, b = self.root / 'one.csv', self.root / 'two.csv'
        a.write_bytes(b'old-one'); b.write_bytes(b'old-two')
        marker = self.root / 'metadata.json'
        import generate_synthetic_hotel as module
        replace = module.os.replace
        calls = 0
        def fail_second(src, dst):
            nonlocal calls
            calls += 1
            if calls == 2: raise OSError('simulated write failure')
            return replace(src, dst)
        with patch.object(module.os, 'replace', side_effect=fail_second):
            with self.assertRaises(OSError): _commit(self.root, {a: b'new-one', b: b'new-two'}, marker, {})
        self.assertEqual(a.read_bytes(), b'old-one'); self.assertEqual(b.read_bytes(), b'old-two')
        self.assertFalse(marker.exists())


if __name__ == '__main__': unittest.main()
