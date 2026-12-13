"""Offline regression tests for CSV cache and incremental weather collection."""
import sys
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import commit_csv, valid_cached_csv
import collect_open_meteo as weather


def frame(start, end):
    days = pd.date_range(start, end)
    return pd.DataFrame({'date': days.strftime('%Y-%m-%d'), 'temperature_mean': 0.,
                         'temperature_max': 1., 'temperature_min': -1.,
                         'precipitation_sum': 0., 'wind_speed_max': 5.})


class WeatherCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.start, self.end = date(2024, 1, 1), date(2024, 1, 31)
        self.path = self.root / 'cached.csv'
        self.data = frame(self.start, self.end)
        commit_csv(self.path, self.data, self.start, self.end, exact_daily=True)

    def valid(self):
        return valid_cached_csv(self.path, self.start, self.end, weather.REQUIRED, exact_daily=True)

    def test_equal_dates_with_different_storage_precision_are_cached(self):
        self.assertTrue(self.valid())
        self.assertFalse(valid_cached_csv(self.path, self.start, self.end,
                                         weather.REQUIRED, exact_daily=True, force=True))

    def test_gaps_duplicates_times_and_missing_values_are_rejected(self):
        for problem in ['gap', 'duplicate', 'time', 'missing', 'outside']:
            d = self.data.copy()
            if problem == 'gap': d = d.drop(index=5)
            if problem == 'duplicate': d.loc[5, 'date'] = d.loc[4, 'date']
            if problem == 'time': d['date'] = d.date + 'T01:00:00'
            if problem == 'missing': d.loc[5, 'temperature_mean'] = float('nan')
            if problem == 'outside': d.loc[5, 'date'] = '2024-02-01'
            commit_csv(self.path, d, self.start, self.end, exact_daily=True)
            with self.subTest(problem=problem): self.assertFalse(self.valid())

    def test_old_period_metadata_is_rejected(self):
        meta = self.path.with_suffix('.meta.json')
        payload = json.loads(meta.read_text('utf-8'))
        payload['requested_end'] = '2024-02-29'
        meta.write_text(json.dumps(payload), encoding='utf-8')
        self.assertFalse(self.valid())

    def test_extension_fetches_only_new_month_and_next_run_uses_cache(self):
        folder = self.root / 'data/raw/open_meteo'
        commit_csv(folder / 'moscow_weather_daily.csv', self.data, self.start, self.end, exact_daily=True)
        commit_csv(folder / 'months/moscow_2024_01.csv', self.data, self.start, self.end, exact_daily=True)
        old_bytes = (folder / 'months/moscow_2024_01.csv').read_bytes()
        settings = SimpleNamespace(start_date=self.start, end_date=date(2024, 2, 29), sleep_seconds=0)
        with patch.object(weather, 'RAW_DIR', self.root / 'data/raw'), \
             patch.object(weather, 'PROJECT_ROOT', self.root), \
             patch.object(weather, 'SETTINGS', settings), \
             patch.object(weather, 'update_state'), patch.object(weather, 'log_run'), \
             patch.object(weather, '_fetch_month', return_value=(frame('2024-02-01', '2024-02-29'), b'{}')) as fetch:
            result = weather.collect_open_meteo()
            self.assertEqual(result['status'], 'success')
            self.assertEqual(result['months_cached'], 1)
            self.assertEqual(result['months_downloaded'], 1)
            self.assertEqual(result['rows'], 60)
            fetch.assert_called_once_with(date(2024, 2, 1), date(2024, 2, 29))
            self.assertEqual((folder / 'months/moscow_2024_01.csv').read_bytes(), old_bytes)
            fetch.reset_mock()
            self.assertEqual(weather.collect_open_meteo()['status'], 'cached')
            fetch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
