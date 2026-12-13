"""Auto periods across month boundaries and explicit EDA overrides."""
import os
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import Settings, last_completed_month_end
from eda_pipeline import prepare


class ProjectPeriodTests(unittest.TestCase):
    def test_calendar_boundaries(self):
        for today, expected in [(date(2026,12,13),date(2026,11,30)),
                                (date(2027,1,1),date(2026,12,31)),
                                (date(2024,3,1),date(2024,2,29)),
                                (date(2025,3,31),date(2025,2,28))]:
            with self.subTest(today=today):
                self.assertEqual(last_completed_month_end(today),expected)

    def test_auto_missing_and_empty_end(self):
        for value in [None,'','auto',' AUTO ']:
            env={'PROJECT_START':'2024-01-01'}
            if value is not None:env['PROJECT_END']=value
            with self.subTest(value=value), patch.dict(os.environ,env,clear=True), \
                 patch('common.last_completed_month_end',return_value=date(2026,11,30)):
                self.assertEqual(Settings.from_env().end_date,date(2026,11,30))

    def test_explicit_period_and_future_clamp(self):
        for value, expected in [('2026-09-30',date(2026,9,30)),('2027-01-31',date(2026,11,30))]:
            with self.subTest(value=value), patch.dict(os.environ,{'PROJECT_START':'2024-01-01','PROJECT_END':value}), \
                 patch('common.last_completed_month_end',return_value=date(2026,11,30)):
                self.assertEqual(Settings.from_env().end_date,expected)

    def test_auto_recomputes_on_next_call(self):
        with patch.dict(os.environ,{'PROJECT_START':'2024-01-01','PROJECT_END':'auto'}), \
             patch('common.last_completed_month_end',side_effect=[date(2026,11,30),date(2026,12,31)]):
            self.assertEqual(Settings.from_env().end_date,date(2026,11,30))
            self.assertEqual(Settings.from_env().end_date,date(2026,12,31))

    def test_eda_uses_settings_and_preserves_explicit_arguments(self):
        settings=Settings(date(2024,1,1),date(2026,11,30))
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            root=Path(folder);(root/'config').mkdir()
            (root/'config/synthetic_hotel.json').write_text('{}',encoding='utf-8')
            for start,end,expected in [(None,None,('2024-01-01','2026-11-30')),
                                        ('2025-01-01',None,('2025-01-01','2026-11-30')),
                                        (None,'2026-09-30',('2024-01-01','2026-09-30')),
                                        ('2024-01-01','2026-08-31',('2024-01-01','2026-08-31'))]:
                with self.subTest(start=start,end=end), patch('common.Settings.from_env',return_value=settings), \
                     patch('eda_pipeline.load_inputs',side_effect=RuntimeError('stop before source reads')) as load:
                    with self.assertRaises(RuntimeError):prepare(root,start=start,end=end)
                    self.assertEqual(load.call_args.args[1:3],expected)


if __name__=='__main__':unittest.main()
