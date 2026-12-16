"""Daily updates use temporary fixtures and never call external APIs."""
import json
from datetime import datetime, date, timezone
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import daily_history as dh
import daily_sources as sources
from eda_pipeline import forecast_features, TARGETS
from forecasting.mart import evaluation_split, publish, read_json
from forecasting.models import last_complete
from generate_synthetic_hotel import generate_synthetic_hotel_history
from test_synthetic import write_fixture


class DailyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT/'tests')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        write_fixture(self.root)
        generate_synthetic_hotel_history(project_root=self.root,start='2024-01-01',end='2024-12-31')
        self.config = dh.load_config(self.root)
        self.base, _, _ = dh.load_base(self.root,self.config)
        self.raw = (self.root/dh.BASE).read_bytes()

    def simulate_days(self, root, dates, config, calendar):
        rows = self.base.drop(columns=TARGETS).tail(len(dates)).copy().reset_index(drop=True)
        rows['date'] = dates
        return rows

    def update(self,day):
        return dh.prepare_daily(self.root,update=True,instant=datetime(2025,1,day,8,tzinfo=timezone.utc))[0]

    def test_midnight_and_leap_day_in_moscow(self):
        self.assertEqual(dh.yesterday(datetime(2024,2,29,20,59,tzinfo=timezone.utc)),date(2024,2,28))
        self.assertEqual(dh.yesterday(datetime(2024,2,29,21,tzinfo=timezone.utc)),date(2024,2,29))

    @patch('daily_history.calendar_for_period')
    def test_catch_up_retry_and_append(self,calendar):
        with patch.object(dh,'observations',side_effect=self.simulate_days) as fetch:
            first = self.update(4)
            self.assertEqual(first.date.max(),pd.Timestamp('2025-01-03'))
            self.assertEqual(calendar.call_args.args[1][-1],pd.Timestamp('2025-01-10'))
            path = self.root/dh.HISTORY
            before = path.read_bytes()
            self.update(4)
            self.assertEqual(fetch.call_count,1)
            self.assertEqual(before,path.read_bytes())
            second = self.update(5)
            self.assertEqual(len(second),370)
            self.assertTrue(path.read_bytes().startswith(before))
            self.assertEqual((self.root/dh.BASE).read_bytes(),self.raw)
            self.assertEqual(len(fetch.call_args.args[1]),1)
            self.assertFalse(second.date.duplicated().any())
            offline,_ = dh.prepare_daily(self.root,update=False)
            pd.testing.assert_frame_equal(second,offline,check_dtype=False)

    @patch('daily_history.calendar_for_period')
    def test_incomplete_update_cannot_advance_history(self,calendar):
        with patch.object(dh,'observations',side_effect=self.simulate_days):
            self.update(4)
        path = self.root/dh.HISTORY
        before = path.read_bytes()
        with patch.object(dh,'observations',side_effect=ValueError('bad source')):
            with self.assertRaisesRegex(ValueError,'bad source'):
                self.update(5)
        self.assertEqual(before,path.read_bytes())
        with self.assertRaisesRegex(ValueError,'будущий'):
            self.update(3)

    def test_missing_event_page_does_not_create_cache(self):
        value = {'id':15,'name':'event','starts_at':'2025-01-01T10:00:00+03:00',
                 'ends_at':'2025-01-01T12:00:00+03:00','location':{'city':'Москва'}}
        with (patch.dict('os.environ',{'TIMEPAD_TOKEN':'test'}),
              patch.object(sources.time,'sleep'),
              patch.object(sources,'timepad_page',side_effect=[([value],2),([],2)])):
            with self.assertRaisesRegex(ValueError,'Timepad'):
                sources.event_count(self.root,date(2025,1,1),self.config)
        self.assertFalse((self.root/'data/raw/daily/timepad/2025-01-01.json').exists())

    def test_previous_day_rate_only(self):
        series = {'usd_rub':('usd_rub.csv',['date','usd_rub'],
                  lambda start,end:(pd.DataFrame({'date':[str(end)],'usd_rub':[99.]}),None,None))}
        with patch.object(sources,'SERIES',series):
            out,_ = sources.economics(self.root,pd.date_range(date(2025,1,4),periods=1,unit='s'),self.config)
        self.assertEqual(out.usd_rub.iloc[0],99.)
        self.assertEqual(out.usd_rub_observation_date.iloc[0],pd.Timestamp('2025-01-03'))

    def test_online_event_is_excluded_but_other_cities_are_rejected(self):
        day = date(2025,1,1)
        path = self.root/'data/raw/daily/timepad/2025-01-01.json'
        event = dict(id=1,name='Конференция',starts_at='2025-01-01T10:00:00+03:00',
                     ends_at='2025-01-01T12:00:00+03:00',location=dict(city='Москва'))
        rows = [sources._normalize_event(event), sources._normalize_event(dict(event,id=2,location=dict(city='Онлайн')))]
        data = dict(date=str(day),total=2,records=rows)
        sources.save(path,json.dumps(data).encode())
        result = sources.event_count(self.root,day,self.config)
        self.assertEqual((result['events_count'],result['excluded_online']),(1,1))
        rows[1]['city'] = 'Казань'
        sources.save(path,json.dumps(data).encode())
        with self.assertRaisesRegex(ValueError,'неверный город'):
            sources.event_count(self.root,day,self.config)

    def test_partial_month_does_not_shift_cv(self):
        d = self.base.copy()
        d.date += pd.Timedelta(days=12)
        features,_ = forecast_features(d)
        split = evaluation_split(features)
        self.assertEqual(split['summary']['validation_start'],'2024-10-01')
        self.assertEqual(split['validation'].target_date.max(),pd.Timestamp('2025-01-12'))
        self.assertEqual(str(last_complete(features)),'2024-12')
        self.assertEqual(str(last_complete(split['train'])),'2024-09')

    def test_lock_and_failed_snapshot(self):
        with patch('forecasting.mart.build',return_value=('good','published')):
            publish(self.root,'mart')
        def compete(root,mode):
            return publish(root,mode)
        with patch('forecasting.mart.build',side_effect=compete):
            with self.assertRaisesRegex(RuntimeError,'уже выполняется'):
                publish(self.root,'daily')
        status = read_json(self.root/'data/mart/current.json')
        self.assertEqual(status['run_id'],'good')
        self.assertEqual(status['status'],'error')
