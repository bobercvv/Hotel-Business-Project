"""Exercise the actual Streamlit script with isolated publication pointers."""
from pathlib import Path
import json
import hashlib
import shutil
import tempfile
import unittest

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
MART = ROOT/'data/mart'


class DashboardTests(unittest.TestCase):
    def setUp(self):
        if not (MART/'current.json').exists():
            self.skipTest('Publish refresh before dashboard integration tests')
        self.run_id = json.loads((MART/'current.json').read_text('utf-8'))['run_id']
        self.source = MART/'snapshots'/self.run_id
        if not (self.source/'forecast.csv').exists():
            self.skipTest('Full snapshot required')

    def test_views_and_filters(self):
        app = AppTest.from_file(str(ROOT/'dashboard/app.py'),default_timeout=15).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric),3)
        app.selectbox[1].select('Праздники').run()
        self.assertEqual(len(app.dataframe[0].value),7)
        app.get('segmented_control')[0].set_value('Аналитика спроса').run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value),6)
        app.get('segmented_control')[0].set_value('Качество прогноза').run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value),3)
        app.selectbox[1].select(7).run()
        app.selectbox[2].select('boost').run()
        self.assertFalse(app.exception)
        self.assertTrue(any('7 дн.' in s.value for s in app.subheader))
        for t,n in [('avg_room_price_rub',3),('revpar_rub',1)]:
            app.selectbox[0].select(t).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe[0].value),n)

    def test_snapshot_switch_and_last_error_in_same_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root/'dashboard/app.py'
            script.parent.mkdir()
            shutil.copyfile(ROOT/'dashboard/app.py',script)
            m = root/'data/mart'
            meta = json.loads((self.source/'manifest.json').read_text('utf-8'))
            pointer = dict(updated_at=meta['published_at'],status='published')
            for mode in ('mart','refresh'):
                rid = mode+root.name
                folder = m/'snapshots'/rid
                folder.mkdir(parents=True)
                for name in ('facts.csv','eda_summary.json','forecast.csv','metrics.csv','backtest.csv'):
                    if mode=='refresh' or name in ('facts.csv','eda_summary.json'):
                        shutil.copyfile(self.source/name,folder/name)
                if mode == 'refresh':
                    csv = folder/'forecast.csv'
                    csv.write_text(csv.read_text('utf8').replace(self.run_id, rid), encoding='utf8')
                    meta['files']['forecast.csv'] = hashlib.sha256(csv.read_bytes()).hexdigest()
                (folder/'manifest.json').write_text(json.dumps(dict(meta,run_id=rid,mode=mode)))
                pointer['run_id'] = rid
                (m/'current.json').write_text(json.dumps(pointer))
                if mode=='mart':
                    app = AppTest.from_file(str(script),default_timeout=15).run()
                    self.assertTrue(any('не рассчитан' in x.value for x in app.info))
                else:
                    app.run()
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.dataframe[0].value),7)
            pointer.update(status='error',error='incomplete')
            (m/'current.json').write_text(json.dumps(pointer))
            app.run()
            self.assertIn('incomplete',app.error[0].value)
            self.assertEqual(len(app.dataframe[0].value),7)
            (folder/'metrics.csv').write_text('broken',encoding='utf8')
            app.run()
            self.assertFalse(app.exception)
            self.assertIn('metrics.csv',app.error[-1].value)
            self.assertFalse(app.dataframe)

