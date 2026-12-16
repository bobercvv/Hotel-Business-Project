"""Offline checkpoints: page-only work, recovery and legacy migration."""
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import collect_timepad as tp


def events(n):
    return [{'id': i + 1, 'name': f'Мероприятие {i + 1}',
             'starts_at': '2026-10-10T10:00:00+03:00',
             'ends_at': '2026-10-10T12:00:00+03:00',
             'location': {'city': 'Москва', 'address': ''},
             'categories': [], 'url': ''} for i in range(n)]


class TimepadCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='timepad_fixture_', dir=ROOT / 'tests')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.start, self.end = date(2026, 10, 1), date(2026, 10, 31)
        self.data = events(250)
        for target, value in [('OUTPUT_DIR', self.folder),
                              ('SETTINGS', SimpleNamespace(start_date=self.start, end_date=self.end))]:
            p = patch.object(tp, target, value); p.start(); self.addCleanup(p.stop)
        for target in ['update_state', 'log_run']:
            p = patch.object(tp, target); p.start(); self.addCleanup(p.stop)
        self.fetch = patch.object(tp, '_get_page', side_effect=self.page).start()
        self.addCleanup(patch.stopall)

    def page(self, month, end, offset, token):
        return self.data[offset:offset + 100], len(self.data)

    def download(self, **kw):
        return tp._download_month(2026, 10, 'test-token', interval_seconds=0, **kw)

    @property
    def directory(self):
        return self.folder / 'timepad_moscow_2026_10.pages'

    def checkpoint(self):
        return tp._PageCheckpoint.load(self.directory, '2026-10', self.start, self.end)

    def test_only_new_pages_are_validated_and_written(self):
        self.data = events(500)
        sizes = []
        validate = tp._validate_rows
        def watch(frame, start, end):
            sizes.append(len(frame)); return validate(frame, start, end)
        writes = []
        write = tp._checkpoint_write
        def watch_write(path, content):
            writes.append((path.name, len(json.loads(content))))
            return write(path, content)
        with patch.object(tp, '_validate_rows', side_effect=watch), \
             patch.object(tp, '_checkpoint_write', side_effect=watch_write), \
             patch.object(tp, 'save_csv', wraps=tp.save_csv) as save, \
             patch.object(tp, 'inherit_project_access') as acl:
            self.assertEqual(self.download(), ('success', 500))
        self.assertEqual(sizes, [100] * 5 + [500])
        self.assertEqual([n for name, n in writes if name != 'state.json'], [100] * 5)
        self.assertEqual(save.call_count, 1)  # Only the final month CSV.
        self.assertEqual(acl.call_count, 1)  # Directory preparation, not per page.
        final, meta, _, _ = tp._paths(2026, 10)
        self.assertEqual(tp._valid_complete(final, meta, '2026-10', self.start, self.end), 500)
        self.fetch.reset_mock()
        self.assertEqual(self.download(), ('cached', 500))
        self.fetch.assert_not_called()

    def test_interruption_resumes_at_last_committed_offset(self):
        def interrupted(month, end, offset, token):
            if offset == 100: raise KeyboardInterrupt()
            return self.page(month, end, offset, token)
        self.fetch.side_effect = interrupted
        with self.assertRaises(KeyboardInterrupt): self.download()
        self.assertEqual(len(self.checkpoint().records), 100)
        self.fetch.reset_mock(); self.fetch.side_effect = self.page
        self.assertEqual(self.download(), ('success', 250))
        self.assertEqual([call.args[2] for call in self.fetch.call_args_list], [0, 100, 200])

    def test_uncommitted_page_after_state_failure_is_ignored(self):
        checkpoint = tp._PageCheckpoint(self.directory, '2026-10', self.start, self.end, 250)
        rows = [tp._normalize_event(e) for e in self.data]
        checkpoint.append(rows[:100])
        write = tp._checkpoint_write
        def fail_state(path, content):
            if path.name == 'state.json': raise OSError('simulated state failure')
            return write(path, content)
        with patch.object(tp, '_checkpoint_write', side_effect=fail_state):
            with self.assertRaises(OSError): checkpoint.append(rows[100:200])
        self.assertEqual(len(checkpoint.records), 100)
        loaded = self.checkpoint()
        self.assertEqual(len(loaded.records), 100)
        loaded.append(rows[100:200])
        self.assertEqual(len(self.checkpoint().records), 200)

    def test_failed_page_write_does_not_advance_state(self):
        checkpoint = tp._PageCheckpoint(self.directory, '2026-10', self.start, self.end, 250)
        rows = [tp._normalize_event(e) for e in self.data]
        checkpoint.append(rows[:100])
        before = checkpoint.state_path.read_bytes()
        with patch.object(tp, '_checkpoint_write', side_effect=OSError('disk error')):
            with self.assertRaises(OSError): checkpoint.append(rows[100:200])
        self.assertEqual(checkpoint.state_path.read_bytes(), before)
        self.assertEqual(len(self.checkpoint().records), 100)

    def test_duplicate_page_is_rejected_without_losing_progress(self):
        def duplicate(month, end, offset, token):
            return (self.data[:100], 250) if offset == 100 else self.page(month, end, offset, token)
        self.fetch.side_effect = duplicate
        with self.assertRaisesRegex(ValueError, 'repeats'): self.download()
        self.assertEqual(len(self.checkpoint().records), 100)

    def test_corrupted_committed_page_stops_without_network(self):
        checkpoint = tp._PageCheckpoint(self.directory, '2026-10', self.start, self.end, 250)
        checkpoint.append([tp._normalize_event(e) for e in self.data[:100]])
        path = checkpoint.run_dir / '00000000.json'
        rows = json.loads(path.read_text('utf-8')); rows[0]['name'] = 'Changed'
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'checksum'): self.download()
        self.fetch.assert_not_called()
        self.assertTrue(path.exists())

    def test_legacy_csv_migrates_once_and_survives_interruption(self):
        final, _, partial, meta = tp._paths(2026, 10)
        normalized = [tp._normalize_event(e) for e in self.data[:200]]
        pd.DataFrame(normalized, columns=tp.COLUMNS).to_csv(partial, index=False)
        meta.write_text(json.dumps({'month': '2026-10', 'complete': False, 'offset': 200,
            'expected_total': 250, 'requested_start': str(self.start), 'requested_end': str(self.end)}), encoding='utf-8')
        original = partial.read_bytes()
        def fail(month, end, offset, token):
            if offset == 200: raise OSError('network interruption')
            return self.page(month, end, offset, token)
        self.fetch.side_effect = fail
        with self.assertRaises(OSError): self.download()
        self.assertEqual(partial.read_bytes(), original)
        self.assertEqual(len(self.checkpoint().records), 200)
        self.fetch.reset_mock(); self.fetch.side_effect = self.page
        self.assertEqual(self.download(), ('success', 250))
        self.assertEqual([call.args[2] for call in self.fetch.call_args_list], [0, 200])
        self.assertFalse(partial.exists()); self.assertFalse(meta.exists())
        self.assertEqual(len(pd.read_csv(final)), 250)

    def test_changed_first_page_starts_new_run_without_overwriting_old_pages(self):
        checkpoint = tp._PageCheckpoint(self.directory, '2026-10', self.start, self.end, 250)
        checkpoint.append([tp._normalize_event(e) for e in self.data[:100]])
        old_page = checkpoint.run_dir / '00000000.json'
        before = old_page.read_bytes()
        for event in self.data: event['id'] += 1000
        self.assertEqual(self.download(), ('success', 250))
        self.assertEqual(old_page.read_bytes(), before)
        final, meta, _, _ = tp._paths(2026, 10)
        self.assertEqual(tp._valid_complete(final, meta, '2026-10', self.start, self.end), 250)
        self.assertEqual(pd.read_csv(final).id.min(), 1001)

    def test_changed_total_preserves_checkpoint_and_existing_final(self):
        final, _, _, _ = tp._paths(2026, 10)
        final.write_bytes(b'old validated history')
        def changed(month, end, offset, token):
            rows, total = self.page(month, end, offset, token)
            return rows, total + (1 if offset else 0)
        self.fetch.side_effect = changed
        with self.assertRaisesRegex(ValueError, 'changed total'): self.download(force=True)
        self.assertEqual(final.read_bytes(), b'old validated history')
        self.assertEqual(len(self.checkpoint().records), 100)

    def test_interrupted_final_publication_can_be_retried_without_redownload(self):
        with patch.object(tp, 'save_csv', side_effect=OSError('final publication failed')):
            with self.assertRaises(OSError): self.download()
        self.assertEqual(len(self.checkpoint().records), 250)
        self.fetch.reset_mock()
        self.assertEqual(self.download(), ('success', 250))
        self.assertEqual([call.args[2] for call in self.fetch.call_args_list], [0])


class CurrentMonthTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT/'tests')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.days = self.root/'data/raw/daily/timepad'
        self.days.mkdir(parents=True)
        settings = SimpleNamespace(start_date=date(2024,1,1), end_date=date(2026,11,30))
        for target in [patch.object(tp,'PROJECT_ROOT',self.root),patch.object(tp,'SETTINGS',settings),
                       patch.object(tp,'log_run'),patch('synthetic_model.load_config',
                       return_value={'gift_certificate_pattern':'gift','max_event_duration_days':7}),
                       patch('daily_sources.time.sleep'),patch.dict('os.environ',{'TIMEPAD_TOKEN':'test'})]:
            target.start()
            self.addCleanup(target.stop)
        clock = patch.object(tp,'_moscow_today')
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.clock.return_value = date(2026,12,4)

    @staticmethod
    def page(day,offset,token):
        row = dict(id=day.day,name='Встреча',location={'city':'Москва'},
                   starts_at=f'{day}T15:00:00+03:00',ends_at=f'{day}T17:00:00+03:00')
        return [row],1

    def test_only_completed_days_and_missing_cache(self):
        with patch('daily_sources.timepad_page',side_effect=self.page) as fetch:
            answer = tp.collect_timepad('2026-12')
            self.assertEqual((answer['through'],answer['days_downloaded'],answer['used_rows']),
                             ('2026-12-03',3,3))
            self.assertFalse((self.days/'2026-12-04.json').exists())
            self.assertEqual(tp.collect_timepad('2026-12')['status'],'cached')
            self.assertEqual(fetch.call_count,3)
            (self.days/'2026-12-02.json').unlink()
            self.assertEqual(tp.collect_timepad('2026-12')['days_downloaded'],1)
            self.assertEqual(fetch.call_args.args[0],date(2026,12,2))

    def test_first_day_and_future_month(self):
        self.clock.return_value = date(2026,12,1)
        with patch('daily_sources.timepad_page') as fetch:
            answer = tp.collect_timepad('2026-12')
            self.assertEqual(answer['days_checked'],0)
            self.assertIsNone(answer['through'])
            for value in ('2027-01','2026-13','2023-12'):
                self.assertEqual(tp.collect_timepad(value)['status'],'error')
            fetch.assert_not_called()

    def test_failed_force_keeps_valid_day(self):
        with patch('daily_sources.timepad_page',side_effect=self.page):
            tp.collect_timepad('2026-12')
        path = self.days/'2026-12-01.json'
        before = path.read_bytes()
        with patch('daily_sources.timepad_page',return_value=([],0)):
            answer = tp.collect_timepad('2026-12',force=True)
        self.assertEqual((answer['status'],answer['failed_day']),('partial','2026-12-01'))
        self.assertEqual(before,path.read_bytes())


if __name__ == '__main__':
    unittest.main()
