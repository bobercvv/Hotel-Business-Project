"""Meaningful temporal and validation checks, independent of network/raw data."""
import sys
import unittest
import tempfile
import json
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from eda_pipeline import TARGETS, WEATHER, CALENDAR, ECONOMIC, forecast_features, validate_daily, anomaly_flags, prepare, temporal_split
from synthetic_inputs import InputBundle


def fixture():
    dates=pd.date_range('2024-01-01',periods=100)
    d=pd.DataFrame({'date':dates,'occupancy_pct':70+np.arange(100)/10,'avg_room_price_rub':9000+np.arange(100)})
    d['revpar_rub']=d.occupancy_pct*d.avg_room_price_rub/100
    for c,v in zip(WEATHER,[10,15,5,0,3]):d[c]=v
    for c in CALENDAR:d[c]=0
    d['is_workday']=1;d['events_count']=5
    for c in ECONOMIC:
        d[c]=10.;d[c+'_known']=1;d[c+'_observation_date']=dates-pd.Timedelta(days=1);d[c+'_available_date']=dates
    return d


class EDATests(unittest.TestCase):
    def test_horizons_lags_and_rolls(self):
        d=fixture();f,dictionary=forecast_features(d)
        self.assertEqual(len(f),sum(100-h for h in range(1,8)))
        self.assertFalse(f.duplicated(['origin_date','horizon']).any())
        self.assertTrue(((f.target_date-f.origin_date).dt.days==f.horizon).all())
        rows=f[f.origin_date.eq(d.date[40])]
        self.assertEqual(set(rows.horizon),set(range(1,8)))
        self.assertTrue(rows.occupancy_pct_lag7.eq(d.occupancy_pct[33]).all())
        self.assertTrue(np.allclose(rows.occupancy_pct_mean7,d.occupancy_pct.iloc[34:41].mean()))
        self.assertEqual(set(dictionary.feature),set(f.columns))
        self.assertFalse(any('events' in c or 'index' in c or 'effect' in c for c in f.columns))
        self.assertTrue(f.loc[f.origin_date.eq(d.date[0]),'occupancy_pct_lag28'].isna().all())

    def test_future_invariance(self):
        d=fixture();f,_=forecast_features(d);changed=d.copy();mask=changed.date>d.date[45]
        changed.loc[mask,'occupancy_pct']=60
        changed.loc[mask,'avg_room_price_rub']=12000
        changed['revpar_rub']=changed.occupancy_pct*changed.avg_room_price_rub/100
        changed.loc[mask,'temperature_mean']=12
        changed.loc[mask,'usd_rub']=99
        g,dictionary=forecast_features(changed)
        cols=dictionary.loc[dictionary.role.ne('label'),'feature'].tolist()
        pd.testing.assert_frame_equal(f.loc[f.origin_date<=d.date[45],cols],g.loc[g.origin_date<=d.date[45],cols])

    def test_quality_failures(self):
        for edit in ['duplicate','gap','missing','infinite','range','revpar','weather','availability']:
            d=fixture()
            if edit=='duplicate':d.loc[2,'date']=d.date[1]
            if edit=='gap':d=d.drop(index=2).reset_index(drop=True)
            if edit=='missing':d.loc[2,'occupancy_pct']=np.nan
            if edit=='infinite':d.loc[2,'usd_rub']=np.inf
            if edit=='range':d.loc[2,'occupancy_pct']=101
            if edit=='revpar':d.loc[2,'revpar_rub']=1
            if edit=='weather':d.loc[2,'temperature_min']=20
            if edit=='availability':d.loc[2,'usd_rub_available_date']=d.date[3]
            with self.subTest(edit=edit):self.assertTrue(validate_daily(d))

    def test_zero_mad_and_missing_warmup(self):
        d=fixture();d.loc[40,'precipitation_sum']=10
        f=anomaly_flags(d)
        self.assertTrue(f.precipitation_sum_mad28.iloc[:27].isna().all())
        self.assertFalse(f.precipitation_sum_mad28.iloc[28])
        self.assertTrue(f.precipitation_sum_mad28.iloc[40])

    def test_critical_failure_saves_audit_and_preserves_raw(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            root=Path(folder)
            (root/'config').mkdir()
            (root/'config/synthetic_hotel.json').write_text('{}')
            raw=root/'data/raw/synthetic_hotel/hotel_history.csv'
            raw.parent.mkdir(parents=True)
            d=fixture();d.loc[5,'occupancy_pct']=110
            d[['date']+TARGETS].to_csv(raw,index=False)
            before=raw.read_bytes()
            stale=root/'data/processed/eda/forecast_features.csv'
            stale.parent.mkdir(parents=True);stale.write_text('old result')
            for name in ['train.csv','validation.csv']:(stale.parent/name).write_text('old result')
            bundle=InputBundle(d.drop(columns=TARGETS))
            with patch('eda_pipeline.load_inputs',return_value=bundle):
                with self.assertRaises(ValueError):prepare(root)
            self.assertEqual(raw.read_bytes(),before)
            self.assertFalse(stale.exists())
            self.assertFalse((stale.parent/'train.csv').exists())
            self.assertFalse((stale.parent/'validation.csv').exists())
            audit=json.loads((root/'reports/eda/audit.json').read_text('utf-8'))
            self.assertEqual(audit['status'],'incomplete')
            self.assertTrue(audit['errors'])


class TemporalSplitTests(unittest.TestCase):
    def setUp(self):
        self.daily=fixture()
        self.features,_=forecast_features(self.daily)

    def test_boundary_labels_and_origins_do_not_overlap(self):
        result=temporal_split(self.features,validation_start='2024-03-01')
        train,validation,excluded=(result[k] for k in ['train','validation','excluded'])
        cutoff=pd.Timestamp('2024-02-29')
        self.assertTrue(train.target_date.le(cutoff).all())
        self.assertTrue(validation.origin_date.ge(cutoff).all())
        self.assertEqual(validation.target_date.min(),pd.Timestamp('2024-03-01'))
        self.assertLess(train.origin_date.max(),validation.origin_date.min())
        self.assertLessEqual(train.target_date.max(),validation.origin_date.min())
        self.assertFalse(set(train.target_date).intersection(validation.target_date))
        self.assertFalse(set(train.origin_date).intersection(validation.origin_date))
        self.assertEqual(len(excluded),21)
        self.assertTrue(excluded.origin_date.lt(cutoff).all())
        self.assertTrue(excluded.target_date.gt(cutoff).all())
        all_keys=pd.concat([train,validation,excluded])[['origin_date','horizon']]
        self.assertEqual(len(all_keys),len(self.features))
        self.assertFalse(all_keys.duplicated().any())
        for part in [train,validation]:self.assertEqual(set(part.horizon),set(range(1,8)))

    def test_validation_windows_keep_available_training_history(self):
        result=temporal_split(self.features,validation_start='2024-03-01')
        row=result['validation'].iloc[0]
        self.assertEqual(row.origin_date,pd.Timestamp('2024-02-29'))
        self.assertAlmostEqual(row.occupancy_pct_mean28,self.daily.occupancy_pct.iloc[32:60].mean())
        self.assertAlmostEqual(row.occupancy_pct_lag28,self.daily.occupancy_pct.iloc[31])
        # No filling or data removal is silently introduced by splitting.
        self.assertGreater(result['train'].isna().any(axis=1).sum(),0)
        self.assertFalse(result['validation'].isna().any(axis=1).any())

    def test_auto_last_three_target_months_across_year_boundary(self):
        d=self.daily.copy();d['date']=pd.date_range('2025-11-01',periods=len(d))
        f,_=forecast_features(d)
        result=temporal_split(f)
        self.assertEqual(result['summary']['validation_start'],'2025-12-01')
        self.assertEqual(result['summary']['train_target_cutoff'],'2025-11-30')
        self.assertEqual(result['summary']['validation_months'],3)

    def test_shuffling_input_cannot_change_split_or_modify_source(self):
        original=self.features.copy(deep=True)
        shuffled=self.features.sample(frac=1,random_state=42)
        a=temporal_split(self.features,validation_start='2024-03-01')
        b=temporal_split(shuffled,validation_start='2024-03-01')
        for name in ['train','validation','excluded']:pd.testing.assert_frame_equal(a[name],b[name])
        pd.testing.assert_frame_equal(self.features,original)

    def test_impossible_boundaries_are_rejected(self):
        for start in ['2023-01-01','2025-01-01','2024-04-09','not-a-date']:
            with self.subTest(start=start),self.assertRaises(ValueError):
                temporal_split(self.features,validation_start=start)
        with self.assertRaises(ValueError):temporal_split(self.features,validation_months=0)

    def test_invalid_keys_and_horizons_are_rejected(self):
        bad=[]
        bad.append(pd.concat([self.features,self.features.iloc[:1]],ignore_index=True))
        f=self.features.copy();f.loc[0,'horizon']=0;bad.append(f)
        f=self.features.copy();f.loc[0,'target_date']=f.loc[0,'origin_date'];bad.append(f)
        f=self.features.copy();f.loc[0,'origin_date']=pd.NaT;bad.append(f)
        for i,f in enumerate(bad):
            with self.subTest(case=i),self.assertRaises(ValueError):temporal_split(f)


if __name__=='__main__':unittest.main()
