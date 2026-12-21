import sys,csv,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from build import build
from verify import SCHEMA,validate

class TestStudy(unittest.TestCase):
    def put(self,name,*rows):
        p=self.root/(name+'.csv')
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,SCHEMA[name])
            w.writeheader()
            w.writerows(rows)

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        for t in SCHEMA:
            self.put(t)
        self.put('metadata/experiment',dict(exp_id='DEMO',participants=1,sessions=1))
        self.put('metadata/participants',dict(part_id='P01',exp_id='DEMO'))
        self.put('metadata/sessions',dict(exp_id='DEMO',part_id='P01',session_id='S1',minutes=2))
        self.k=dict(part_id='P01',session_id='S1',minute=0)
        self.put('data/context',dict(**self.k,segment='exposure',valid_session=1,conflict=0,on_break=0,source_rows=1),
                 dict(part_id='P01',session_id='S1',minute=1,segment='break',valid_session=0,on_break=1))
        self.put('data/climate',dict(**self.k,in_room=1,ta_c=25))
        self.put('data/physiology',dict(**self.k,hr_bpm=70))
        self.put('data/behaviour',dict(session_id='S1',minute=0,event='drink',matched=1))
    def test_merge(self):
        build(self.root)
        t=validate(self.root,release=True)
        x,y=t['data/minutes']
        self.assertEqual((x['hr_bpm'],x['events'],y['hr_bpm']),('70','drink',''))
        self.assertEqual(t['qc/coverage'][0]['room_minutes'],'1')
    def test_duplicate(self):
        self.put('data/climate',self.k,self.k)
        with self.assertRaises(ValueError):build(self.root)
    def test_invalid_break(self):
        self.put('data/context',dict(**self.k,on_break=1,valid_session=1,segment='break'))
        with self.assertRaises(ValueError):build(self.root)
    def test_orphan(self):
        self.put('data/surveys',dict(session_id='unknown'))
        with self.assertRaises(ValueError):build(self.root)
    def test_time(self):
        self.put('data/windows',dict(session_id='S1',start_s=0,end_s=125))
        with self.assertRaises(ValueError):build(self.root)

    def instrument(self):
        self.put('metadata/device_models',dict(model_id='M',brand='Example',model='T'))
        self.put('metadata/model_signals',dict(model_signal_id='CH',model_id='M',signal='temperature'))
        self.put('metadata/devices',dict(device_id='D',model_id='M'),dict(device_id='D2',model_id='M'))
        self.put('metadata/calibrations',dict(calibration_id='C',device_id='D',signal='temperature'))
        self.put('metadata/measurement_definitions',dict(exp_id='DEMO',measurement_id='T1',model_signal_id='CH',signal='temperature',site='ankle'))
        self.put('metadata/sensor_applications',dict(session_id='S1',application_id='A1',measurement_id='T1',device_id='D',calibration_id='C',start_s=0,end_s=90))
        self.put('metadata/sessions',dict(exp_id='DEMO',session_id='S1',part_id='P01',minutes=2,application_refs='A1'))
        self.put('data/observations',dict(session_id='S1',second=45,application_id='A1',signal='temperature',value=32,unit='°C'))

    def test_device_chain(self):
        self.instrument()
        build(self.root)
        validate(self.root,release=True)

    def test_unit_mismatch(self):
        self.instrument()
        self.put('metadata/calibrations',dict(calibration_id='C',device_id='D2'))
        with self.assertRaisesRegex(ValueError,'another device'):build(self.root)

    def test_wrong_application(self):
        self.instrument()
        self.put('metadata/sessions',dict(exp_id='DEMO',session_id='S1',part_id='P01',minutes=2,application_refs='A2'))
        with self.assertRaisesRegex(ValueError,'application_refs'):build(self.root)

    def test_outside_application(self):
        self.instrument()
        self.put('data/observations',dict(session_id='S1',second=90,application_id='A1',signal='temperature'))
        with self.assertRaisesRegex(ValueError,'Outside device interval'):build(self.root)

    def test_metric_cycle(self):
        self.put('metadata/derived_metrics',dict(exp_id='DEMO',metric_id='X',formula='recursive'))
        self.put('metadata/metric_inputs',dict(metric_id='X',input_metric_id='X'))
        with self.assertRaisesRegex(ValueError,'Cyclic'):build(self.root)

    def test_provenance(self):
        from metadata_checks import reporting_gaps
        from verify import ROOT
        build(self.root)
        gaps=reporting_gaps(validate(self.root),ROOT)
        r=dict(table='metadata/participants',record_id='P01',field='age_y',basis='No entry in form',code='not_reported')
        self.put('metadata/provenance',r)
        self.assertEqual(len(reporting_gaps(validate(self.root),ROOT)),len(gaps)-1)
        self.put('metadata/provenance',dict(r,code='protocol_derived'))
        with self.assertRaisesRegex(ValueError,'conflicts'):validate(self.root)

    def test_invalid_study(self):
        self.put('metadata/participants',dict(exp_id='OTHER',part_id='P01'))
        with self.assertRaisesRegex(ValueError,'Unknown exp_id'):build(self.root)

    def test_dictionary(self):
        from verify import ROOT
        with (ROOT/'metadata/dictionary.csv').open(encoding='utf8') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual([(r['table'],r['field']) for r in rows],[(t,k) for t,h in SCHEMA.items() for k in h])
        self.assertEqual(sum(r['tier']!='local' for r in rows),188)
        self.assertEqual(sum(r['tier']=='1' for r in rows),95)

    def test_paired_coverage(self):
        self.put('data/climate',dict(**self.k,in_room=1,top_iso_c=26))
        build(self.root)
        t=validate(self.root)
        hr=next(r for r in t['qc/availability'] if r['signal']=='hr_bpm')
        self.assertEqual((hr['grid_n'],hr['eligible_n'],hr['paired_top_n']),('2','1','1'))
        self.put('qc/availability')
        with self.assertRaisesRegex(ValueError,'availability'):validate(self.root)

    def test_recording_without_serial(self):
        self.instrument()
        self.put('metadata/sources',dict(source_id='F1'))
        r=dict(session_id='S1',recording_id='R',source_id='F1',measurement_id='T1',start_s=0,end_s=30,frequency_hz=4,samples=120,identity_status='unresolved')
        self.put('data/recordings',r)
        build(self.root)
        self.put('data/recordings',dict(r,identity_status='linked'))
        with self.assertRaisesRegex(ValueError,'identity'):validate(self.root)
