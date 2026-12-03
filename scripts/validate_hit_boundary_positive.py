"""Source-clock, supervision, RNG and entry-point checks for early-contact crops."""
import copy
from contextlib import ExitStack,redirect_stdout,redirect_stderr
import io,json
from pathlib import Path
import sys,tempfile,unittest
from unittest.mock import patch

import numpy as np
import torch
from scripts import hit_boundary_training as helper,train_hit_raw_adaptation as adaptation
from scripts import validate_hit_boundary_training as negative_checks

fixture=negative_checks.fixture

ROOT=Path(__file__).resolve().parents[1]

class BoundaryPositiveTests(unittest.TestCase):
    def test_clock_envelope_original_serve_and_nonmutation(self):
        record=fixture();before=copy.deepcopy(record)
        view,audit=helper.make_boundary_positive_view(record,np.random.default_rng(helper.POSITIVE_SEED))
        again,second=helper.make_boundary_positive_view(record,np.random.default_rng(helper.POSITIVE_SEED))
        self.assertTrue(audit['accepted']);self.assertEqual(audit,second)
        a,b=audit['source_start_index'],audit['source_stop_exclusive']
        for key in ('times_s','xy_px','hits_s','bounces_s'):
            np.testing.assert_array_equal(record[key],before[key]);np.testing.assert_array_equal(view[key],again[key])
        np.testing.assert_array_equal(view['times_s'],record['times_s'][a:b])
        self.assertGreater(view['times_s'][0],17.3)
        lo,hi=audit['visual_contact_envelope_s']
        self.assertGreaterEqual(lo,view['times_s'][0]-1e-9)
        self.assertLessEqual(hi,view['times_s'][0]+.12+1e-9)
        y=adaptation.camera_sequence_targets(view['times_s'],view['hits_s'],view['bounces_s'],view['camera_target_policy'])
        frame=audit['source_departure_index']-a
        self.assertIn(frame,(2,3));self.assertEqual(float(y[frame,0]),1.)
        self.assertTrue((y[:,1]==0).all());self.assertTrue((y[:frame+1,3]==1).all())
        self.assertGreater(float(y[frame,5]),0)
        for key in ('times_s','xy_px','hits_s','bounces_s'):
            view[key].flat[0]=-999;np.testing.assert_array_equal(record[key],before[key])

    def test_nontraining_and_already_augmented_rejected(self):
        for change in ({'split':'validation'},{'split':'test'},{'split':'legacy'},
                       {'match':'new_match'},{'id':'malaysia/000/camera-0'},
                       {'camera_target_policy':'visible-events-v2'},{'fps':25}):
            with self.subTest(change=change),self.assertRaises(ValueError):
                helper.make_boundary_positive_view(dict(fixture(),**change),np.random.default_rng(helper.POSITIVE_SEED))

    def test_no_candidate_consumes_no_rng(self):
        record=fixture();record['hits_s']=record['hits_s'][:1]
        rng=np.random.default_rng(helper.POSITIVE_SEED);state=copy.deepcopy(rng.bit_generator.state)
        view,audit=helper.make_boundary_positive_view(record,rng)
        self.assertIsNone(view);self.assertEqual(audit['attempts'],0)
        self.assertEqual(rng.bit_generator.state,state)

    def test_off_grid_contact_rejected_before_rng(self):
        record=fixture();record['hits_s'][1]+=.001
        rng=np.random.default_rng(helper.POSITIVE_SEED);state=copy.deepcopy(rng.bit_generator.state)
        with self.assertRaises(ValueError):helper.make_boundary_positive_view(record,rng)
        self.assertEqual(rng.bit_generator.state,state)

    def test_cleanup_rejects_once_without_redraw(self):
        rng=np.random.default_rng(helper.POSITIVE_SEED)
        with patch.object(helper.rhm,'macro_runs',return_value=[]) as cleanup:
            view,audit=helper.make_boundary_positive_view(fixture(),rng)
        self.assertIsNone(view);self.assertEqual(audit['attempts'],1);cleanup.assert_called_once()
        self.assertEqual(audit['rejection_reasons'],['no_encoded_macro'])
        expected=np.random.default_rng(helper.POSITIVE_SEED)
        expected.integers(audit['candidate_start_count']);expected.uniform(.8,2.)
        self.assertEqual(expected.bit_generator.state,rng.bit_generator.state)

    def test_dataset_disabled_unchanged_and_enabled_appended_after_negatives(self):
        record=fixture();raw=dict(fixture(),id='opened-raw/track',match='opened-raw')
        source=(ROOT/'results/hit_detection/boundary-positive-proposal/build-before-positive.txt').read_text(encoding='utf-8')
        args=([record],[raw],{'pre_serve_window_s':.5},2)
        opts=dict(camera_views=1,camera_target_policy='visible-events-v2',boundary_negative_views=1)
        with patch.object(adaptation,'encode_record',side_effect=negative_checks.BoundaryIntegrationTests.encode_stub):
            namespace=dict(vars(adaptation));exec(source,namespace)
            old_audit=[];old=namespace['build_dataset'](*args,**opts,boundary_audit=old_audit)
            with patch.object(helper,'make_boundary_positive_view',side_effect=AssertionError('disabled helper invoked')):
                disabled=adaptation.build_dataset(*args,**opts)
            negative=[];positive=[]
            enabled=adaptation.build_dataset(*args,**opts,boundary_audit=negative,
                                             boundary_positive_views=1,boundary_positive_audit=positive)
        self.assertEqual(old[1:],disabled[1:]);self.assertEqual(old[2],enabled[2])
        self.assertEqual(old_audit,negative);self.assertEqual(len(enabled[0]),len(old[0])+1)
        self.assertEqual(enabled[1]['boundary_positive_accepted'],1)
        self.assertTrue(positive[0]['accepted'])
        for previous,current in ((old[0],disabled[0]),(old[0],enabled[0])):
            for (x,y),(xx,yy) in zip(previous,current):
                self.assertTrue(torch.equal(x,xx));self.assertTrue(torch.equal(y,yy))
        for k,v in old[1].items():self.assertEqual(enabled[1][k],v)

    def test_cli_routes_positive_flag_without_new_validation_sources(self):
        for enabled in (False,True):
            split_calls=[];calls=[]
            def build(*args,**kwargs):
                calls.append(kwargs)
                self.assertEqual(kwargs['boundary_positive_views'],int(enabled))
                self.assertEqual(kwargs['boundary_negative_views'],0)
                if enabled:kwargs['boundary_positive_audit'].append({'source_record_id':'malaysia/000','accepted':True})
                else:self.assertIsNone(kwargs['boundary_positive_audit'])
                return [],{},[]
            def records(split):split_calls.append(split);return []
            with tempfile.TemporaryDirectory() as folder,ExitStack() as stack:
                output=Path(folder)/'fixture.npz'
                argv=['train_hit_raw_adaptation','--output',str(output),'--device','cpu']
                if enabled:argv+=['--boundary-positive-views','1']
                for obj,name,value in ((sys,'argv',argv),(adaptation.rhm,'load_model',lambda *a,**k:dict(norm_scope='frame',version=3,networks=[])),
                    (adaptation.torch,'set_num_threads',lambda *a:None),
                    (adaptation,'training_serve_visibility',lambda:dict(long_probability_within_delayed_augmentation=0.)),
                    (adaptation,'load_raw_training',lambda:([],[])),(adaptation.training,'iter_rich_rallies',records),
                    (adaptation,'raw_metrics',lambda *a:{}),(adaptation,'build_dataset',build),
                    (adaptation.training,'score_validation_groups',lambda *a:[[],[],[]]),
                    (adaptation.training,'evaluate_policy_grid',lambda *a:dict(objective=0.)),
                    (adaptation.training,'detailed_dev_metrics',lambda *a:{}),
                    (adaptation.rhm,'save_model',lambda p,*a:p.write_bytes(b'fixture only')),
                    (adaptation,'digest',lambda *a:'fixture-hash')):
                    stack.enter_context(patch.object(obj,name,new=value))
                with redirect_stdout(io.StringIO()):adaptation.main()
                report=json.loads(output.with_suffix('.validation.json').read_bytes())
                self.assertEqual(report['training_boundary_positive_views'],int(enabled))
                if enabled:
                    self.assertEqual(report['boundary_positive_training']['seed'],helper.POSITIVE_SEED)
                    self.assertEqual(report['boundary_positive_training']['policy'],helper.POSITIVE_POLICY)
                    self.assertEqual(len(report['boundary_positive_training']['records']),1)
                else:self.assertIsNone(report['boundary_positive_training'])
                self.assertIsNone(report['boundary_negative_training'])
            self.assertEqual(split_calls,['train','validation']);self.assertEqual(len(calls),1)

    def test_invalid_count_before_data_loading(self):
        with self.assertRaises(ValueError):adaptation.build_dataset([],[],{},1,boundary_positive_views=2)
        with patch.object(sys,'argv',['train_hit_raw_adaptation','--boundary-positive-views','2']),patch.object(adaptation,'load_raw_training') as loader:
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as error:adaptation.main()
            self.assertEqual(error.exception.code,2);loader.assert_not_called()

if __name__=='__main__':unittest.main()
