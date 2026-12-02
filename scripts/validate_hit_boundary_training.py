"""Boundary-augmentation invariants; optionally replay the five native train matches."""
import argparse
import copy
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import ExitStack, redirect_stdout, redirect_stderr

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.hit_boundary_training import DEFAULT_SEED, make_boundary_negative_view
from scripts import train_hit_rally as training, train_hit_raw_adaptation as adaptation

ROOT=Path(__file__).resolve().parents[1]


def fixture():
    t=17.3+np.arange(300)/30
    return dict(id='malaysia/000',match='malaysia',split='train',fps=30,
                image_size=(1280,720),times_s=t,
                xy_px=np.column_stack((640+220*np.sin(np.arange(300)/6),350+120*np.sin(np.arange(300)/10))),
                hits_s=t[[10,100,200,290]],bounces_s=t[[295]])


class BoundaryTrainingTests(unittest.TestCase):
    def test_deterministic_nonzero_clock_and_no_mutation(self):
        rec=fixture();before=copy.deepcopy(rec)
        a,aa=make_boundary_negative_view(rec,np.random.default_rng(DEFAULT_SEED))
        b,bb=make_boundary_negative_view(rec,np.random.default_rng(DEFAULT_SEED))
        self.assertTrue(aa['accepted']);self.assertEqual(aa,bb)
        for k in ('times_s','xy_px','hits_s','bounces_s'):
            np.testing.assert_array_equal(rec[k],before[k]);np.testing.assert_array_equal(a[k],b[k])
        lo,hi=aa['source_start_index'],aa['source_stop_exclusive']
        np.testing.assert_array_equal(a['times_s'],rec['times_s'][lo:hi])
        self.assertGreater(a['times_s'][0],17.3)
        a['times_s'][0]=-1;a['xy_px'][0]=0;a['hits_s'][0]=-1
        for k in ('times_s','xy_px','hits_s','bounces_s'):np.testing.assert_array_equal(rec[k],before[k])

    def test_keeps_original_serve_and_live_identity(self):
        rec=fixture();view,audit=make_boundary_negative_view(rec,np.random.default_rng(DEFAULT_SEED))
        self.assertEqual(view['camera_target_policy'],'visible-events-v2')
        self.assertEqual(view['source_record_id'],rec['id']);self.assertEqual(view['match'],rec['match'])
        np.testing.assert_array_equal(view['hits_s'],rec['hits_s'])
        np.testing.assert_array_equal(view['bounces_s'],rec['bounces_s'])
        y=adaptation.camera_sequence_targets(view['times_s'],view['hits_s'],view['bounces_s'],view['camera_target_policy'])
        prefix=view['times_s']<=view['times_s'][0]+.12+1e-9
        self.assertTrue((y[:,1]==0).all())
        self.assertTrue((y[prefix,3]==1).all())
        self.assertTrue((y[prefix,5]==0).all())
        self.assertLess(float(y[prefix,0].max()),1e-5)
        self.assertGreater(audit['minimum_prefix_visual_distance_s'],.1)

    def test_stationary_rejection_consumes_no_rng(self):
        rec=fixture();rec['xy_px'][:]=[640,360]
        rng=np.random.default_rng(DEFAULT_SEED);state=copy.deepcopy(rng.bit_generator.state)
        view,audit=make_boundary_negative_view(rec,rng)
        self.assertIsNone(view);self.assertEqual(audit['attempts'],0)
        self.assertEqual(audit['rejection_reasons'],['no_label_and_motion_safe_start'])
        self.assertEqual(state,rng.bit_generator.state)

    def test_cleanup_rejects_once_without_redraw(self):
        t=np.arange(60,dtype=float)/30
        xy=np.full((60,2),np.nan);xy[5:9]=[[587.12,565.12],[282.12,61.12],[285.12,60.12],[288.12,61.12]]
        rec=dict(id='malaysia/001',match='malaysia',split='train',fps=30,image_size=(1280,720),times_s=t,
                 xy_px=xy,hits_s=t[[0,30,59]],bounces_s=np.array([],float))
        rng=np.random.default_rng(DEFAULT_SEED);view,audit=make_boundary_negative_view(rec,rng)
        self.assertIsNone(view);self.assertEqual(audit['candidate_start_count'],1);self.assertEqual(audit['attempts'],1)
        self.assertEqual(audit['source_start_index'],5)
        self.assertIn('source_first_removed_by_cleaning',audit['rejection_reasons'])
        expected=np.random.default_rng(DEFAULT_SEED);expected.choice(np.array([5]));expected.uniform(.8,2.)
        self.assertEqual(rng.bit_generator.state,expected.bit_generator.state)

    def test_dedicated_rng_leaves_camera_generator_untouched(self):
        rec=fixture();camera=np.random.default_rng(7916);state=copy.deepcopy(camera.bit_generator.state)
        make_boundary_negative_view(rec,np.random.default_rng(DEFAULT_SEED))
        self.assertEqual(camera.bit_generator.state,state)
        expected=adaptation.random_camera_views(rec,np.random.default_rng(7916),1,target_policy='visible-events-v2')[0]
        actual=adaptation.random_camera_views(rec,camera,1,target_policy='visible-events-v2')[0]
        np.testing.assert_array_equal(actual['times_s'],expected['times_s'])
        np.testing.assert_array_equal(actual['xy_px'],expected['xy_px'])

    def test_rejects_nontraining_and_augmented_records(self):
        for change in ({'split':'validation'},{'split':'test'},{'split':'legacy'},
                       {'match':'unseen_match'},{'id':'malaysia/000/camera-0'},
                       {'camera_target_policy':'visible-events-v2'},{'fps':25}):
            with self.subTest(change=change),self.assertRaises(ValueError):
                make_boundary_negative_view(dict(fixture(),**change),np.random.default_rng(DEFAULT_SEED))

    def test_bad_clock_or_shape_fails_before_rng_draw(self):
        rec=fixture();rec['times_s'][15]=rec['times_s'][14]
        rng=np.random.default_rng(DEFAULT_SEED);state=copy.deepcopy(rng.bit_generator.state)
        with self.assertRaises(ValueError):make_boundary_negative_view(rec,rng)
        self.assertEqual(state,rng.bit_generator.state)
        rec=fixture();rec['xy_px']=rec['xy_px'][:-1]
        with self.assertRaises(ValueError):make_boundary_negative_view(rec,rng)


class BoundaryIntegrationTests(unittest.TestCase):
    @staticmethod
    def encode_stub(record, teacher, *, raw=False):
        t=record['times_s'];xy=np.nan_to_num(record['xy_px'])/np.asarray(record['image_size'])
        # Track/clock-dependent tensors expose any changed crop or RNG output.
        x=np.tile(np.column_stack((t*.01,xy)),(1,70)).astype(np.float32)
        y=adaptation.camera_sequence_targets(t,record['hits_s'],record['bounces_s'],record.get('camera_target_policy','source-context-v1'))
        y=np.column_stack((y,np.ones(len(t)))).astype(np.float32)
        return [(torch.from_numpy(x),torch.from_numpy(y))], {'id':record['id']} if raw else None

    def build_pair(self, *, enabled):
        record=fixture();raw=dict(fixture(),id='opened-raw/track',match='opened-raw')
        teacher={'pre_serve_window_s':.5}
        audits=[]
        with patch.object(adaptation,'encode_record',side_effect=self.encode_stub):
            namespace=dict(vars(adaptation))
            source=(ROOT/'results/hit_detection/left-boundary-training-audit/build-dataset-before-boundary.txt').read_text(encoding='utf8')
            exec(source,namespace)
            legacy=namespace['build_dataset']([record],[raw],teacher,2,camera_views=1,camera_target_policy='visible-events-v2')
            updated=adaptation.build_dataset([record],[raw],teacher,2,camera_views=1,camera_target_policy='visible-events-v2',
                                             boundary_negative_views=int(enabled),boundary_audit=audits)
        return legacy,updated,audits

    def assert_same_prefix(self, old, new):
        for (a,b),(c,d) in zip(old,new):
            self.assertTrue(torch.equal(a,c));self.assertTrue(torch.equal(b,d))

    def test_default_off_matches_prechange_api_targets_and_weights(self):
        from scripts import hit_boundary_training as helper
        with patch.object(helper,'make_boundary_negative_view',side_effect=AssertionError('disabled helper called')):
            old,new,audits=self.build_pair(enabled=False)
        self.assertEqual(len(old),3);self.assertEqual(len(new),3)
        self.assertEqual(len(old[0]),len(new[0]));self.assertEqual(old[1:],new[1:]);self.assertEqual(audits,[])
        self.assert_same_prefix(old[0],new[0])
        class TinyNet(torch.nn.Module):
            def __init__(self):super().__init__();self.head=torch.nn.Linear(210,5)
            def forward(self,x,lengths):return self.head(x)
        torch.manual_seed(902);a=TinyNet();b=copy.deepcopy(a)
        outputs=[]
        for net,data in ((a,old[0]),(b,new[0])):
            opt=torch.optim.AdamW(net.parameters(),lr=1e-4)
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=1)
            outputs.append(adaptation.adaptation_epoch(net,data,np.random.default_rng(904),opt,sch,'cpu'))
        self.assertEqual(outputs[0],outputs[1])
        for key,value in a.state_dict().items():self.assertTrue(torch.equal(value,b.state_dict()[key]))

    def test_enabled_appends_after_raw_repeats_and_preserves_old_rng(self):
        old,new,audits=self.build_pair(enabled=True)
        self.assert_same_prefix(old[0],new[0]);self.assertEqual(old[2],new[2])
        for k,v in old[1].items():self.assertEqual(new[1][k],v)
        self.assertEqual(len(audits),1);self.assertTrue(audits[0]['accepted'])
        self.assertEqual(len(new[0]),len(old[0])+1)
        self.assertEqual(new[1]['boundary_negative_sequences'],1)
        self.assertEqual(new[1]['boundary_negative_accepted'],1)
        self.assertEqual(new[1]['boundary_negative_source_records'],1)
        extra=new[0][-1][1]
        self.assertTrue(torch.all(extra[:,1]==0));self.assertTrue(torch.all(extra[:,6]==1))

    def test_invalid_count_fails_before_sampling(self):
        with self.assertRaises(ValueError):adaptation.build_dataset([],[],{},1,boundary_negative_views=2)

    def test_entry_point_routes_flag_audit_and_preserves_validation_groups(self):
        for enabled in (False,True):
            calls=[];split_calls=[]
            def build(bfmd,raw,teacher,repeats,**kwargs):
                calls.append(kwargs);self.assertEqual(kwargs['boundary_negative_views'],int(enabled))
                if enabled:kwargs['boundary_audit'].append({'source_record_id':'malaysia/000','accepted':True})
                else:self.assertIsNone(kwargs['boundary_audit'])
                return [],{'fixture_sequences':0},[]
            def iter_rallies(split):split_calls.append(split);return []
            with tempfile.TemporaryDirectory() as folder,ExitStack() as stack:
                output=Path(folder)/'fixture.npz'
                argv=['train_hit_raw_adaptation','--output',str(output),'--device','cpu']
                if enabled:argv+=['--boundary-negative-views','1']
                stack.enter_context(patch.object(sys,'argv',argv))
                stack.enter_context(patch.object(adaptation.rhm,'load_model',return_value={'norm_scope':'frame','version':3,'networks':[]}))
                stack.enter_context(patch.object(adaptation.torch,'set_num_threads'))
                stack.enter_context(patch.object(adaptation,'training_serve_visibility',return_value={'long_probability_within_delayed_augmentation':0.}))
                stack.enter_context(patch.object(adaptation,'load_raw_training',return_value=([],[])))
                stack.enter_context(patch.object(adaptation.training,'iter_rich_rallies',side_effect=iter_rallies))
                stack.enter_context(patch.object(adaptation,'raw_metrics',return_value={'unchanged':True}))
                stack.enter_context(patch.object(adaptation,'build_dataset',side_effect=build))
                stack.enter_context(patch.object(adaptation.training,'score_validation_groups',return_value=[[],[],[]]))
                stack.enter_context(patch.object(adaptation.training,'evaluate_policy_grid',return_value={'objective':0.}))
                stack.enter_context(patch.object(adaptation.training,'detailed_dev_metrics',return_value={}))
                stack.enter_context(patch.object(adaptation.rhm,'save_model',side_effect=lambda p,*a:p.write_bytes(b'synthetic test only')))
                stack.enter_context(patch.object(adaptation,'digest',return_value='fixture-hash'))
                with redirect_stdout(io.StringIO()):adaptation.main()
                result=json.loads(output.with_suffix('.validation.json').read_text())
                self.assertEqual(result['training_boundary_negative_views'],int(enabled))
                if enabled:
                    self.assertEqual(result['boundary_negative_training']['seed'],8017)
                    self.assertEqual(result['boundary_negative_training']['helper_sha256'],'fixture-hash')
                    self.assertEqual(len(result['boundary_negative_training']['records']),1)
                else:self.assertIsNone(result['boundary_negative_training'])
                self.assertIsNone(result['reviewed_raw_training_sources'])
            self.assertEqual(split_calls,['train','validation']);self.assertEqual(len(calls),1)

    def test_cli_rejects_multiple_views_before_loading_data(self):
        with patch.object(sys,'argv',['train_hit_raw_adaptation','--boundary-negative-views','2']),patch.object(adaptation,'load_raw_training') as loader:
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as error:adaptation.main()
            self.assertEqual(error.exception.code,2);loader.assert_not_called()


def audit_real_train(output,expected_rows):
    rng=np.random.default_rng(DEFAULT_SEED);records=list(training.iter_rich_rallies('train'))
    payload=expected_rows.read_bytes()
    if expected_rows.suffix=='.gz':payload=gzip.decompress(payload)
    expected=json.loads(payload)
    expected={r['id'].split('/hard-boundary-proposal')[0]:r for r in expected}
    audits=[];accepted=[]
    for native in records:
        rec=training.pad_missing_context(native,before_s=.75)
        view,audit=make_boundary_negative_view(rec,rng,pre_serve_window_s=.5)
        audits.append(audit)
        if audit['attempts']:
            old=expected[rec['id']]
            assert audit['source_start_index']==old['source_variant_start_index']
            assert audit['source_stop_exclusive']==old['source_variant_stop_exclusive']
            assert audit['crop_clock_sha256']==old['clock_sha256'] and audit['crop_xy_sha256']==old['xy_sha256']
            assert audit['accepted']==old['training_proposal_accepted']
            assert audit['rejection_reasons']==old['proposal_rejection_reasons']
        if view is not None:
            accepted.append(view['source_record_id'])
            y=adaptation.camera_sequence_targets(view['times_s'],view['hits_s'],view['bounces_s'],'visible-events-v2')
            prefix=view['times_s']<=view['times_s'][0]+.12+1e-9
            assert np.all(y[:,1]==0) and np.all(y[prefix,3]==1) and np.all(y[prefix,5]==0)
            assert y[prefix,0].max()<1e-5
    assert len(records)==461 and sum(r['attempts'] for r in audits)==452 and len(accepted)==451
    rejected=[r for r in audits if r['attempts'] and not r['accepted']]
    assert [r['source_record_id'] for r in rejected]==['china_shi_wang/085']
    result={'scope':'Only original five native BFMD train matches; no model inference',
        'native_rallies':len(records),'attempted':452,'accepted':451,'no_safe_candidate':9,'post_cleanup_rejected':rejected,
        'all_attempted_geometry_matches_frozen_probe':True,'all_accepted_prefix_hit_targets_below_1e_5':True,
        'all_accepted_prefix_offset_weight_zero':True,'all_accepted_serve_targets_zero':True,
        'all_accepted_prefix_original_live_identity_preserved':True,'helper_sha256':hashlib.sha256((ROOT/'scripts/hit_boundary_training.py').read_bytes()).hexdigest(),
        'frozen_probe_rows_sha256':hashlib.sha256(expected_rows.read_bytes()).hexdigest(),
        'frozen_probe_decoded_json_sha256':hashlib.sha256(payload).hexdigest(),'audits':audits}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')
    print('Real native train replay: 461 rallies, 452 proposals, 451 accepted; exact frozen geometry and target invariants verified.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-train',action='store_true')
    parser.add_argument('--expected-rows',type=Path,default=ROOT/'results/hit_detection/left-boundary-training-audit/hard-boundary-proposal-rows.json.gz')
    parser.add_argument('--output',type=Path,default=ROOT/'data/work/hit_left_boundary_training/helper-validation.json')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                                  for cls in (BoundaryTrainingTests,BoundaryIntegrationTests)])
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():raise SystemExit(1)
        if args.real_train:audit_real_train(args.output,args.expected_rows)
