"""Confirmed interval, isolation, preservation and retirement checks."""
import copy,unittest
import numpy as np
from scripts.hit_supervision_revision import revise_contact_groups


class SupervisionRevisionTests(unittest.TestCase):
    def example(self,fps=30):
        t=np.arange(60)/fps;c=np.ones(60,bool);m=c.copy();p=np.arange(60)
        pos=[dict(reference_frame=15,frames=[14,15,16]),dict(reference_frame=45,frames=[44,45,46])]
        neg=[list(range(3,10)),list(range(20,27)),list(range(32,39))]
        rank=[dict(reference_frame=15,output_reference_frame=15,positive_frames=[14,15,16],negative_frames=[20,21])]
        return t,c,m,p,pos,neg,rank

    def test_no_revision_preserves_all_original_groups(self):
        t,c,m,p,pos,neg,rank=self.example()
        a=revise_contact_groups(t,c,m,p,pos,neg,rank,[])
        self.assertEqual(a['positive_groups'],pos);self.assertEqual(a['negative_groups'],neg);self.assertEqual(a['ranking_pairs'],rank)
        np.testing.assert_array_equal(a['effective_loss_mask'],m)

    def test_replace_anchor_and_extend_only_positive_supervision(self):
        t,c,m,p,pos,neg,rank=self.example();m[28:33]=False
        # Retire a confirmed wrong old anchor; introduce the corrected contact at frame 30.
        neg=[g for g in neg if min(g)>33 or max(g)<28]
        revisions=[dict(id='corrected',output_interval_s=[t[30],t[30]],retire_reference_frames=[15])]
        a=revise_contact_groups(t,c,m,p,pos,neg,rank,revisions)
        self.assertEqual(a['positive_groups'][0],pos[1]);self.assertEqual(a['positive_groups'][1]['frames'],[29,30,31])
        self.assertEqual(a['added_supervised_candidate_frames'],[29,30,31]);self.assertFalse(a['effective_loss_mask'][28]);self.assertFalse(a['effective_loss_mask'][32])
        self.assertEqual(a['ranking_pairs'],[]);self.assertEqual(a['retired_reference_frames'],[15])

    def test_interval_at_crop_boundary_has_no_synthetic_midpoint(self):
        t=np.arange(316,330)/25;c=np.ones(14,bool);m=np.zeros(14,bool);p=np.maximum(np.arange(14),1)
        revision=dict(id='interval',output_interval_s=[314/25,316/25],retire_reference_frames=[])
        a=revise_contact_groups(t,c,m,p,[],[],[],[revision])
        self.assertEqual(a['positive_groups'][0],dict(revision_id='interval',output_interval_s=[314/25,316/25],frames=[0,1]))
        self.assertNotIn('reference_frame',a['positive_groups'][0])
        self.assertEqual(a['added_supervised_candidate_frames'],[0,1])

    def test_guard_removes_conflicting_negatives_and_ranking(self):
        t,c,m,p,pos,neg,rank=self.example()
        r=dict(id='new',output_interval_s=[t[22],t[22]],retire_reference_frames=[])
        a=revise_contact_groups(t,c,m,p,pos,neg,rank,[r])
        self.assertEqual(a['removed_negative_frames'],[20,21,22,23,24,25]);self.assertIn([26],a['negative_groups']);self.assertEqual(a['ranking_pairs'],[])
        self.assertEqual(a['positive_groups'][:2],pos)

    def test_native_clock_shift_and_input_immutability(self):
        for fps in (25,30,60):
            t,c,m,p,pos,neg,rank=self.example(fps);before=copy.deepcopy((pos,neg,rank));old_m=m.copy()
            r=dict(id='new',output_interval_s=[t[30],t[31]],retire_reference_frames=[])
            a=revise_contact_groups(t,c,m,p,pos,neg,rank,[r]);b=revise_contact_groups(t+1500,c,m,p,pos,neg,rank,[dict(r,output_interval_s=[t[30]+1500,t[31]+1500])])
            self.assertEqual(a['positive_groups'][-1]['frames'],b['positive_groups'][-1]['frames']);self.assertEqual(a['negative_groups'],b['negative_groups'])
            self.assertEqual((pos,neg,rank),before);np.testing.assert_array_equal(m,old_m)

    def test_unrepresented_revision_keeps_other_supervision(self):
        t,c,m,p,pos,neg,rank=self.example();c[28:33]=False;p[28:33]=-1
        neg=[sorted(f for f in group if c[f]) for group in neg]
        r=dict(id='unseen',output_interval_s=[t[30],t[30]],retire_reference_frames=[])
        a=revise_contact_groups(t,c,m,p,pos,neg,rank,[r])
        self.assertEqual(a['unrepresented_revisions'],['unseen']);self.assertEqual(a['positive_groups'],pos)

    def test_overlap_and_cross_domain_are_rejected(self):
        t,c,m,p,pos,neg,rank=self.example()
        with self.assertRaises(ValueError):revise_contact_groups(t,c,m,p,pos,neg,rank,[dict(id='overlap',output_interval_s=[t[15],t[15]],retire_reference_frames=[])])
        c[30]=False;p[30]=-1
        with self.assertRaises(ValueError):revise_contact_groups(t,c,m,p,pos,neg,rank,[dict(id='gap',output_interval_s=[t[29],t[31]],retire_reference_frames=[])])

    def test_invalid_arrays_and_revision_bounds(self):
        t,c,m,p,pos,neg,rank=self.example()
        with self.assertRaises(ValueError):revise_contact_groups(t,c.astype(int),m,p,pos,neg,rank,[])
        with self.assertRaises(ValueError):revise_contact_groups(t,c,m,p,pos,neg,rank,[dict(id='bad',output_interval_s=[2.,1.],retire_reference_frames=[])])


if __name__=='__main__':unittest.main()
