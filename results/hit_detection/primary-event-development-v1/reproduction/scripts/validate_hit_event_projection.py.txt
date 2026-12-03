"""Projection-to-real-decoder and training-supervision isolation checks."""
import unittest
import numpy as np
from badminton import hit_rally_model as rhm
from scripts.hit_event_projection import isolated_contact_frames
from scripts.hit_event_training import event_bags


class EventProjectionTests(unittest.TestCase):
    def test_isolated_peaks_match_real_decoder_across_clocks_and_masks(self):
        rng=np.random.default_rng(9731)
        clocks=[np.arange(42)/fps for fps in (25,30,60)]
        clocks.append(np.r_[0,np.cumsum(rng.uniform(.012,.09,41))])
        for t in clocks:
            t=t+1200; t[24:]+=3
            candidate=np.ones(len(t),bool);candidate[7:10]=False;candidate[19:23]=False
            offsets=rng.uniform(-.12,.12,len(t));seen=rng.random(len(t))>.5
            view=np.ones(len(t),bool);view[32:35]=False
            domains=[np.arange(32),np.arange(35,len(t))]
            for visual in (False,True):
                projected=isolated_contact_frames(t,candidate,offsets,main_view=view,
                                                  clean_seen=seen if visual else None)
                for frame in range(len(t)):
                    events=[]
                    for domain in domains:
                        score=np.zeros(len(domain));score[domain==frame]=1
                        pred=dict(eligible=candidate[domain],offset_s=offsets[domain])
                        local=rhm.decode_events(t[domain],score,pred,offset_gain=.7)
                        if visual:local=rhm.align_visual_contacts(t[domain],seen[domain],local)
                        events.extend(int(e['frame']+domain[0]) for e in local)
                    self.assertEqual(projected[frame],events[0] if events else -1)

    def test_visible_alignment_uses_camera_start_not_candidate_start(self):
        t=np.arange(15)/30;candidate=np.ones(15,bool);candidate[:5]=False
        seen=np.ones(15,bool);offset=np.zeros(15)
        self.assertEqual(isolated_contact_frames(t,candidate,offset,clean_seen=seen)[5],4)
        self.assertEqual(isolated_contact_frames(t,candidate,offset,clean_seen=seen,main_view=candidate)[5],5)

    def test_multi_peak_neighbor_constraint_is_explicit_surrogate_limit(self):
        t=np.arange(10)*.12;mask=np.ones(10,bool);offset=np.zeros(10)
        offset[2]=.5;offset[4]=-.5;score=np.zeros(10);score[[2,4]]=[.9,.8]
        projected=isolated_contact_frames(t,mask,offset)
        events=rhm.decode_events(t,score,dict(eligible=mask,offset_s=offset),separation_s=.22,offset_gain=.7)
        self.assertEqual(len(events),2)
        self.assertNotEqual([projected[2],projected[4]],[e['frame'] for e in events])

    def test_projected_bags_match_output_clock_not_peak_clock(self):
        t=np.arange(30)/30;mask=np.ones(30,bool);refs=np.array([15]);y=np.ones(30)
        projected=np.clip(np.arange(30)+2,0,29)
        bags=event_bags(t,refs,mask,mask,y,projected_frames=projected)
        self.assertEqual(bags['positive'][0]['frames'],[12,13,14])
        for b in bags['positive']:
            self.assertTrue((abs(t[projected[b['frames']]]-t[b['reference_frame']])<=.05).all())
        self.assertEqual(event_bags(t,refs,mask,mask,y),event_bags(t,refs,mask,mask,y,projected_frames=np.arange(30)))

    def test_nonmonotone_projection_nearest_ownership(self):
        t=np.arange(20)/100;mask=np.ones(20,bool);refs=np.array([5,12]);p=np.arange(20)
        p[[6,7,8]]=[12,5,5]
        bags=event_bags(t,refs,mask,mask,np.ones(20),projected_frames=p)
        owners={f:b['reference_frame'] for b in bags['positive'] for f in b['frames']}
        self.assertEqual([owners[f] for f in (6,7,8)],[12,5,5])

    def test_projection_never_leaks_across_unknown_supervision(self):
        t=np.arange(20)/30;c=np.ones(20,bool);m=c.copy();m[10]=False
        p=np.arange(20);p[9]=11;p[11]=9;p[5]=-1
        bags=event_bags(t,np.array([8,12]),c,m,np.zeros(20),projected_frames=p)
        frames=[f for b in bags['positive'] for f in b['frames']]+[f for b in bags['negative'] for f in b]
        self.assertFalse(set(frames).intersection((5,9,10,11)))

    def test_empty_and_invalid_inputs(self):
        self.assertEqual(isolated_contact_frames([],np.array([],bool),[]).tolist(),[])
        t=np.arange(5)/30;m=np.ones(5,bool);offset=np.zeros(5)
        for bad in (np.array([0,0,1,2,3]),np.array([0,1,np.nan,3,4])):
            with self.assertRaises(ValueError):isolated_contact_frames(bad,m,offset)
        with self.assertRaises(ValueError):isolated_contact_frames(t,m,offset,clean_seen=m.astype(int))
        for p in (np.arange(5,dtype=float),np.array([-2,1,2,3,4]),np.array([0,1,2,3,5])):
            with self.assertRaises(ValueError):event_bags(t,np.array([2]),m,m,offset,projected_frames=p)


if __name__=='__main__':unittest.main()
