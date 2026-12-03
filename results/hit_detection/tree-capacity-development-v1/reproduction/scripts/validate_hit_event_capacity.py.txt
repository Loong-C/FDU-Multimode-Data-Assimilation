"""Independent checks for the training-only event capacity diagnostic."""
import unittest
import numpy as np
from scipy.optimize import differential_evolution
from scripts.hit_event_capacity import independent_event_fit
from scripts.hit_event_tree_training import pack_groups, event_objective


class IndependentEventFitTests(unittest.TestCase):
    def groups(self):
        return dict(positive=[dict(rows=[0,1],weight=2.)],
                    negative=[dict(rows=[2,3],weight=1.)])

    def test_matches_independent_global_numerical_search(self):
        groups = self.groups()
        pos, neg = (pack_groups(groups[k],5) for k in ('positive','negative'))
        for seed in range(3):
            rng = np.random.default_rng(seed)
            base = rng.normal(size=5); prior = rng.uniform(.02,.3,5)
            result = independent_event_fit(base,prior,groups,limit=2.)
            scalar = lambda d: event_objective(np.r_[d,0.],base,pos,neg,prior)[0]
            numerical = differential_evolution(scalar,[(-2.,2.)]*4,seed=seed,tol=1e-10,polish=True)
            self.assertAlmostEqual(result['objective'],numerical.fun,places=7)
            self.assertEqual(result['correction'][4],0.)

    def test_zero_priors_reach_correct_box_endpoints(self):
        result = independent_event_fit(np.array([0.,1.,1.,2.,5.]),np.zeros(5),self.groups(),limit=2.)
        np.testing.assert_array_equal(result['correction'],[0.,2.,-1.,-2.,0.])

    def test_positive_winner_may_change_with_prior_cost(self):
        base = np.array([1.,0.,-2.,-1.]);prior = np.array([100.,0.,1.,1.])
        result = independent_event_fit(base,prior,self.groups(),limit=3.)
        self.assertEqual(result['correction'][0],0.)
        self.assertEqual(result['correction'][1],3.)

    def test_negative_ties_are_optimized_together(self):
        result = independent_event_fit(np.array([0.,0.,3.,3.]),np.ones(4)*.1,self.groups())
        self.assertEqual(result['correction'][2],result['correction'][3])
        self.assertLess(result['correction'][2],0.)

    def test_all_group_overlap_is_rejected(self):
        for key in ('positive','negative'):
            groups = self.groups();groups[key].append(dict(rows=[0,4],weight=1.))
            with self.subTest(key=key),self.assertRaises(ValueError):
                independent_event_fit(np.zeros(5),np.ones(5),groups)

    def test_invalid_boxes_and_priors_are_rejected(self):
        for limit in (0.,-1.,np.nan,np.inf):
            with self.subTest(limit=limit),self.assertRaises(ValueError):
                independent_event_fit(np.zeros(5),np.ones(5),self.groups(),limit=limit)
        with self.assertRaises(ValueError):
            independent_event_fit(np.zeros(5),-np.ones(5),self.groups())


if __name__ == '__main__':
    unittest.main()
