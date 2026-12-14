"""Run from project directory: python3 -m unittest discover -s tests -v.
Set BOOTSTRAP_MODULE to the module name if not bootstrap_engine.py.
"""
import importlib
import os
import unittest
import numpy as np

engine = importlib.import_module(os.environ.get('BOOTSTRAP_MODULE', 'bootstrap_engine'))
Y = [100, 200, 300, 400, 500]
P = [110, 190, 310, 380, 510]

class TestRandom(unittest.TestCase):
    def test_index_shape_and_range(self):
        a = engine.generate_random_indices(5, 100, 42)
        self.assertEqual(a.shape, (100, 5))
        self.assertTrue(np.issubdtype(a.dtype, np.integer))
        self.assertTrue(np.all((a >= 0) & (a < 5)))
    def test_index_reproducibility(self):
        np.testing.assert_array_equal(engine.generate_random_indices(5, 10, 42), engine.generate_random_indices(5, 10, 42))
    def test_simulation(self):
        d = engine.simulate_predictions(100, 10, 42)
        for v in d.values(): self.assertEqual(v.shape, (100,))
        self.assertTrue(np.all((d['y_true'] >= 50) & (d['y_true'] <= 150)))
        np.testing.assert_allclose(d['y_pred'], d['y_true'] + d['noise'])
    def test_zero_noise(self):
        d = engine.simulate_predictions(5, 0, 42)
        np.testing.assert_array_equal(d['y_true'], d['y_pred'])
    def test_simulation_reproducibility(self):
        a, b = [engine.simulate_predictions(10, seed=42) for _ in range(2)]
        for k in a: np.testing.assert_array_equal(a[k], b[k])

class TestBootstrap(unittest.TestCase):
    def test_paired_sampling(self):
        d = engine.resample_predictions(Y, P, 3, 42)
        self.assertEqual(d['indices'].shape, (3, 5))
        np.testing.assert_array_equal(d['y_true_samples'], np.asarray(Y)[d['indices']])
        np.testing.assert_array_equal(d['y_pred_samples'], np.asarray(P)[d['indices']])
    def test_metrics(self):
        d = engine.calculate_bootstrap_metrics([[100,400,400,300,300],[500,100,400,200,100],[300,500,400,400,400]], [[110,380,380,310,310],[510,110,380,190,110],[310,510,380,380,380]])
        np.testing.assert_allclose(d['mae'], [14,12,16])
        np.testing.assert_allclose(d['mse'], [220,160,280])
        np.testing.assert_allclose(d['rmse'], np.sqrt([220,160,280]))
    def test_negative_values(self):
        d = engine.calculate_bootstrap_metrics([[-2, 2]], [[1,-1]])
        np.testing.assert_allclose(d['mae'], [3])
        np.testing.assert_allclose(d['mse'], [9])
    def test_summary(self):
        d = engine.summarize_bootstrap([14,12,16])
        self.assertEqual(d['n_resamples'], 3)
        for k,v in {'mean':14,'median':14,'standard_error':2,'ci_lower':12.1,'ci_upper':15.9,'confidence_level':.95}.items(): self.assertAlmostEqual(d[k],v)
    def test_confidence_levels(self):
        for c,lo,hi in [(.90,12.2,15.8),(.99,12.02,15.98)]:
            with self.subTest(c=c):
                d = engine.summarize_bootstrap([14,12,16],c)
                self.assertAlmostEqual(d['ci_lower'],lo)
                self.assertAlmostEqual(d['ci_upper'],hi)
    def test_constant_distribution(self):
        d = engine.summarize_bootstrap([5,5,5])
        self.assertEqual(d['standard_error'],0)
        self.assertEqual(d['ci_lower'],5)
        self.assertEqual(d['ci_upper'],5)

class TestValidation(unittest.TestCase):
    def test_valid(self):
        a,b = engine.validate_bootstrap_inputs(Y,P,100,.95)
        self.assertEqual(a.dtype.kind,'f')
        self.assertEqual(b.dtype.kind,'f')
        np.testing.assert_array_equal(a,Y)
        np.testing.assert_array_equal(b,P)
    def test_dimensions(self):
        with self.assertRaises(ValueError): engine.validate_bootstrap_inputs([[1,2]],[[1,2]],100,.95)
    def test_too_few_samples(self):
        for a in ([],[1]):
            with self.subTest(a=a), self.assertRaises(ValueError): engine.validate_bootstrap_inputs(a,a,100,.95)
    def test_mismatched_lengths(self):
        with self.assertRaises(ValueError): engine.validate_bootstrap_inputs([1,2],[1,2,3],100,.95)
    def test_nonfinite(self):
        for v in (np.nan,np.inf,-np.inf):
            for a,b in (([1,v],[1,2]),([1,2],[1,v])):
                with self.subTest(v=v,a=a,b=b), self.assertRaises(ValueError): engine.validate_bootstrap_inputs(a,b,100,.95)
    def test_resample_type(self):
        for n in (True,2.5,'100'):
            with self.subTest(n=n), self.assertRaises(TypeError): engine.validate_bootstrap_inputs(Y,P,n,.95)
    def test_resample_count(self):
        for n in (-1,0,1):
            with self.subTest(n=n), self.assertRaises(ValueError): engine.validate_bootstrap_inputs(Y,P,n,.95)
    def test_invalid_confidence(self):
        for c in (-.1,0,1,1.5,np.nan,np.inf):
            with self.subTest(c=c), self.assertRaises(ValueError): engine.validate_bootstrap_inputs(Y,P,100,c)

class TestPipeline(unittest.TestCase):
    def test_point_estimates(self):
        d = engine.run_bootstrap_evaluation(Y,P,3,seed=42)
        self.assertAlmostEqual(d['point_estimates']['mae'],12)
        self.assertAlmostEqual(d['point_estimates']['mse'],160)
        self.assertAlmostEqual(d['point_estimates']['rmse'],np.sqrt(160))
    def test_report_consistency(self):
        d = engine.run_bootstrap_evaluation(Y,P,50,.90,42)
        self.assertEqual(d['n_samples'],5)
        self.assertEqual(d['n_resamples'],50)
        self.assertEqual(d['confidence_level'],.90)
        for k in ('mae','mse','rmse'):
            a = d['bootstrap_distributions'][k]
            s = d['bootstrap_summary'][k]
            self.assertEqual(a.shape,(50,))
            self.assertEqual(s['n_resamples'],50)
            self.assertEqual(s['confidence_level'],.90)
            self.assertAlmostEqual(s['mean'],np.mean(a))
            self.assertAlmostEqual(s['standard_error'],np.std(a,ddof=1))
            np.testing.assert_allclose([s['ci_lower'],s['ci_upper']],np.percentile(a,[5,95]))
    def test_pipeline_reproducibility(self):
        a,b = [engine.run_bootstrap_evaluation(Y,P,100,seed=42) for _ in range(2)]
        for k in a['bootstrap_distributions']: np.testing.assert_array_equal(a['bootstrap_distributions'][k],b['bootstrap_distributions'][k])
    def test_perfect_predictions(self):
        d = engine.run_bootstrap_evaluation(Y,Y,20,seed=42)
        for k in d['point_estimates']:
            self.assertEqual(d['point_estimates'][k],0)
            np.testing.assert_array_equal(d['bootstrap_distributions'][k],np.zeros(20))
            self.assertEqual(d['bootstrap_summary'][k]['standard_error'],0)
    def test_input_not_mutated(self):
        a,b = np.array(Y),np.array(P)
        engine.run_bootstrap_evaluation(a,b,20,seed=42)
        np.testing.assert_array_equal(a,Y)
        np.testing.assert_array_equal(b,P)
    def test_pipeline_rejects_invalid_data(self):
        with self.assertRaises(ValueError): engine.run_bootstrap_evaluation([1,2],[1,np.nan])
    def test_simulated_data_integration(self):
        d = engine.simulate_predictions(100,10,42)
        r = engine.run_bootstrap_evaluation(d['y_true'],d['y_pred'],1000,seed=42)
        self.assertAlmostEqual(r['point_estimates']['mae'],np.mean(np.abs(d['noise'])))
        self.assertTrue(np.isfinite(r['bootstrap_summary']['mae']['standard_error']))

if __name__ == '__main__':
    unittest.main()
