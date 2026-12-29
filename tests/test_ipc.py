import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from ipc_module import config
from ipc_module.helper import count_ipc_candidates, make_delay_list, make_permutation
from ipc_module.polynomial import GramSchmidt, Laguerre
from ipc_module.profiler import UnivariateProfiler, UnivariateViewer
from ipc_module.regressor import BatchRegressor


class TestIPC(unittest.TestCase):
    def setUp(self):
        self.addCleanup(config.set_progress_bar, config.SHOW_PROGRESS_BAR)
        config.set_progress_bar(False)
        self.u = np.random.default_rng(4).normal(size=(128, 1))

    def profiler(self, us=None, xs=None, **options):
        return UnivariateProfiler(
            self.u if us is None else us,
            self.u if xs is None else xs,
            **({"offset": 8, "surrogate_num": 3} | options),
        )

    def test_rank_and_ipc_are_scale_invariant(self):
        x = np.random.default_rng(4).normal(size=(1024, 1)).astype(np.float32)
        y = x[8:] - x[8:].mean()
        for mode in ("linear", "sqrt"):
            for scale in (1e-3, 1, 1e3):
                with self.subTest(mode=mode, scale=scale):
                    r = BatchRegressor(x * scale, offset=8, threshold_mode=mode)
                    self.assertEqual(r.rank, 1)
                    assert_allclose(r.calc(y), 1, rtol=1e-6)

    def test_linear_rank_matches_numpy_after_offset(self):
        x = np.zeros((100, 2), dtype=np.float32)
        x[-4:] = [[1, 0], [-1, 0], [0, 1e-6], [0, -1e-6]]
        actual = BatchRegressor(x, offset=96).rank
        self.assertEqual(actual, np.linalg.matrix_rank(x[-4:]))

    def test_batch_rank_follows_selection(self):
        view = UnivariateViewer(None)
        view.rank = np.array([0, 1])
        view.results = {(1,): ([(0,)], np.array([[[0.8], [0.8]]]), np.zeros((3, 2, 1)))}
        for batch, squeeze, column in [((1,), False, "ipc_"), ((slice(1, 2),), True, "ipc_")]:
            with self.subTest(batch=batch, squeeze=squeeze):
                df, rank = view.to_dataframe(extracted_batch=batch, squeeze=squeeze)
                assert_array_equal(rank, 1)
                assert_allclose(df[column].to_numpy(), [0.8])
        df, rank = view.to_dataframe(method=9, extracted_batch=(slice(1, 2),))
        self.assertEqual(df.shape, (0, 2))
        assert_array_equal(rank, [1])

    def test_batch_rank_broadcasts_with_input(self):
        p = self.profiler(us=np.stack((self.u, self.u), axis=1))
        p.calc(1, 1)
        df, rank = p.to_dataframe()
        assert_array_equal(rank, [1, 1])
        assert_allclose(p.total(), [1, 1], atol=1e-4)
        self.assertEqual(df.shape, (1, 5))

    def test_integer_and_constant_inputs(self):
        integer = np.random.default_rng(4).integers(-10, 10, size=self.u.shape)
        p = self.profiler(us=integer, xs=integer, surrogate_num=0)
        p.calc(1, 2)
        _, base, _ = p[(1,)]
        self.assertEqual(base.dtype.kind, "f")
        self.assertGreater(float(base[0, 0]), 0.99)
        floating = self.profiler(
            us=integer.astype(float), xs=integer.astype(float), surrogate_num=0
        )
        floating.calc(1, 2)
        assert_allclose(base, floating[(1,)][1])
        for constant in (1, 0.1):
            with self.subTest(constant=constant), np.errstate(all="raise"):
                p = self.profiler(us=np.full_like(self.u, constant))
                p.calc(1, 1)
                assert_allclose(p[(1,)][1], 0)
                assert_allclose(p.total(), 0)

    def test_binary_input_has_no_quadratic_ipc(self):
        binary = np.random.default_rng(5).integers(0, 2, size=self.u.shape)
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype), np.errstate(all="raise"):
                u = binary.astype(dtype)
                p = self.profiler(us=u, xs=u, surrogate_num=8)
                p.calc([1, 2], 1)
                self.assertEqual(p.rank, 1)
                self.assertGreater(float(p[(1,)][1][0, 0]), 0.99)
                assert_array_equal(p.poly[2], 0)
                assert_array_equal(p[(2,)][1], 0)
                assert_array_equal(p[(2,)][2], 0)
                assert_allclose(p.total(), p.total(method=(1,)))

    def test_gram_schmidt_checks_degeneracy_per_batch(self):
        binary = np.tile([-1.0, 1.0], len(self.u) // 2).reshape(-1, 1)
        for scale in (1e-8, 1.0, 1e8):
            with self.subTest(scale=scale):
                inputs = np.stack((binary * scale, self.u * scale + 2 * scale))
                poly = GramSchmidt(inputs, axis=-2)
                assert_array_equal(poly[2][0], 0)
                assert_allclose(np.linalg.norm(poly[2][1]), 1)
                assert_allclose((poly[1][1] * poly[2][1]).sum(), 0, atol=1e-12)

    def test_laguerre_evaluation_and_profiler(self):
        laguerre = Laguerre(self.u)
        expected = 1 - 2 * self.u + self.u**2 / 2
        assert_allclose(laguerre[2], expected)
        assert_allclose(laguerre[2, 1:4], expected[1:4])
        p = self.profiler(poly_name="Laguerre")
        p.calc(1, 1)
        self.assertEqual(len(p), 1)

    def test_save_load_roundtrip_and_filter(self):
        profiler = self.profiler()
        profiler.calc([1, 2], 3)
        with tempfile.TemporaryDirectory() as tmp:
            for suffix in (".npz", ".joblib"):
                with self.subTest(suffix=suffix):
                    path = Path(tmp) / ("result" + suffix)
                    profiler.save(path, label="test")
                    view = UnivariateViewer(path, method=(2,))
                    self.assertEqual(list(view.keys()), [(2,)])
                    self.assertEqual(view.info["label"], "test")
                    assert_allclose(view.total(), profiler.total(method=(2,)))
                    assert_array_equal(view.rank, profiler.rank)
            basename = Path(tmp) / "basename.npz"
            old_cwd = Path.cwd()
            try:
                os.chdir(tmp)
                profiler.save(basename.name)
                self.assertTrue(basename.is_file())
            finally:
                os.chdir(old_cwd)
            invalid = Path(tmp) / "invalid.npz"
            with self.assertRaisesRegex(ValueError, "cannot contain Python objects"):
                profiler.save(invalid, metadata={"value": 42})
            self.assertFalse(invalid.exists())

    def test_count_matches_regression_calls(self):
        for start in (True, False, 2):
            with self.subTest(start=start):
                p = self.profiler()
                options = {
                    "degree_sum": [1, 2, (2, 1)],
                    "delay_max": [3, 4, 5],
                    "zero_offset": start,
                }
                p.calc(**options)
                actual = sum(len(delay) + len(surr) for delay, _, surr in p.values())
                self.assertEqual(actual, count_ipc_candidates(**options, surrogate_num=3))
        self.assertEqual(count_ipc_candidates([1, 2], 3, surrogate_num=0), 9)
        self.assertEqual(
            make_delay_list(range(3), (2, 1)), [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
        )

    def test_invalid_settings_fail_early(self):
        p = self.profiler()
        for args, match in [
            (([1, 2], [3]), "same length"),
            ((1, 10), "exceeds offset"),
            ((0, 3), "positive integer"),
        ]:
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, match):
                p.calc(*args)
            self.assertEqual(len(p), 0)
        with self.assertRaisesRegex(ValueError, "offset must be"):
            self.profiler(offset=len(self.u))
        with self.assertRaisesRegex(ValueError, "surrogate_num"):
            self.profiler(surrogate_num=-1)

    def test_zero_surrogates_and_short_offset(self):
        for num in (0, 3):
            with self.subTest(num=num):
                p = self.profiler(offset=0, surrogate_num=num)
                p.calc(1, 1)
                self.assertEqual(p[(1,)][2].shape, (num, 1))
                assert_allclose(p.total(), 1)
                df, _ = p.to_dataframe()
                assert_allclose(df["ipc_"].to_numpy(), [1])

    def test_seeded_permutations_do_not_share_cached_arrays(self):
        first = make_permutation(16, seed=42, tolist=False)
        expected = first.copy()
        first[:] = -1
        assert_array_equal(make_permutation(16, seed=42, tolist=False), expected)


if __name__ == "__main__":
    unittest.main()
