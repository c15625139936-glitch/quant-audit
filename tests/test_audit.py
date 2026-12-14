"""最小但够用的测试：公式对不对、脏数据能不能吃、结论会不会翻转。"""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from qa import audit as audit_mod
from qa import loaders, report, stats

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


class TestStats(unittest.TestCase):
    def test_norm_ppf(self):
        for p, want in [(0.5, 0.0), (0.975, 1.959964), (0.025, -1.959964), (0.95, 1.644854)]:
            self.assertAlmostEqual(stats.norm_ppf(p), want, places=4)

    def test_min_trl_scales_with_sharpe(self):
        rng = np.random.default_rng(0)
        hi = rng.normal(0.001, 0.01, 2000)
        lo = rng.normal(0.0002, 0.01, 2000)
        self.assertLess(stats.min_track_record_length(hi), stats.min_track_record_length(lo))

    def test_min_trl_infinite_when_below_benchmark(self):
        rng = np.random.default_rng(1)
        flat = rng.normal(0.0, 0.01, 500)
        self.assertEqual(stats.min_track_record_length(flat), float("inf"))

    def test_deflated_sharpe_penalises_more_trials(self):
        rng = np.random.default_rng(2)
        r = rng.normal(0.0008, 0.01, 500)
        d1, _ = stats.deflated_sharpe(r, 1)
        d500, sr0 = stats.deflated_sharpe(r, 500)
        self.assertGreater(d1, d500)
        self.assertGreater(sr0, 0)

    def test_bootstrap_ci_brackets_point_estimate(self):
        rng = np.random.default_rng(3)
        r = rng.normal(0.0006, 0.01, 1000)
        lo, hi = stats.bootstrap_sharpe_ci(r, seed=42)
        point = r.mean() / r.std() * math.sqrt(252)
        self.assertLess(lo, point)
        self.assertGreater(hi, point)

    def test_lo_correction_shrinks_positive_autocorr(self):
        rng = np.random.default_rng(4)
        eps = rng.normal(0, 0.01, 2000)
        r = np.empty_like(eps)
        r[0] = eps[0]
        for i in range(1, len(r)):
            r[i] = 0.5 * r[i - 1] + eps[i]
        raw = stats.per_period_sharpe(r) * math.sqrt(252)
        self.assertLess(stats.lo_adjusted_sharpe(r, 252), raw)


class TestLoaders(unittest.TestCase):
    def _tmp(self, text: str) -> Path:
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as f:
            f.write(text)
        return Path(f.name)

    def test_returns_file_with_chinese_headers(self):
        p = self._tmp("日期,收益率\n2020-01-02,0.01\n2020-01-03,-0.005\n2020-01-06,0.003\n")
        r = loaders.load_returns(p)
        self.assertEqual(len(r), 3)
        self.assertAlmostEqual(float(r.iloc[0]), 0.01)

    def test_equity_series_is_converted_to_returns(self):
        p = self._tmp("date,equity\n2020-01-02,1.00\n2020-01-03,1.10\n2020-01-06,1.21\n")
        r = loaders.load_returns(p)
        self.assertAlmostEqual(float(r.iloc[0]), 0.10, places=6)

    def test_unsorted_and_duplicated_rows_are_cleaned(self):
        p = self._tmp("date,ret\n2020-01-06,0.02\n2020-01-02,0.01\n2020-01-02,0.05\n")
        r = loaders.load_returns(p)
        self.assertTrue(r.index.is_monotonic_increasing)
        self.assertEqual(len(r), 2)
        self.assertAlmostEqual(float(r.loc[pd.Timestamp("2020-01-02")]), 0.05)

    def test_unknown_columns_raise(self):
        p = self._tmp("a,b\n1,2\n")
        with self.assertRaises(ValueError):
            loaders.load_returns(p)


class TestAuditAndReport(unittest.TestCase):
    def test_three_samples_land_on_three_verdicts(self):
        good = audit_mod.audit(loaders.load_returns(SAMPLES / "synthetic_good.csv"))
        over = audit_mod.audit(loaders.load_returns(SAMPLES / "synthetic_overfit.csv"))
        short = audit_mod.audit(loaders.load_returns(SAMPLES / "synthetic_short.csv"))
        self.assertEqual(good.verdict, "通过")
        self.assertEqual(over.verdict, "存疑")
        self.assertEqual(short.verdict, "不通过")
        self.assertLess(short.score, over.score)

    def test_more_trials_turns_pass_into_fail(self):
        over = loaders.load_returns(SAMPLES / "synthetic_overfit.csv")
        low = audit_mod.audit(over, n_trials=1)
        high = audit_mod.audit(over, n_trials=2000)
        self.assertGreater(high.n_trials, low.n_trials)
        self.assertLess(high.dsr, low.dsr)

    def test_single_trial_does_not_report_multiple_testing(self):
        res = audit_mod.audit(loaders.load_returns(SAMPLES / "synthetic_short.csv"), n_trials=1)
        self.assertNotIn("multiple_testing", [f.code for f in res.findings])

    def test_report_html_is_self_contained(self):
        res = audit_mod.audit(loaders.load_returns(SAMPLES / "synthetic_overfit.csv"), n_trials=2000)
        doc = report.render(res, "测试策略", is_synthetic=True)
        self.assertIn("测试策略", doc)
        self.assertIn(res.verdict, doc)
        self.assertIn("模拟", doc)
        self.assertNotIn("<script", doc)
        self.assertNotIn("http://", doc)
        self.assertNotIn("https://", doc)

    def test_empty_series_does_not_crash(self):
        with self.assertRaises((ValueError, ZeroDivisionError, IndexError)):
            audit_mod.audit(pd.Series(dtype=float))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestPBO(unittest.TestCase):
    """PBO 三个档位必须分得开：无边际 / 参数针尖 / 稳健。"""

    def _matrix(self, name):
        from qa import pbo
        return pbo.pbo_cscv(loaders.load_matrix(SAMPLES / name), n_splits=10)

    def test_three_samples_land_on_three_verdicts(self):
        self.assertEqual(self._matrix("trials_overfit.csv").verdict, "无可验证边际")
        self.assertEqual(self._matrix("trials_tuned.csv").verdict, "参数针尖")
        self.assertEqual(self._matrix("trials_robust.csv").verdict, "稳健")

    def test_robust_has_lower_pbo_than_tuned(self):
        self.assertLess(self._matrix("trials_robust.csv").pbo,
                        self._matrix("trials_tuned.csv").pbo)

    def test_neighborhood_decay_flags_pin_parameter(self):
        self.assertGreater(self._matrix("trials_tuned.csv").neighbor_decay, 0.5)
        self.assertLess(self._matrix("trials_robust.csv").neighbor_decay, 0.34)

    def test_single_column_is_rejected(self):
        with self.assertRaises(ValueError):
            from qa import pbo
            pbo.pbo_cscv(pd.DataFrame({"a": np.random.default_rng(0).normal(0, 0.01, 200)}))

    def test_matrix_loader_reads_dates_and_columns(self):
        m = loaders.load_matrix(SAMPLES / "trials_robust.csv")
        self.assertEqual(m.shape[1], 20)
        self.assertTrue(m.index.is_monotonic_increasing)


class TestMemo(unittest.TestCase):
    """意见书是交付物，必须单页、无外链、带免责声明。"""

    def test_memo_contains_verdict_and_three_actions(self):
        from qa import memo as memo_mod
        res = audit_mod.audit(loaders.load_returns(SAMPLES / "synthetic_overfit.csv"), n_trials=2000)
        doc = memo_mod.render(res, None, memo_mod.Memo(client="某私募"), name="演示策略")
        self.assertIn("不通过", doc)
        self.assertIn("某私募", doc)
        self.assertIn("必改项", doc)
        self.assertIn("不构成投资建议", doc)
        self.assertNotIn("<script", doc)
        self.assertNotIn("https://", doc)
        self.assertEqual(doc.count("1. "), 1)

    def test_memo_with_pbo_mentions_pin_parameter(self):
        from qa import memo as memo_mod
        from qa import pbo
        res = audit_mod.audit(loaders.load_returns(SAMPLES / "synthetic_overfit.csv"), n_trials=2000)
        pr = pbo.pbo_cscv(loaders.load_matrix(SAMPLES / "trials_tuned.csv"))
        doc = memo_mod.render(res, pr, name="演示策略")
        self.assertIn("参数针尖", doc)

    def test_memo_never_leaks_placeholders(self):
        from qa import memo as memo_mod
        res = audit_mod.audit(loaders.load_returns(SAMPLES / "real_000300.csv"))
        doc = memo_mod.render(res, name="沪深300")
        self.assertNotIn("__", doc)


class TestBatchRouting(unittest.TestCase):
    """参数矩阵不能当单条曲线体检：会把 20 组参数压成一条噪声曲线。"""

    def test_single_curve_has_one_data_column(self):
        from qa.cli import _data_columns
        self.assertEqual(_data_columns(SAMPLES / "synthetic_good.csv"), 1)

    def test_matrix_has_many_data_columns(self):
        from qa.cli import _data_columns
        self.assertEqual(_data_columns(SAMPLES / "trials_tuned.csv"), 20)


class TestNearZeroCI(unittest.TestCase):
    """下限 0.0007 这种「勉强大于 0」，打印成 0.00，决策上与跨 0 没区别，不能给 100 分。"""

    def test_real_500_is_not_a_clean_pass(self):
        res = audit_mod.audit(loaders.load_returns(SAMPLES / "real_000905.csv"))
        codes = [f.code for f in res.findings]
        self.assertIn("ci_near_zero", codes)
        self.assertEqual(res.verdict, "存疑")
        self.assertLess(res.score, 100)


class TestRecoveryHonesty(unittest.TestCase):
    """沪深300 从没回到 2007 年高点。说「恢复用了 6996 天」是错的，必须说「至今未恢复」。"""

    def test_unrecovered_is_flagged_as_lower_bound(self):
        res = audit_mod.audit(loaders.load_returns(SAMPLES / "real_000300.csv"))
        self.assertFalse(res.m["max_dd_recovered"])
        text = " ".join(f.detail for f in res.findings)
        self.assertIn("至今未恢复", text)
        self.assertIn("下限", text)

    def test_recovered_case_says_recovered(self):
        res = audit_mod.audit(loaders.load_returns(SAMPLES / "synthetic_good.csv"))
        self.assertTrue(res.m["max_dd_recovered"])
        self.assertNotIn("至今未恢复", " ".join(f.detail for f in res.findings))
