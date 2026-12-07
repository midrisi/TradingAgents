#!/usr/bin/env python3
"""Tests for the operational layer: journal chain, daily summary, backtest.

Run:  python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


journal_io = _load("journal_io", ROOT / "scripts" / "journal_io.py")
daily_summary = _load("daily_summary", ROOT / "scripts" / "daily_summary.py")
signal_lab = _load("signal_lab", ROOT / "scripts" / "signal_lab.py")
backtest = _load("backtest_baseline", ROOT / "scripts" / "backtest_baseline.py")
score_journal = _load("score_journal", ROOT / "scripts" / "score_journal.py")
walkforward = _load("walkforward", ROOT / "scripts" / "walkforward.py")
portfolio = _load("portfolio_backtest", ROOT / "scripts" / "portfolio_backtest.py")
review_check = _load("review_check", ROOT / "scripts" / "review_check.py")


class TestJournalChain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.tmp.name) / "j.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_and_chain(self):
        journal_io.append_entry(self.path, {"a": 1})
        journal_io.append_entry(self.path, {"a": 2})
        journal_io.append_entry(self.path, {"a": 3})
        entries, issues = journal_io.read_entries(self.path)
        self.assertEqual(len(entries), 3)
        self.assertEqual(issues, [])
        raw = [json.loads(line) for line in self.path.read_text().splitlines()]
        self.assertEqual(raw[0]["prev"], journal_io.GENESIS)
        self.assertEqual(raw[1]["prev"], raw[0]["hash"])

    def test_tamper_detected(self):
        journal_io.append_entry(self.path, {"a": 1})
        journal_io.append_entry(self.path, {"a": 2})
        lines = self.path.read_text().splitlines()
        lines[0] = lines[0].replace('"a": 1', '"a": 99')
        self.path.write_text("\n".join(lines) + "\n")
        _entries, issues = journal_io.read_entries(self.path)
        self.assertTrue(any("hash mismatch" in i for i in issues))

    def test_malformed_line_skipped_not_raised(self):
        journal_io.append_entry(self.path, {"a": 1})
        with self.path.open("a") as fh:
            fh.write("{not valid json}\n")
        entries, issues = journal_io.read_entries(self.path)
        self.assertEqual(len(entries), 1)
        self.assertTrue(any("malformed" in i for i in issues))

    def test_missing_file(self):
        entries, issues = journal_io.read_entries(self.path)
        self.assertEqual(entries, [])
        self.assertTrue(any("missing" in i for i in issues))


class TestDailySummary(unittest.TestCase):
    def _run(self, root: pathlib.Path, name: str, rec: str, passed,
             generated: str, as_of: str = "2026-12-04", valid_until=None):
        d = root / "reports" / "all_agents" / name
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps(
            {"symbol": "X", "as_of": as_of, "generated_at": generated}))
        (d / "decision_matrix.json").write_text(json.dumps(
            {"recommendation": rec, "gate": {"passed": passed},
             "validity": {"valid_until": valid_until}}))

    def test_counts_no_view_and_gate(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            self._run(root, "r1", "Hold", True, "2026-12-06T10:00:00+00:00")
            self._run(root, "r2", "No view", False, "2026-12-06T10:00:00+00:00")
            self._run(root, "r3", "No view", True, "2026-12-06T10:00:00+00:00")
            out = daily_summary.summarise(root, "2026-12-06")
            self.assertEqual(out["total"], 3)
            self.assertEqual(out["no_view"], 2)
            self.assertEqual(out["data_gate"], 1)

    def test_date_filter(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            self._run(root, "old", "Hold", True, "2026-12-05T10:00:00+00:00")
            self._run(root, "new", "Sell", True, "2026-12-06T10:00:00+00:00")
            out = daily_summary.summarise(root, "2026-12-06")
            self.assertEqual(out["total"], 1)
            self.assertEqual(out["by_recommendation"], {"Sell": 1})

    def test_expired_flag(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            self._run(root, "old", "Hold", True, "2026-12-06T10:00:00+00:00",
                      valid_until="2026-12-05")
            self._run(root, "new", "Hold", True, "2026-12-06T10:00:00+00:00",
                      valid_until="2026-12-10")
            out = daily_summary.summarise(root, "2026-12-06")
            self.assertEqual(out["total"], 2)
            self.assertEqual(out["expired"], 1)

    def test_malformed_matrix_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d = root / "reports" / "all_agents" / "bad"
            d.mkdir(parents=True)
            (d / "decision_matrix.json").write_text("{broken")
            out = daily_summary.summarise(root, "")
            self.assertEqual(out["total"], 0)


class TestMultipleTesting(unittest.TestCase):
    def test_pvalue_center_and_edge(self):
        self.assertGreater(signal_lab.ba_pvalue(50.0, 100), 0.9)
        self.assertLess(signal_lab.ba_pvalue(60.0, 100), 0.05)
        self.assertIsNone(signal_lab.ba_pvalue(None, 100))

    def test_holm_stepdown(self):
        out = signal_lab.holm({"a": 0.001, "b": 0.04, "c": 0.5})
        self.assertTrue(out["a"]["significant"])
        self.assertFalse(out["b"]["significant"])   # 0.04 * 2 = 0.08
        self.assertFalse(out["c"]["significant"])
        self.assertGreaterEqual(out["b"]["p_adj"], out["a"]["p_adj"])
        self.assertGreaterEqual(out["c"]["p_adj"], out["b"]["p_adj"])

    def test_combine_reports_effective_n(self):
        acc = {"n": 200,
               "long": signal_lab.side_stats(60, 100, 20),
               "short": signal_lab.side_stats(55, 100, 20)}
        out = signal_lab.combine(acc)
        self.assertEqual(out["n_eff"], min(out["long"]["n_eff"], out["short"]["n_eff"]))


class TestSignals(unittest.TestCase):
    def test_momentum_sign(self):
        up = [float(i) for i in range(1, 31)]
        down = [float(i) for i in range(30, 0, -1)]
        self.assertEqual(signal_lab.pos_momentum(up, 5)[-1], 1)
        self.assertEqual(signal_lab.pos_momentum(down, 5)[-1], -1)

    def test_sma_sign(self):
        up = [float(i) for i in range(1, 80)]
        self.assertEqual(signal_lab.pos_sma(up, 20, 50)[-1], 1)

    def test_momentum_12_1_warmup(self):
        closes = [float(i) for i in range(1, 260)]
        pos = signal_lab.pos_mom_12_1(closes)
        self.assertIsNone(pos[200])
        self.assertEqual(pos[-1], 1)

    def test_wilson_clamps_at_extremes(self):
        # Regression: a 100% side must not raise a math-domain error.
        st = signal_lab.side_stats(10, 10, 5)
        self.assertEqual(st["rate"], 100.0)
        self.assertIsNotNone(st["wilson95"])
        st0 = signal_lab.side_stats(0, 10, 5)
        self.assertEqual(st0["rate"], 0.0)

    def test_balanced_accuracy(self):
        acc = {"n": 200,
               "long": signal_lab.side_stats(60, 100, 20),
               "short": signal_lab.side_stats(55, 100, 20)}
        out = signal_lab.combine(acc)
        self.assertAlmostEqual(out["balanced_accuracy"], 57.5, places=1)

    def test_trend_confirmation_long_in_uptrend(self):
        closes = [float(i) for i in range(1, 300)]
        self.assertEqual(signal_lab.pos_mom_12_1_trend(closes)[-1], 1)

    def test_threshold_flat_when_small(self):
        closes = [100.0] * 253
        self.assertEqual(signal_lab.pos_mom_12_1_thr(closes, 0.2)[-1], 0)

    def test_rules_present(self):
        self.assertIn("momentum_12_1", backtest.RULES)
        self.assertIn("sma_50_200", backtest.RULES)
        self.assertIn("mom_12_1_trend", backtest.RULES)
        self.assertIn("mom_12_1_trend_thr20", backtest.RULES)
        self.assertEqual(backtest.DEFAULT_RULE, "mom_12_1_trend_thr20")


class TestExpectancy(unittest.TestCase):
    def _row(self, rating, move, conf="High", matrix=None, score=1.0, symbol="X"):
        return {"symbol": symbol, "as_of": "2026-01-01", "run": "r", "generated_at": "",
                "rating": rating, "confidence": conf, "move_t20": move,
                "matrix_recommendation": matrix if matrix is not None else rating,
                "matrix_score": score}

    def test_signed_return_direction(self):
        self.assertEqual(score_journal._signed(5.0, "Buy"), 5.0)
        self.assertEqual(score_journal._signed(5.0, "Overweight"), 5.0)
        self.assertEqual(score_journal._signed(5.0, "Sell"), -5.0)
        self.assertEqual(score_journal._signed(5.0, "Underweight"), -5.0)
        self.assertIsNone(score_journal._signed(5.0, "Hold"))
        self.assertIsNone(score_journal._signed(None, "Buy"))

    def test_stats_win_loss_and_cost(self):
        s = score_journal._stats([10.0, -5.0, 10.0, -5.0], 0.2)
        self.assertEqual(s["n"], 4)
        self.assertEqual(s["win_rate"], 50.0)
        self.assertAlmostEqual(s["mean_signed_pct"], 2.5, places=2)
        self.assertAlmostEqual(s["net_expectancy_pct"], 2.3, places=2)
        self.assertAlmostEqual(s["win_loss"], 2.0, places=2)
        self.assertEqual(score_journal._stats([], 0.2)["n"], 0)

    def test_expectancy_groups_and_confidence_monotonic(self):
        rows = [self._row("Buy", 5.0, "High", symbol="A"),
                self._row("Buy", 3.0, "High", symbol="B"),
                self._row("Buy", -1.0, "Medium", symbol="C"),
                self._row("Sell", 2.0, "Low", symbol="D")]
        e = score_journal._expectancy_for(score_journal.dedupe(rows), "rating", "move_t20", 20.0)
        self.assertEqual(e["overall"]["n"], 4)
        self.assertAlmostEqual(e["overall"]["mean_signed_pct"], 1.25, places=2)
        self.assertTrue(e["confidence_monotonic"])  # 4.0 > -1.0 > -2.0

    def test_band_matches_matrix_thresholds(self):
        self.assertEqual(score_journal.band(1.2), "Buy")
        self.assertEqual(score_journal.band(0.4), "Overweight")
        self.assertEqual(score_journal.band(0.0), "Hold")
        self.assertEqual(score_journal.band(-0.4), "Underweight")
        self.assertEqual(score_journal.band(-1.2), "Sell")
        self.assertIsNone(score_journal.band(None))

    def test_ablation_compares_matrix_and_final(self):
        rows = [
            {"symbol": "A", "as_of": "2026-01-01", "generated_at": "", "run": "a",
             "rating": "Buy", "confidence": "High", "move_t20": 5.0,
             "matrix_recommendation": "Sell", "matrix_score": -2.0},
            {"symbol": "B", "as_of": "2026-01-01", "generated_at": "", "run": "b",
             "rating": "Sell", "confidence": "High", "move_t20": -5.0,
             "matrix_recommendation": "Sell", "matrix_score": -2.0},
        ]
        ab = score_journal.ablation(rows, 20.0)
        self.assertEqual(ab["sources"]["matrix"]["scored"], 2)
        self.assertEqual(ab["sources"]["final"]["scored"], 2)
        self.assertEqual(ab["sources"]["final"]["hit_rate"], 100.0)
        self.assertEqual(ab["sources"]["matrix"]["hit_rate"], 50.0)
        self.assertEqual(ab["llm_vs_matrix"]["hit_rate_pp"], 50.0)


class TestWalkForward(unittest.TestCase):
    def test_select_files_evenly_spaced_not_alphabetical_head(self):
        paths = [f"f{i:03d}" for i in range(100)]
        picked = walkforward.select_files(paths, 10)
        self.assertEqual(len(picked), 10)
        self.assertIn("f000", picked)
        self.assertIn("f090", picked)
        self.assertNotEqual(picked, paths[:10])

    def test_regime_and_contamination(self):
        self.assertEqual(walkforward.regime_label(2020), "COVID crash")
        self.assertEqual(walkforward.regime_label(2019), "")
        self.assertTrue(walkforward.contaminated(2018))
        self.assertFalse(walkforward.contaminated(2017))

    def _series(self, d, name, closes):
        import datetime as dt
        lines = ["date,sym,series,open,high,low,close,last,prev,vol,extra"]
        start = dt.date(2015, 1, 1)
        for i, c in enumerate(closes, 1):
            date = (start + dt.timedelta(days=i)).isoformat()
            lines.append(f"{date},X,EQ,{c},{c},{c},{c},{c},{c},1,0")
        (d / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_walk_forward_uptrend_is_long(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            self._series(d, "UP.csv", [100.0 + i for i in range(1, 801)])
            res = walkforward.walk_forward(
                [d / "UP.csv"],
                lambda cl: signal_lab.pos_mom_12_1_trend_thr(cl, 0.2),
                20, 2016, 2019, 320,
            )
            self.assertGreater(res["pooled"]["n"], 0)
            self.assertIsNotNone(res["pooled"]["long"])
            self.assertEqual(res["pooled"]["long"]["rate"], 100.0)
            self.assertTrue(res["by_year"])
            self.assertIn("2016", res["by_year"])

    def test_walk_forward_downtrend_is_short(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            self._series(d, "DOWN.csv", [1000.0 - i for i in range(1, 801)])
            res = walkforward.walk_forward(
                [d / "DOWN.csv"],
                lambda cl: signal_lab.pos_mom_12_1_trend_thr(cl, 0.2),
                20, 2016, 2019, 320,
            )
            self.assertGreater(res["pooled"]["n"], 0)
            self.assertIsNotNone(res["pooled"]["short"])
            self.assertEqual(res["pooled"]["short"]["rate"], 100.0)

    def test_render_markdown_contains_verdict(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            self._series(d, "UP.csv", [100.0 + i for i in range(1, 801)])
            res = walkforward.walk_forward(
                [d / "UP.csv"],
                lambda cl: signal_lab.pos_mom_12_1_trend_thr(cl, 0.2),
                20, 2016, 2019, 320,
            )
            res.update({"generated_at": "x", "rule": "r", "horizon": 20})
            md = walkforward.render_markdown(res)
            self.assertIn("Stability verdict", md)
            self.assertIn("| Flag |", md)
            self.assertIn("clean", md)


class TestPortfolioMath(unittest.TestCase):
    def test_turnover_fraction(self):
        self.assertEqual(portfolio._turnover({"a", "b"}, None), 1.0)
        self.assertEqual(portfolio._turnover({"a", "b"}, {"a", "c"}), 0.5)
        self.assertEqual(portfolio._turnover({"a", "b"}, {"a", "b"}), 0.0)

    def test_bench_return_nearest_prior(self):
        close = {"2024-01-01": 100.0, "2024-01-05": 110.0, "2024-01-10": 121.0}
        dates = sorted(close)
        self.assertAlmostEqual(
            portfolio.bench_return(close, dates, "2024-01-01", "2024-01-10"), 0.21)
        self.assertAlmostEqual(
            portfolio.bench_return(close, dates, "2024-01-02", "2024-01-06"), 0.10)
        self.assertIsNone(
            portfolio.bench_return(close, dates, "2023-12-01", "2024-01-05"))

    def test_bench_stats_alpha_beta(self):
        bench = [0.01, -0.02, 0.03, 0.0]
        port = [0.02, -0.04, 0.06, 0.0]  # exactly 2x -> beta 2, alpha 0
        st = portfolio.bench_stats(port, bench, horizon=20)
        self.assertAlmostEqual(st["beta"], 2.0, places=2)
        self.assertAlmostEqual(st["alpha_ann_pct"], 0.0, places=1)

    def test_spearman_perfect_and_inverse(self):
        self.assertAlmostEqual(portfolio.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(portfolio.spearman([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)
        self.assertIsNone(portfolio.spearman([1, 1, 1], [1, 2, 3]))

    def test_metrics_cost_and_drawdown(self):
        m = portfolio.metrics([0.01, -0.02, 0.03], 20)
        self.assertEqual(m["periods"], 3)
        self.assertLess(m["max_dd_pct"], 0)
        self.assertGreater(m["cum_pct"], 0)
        self.assertIsNotNone(m["sharpe"])

    def test_metrics_empty(self):
        m = portfolio.metrics([], 20)
        self.assertEqual(m["periods"], 0)
        self.assertIsNone(m["sharpe"])
        self.assertIsNone(m["ann_pct"])

    def test_signal_value_needs_history(self):
        self.assertIsNone(portfolio.signal_value([100.0] * 10, 5))
        closes = [100.0] * 253 + [120.0]
        self.assertAlmostEqual(portfolio.signal_value(closes, 252), 0.0)

    def test_select_files_even_spaced(self):
        paths = [pathlib.Path(f"{i:02d}.csv") for i in range(10)]
        picked = portfolio.select_files(paths, 3)
        self.assertEqual(len(picked), 3)
        self.assertEqual(picked[0].name, "00.csv")
        self.assertNotEqual(picked[1].name, "01.csv")

    def test_dollar_volume_median(self):
        closes = [10.0, 10.0, 10.0, 10.0, 10.0]
        vols = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertEqual(portfolio.dollar_volume(closes, vols, 4, window=5), 30.0)
        self.assertIsNone(portfolio.dollar_volume(closes, [], 4))

    def test_load_volumes_reads_column_9(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "X.csv"
            p.write_text(
                "date,symbol,series,open,high,low,close,last,prev_close,volume\n"
                "2020-01-01,X,EQ,1,1,1,10,10,9,500\n", encoding="utf-8")
            self.assertEqual(portfolio.load_volumes(p), {"2020-01-01": 500.0})

    def test_liquidity_top_keeps_most_liquid(self):
        import datetime as _dt
        start = _dt.date(2020, 1, 1)
        dates = [(start + _dt.timedelta(days=i)).isoformat() for i in range(320)]
        universe = []
        for k in range(40):
            closes = [100.0 + i * 0.1 for i in range(320)]
            universe.append({
                "symbol": f"S{k}", "dates": dates, "closes": closes,
                "rule": [1] * 320, "bad": [False] * 320,
                "volumes": [1000.0 * (k + 1)] * 320,
                "index": {d: i for i, d in enumerate(dates)},
            })
        periods, _cost, _dropped, illiquid = portfolio.run(
            universe, dates, 2020, 2021, 20, 20.0, 20, liquidity_top=35)
        self.assertTrue(periods)
        self.assertTrue(all(p["names"] == 35 for p in periods))
        self.assertEqual(illiquid, 5 * len(periods))

    def test_render_contains_sections(self):
        periods = [{"date": "2020-01-02", "year": 2020, "names": 50, "ic": 0.05,
                    "decile_gross": 0.01, "decile_net": 0.006, "rule_gross": 0.008,
                    "rule_net": 0.004, "n_long": 5, "n_short": 5}]
        md = portfolio.render_markdown(periods, 20, 2012, 2025, 20,
                                       "mom_12_1_trend_thr20")
        self.assertIn("Information coefficient", md)
        self.assertIn("Decile long-short", md)
        self.assertIn("Rule book", md)

    def test_long_only_excess_and_borrow(self):
        import datetime as _dt
        start = _dt.date(2020, 1, 1)
        dates = [(start + _dt.timedelta(days=i)).isoformat() for i in range(320)]
        universe = []
        for k in range(40):
            closes = [100.0 + i * 0.1 for i in range(320)]
            universe.append({
                "symbol": f"S{k}", "dates": dates, "closes": closes,
                "rule": [1] * 320, "bad": [False] * 320,
                "volumes": [1000.0] * 320,
                "index": {d: i for i, d in enumerate(dates)},
            })
        p0, *_ = portfolio.run(universe, dates, 2020, 2021, 20, 20.0, 20,
                               borrow_bps=0.0)
        p1, *_ = portfolio.run(universe, dates, 2020, 2021, 20, 20.0, 20,
                               borrow_bps=1000.0)
        self.assertTrue(p0 and p1)
        # all names identical -> long book has zero excess vs the universe
        self.assertAlmostEqual(p0[0]["decile_long_excess"], 0.0, places=9)
        # borrow cost must hit the long-short book only
        expected = 1000.0 / 10000.0 * 20 / 252.0
        self.assertAlmostEqual(p0[0]["decile_net"] - p1[0]["decile_net"],
                               expected, places=9)

    def test_render_long_only_section(self):
        periods = [{"date": "2020-01-02", "year": 2020, "names": 50, "ic": 0.05,
                    "decile_gross": 0.01, "decile_net": 0.006, "rule_gross": 0.008,
                    "rule_net": 0.004, "n_long": 5, "n_short": 5,
                    "decile_long": 0.02, "decile_long_excess": 0.01,
                    "decile_long_net": 0.005, "rule_long": 0.02,
                    "rule_long_excess": 0.01, "rule_long_net": 0.005,
                    "universe_fwd": 0.01}]
        md = portfolio.render_markdown(periods, 20, 2012, 2025, 20,
                                       "mom_12_1_trend_thr20",
                                       borrow_bps=500, long_only=True)
        self.assertIn("Long-only", md)
        self.assertIn("LONG-ONLY headline", md)
        self.assertIn("Rule (long signals)", md)


class TestReviewAlerts(unittest.TestCase):
    def _summary(self, **over):
        base = {
            "deduped": {"scored": 0, "hits": 0, "hit_rate": None,
                        "wilson95": None, "small_sample": True},
            "expectancy": {"horizon": 20, "cost_bps": 20.0,
                           "overall": {"n": 0, "net_expectancy_pct": None}},
            "ops": {"parse_failure_rate": 0.0, "mismatch_rate": 0.0},
            "journals": {},
        }
        base.update(over)
        return base

    def test_clean_is_empty(self):
        self.assertEqual(review_check.alerts(self._summary()), [])

    def test_small_sample_is_not_an_alert(self):
        s = self._summary(deduped={"scored": 10, "hit_rate": 30.0,
                                   "wilson95": [10.0, 60.0]})
        self.assertEqual(review_check.alerts(s), [])

    def test_weak_edge_alerts(self):
        s = self._summary(deduped={"scored": 40, "hit_rate": 52.0,
                                   "wilson95": [41.0, 63.0]})
        self.assertTrue(any("no proven edge" in x
                            for x in review_check.alerts(s)))

    def test_negative_expectancy_alerts(self):
        s = self._summary(expectancy={"horizon": 20, "cost_bps": 20.0,
                                      "overall": {"n": 12,
                                                  "net_expectancy_pct": -0.4}})
        self.assertTrue(any("negative" in x for x in review_check.alerts(s)))

    def test_contract_degradation_alerts(self):
        s = self._summary(ops={"parse_failure_rate": 40.0, "mismatch_rate": 0.0})
        self.assertTrue(any("parse-failure" in x
                            for x in review_check.alerts(s)))

    def test_override_drift_alerts(self):
        s = self._summary(ops={"parse_failure_rate": 0.0, "mismatch_rate": 30.0})
        self.assertTrue(any("mismatch" in x for x in review_check.alerts(s)))

    def test_journal_issues_alert(self):
        s = self._summary(journals={
            "btc.jsonl": {"entries": 2, "issues": ["hash mismatch at 1"]}})
        self.assertTrue(any("integrity" in x
                            for x in review_check.alerts(s)))

    def test_cli_reports_unreadable_scorecard(self):
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "review.json"
            argv = ["review_check.py",
                    "--scorecard", str(pathlib.Path(td) / "nope.json"),
                    "--json-out", str(out)]
            import contextlib, io
            with mock.patch.object(sys, "argv", argv), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = review_check.main()
            self.assertEqual(rc, 1)
            payload = json.loads(out.read_text())
            self.assertIn("could not read", payload["alerts"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
