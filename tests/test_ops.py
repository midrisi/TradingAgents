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


if __name__ == "__main__":
    unittest.main(verbosity=2)
