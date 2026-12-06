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
             generated: str, as_of: str = "2026-12-04"):
        d = root / "reports" / "all_agents" / name
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps(
            {"symbol": "X", "as_of": as_of, "generated_at": generated}))
        (d / "decision_matrix.json").write_text(json.dumps(
            {"recommendation": rec, "gate": {"passed": passed}}))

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

    def test_malformed_matrix_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            d = root / "reports" / "all_agents" / "bad"
            d.mkdir(parents=True)
            (d / "decision_matrix.json").write_text("{broken")
            out = daily_summary.summarise(root, "")
            self.assertEqual(out["total"], 0)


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
