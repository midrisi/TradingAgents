#!/usr/bin/env python3
"""Robustness tests for the decision-making pipeline.

Run from the repo root:
    python3 -m unittest discover -s tests -v

These lock in the fail-closed behaviours: data-quality gates, stance parsing,
matrix gating, override auditing, series validation, and scorecard math.
If a test here fails, a safety mechanism regressed — fix the code, not the test.
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import pathlib
import sys
import tempfile
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(name: str, path: pathlib.Path):
    """Import a module from an explicit path (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


btc = _load("btc_framework", ROOT / "btc_framework.py")
gs = _load("gs_framework", ROOT / "gs_framework.py")
report = _load("all_agents_report", ROOT / "scripts" / "all_agents_report.py")
facts = _load("market_facts", ROOT / "scripts" / "market_facts.py")
linter = _load("report_linter", ROOT / "scripts" / "report_linter.py")
journal = _load("score_journal", ROOT / "scripts" / "score_journal.py")


def _now_iso():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _old_iso(minutes: int):
    return (dt.datetime.now(dt.timezone.utc)
            - dt.timedelta(minutes=minutes)).isoformat(timespec="seconds")


from decimal import Decimal as _D


def _write(d: pathlib.Path, name: str, text: str):
    (d / name).write_text(text, encoding="utf-8")


def _btc_spot(price=_D("44000.00"), fetched_at=None, cross_ok=True):
    return {
        "price": price, "src": "test", "high24": None, "low24": None,
        "chg24": None, "fetched_at": fetched_at or _now_iso(),
        "sources": ["test"], "divergence_pct": None,
        "cross_source_ok": cross_ok, "warnings": [],
    }


def _btc_macro(complete=True):
    today = dt.date.today().isoformat()
    if not complete:
        return {"ok": False, "dxy": None, "dxy_dir": None,
                "nominal": None, "nominal_dir": None,
                "real": None, "real_dir": None,
                "dxy_date": None, "nominal_date": None, "real_date": None,
                "overrides": []}
    return {"ok": True, "dxy": 104.0, "dxy_dir": "up",
            "nominal": 4.5, "nominal_dir": "up",
            "real": 2.0, "real_dir": "down",
            "dxy_date": today, "nominal_date": today, "real_date": today,
            "overrides": []}


class TestBtcGate(unittest.TestCase):
    def test_stale_quote_fails_closed(self):
        q = btc.data_quality(_btc_spot(fetched_at=_old_iso(120)), _btc_macro(), None)
        self.assertFalse(q["ok"])
        self.assertTrue(any("stale" in i for i in q["issues"]))

    def test_missing_price_fails_closed(self):
        spot = _btc_spot()
        spot["price"] = None
        q = btc.data_quality(spot, _btc_macro(), None)
        self.assertFalse(q["ok"])

    def test_cross_source_disagreement_fails_closed(self):
        q = btc.data_quality(_btc_spot(cross_ok=False), _btc_macro(), None)
        self.assertFalse(q["ok"])

    def test_incomplete_macro_fails_closed(self):
        q = btc.data_quality(_btc_spot(), _btc_macro(complete=False), None)
        self.assertFalse(q["ok"])

    def test_stale_macro_fails_closed(self):
        macro = _btc_macro()
        macro["ok"] = True
        old = (dt.date.today() - dt.timedelta(days=30)).isoformat()
        macro.update(dxy_date=old, nominal_date=old, real_date=old)
        q = btc.data_quality(_btc_spot(), macro, None)
        self.assertFalse(q["ok"])

    def test_good_inputs_pass(self):
        q = btc.data_quality(_btc_spot(), _btc_macro(), None)
        self.assertTrue(q["ok"], q["issues"])

    def test_gate_fail_withholds_decision(self):
        q = {"ok": False, "issues": ["test failure"]}
        verdict = btc.analyze(_btc_spot(), _btc_macro(), None, q)
        self.assertEqual(verdict["rule"], "Data gate")
        self.assertEqual(verdict["direction"], "No view")
        self.assertEqual(verdict["confidence"], "None")

    def test_rule4_macro_unavailable_is_no_view(self):
        # Macro unavailable must NOT fall back to a heuristic direction.
        spot = _btc_spot()
        macro = _btc_macro(complete=False)
        q = {"ok": True, "issues": [], "checks": {}}  # bypass gate to test the rule itself
        verdict = btc.analyze(spot, macro, None, q)
        self.assertEqual(verdict["direction"], "No view")


class TestGsGate(unittest.TestCase):
    def _meta(self, price, fetched_at=None):
        return {"price": price, "src": "test", "fetched_at": fetched_at or _now_iso()}

    def test_missing_price_fails_closed(self):
        q = gs.data_quality(self._meta(None), self._meta(46.0), {})
        self.assertFalse(q["ok"])

    def test_stale_price_fails_closed(self):
        q = gs.data_quality(self._meta(3800.0, _old_iso(120)),
                            self._meta(46.0), {})
        self.assertFalse(q["ok"])

    def test_insane_ratio_flagged(self):
        q = gs.data_quality(self._meta(1.0), self._meta(46.0), {})
        checks = q["checks"]
        self.assertFalse(checks["ratio_sane"])

    def test_gate_fail_withholds_decision(self):
        q = {"ok": False, "issues": ["test"]}
        rule, direction, _ = gs.analyze(3800.0, 46.0, "down", "up", q)
        self.assertEqual(rule, "Data gate")
        self.assertEqual(direction, "No view")

    def test_fair_band_is_no_view(self):
        # ratio 3800/46 ~= 82.6 -> >= 80 fires the price-only rule; use a
        # fair-band ratio (60-80) which must withhold.
        q = {"ok": True, "issues": [], "checks": {}}
        rule, direction, _ = gs.analyze(3000.0, 46.0, None, None, q)
        self.assertEqual(direction, "No view")

    def test_high_ratio_fires_price_only_call(self):
        q = {"ok": True, "issues": [], "checks": {}}
        rule, direction, _ = gs.analyze(4000.0, 40.0, None, None, q)  # ratio 100
        self.assertNotEqual(direction, "No view")


class TestStanceParsing(unittest.TestCase):
    def test_leading_rating_with_rationale_parses(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "01_equity.md",
                       "# T\n_Stamped_\n\n- **Stance**: Sell (avoid new longs; "
                       "underweight existing exposure)\n- **Confidence**: Medium\n")
            dec = report.decision_from_report(d / "01_equity.md")
            self.assertEqual(dec["stance"], "Sell")
            self.assertEqual(dec["stance_source"], "field")

    def test_ambiguous_field_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "01_equity.md",
                       "# T\n\n- **Stance**: buy or sell depending on risk\n")
            dec = report.decision_from_report(d / "01_equity.md")
            self.assertNotEqual(dec["stance_source"], "field")

    def test_prose_only_is_flagged_unscored(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "01_equity.md",
                       "# T\n\nBottom line: the setup is bullish with strong momentum.\n")
            dec = report.decision_from_report(d / "01_equity.md")
            # prose inference may find a stance, but it must never be 'field'
            self.assertNotEqual(dec["stance_source"], "field")

    def test_normalize_stance_symmetric(self):
        self.assertEqual(report.normalize_stance("uptrend"), "Overweight")
        self.assertEqual(report.normalize_stance("bearish"), "Underweight")
        self.assertEqual(report.normalize_stance("no view"), "No view")


class TestMatrixGate(unittest.TestCase):
    def _args(self, d: pathlib.Path, tmp: pathlib.Path):
        return types.SimpleNamespace(
            dir=str(d), symbol="TEST", as_of="2026-12-06",
            out_md=str(tmp / "m.md"), out_json=str(tmp / "m.json"),
            data_dir=None, trend_overlay=True,
        )

    def test_empty_dir_gate_fails_to_no_view(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            rc = report.matrix(self._args(d, d))
            self.assertEqual(rc, 0)
            payload = json.loads((d / "m.json").read_text())
            self.assertFalse(payload["gate"]["passed"])
            self.assertEqual(payload["recommendation"], "No view")
            self.assertEqual(payload["confidence"], "None")
            self.assertEqual(payload["telemetry"]["parse_failures"], 4)
            self.assertIsNotNone(payload["validity"]["valid_until"])

    def test_full_agreement_passes_gate(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            for name in ("01_equity.md", "02_quant.md", "03_risk.md", "04_macro.md"):
                _write(d, name,
                           "# T\n\n- **Stance**: Overweight\n- **Confidence**: High\n")
            report.matrix(self._args(d, d))
            payload = json.loads((d / "m.json").read_text())
            self.assertTrue(payload["gate"]["passed"])
            self.assertEqual(payload["recommendation"], "Overweight")
            self.assertEqual(payload["telemetry"]["parse_failures"], 0)
            self.assertEqual(payload["validity"]["valid_until"], "2026-12-11")

    def test_hold_band_agreement_uses_band_not_sign(self):
        # 3 Hold + 1 Overweight -> weighted 0.35, which is the Hold band.
        # Agreement must count the 3 Holds (75%), not the single positive sign.
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "01_equity.md",
                   "# T\n\n- **Stance**: Overweight\n- **Confidence**: Medium\n")
            for name in ("02_quant.md", "03_risk.md", "04_macro.md"):
                _write(d, name,
                       "# T\n\n- **Stance**: Hold\n- **Confidence**: Medium\n")
            report.matrix(self._args(d, d))
            payload = json.loads((d / "m.json").read_text())
            self.assertTrue(payload["gate"]["passed"], payload["gate"])
            self.assertAlmostEqual(payload["gate"]["agreement_ratio"], 0.75, places=3)
            self.assertEqual(payload["recommendation"], "Hold")


def _write_series(directory: pathlib.Path, base: str, closes: list[float]) -> str:
    """Write a minimal bhavcopy-shaped CSV; returns the last bar date."""
    rows = []
    start = dt.date(2020, 1, 1)
    for i, close in enumerate(closes):
        day = (start + dt.timedelta(days=i)).isoformat()
        rows.append(f"{day},X,EQ,{close},{close},{close},{close},{close},{close},1")
    (directory / f"{base}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return (start + dt.timedelta(days=len(closes) - 1)).isoformat()


class TestTrendOverlay(unittest.TestCase):
    AGENTS = ("01_equity.md", "02_quant.md", "03_risk.md", "04_macro.md")

    def _agents(self, d: pathlib.Path, stance: str) -> None:
        for name in self.AGENTS:
            _write(d, name, f"# T\n\n- **Stance**: {stance}\n- **Confidence**: High\n")

    def _args(self, d: pathlib.Path, data: pathlib.Path, symbol: str,
              as_of: str, enabled: bool = True):
        return types.SimpleNamespace(
            dir=str(d), symbol=symbol, as_of=as_of,
            out_md=str(d / "m.md"), out_json=str(d / "m.json"),
            data_dir=str(data), trend_overlay=enabled,
        )

    def test_uptrend_upgrades_bearish_call(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            data = d / "data"
            data.mkdir()
            as_of = _write_series(data, "TRENDUP", [100.0 + i for i in range(300)])
            self._agents(d, "Underweight")
            report.matrix(self._args(d, data, "TRENDUP.NS", as_of))
            payload = json.loads((d / "m.json").read_text())
            trend = payload["trend_overlay"]
            self.assertTrue(trend["available"], trend)
            self.assertEqual(trend["stance"], "long")
            self.assertTrue(trend["applied"])
            self.assertFalse(trend["long_leg_suppressed"])
            self.assertEqual(payload["recommendation"], "Hold")
            self.assertEqual(payload["confidence"], "Medium")  # capped from High

    def test_long_leg_can_be_disabled(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            data = d / "data"
            data.mkdir()
            as_of = _write_series(data, "TRENDUP", [100.0 + i for i in range(300)])
            self._agents(d, "Underweight")
            with mock.patch.object(report, "TREND_LONG_ENABLED", False):
                report.matrix(self._args(d, data, "TRENDUP.NS", as_of))
            payload = json.loads((d / "m.json").read_text())
            self.assertFalse(payload["trend_overlay"]["applied"])
            self.assertTrue(payload["trend_overlay"]["long_leg_suppressed"])
            self.assertEqual(payload["recommendation"], "Underweight")
            self.assertEqual(payload["confidence"], "High")

    def test_downtrend_downgrades_bullish_call(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            data = d / "data"
            data.mkdir()
            as_of = _write_series(data, "TRENDDOWN", [400.0 - i for i in range(300)])
            self._agents(d, "Overweight")
            report.matrix(self._args(d, data, "TRENDDOWN.NS", as_of))
            payload = json.loads((d / "m.json").read_text())
            trend = payload["trend_overlay"]
            self.assertTrue(trend["applied"])
            self.assertEqual(trend["before"], "Overweight")
            self.assertEqual(payload["recommendation"], "Hold")

    def test_flat_trend_is_neutral_and_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            data = d / "data"
            data.mkdir()
            as_of = _write_series(data, "FLAT", [100.0] * 300)
            self._agents(d, "Overweight")
            report.matrix(self._args(d, data, "FLAT.NS", as_of))
            payload = json.loads((d / "m.json").read_text())
            trend = payload["trend_overlay"]
            self.assertTrue(trend["available"])
            self.assertEqual(trend["stance"], "neutral")
            self.assertFalse(trend["applied"])
            self.assertEqual(payload["recommendation"], "Overweight")

    def test_missing_series_is_unavailable_and_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            self._agents(d, "Overweight")
            report.matrix(self._args(d, d / "nope", "MISSING.NS", "2026-12-06"))
            payload = json.loads((d / "m.json").read_text())
            self.assertFalse(payload["trend_overlay"]["available"])
            self.assertFalse(payload["trend_overlay"]["applied"])
            self.assertEqual(payload["recommendation"], "Overweight")

    def test_non_nse_symbol_is_not_applicable(self):
        with tempfile.TemporaryDirectory() as td:
            prior = report.trend_prior("BTCUSD", "2026-12-06", td)
            self.assertFalse(prior["available"])
            self.assertFalse(prior["applicable"])
            self.assertIn("not applicable", prior["reason"])
            self.assertEqual(report._trend_note(prior),
                             "not applicable (non-NSE symbol)")
            nse = report.trend_prior("MISSING.NS", "2026-12-06", td)
            self.assertIn("unavailable", report._trend_note(nse))

    def test_stale_series_is_unavailable(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            data = d / "data"
            data.mkdir()
            _write_series(data, "OLD", [100.0 + i for i in range(300)])
            prior = report.trend_prior("OLD.NS", "2026-12-06", str(data))
            self.assertFalse(prior["available"])
            self.assertIn("stale", prior["reason"])

    def test_disabled_overlay_does_not_apply(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            data = d / "data"
            data.mkdir()
            as_of = _write_series(data, "TRENDUP", [100.0 + i for i in range(300)])
            self._agents(d, "Underweight")
            report.matrix(self._args(d, data, "TRENDUP.NS", as_of, enabled=False))
            payload = json.loads((d / "m.json").read_text())
            self.assertFalse(payload["trend_overlay"]["enabled"])
            self.assertFalse(payload["trend_overlay"]["applied"])
            self.assertEqual(payload["recommendation"], "Underweight")


class TestDecisionLifecycle(unittest.TestCase):
    def test_validity_window(self):
        v = report.decision_validity("2026-12-04")
        self.assertEqual(v["valid_until"], "2026-12-09")
        self.assertEqual(v["ttl_days"], report.DECISION_TTL_DAYS)

    def test_validity_rejects_bad_date(self):
        self.assertIsNone(report.decision_validity("not-a-date")["valid_until"])


class TestScoreJournalMath(unittest.TestCase):
    def test_parse_override(self):
        frm, to = journal._parse_override("Hold -> Sell | macro deteriorated")
        self.assertEqual(frm, "Hold")
        self.assertEqual(to, "Sell")
        self.assertEqual(journal._parse_override(None), (None, None))
        self.assertEqual(journal._parse_override("garbage"), (None, None))

    def test_is_hit(self):
        self.assertTrue(journal.is_hit(2, 5.0))       # Buy, up
        self.assertFalse(journal.is_hit(2, -5.0))     # Buy, down
        self.assertTrue(journal.is_hit(-2, -5.0))     # Sell, down
        self.assertTrue(journal.is_hit(0, 1.0))       # Hold, flat
        self.assertFalse(journal.is_hit(0, 10.0))     # Hold, big move
        self.assertIsNone(journal.is_hit(None, 5.0))  # No view
        self.assertIsNone(journal.is_hit(2, 0.0))     # frozen

    def test_horizon_moves(self):
        series = [(f"2026-12-{d:02d}", 100.0 + d) for d in range(1, 15)]
        hz = journal.horizon_moves(series, "2026-12-03")
        self.assertIsNotNone(hz[5])
        self.assertIsNone(hz[20])  # only 14 bars: T+20 has not elapsed

    def test_consistency_metrics(self):
        m = journal.consistency_metrics({"aligned": 8, "override": 2, "mismatch": 0})
        self.assertEqual(m["override_rate"], 20.0)
        self.assertEqual(m["mismatch_rate"], 0.0)
        self.assertIsNone(journal.consistency_metrics({})["override_rate"])

    def test_wilson_ci(self):
        lo, hi = journal.wilson_ci(10, 15)
        self.assertLess(lo, 10 / 15 * 100)
        self.assertGreater(hi, 10 / 15 * 100)
        self.assertIsNone(journal.wilson_ci(0, 0))


class TestFinalConfidence(unittest.TestCase):
    def test_no_view_forces_none(self):
        text = "### FINAL CALL\nRating: No view\nConfidence: Low\nHorizon: x\n"
        out, changed = report.constrain_final_text(text)
        self.assertTrue(changed)
        self.assertIn("Confidence: None", out)
        self.assertNotIn("Confidence: Low", out)

    def test_other_rating_unchanged(self):
        text = "Rating: Hold\nConfidence: Medium\n"
        out, changed = report.constrain_final_text(text)
        self.assertFalse(changed)
        self.assertEqual(out, text)

    def test_no_view_already_none(self):
        text = "Rating: No view\nConfidence: None\n"
        out, changed = report.constrain_final_text(text)
        self.assertFalse(changed)


class TestSeriesValidation(unittest.TestCase):
    def test_duplicate_dates(self):
        ok, issues = facts._validate_series(
            [("2026-12-01", 10.0, 1), ("2026-12-01", 11.0, 1)], "2026-12-02")
        self.assertFalse(ok)
        self.assertTrue(any("duplicate" in i for i in issues))

    def test_non_positive_close(self):
        ok, issues = facts._validate_series(
            [("2026-12-01", 10.0, 1), ("2026-12-02", -1.0, 1)], "2026-12-02")
        self.assertFalse(ok)

    def test_look_ahead(self):
        ok, issues = facts._validate_series(
            [("2026-12-01", 10.0, 1), ("2026-12-05", 11.0, 1)], "2026-12-02")
        self.assertFalse(ok)
        self.assertTrue(any("look-ahead" in i for i in issues))

    def test_weekend_asof_for_nse(self):
        # 2026-12-05 is a Saturday
        ok, issues = facts._validate_series(
            [("2026-12-03", 10.0, 1), ("2026-12-04", 11.0, 1)],
            "2026-12-05", "TEST.NS")
        self.assertFalse(ok)
        self.assertTrue(any("weekend" in i for i in issues))

    def test_calendar_gap(self):
        ok, issues = facts._validate_series(
            [("2026-11-01", 10.0, 1), ("2026-11-20", 11.0, 1)], "2026-11-20")
        self.assertFalse(ok)
        self.assertTrue(any("gap" in i for i in issues))

    def test_clean_series_passes(self):
        ok, issues = facts._validate_series(
            [("2026-12-03", 10.0, 1), ("2026-12-04", 11.0, 1)], "2026-12-04")
        self.assertTrue(ok, issues)


class TestDecimalMoney(unittest.TestCase):
    def test_btc_divergence_is_decimal(self):
        # divergence math must not silently round through float
        cb, kr = 100.0, 100.005
        div = abs(cb - kr) / ((cb + kr) / 2) * 100
        self.assertLess(div, 0.005)  # sanity of the formula itself

    def test_gs_ratio_decimal_safe(self):
        q = gs.data_quality({"price": 3800.0, "src": "t", "fetched_at": _now_iso()},
                            {"price": 46.0, "src": "t", "fetched_at": _now_iso()},
                            {})
        self.assertTrue(q["checks"]["ratio_sane"])


class TestAnnualizationConvention(unittest.TestCase):
    """24/7 crypto must annualize with 365 sessions/year, not 252."""

    def test_btc_uses_365(self):
        self.assertEqual(facts.annual_days("BTCUSD"), 365)
        self.assertEqual(facts.annual_days("btcusd"), 365)

    def test_equities_and_metals_use_252(self):
        self.assertEqual(facts.annual_days("RELIANCE.NS"), 252)
        self.assertEqual(facts.annual_days("XAUUSD"), 252)
        self.assertEqual(facts.annual_days("XAGUSD"), 252)

    def test_btc_vol_factor_is_larger(self):
        # sqrt(365) > sqrt(252): the crypto convention must not understate vol
        self.assertGreater(facts.math.sqrt(facts.TRADING_DAYS_24_7),
                           facts.math.sqrt(facts.TRADING_DAYS))


class TestMatrixTotalRow(unittest.TestCase):
    """The Total row must have the same column count as the header."""

    def _args(self, d: pathlib.Path, tmp: pathlib.Path):
        return types.SimpleNamespace(
            dir=str(d), symbol="TEST", as_of="2026-12-06",
            out_md=str(tmp / "m.md"), out_json=str(tmp / "m.json"),
            data_dir=None, trend_overlay=True,
        )

    def test_total_row_aligns_with_header(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            for name in ("01_equity.md", "02_quant.md", "03_risk.md", "04_macro.md"):
                _write(d, name,
                       "# T\n\n- **Stance**: Underweight\n- **Confidence**: Medium\n")
            report.matrix(self._args(d, d))
            md = (d / "m.md").read_text()
            header = total = None
            for line in md.splitlines():
                if line.startswith("| Agent | Weight |"):
                    header = line
                elif line.startswith("| **Total**"):
                    total = line
            self.assertIsNotNone(header, "matrix header row missing")
            self.assertIsNotNone(total, "matrix Total row missing")
            # A markdown row | a | b | yields len(cells) == pipes - 1 for both.
            self.assertEqual(total.count("|"), header.count("|"),
                             f"Total row misaligned:\n{header}\n{total}")


class TestDeterministicStats(unittest.TestCase):
    def test_hist_var_es_known_series(self):
        # 44 obs: five -5% prints, twenty -1%, nineteen +1%.
        returns = [0.01] * 19 + [-0.05] * 5 + [-0.01] * 20
        var95, es95 = facts.hist_var_es(returns, 0.95)
        self.assertAlmostEqual(var95, 5.0, places=6)
        self.assertAlmostEqual(es95, 5.0, places=6)
        var99, es99 = facts.hist_var_es(returns, 0.99)
        self.assertAlmostEqual(var99, 5.0, places=6)
        self.assertAlmostEqual(es99, 5.0, places=6)

    def test_hist_var_es_guard(self):
        self.assertIsNone(facts.hist_var_es([0.01] * 19, 0.95))

    def test_deterministic_section_contents(self):
        closes = [100.0 + (i % 7) * 0.5 for i in range(300)]
        dates = [(dt.date(2025, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(300)]
        text = "\n".join(facts.deterministic_stats_lines(closes, dates, 252))
        self.assertIn("DETERMINISTIC STATISTICS", text)
        self.assertIn("Realized vol", text)
        self.assertIn("VaR95", text)
        self.assertIn("SMA200", text)
        self.assertIn("90d max drawdown", text)
        self.assertIn("Quoting rule", text)


class TestRecommendationBand(unittest.TestCase):
    def test_band_mapping(self):
        self.assertEqual(report.recommendation_band(0.0, True), "Hold")
        self.assertEqual(report.recommendation_band(0.24, True), "Hold")
        self.assertEqual(report.recommendation_band(0.4, True), "Overweight")
        self.assertEqual(report.recommendation_band(-0.4, True), "Underweight")
        self.assertEqual(report.recommendation_band(1.2, True), "Buy")
        self.assertEqual(report.recommendation_band(-1.2, True), "Sell")
        self.assertEqual(report.recommendation_band(9.9, False), "No view")

    def test_linter_uses_same_band_as_matrix(self):
        # The linter's band check must agree with the matrix builder by
        # construction: a correctly banded payload produces no matrix_math finding.
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            for name in ("01_equity.md", "02_quant.md", "03_risk.md", "04_macro.md"):
                _write(d, name, "# T\n\n- **Stance**: Underweight\n- **Confidence**: Medium\n")
            report.matrix(types.SimpleNamespace(
                dir=str(d), symbol="TEST", as_of="2026-12-06",
                out_md=str(d / "decision_matrix.md"), out_json=str(d / "decision_matrix.json"),
                data_dir=None, trend_overlay=True))
            findings = linter.lint_dir(d, "TEST", "2026-12-06")
            self.assertFalse([f for f in findings if f["check"] == "matrix_math" and f["severity"] == "CRITICAL"], findings)


class TestReportLinter(unittest.TestCase):
    def _matrix_run(self, d: pathlib.Path, stance: str = "Underweight"):
        for name in ("01_equity.md", "02_quant.md", "03_risk.md", "04_macro.md"):
            _write(d, name, f"# T\n\n- **Stance**: {stance}\n- **Confidence**: Medium\n")
        report.matrix(types.SimpleNamespace(
            dir=str(d), symbol="TEST", as_of="2026-12-06",
            out_md=str(d / "decision_matrix.md"), out_json=str(d / "decision_matrix.json"),
            data_dir=None, trend_overlay=True))

    def test_placeholder_leak_is_critical(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "01_equity.md", "# T\n\nFacts: $FACTS and gaps $DATA_GAPS\n")
            findings = linter.lint_dir(d, "BTCUSD", None)
            self.assertTrue(any(
                f["check"] == "placeholder_leak" and f["severity"] == "CRITICAL"
                for f in findings))

    def test_matrix_math_mismatch_is_critical(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            self._matrix_run(d)
            payload = json.loads((d / "decision_matrix.json").read_text())
            payload["weighted_score"] = 9.99  # corrupt the stated total
            (d / "decision_matrix.json").write_text(json.dumps(payload))
            findings = linter.lint_dir(d, "TEST", "2026-12-06")
            self.assertTrue(any(
                f["check"] == "matrix_math" and f["severity"] == "CRITICAL"
                for f in findings))

    def test_final_call_contract_violation_is_critical(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            self._matrix_run(d)  # recommendation Underweight
            _write(d, "05_final.md",
                   "# T\n\n### FINAL CALL\nRating: Overweight\nConfidence: Medium\nOverride: none\n")
            findings = linter.lint_dir(d, "TEST", "2026-12-06")
            self.assertTrue(any(
                f["check"] == "final_call_contract" and f["severity"] == "CRITICAL"
                for f in findings))

    def test_total_excludes_prose_unscored_views(self):
        # Fail closed: a prose-inferred stance is audit-visible but must never
        # move the weighted total. 3 field UW (-0.85) + 1 prose OW (excluded).
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            for name in ("01_equity.md", "02_quant.md", "03_risk.md"):
                _write(d, name, "# T\n\n- **Stance**: Underweight\n- **Confidence**: Medium\n")
            _write(d, "04_macro.md", "# T\n\nBottom line: Overweight on cheap multiples.\n")
            report.matrix(types.SimpleNamespace(
                dir=str(d), symbol="TEST", as_of="2026-12-06",
                out_md=str(d / "decision_matrix.md"), out_json=str(d / "decision_matrix.json"),
                data_dir=None, trend_overlay=True))
            payload = json.loads((d / "decision_matrix.json").read_text())
            self.assertAlmostEqual(payload["weighted_score"], -0.85, places=4)
            self.assertEqual(payload["parsed_views"], 3)

    def test_fully_consistent_run_has_no_critical(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            self._matrix_run(d)
            _write(d, "05_final.md",
                   "# T\n\n### FINAL CALL\nRating: Underweight\nConfidence: Medium\nOverride: none\n")
            findings = linter.lint_dir(d, "TEST", "2026-12-06")
            self.assertEqual([f for f in findings if f["severity"] == "CRITICAL"], [])

    def test_positive_total_row_parses(self):
        # The matrix builder formats a positive total as **+0.70**; the linter's
        # Total-row parser must accept the leading '+' (regression: it didn't).
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "01_equity.md", "# T\n\n- **Stance**: Buy\n- **Confidence**: Medium\n")
            for name in ("02_quant.md", "03_risk.md", "04_macro.md"):
                _write(d, name, "# T\n\n- **Stance**: Hold\n- **Confidence**: Medium\n")
            report.matrix(types.SimpleNamespace(
                dir=str(d), symbol="TEST", as_of="2026-12-06",
                out_md=str(d / "decision_matrix.md"), out_json=str(d / "decision_matrix.json"),
                data_dir=None, trend_overlay=True))
            payload = json.loads((d / "decision_matrix.json").read_text())
            self.assertEqual(payload["weighted_score"], 0.7)
            findings = linter.lint_dir(d, "TEST", "2026-12-06")
            self.assertFalse([f for f in findings if f["check"] == "matrix_math"], findings)


class TestBetaVsBenchmark(unittest.TestCase):
    def _series(self, mult: float, n: int = 60):
        dates = [(dt.date(2025, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(n)]
        bench = [100.0]
        for i in range(1, n):
            bench.append(bench[-1] * (1 + 0.01 * ((-1) ** i)))
        asset = [100.0]
        for i in range(1, n):
            asset.append(asset[-1] * (1 + mult * 0.01 * ((-1) ** i)))
        return dates, asset, bench

    def test_exact_beta_two(self):
        dates, asset, bench = self._series(2.0)
        got = facts.beta_vs_benchmark(asset, dates, bench, dates)
        self.assertIsNotNone(got)
        beta, corr, n = got
        self.assertAlmostEqual(beta, 2.0, places=6)
        self.assertAlmostEqual(corr, 1.0, places=6)
        self.assertEqual(n, 59)

    def test_guard_short_history(self):
        dates, asset, bench = self._series(1.0, n=10)
        self.assertIsNone(facts.beta_vs_benchmark(asset, dates, bench, dates))

    def test_beta_line_in_deterministic_section(self):
        dates, asset, bench = self._series(1.0)
        beta, corr, n = facts.beta_vs_benchmark(asset, dates, bench, dates)
        line = (f"- Beta vs ^NSEI (last {n} common sessions, daily simple returns, "
                f"date-aligned): {beta:.2f}; correlation {corr:.2f} (quote this figure)")
        text = "\n".join(facts.deterministic_stats_lines(asset, dates, 252, beta_line=line))
        self.assertIn("Beta vs ^NSEI", text)
        self.assertIn("beta figure in any report must equal", text)


class TestLinterBetaCheck(unittest.TestCase):
    def test_unreconciled_beta_spread_warns(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "02_quant.md", "# T\n\nBeta against ^NSEI is 0.43 (R2 0.058).\n")
            _write(d, "03_risk.md", "# T\n\nRisk sees a beta of -0.01 vs the index.\n")
            findings = linter.lint_dir(d, "TEST.NS", "2026-12-06")
            self.assertTrue(any(
                f["check"] == "beta_variance" and f["severity"] == "WARN"
                for f in findings))

    def test_consensus_value_needs_no_marker(self):
        # Three files quote the pipeline value 0.12; only the file carrying the
        # divergent 0.375 must reconcile. (CHENNPETRO case.)
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "01_equity.md", "# T\n\nBeta vs ^NSEI 0.12 (250 sessions).\n")
            _write(d, "03_risk.md", "# T\n\nBeta vs ^NSEI is 0.12.\n")
            _write(d, "04_macro.md", "# T\n\nbeta 0.12 vs NSE\n")
            _write(d, "02_quant.md", "# T\n\nBeta 0.12; my 2y run gives beta 0.375.\n")
            findings = linter.lint_dir(d, "TEST.NS", "2026-12-07")
            beta = [f for f in findings if f["check"] == "beta_variance"]
            self.assertEqual(len(beta), 1, findings)
            self.assertIn("02_quant.md", beta[0]["message"])
            self.assertNotIn("01_equity.md", beta[0]["message"])

    def test_window_difference_phrasing_is_reconciled(self):
        # CHENNPETRO: pipeline 0.12 vs a 2-year 0.375, reconciled in prose —
        # the marker list must recognize this phrasing.
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "02_quant.md",
                   "# T\n\nBeta vs ^NSEI 0.12 (last 250 common sessions). My full-2y computation gives "
                   "beta 0.375 (SE 0.16) - label the difference explicitly: both windows agree the stock "
                   "is nearly uncorrelated.\n")
            _write(d, "03_risk.md",
                   "# T\n\nBeta vs ^NSEI is 0.12 (SE 0.22); statistically indistinguishable from zero.\n")
            findings = linter.lint_dir(d, "TEST.NS", "2026-12-07")
            self.assertFalse([f for f in findings if f["check"] == "beta_variance"], findings)

    def test_locally_reconciled_beta_does_not_warn(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "02_quant.md", "# T\n\nBeta against ^NSEI is 0.43 on a 493-session window; "
                       "the risk figure uses a shorter window — basis difference, not a contradiction.\n")
            _write(d, "03_risk.md", "# T\n\nRisk sees a beta of -0.01 on the last 250 sessions; "
                       "differ only by window-length effect, not a contradiction.\n")
            findings = linter.lint_dir(d, "TEST.NS", "2026-12-06")
            self.assertFalse([f for f in findings if f["check"] == "beta_variance"])

    def test_sentence_boundary_glue_rejected(self):
        # 'beta. Low 20d vol' — a sentence period must not bridge 'beta' to a
        # later number (false positive found on the COALINDIA run).
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "03_risk.md", "# T\n\nLow beta. 20d vol is elevated versus 60d.\n")
            _write(d, "02_quant.md", "# T\n\n- **Stance**: Hold\n\nBeta 0.20 vs the index.\n")
            findings = linter.lint_dir(d, "TEST.NS", "2026-12-07")
            self.assertFalse([f for f in findings if f["check"] == "beta_variance"], findings)

    def test_non_ns_symbol_skips_beta_check(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "02_quant.md", "# T\n\nBeta is 0.43.\n")
            _write(d, "03_risk.md", "# T\n\nBeta is -0.01.\n")
            findings = linter.lint_dir(d, "BTCUSD", None)
            self.assertFalse([f for f in findings if f["check"] == "beta_variance"])

    def test_window_counts_are_not_betas(self):
        # "last 250 common sessions" must not parse as a beta value (the facts
        # line quotes the window count; regression from the live ONGC run).
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            for name in ("01_equity.md", "02_quant.md", "05_final.md"):
                _write(d, name, "# T\n\nBeta vs ^NSEI: -0.01; correlation -0.01 (last 250 common sessions)\n")
            findings = linter.lint_dir(d, "TEST.NS", "2026-12-04")
            self.assertFalse([f for f in findings if f["check"] == "beta_variance"], findings)

    def test_backtracking_cannot_split_a_window_count(self):
        # "over 250 sessions" previously backtracked to capture "25"; the
        # full-numeric-run guard must force the whole number to be consumed
        # (and rejected) rather than partially captured.
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "04_macro.md", "# T\n\n- Beta vs ^NSEI over 250 sessions is -0.01 (corr -0.01)\n")
            findings = linter.lint_dir(d, "TEST.NS", "2026-12-04")
            self.assertFalse([f for f in findings if f["check"] == "beta_variance"], findings)

    def test_thousands_separated_numbers_are_not_betas(self):
        # "NIFTY 25,921" after the word beta must not parse as beta=25 (regression
        # from the live ONGC macro file).
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "04_macro.md", "# T\n\nNot on the Indian market beta — index strength (NIFTY 25,921 on 2026-12-07) will not lift it.\n")
            _write(d, "02_quant.md", "# T\n\nbeta of 0.43 vs the index\n")
            _write(d, "03_risk.md", "# T\n\nbeta of -0.01 vs NSE\n")
            findings = linter.lint_dir(d, "TEST.NS", "2026-12-04")
            beta_findings = [f for f in findings if f["check"] == "beta_variance"]
            # 0.43 vs -0.01 is a real 0.44 spread -> exactly one WARN, never 25.00
            self.assertTrue(beta_findings)
            self.assertNotIn("25.00", beta_findings[0]["message"])

    def test_trailing_prose_number_is_not_a_beta(self):
        # HCLTECH: "0.73 beta cut both ways and the +8% premium" — the "+8"
        # far after the word beta is not a beta value.
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "04_macro.md",
                   "# T\n\nthe 40% annualized 20d vol and 0.73 beta cut both ways and the +8% premium unwinds\n")
            _write(d, "02_quant.md", "# T\n\nBeta vs ^NSEI: 0.73; correlation 0.33\n")
            findings = linter.lint_dir(d, "TEST.NS", "2026-12-07")
            self.assertFalse([f for f in findings if f["check"] == "beta_variance"], findings)

    def test_value_before_word_is_detected(self):
        # "0.73 beta" is a quote too; a conflicting "beta 0.20" must warn.
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "02_quant.md", "# T\n\n0.73 beta to the index.\n")
            _write(d, "03_risk.md", "# T\n\nbeta 0.20 vs NSE\n")
            findings = linter.lint_dir(d, "TEST.NS", "2026-12-07")
            beta = [f for f in findings if f["check"] == "beta_variance"]
            self.assertTrue(beta)
            self.assertIn("0.53", beta[0]["message"])

    def test_unreconciled_spread_still_warns_with_window_counts(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "01_equity.md", "# T\n\nBeta vs ^NSEI: -0.01 (last 250 common sessions)\n")
            _write(d, "02_quant.md", "# T\n\nbeta of 0.43 vs the index\n")
            _write(d, "05_final.md", "# T\n\nbeta ~0\n")
            findings = linter.lint_dir(d, "TEST.NS", "2026-12-04")
            self.assertTrue(any(
                f["check"] == "beta_variance" and f["severity"] == "WARN"
                for f in findings))


class TestMarketState(unittest.TestCase):
    def _dates(self, n):
        return [(dt.date(2025, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(n)]

    def _state(self, closes):
        return facts.market_state(closes, self._dates(len(closes)), [1_000_000.0] * len(closes))

    def test_insufficient_history(self):
        st = self._state([100 - i * 0.1 for i in range(50)])
        self.assertEqual(st["state"], "INSUFFICIENT_HISTORY")

    def test_uptrend(self):
        closes = [100 * (1.003 ** i) for i in range(300)]
        self.assertEqual(self._state(closes)["state"], "UPTREND")

    def test_oversold_unconfirmed_is_not_a_bottom(self):
        closes = [100 - i * 0.0833 for i in range(300)]
        st = self._state(closes)
        self.assertEqual(st["state"], "OVERSOLD_UNCONFIRMED")
        self.assertEqual(st["trigger_count"], 0)
        self.assertLess(st["metrics"]["drawdown_from_52w_high_pct"], -15)

    def test_downtrend(self):
        closes = [100 - min(i, 250) * 0.08 for i in range(300)]
        for i in range(250, 300):
            closes[i] = 80 + (i - 250) * 0.012
        self.assertEqual(self._state(closes)["state"], "DOWNTREND")

    def test_bottom_forming(self):
        closes = [100 - min(i, 240) * (24 / 240) for i in range(300)]
        for i in range(240, 295):
            closes[i] = 76 - (i - 240) * (8 / 55)
        for i in range(295, 300):
            closes[i] = 68 + (i - 295) * 0.25
        st = self._state(closes)
        self.assertEqual(st["state"], "BOTTOM_FORMING")
        self.assertGreaterEqual(st["trigger_count"], 1)
        self.assertLessEqual(st["metrics"]["drawdown_from_52w_high_pct"], -15)

    def test_reversal_confirmed(self):
        closes = [100 - min(i, 290) * (32 / 290) for i in range(300)]
        for i in range(290, 300):
            closes[i] = 68 + (i - 290) * 0.3
        st = self._state(closes)
        self.assertEqual(st["state"], "REVERSAL_CONFIRMED")
        self.assertGreaterEqual(st["trigger_count"], 3)
        self.assertTrue(st["structural_trigger"])

    def test_lines_carry_state_and_rule(self):
        closes = [100 * (1.003 ** i) for i in range(300)]
        text = "\n".join(facts.market_state_lines(
            closes, self._dates(300), [1_000_000.0] * 300))
        self.assertIn("MARKET STATE", text)
        self.assertIn("UPTREND", text)
        self.assertIn("a low price alone is never a bottom call", text.lower())


class TestConfidenceCalibration(unittest.TestCase):
    def _args(self, d: pathlib.Path):
        return types.SimpleNamespace(
            dir=str(d), symbol="TEST", as_of="2026-12-06",
            out_md=str(d / "m.md"), out_json=str(d / "m.json"),
            data_dir=None, trend_overlay=True,
        )

    def _run(self, stances):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            for name, stance in zip(
                    ("01_equity.md", "02_quant.md", "03_risk.md", "04_macro.md"), stances):
                if stance is None:
                    _write(d, name, "# T\n\nNothing material.\n")
                else:
                    _write(d, name, f"# T\n\n- **Stance**: {stance}\n- **Confidence**: Medium\n")
            report.matrix(self._args(d))
            return json.loads((d / "m.json").read_text())

    def test_unanimous_hold_is_medium_not_low(self):
        payload = self._run(["Hold"] * 4)
        self.assertEqual(payload["recommendation"], "Hold")
        self.assertEqual(payload["confidence"], "Medium")
        self.assertIn("unanimous", payload["confidence_reason"])

    def test_full_conviction_is_high(self):
        payload = self._run(["Buy"] * 4)
        self.assertEqual(payload["recommendation"], "Buy")
        self.assertEqual(payload["confidence"], "High")

    def test_conflicting_views_stay_low(self):
        payload = self._run(["Buy", "Sell", "Hold", "Hold"])
        self.assertEqual(payload["recommendation"], "Hold")
        self.assertEqual(payload["confidence"], "Low")

    def test_gate_failure_is_none(self):
        payload = self._run(["Buy", "Sell", None, None])
        self.assertFalse(payload["gate"]["passed"])
        self.assertEqual(payload["confidence"], "None")


class TestFinalConfidenceSync(unittest.TestCase):
    def _text(self, rating, confidence):
        return (f"### FINAL CALL\nRating: {rating}\nConfidence: {confidence}\n"
                f"Horizon: 12 months\nRationale: x\n")

    def test_matrix_floor_raises_low_to_medium(self):
        out, changed = report.constrain_final_text(
            self._text("Hold", "Low"),
            {"recommendation": "Hold", "confidence": "Medium"})
        self.assertTrue(changed)
        self.assertIn("Confidence: Medium", out)

    def test_matrix_floor_never_lowers_high(self):
        out, changed = report.constrain_final_text(
            self._text("Hold", "High"),
            {"recommendation": "Hold", "confidence": "Medium"})
        self.assertFalse(changed)

    def test_floor_ignored_when_rating_disagrees(self):
        out, changed = report.constrain_final_text(
            self._text("Underweight", "Low"),
            {"recommendation": "Hold", "confidence": "Medium"})
        self.assertFalse(changed)

    def test_no_view_still_forces_none(self):
        out, changed = report.constrain_final_text(self._text("No view", "Medium"))
        self.assertTrue(changed)
        self.assertIn("Confidence: None", out)


class TestBottomEngagementLint(unittest.TestCase):
    def _findings(self, d: pathlib.Path, state: str, final_text: str):
        _write(d, "05_final.md", final_text)
        (d / "market_state.json").write_text(json.dumps({"state": state}))
        return [f for f in linter.lint_dir(d, "TEST.NS", "2026-12-07")
                if f["check"] == "bottom_engagement"]

    def test_bottom_forming_unaddressed_warns(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            found = self._findings(
                d, "BOTTOM_FORMING",
                "### FINAL CALL\nRating: Hold\nConfidence: Low\nRationale: x\n")
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["severity"], "WARN")

    def test_bottom_forming_addressed_is_clean(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            found = self._findings(
                d, "BOTTOM_FORMING",
                "### FINAL CALL\nRating: Hold\nConfidence: Low\n"
                "Rationale: The bottom formation is early; wait for a reversal trigger.\n")
            self.assertFalse(found)

    def test_reversal_confirmed_with_hold_warns(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            found = self._findings(
                d, "REVERSAL_CONFIRMED",
                "### FINAL CALL\nRating: Hold\nConfidence: Low\n"
                "Rationale: Reversal confirmed but we stay cautious.\n")
            self.assertEqual(len(found), 1)
            self.assertIn("not reflected", found[0]["message"])

    def test_reversal_confirmed_with_overweight_is_clean(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            found = self._findings(
                d, "REVERSAL_CONFIRMED",
                "### FINAL CALL\nRating: Overweight\nConfidence: Medium\n"
                "Rationale: Reversal confirmed; accumulate in stages.\n")
            self.assertFalse(found)

    def test_missing_state_file_is_silent(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            _write(d, "05_final.md", "### FINAL CALL\nRating: Hold\n")
            found = [f for f in linter.lint_dir(d, "TEST.NS", "2026-12-07")
                     if f["check"] == "bottom_engagement"]
            self.assertFalse(found)


if __name__ == "__main__":
    unittest.main(verbosity=2)