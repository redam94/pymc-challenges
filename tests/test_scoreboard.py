"""Tests for the method scoreboard. Run: .venv/bin/python -m unittest discover -s tests"""

import time
import unittest

import arviz as az
import matplotlib

matplotlib.use("Agg")
import numpy as np

from pymc_challenges.scoreboard import COLUMNS, Scoreboard, interval_stats


class IntervalStats(unittest.TestCase):
    def test_draws_centred_on_truth_cover_it(self):
        rng = np.random.default_rng(1)
        draws = rng.normal(loc=[0.0, 5.0], scale=1.0, size=(4000, 2))
        covered, width, error = interval_stats(draws, np.array([0.0, 5.0]), ci_prob=0.9)
        self.assertTrue(covered.all())
        np.testing.assert_allclose(width, 2 * 1.645, atol=0.15)
        np.testing.assert_allclose(error, 0.0, atol=0.08)

    def test_shifted_draws_miss_and_report_the_shift(self):
        rng = np.random.default_rng(2)
        draws = rng.normal(loc=3.0, scale=0.1, size=(2000, 1))
        covered, _, error = interval_stats(draws, np.array([0.0]), ci_prob=0.9)
        self.assertFalse(covered.any())
        np.testing.assert_allclose(error, 3.0, atol=0.02)

    def test_shape_mismatch_is_an_error(self):
        with self.assertRaises(ValueError):
            interval_stats(np.zeros((10, 2)), np.zeros(3))


class Track(unittest.TestCase):
    def test_records_wall_time_and_memory(self):
        sb = Scoreboard()
        with sb.track("alloc"):
            block = np.ones(30_000_000)  # 240 MB, held while the tracker polls
            time.sleep(0.3)
        del block
        row = sb.table().loc["alloc"]
        self.assertGreaterEqual(row["seconds"], 0.3)
        self.assertLess(row["seconds"], 5.0)
        self.assertGreater(row["peak_gb"], 0.24)
        self.assertGreater(row["added_gb"], 0.15)

    def test_a_failing_block_still_raises_and_leaves_no_row(self):
        sb = Scoreboard()
        with self.assertRaises(RuntimeError):
            with sb.track("broken"):
                raise RuntimeError("boom")
        self.assertNotIn("broken", sb.table().index)


class Score(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.truth = {"mu": 1.0, "beta": np.array([0.0, 2.0, -1.0])}

    def test_dict_of_draws_scored_against_truth(self):
        sb = Scoreboard(truth=self.truth, ci_prob=0.9)
        good = {
            "mu": self.rng.normal(1.0, 0.5, size=3000),
            "beta": self.rng.normal(self.truth["beta"], 0.5, size=(3000, 3)),
            "ignored": self.rng.normal(size=3000),  # no truth for it: not scored
        }
        sb.score("good", good)
        row = sb.table().loc["good"]
        self.assertEqual(row["coverage"], 1.0)
        self.assertLess(row["rmse"], 0.05)
        self.assertAlmostEqual(row["width"], 2 * 1.645 * 0.5, delta=0.1)
        self.assertTrue(np.isnan(row["ess"]))  # no chains: no ESS claimed

    def test_overconfident_method_is_reported_as_losing(self):
        sb = Scoreboard(truth=self.truth)
        bad = {
            "mu": self.rng.normal(1.4, 0.01, size=2000),
            "beta": self.rng.normal(self.truth["beta"] + 0.4, 0.01, size=(2000, 3)),
        }
        sb.score("bad", bad)
        row = sb.table().loc["bad"]
        self.assertEqual(row["coverage"], 0.0)
        self.assertAlmostEqual(row["rmse"], 0.4, delta=0.01)

    def test_chains_give_ess_and_ess_per_second(self):
        sb = Scoreboard(truth=self.truth)
        with sb.track("nuts"):
            time.sleep(0.2)
        idata = az.from_dict(
            {
                "posterior": {
                    "mu": self.rng.normal(1.0, 0.5, size=(4, 500)),
                    "beta": self.rng.normal(self.truth["beta"], 0.5, size=(4, 500, 3)),
                }
            }
        )
        sb.score("nuts", idata)
        row = sb.table().loc["nuts"]
        self.assertGreater(row["ess"], 1000)
        self.assertLess(row["ess"], 3000)
        self.assertAlmostEqual(row["ess_per_s"], row["ess"] / row["seconds"], places=6)
        self.assertEqual(row["coverage"], 1.0)

    def test_explicit_ess_and_truth_override(self):
        sb = Scoreboard()
        with sb.track("vi"):
            time.sleep(0.1)
        sb.score("vi", {"mu": self.rng.normal(0.0, 1.0, size=1000)}, truth={"mu": 0.0}, ess=1000)
        row = sb.table().loc["vi"]
        self.assertEqual(row["ess"], 1000)
        self.assertEqual(row["coverage"], 1.0)

    def test_truth_name_missing_from_draws_is_an_error(self):
        sb = Scoreboard(truth={"nope": 0.0})
        with self.assertRaises(KeyError):
            sb.score("m", {"mu": np.zeros(10)})


class TableAndPlot(unittest.TestCase):
    def test_table_keeps_method_order_and_columns(self):
        sb = Scoreboard()
        sb.add("second-hand", seconds=2.0, rmse=0.3, coverage=0.5)
        with sb.track("timed"):
            pass
        table = sb.table()
        self.assertEqual(list(table.index), ["second-hand", "timed"])
        self.assertEqual(list(table.columns), list(COLUMNS))
        self.assertEqual(table.loc["second-hand", "rmse"], 0.3)
        self.assertTrue(np.isnan(table.loc["timed", "rmse"]))

    def test_add_rejects_unknown_columns(self):
        with self.assertRaises(KeyError):
            Scoreboard().add("m", speed=1.0)

    def test_plot_has_one_panel_per_filled_column(self):
        sb = Scoreboard()
        sb.add("a", seconds=1.0, peak_gb=0.5, rmse=0.1, coverage=0.9)
        sb.add("b", seconds=10.0, peak_gb=1.5, rmse=0.4, coverage=0.3)
        fig = sb.plot()
        titles = [ax.get_title() for ax in fig.axes]
        self.assertEqual(len(titles), 4)  # ess_per_s is empty; added_gb, ess and width are on request
        self.assertTrue(any("coverage" in t for t in titles))
        self.assertEqual(len(sb.plot(columns=("seconds", "width", "rmse")).axes), 2)


if __name__ == "__main__":
    unittest.main()
