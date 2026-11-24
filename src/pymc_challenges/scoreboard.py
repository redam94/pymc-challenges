"""One table for every method a notebook compares: time, memory, ESS per second, error, coverage.

A notebook that says one method is faster or more honest than another has to measure both
on the same question. The scoreboard times each fit, watches its memory, and scores its
draws against a known answer (a simulated truth, or a reference the notebook names)::

    from pymc_challenges.scoreboard import Scoreboard

    sb = Scoreboard(truth={"beta": beta_true, "sigma": 1.0}, ci_prob=0.9)
    with sb.track("NUTS"):
        idata = pm.sample(random_seed=RANDOM_SEED)
    sb.score("NUTS", idata)                      # chains: ESS, then error and coverage
    with sb.track("ADVI"):
        draws = pm.fit(random_seed=RANDOM_SEED).sample(2000)
    sb.score("ADVI", draws)                      # one chain: no ESS is claimed
    sb.add("closed form", seconds=0.01, rmse=0.02, coverage=0.9)
    sb.table()                                   # a DataFrame, one row per method
    sb.plot();                                   # bars: time, memory, ESS/s, error, coverage

Columns: ``seconds`` (wall time of the tracked block), ``peak_gb`` (resident memory of this
process and its children at its highest during the block), ``added_gb`` (that peak minus the
memory at the start of the block), ``ess`` (smallest bulk ESS over the scored parameters),
``ess_per_s``, ``rmse`` (posterior mean against the truth, over every scored scalar),
``coverage`` (share of scored scalars whose central ``ci_prob`` interval holds the truth) and
``width`` (mean width of those intervals). A method that was not measured on a column shows
NaN there, not a guess: draws without at least two chains get no ESS unless ``ess=`` is given.

``peak_gb`` includes whatever the kernel already held, so compare ``added_gb`` between
methods and report ``peak_gb`` against the 3 GB budget. Memory is polled every 50 ms: a
block shorter than that reports the memory at its start and end.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import psutil

COLUMNS = ("seconds", "peak_gb", "added_gb", "ess", "ess_per_s", "rmse", "coverage", "width")
_LABELS = {
    "seconds": "wall time (s)",
    "peak_gb": "peak memory (GB)",
    "added_gb": "memory added (GB)",
    "ess": "smallest bulk ESS",
    "ess_per_s": "ESS per second",
    "rmse": "RMSE against the truth",
    "coverage": "coverage",
    "width": "mean interval width",
}
PLOT_COLUMNS = ("seconds", "peak_gb", "ess_per_s", "rmse", "coverage")
_LOG_COLUMNS = {"seconds", "ess", "ess_per_s"}


def interval_stats(draws, truth, ci_prob=0.9):
    """Score draws (samples on axis 0) against a truth of the remaining shape.

    Returns three arrays of the truth's shape: whether the central ``ci_prob`` interval
    holds the truth, the interval's width, and the error of the posterior mean.
    """
    draws = np.asarray(draws, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if draws.shape[1:] != truth.shape:
        raise ValueError(f"draws have shape {draws.shape[1:]} per sample, the truth has {truth.shape}")
    tail = (1 - ci_prob) / 2
    lo, hi = np.quantile(draws, [tail, 1 - tail], axis=0)
    return (lo <= truth) & (truth <= hi), hi - lo, draws.mean(axis=0) - truth


def _tree_rss(proc):
    total = 0
    for p in [proc, *proc.children(recursive=True)]:
        try:
            total += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


def _posterior(obj):
    """Return ``(draws, chains)``: arrays with samples on axis 0, and the chain layout or None."""
    if isinstance(obj, dict):
        return {k: np.asarray(v) for k, v in obj.items()}, None
    ds = obj.posterior if hasattr(obj, "posterior") else obj  # DataTree / InferenceData / Dataset
    ds = ds.to_dataset() if hasattr(ds, "to_dataset") else ds
    if "chain" not in ds.dims or "draw" not in ds.dims:
        raise TypeError("expected a dict of arrays or a posterior with chain and draw dimensions")
    stacked = {}
    for name, var in ds.data_vars.items():
        values = var.transpose("chain", "draw", ...).values
        stacked[name] = values.reshape(-1, *values.shape[2:])
    return stacked, ds


class Scoreboard:
    """Collect time, memory, ESS per second, error and coverage for each method compared."""

    def __init__(self, truth=None, ci_prob=0.9, interval=0.05):
        self.truth = dict(truth or {})
        self.ci_prob = ci_prob
        self.interval = interval
        self._rows = {}

    def _row(self, method):
        return self._rows.setdefault(method, dict.fromkeys(COLUMNS, np.nan))

    @contextmanager
    def track(self, method):
        """Time the block and watch the memory of this process and its children."""
        proc = psutil.Process()
        start_rss = _tree_rss(proc)
        peak = [start_rss]
        stop = threading.Event()

        def poll():
            while not stop.wait(self.interval):
                peak[0] = max(peak[0], _tree_rss(proc))

        watcher = threading.Thread(target=poll, daemon=True)
        watcher.start()
        t0 = time.perf_counter()
        try:
            yield self
        finally:
            seconds = time.perf_counter() - t0
            stop.set()
            watcher.join()
        peak[0] = max(peak[0], _tree_rss(proc))
        row = self._row(method)  # reached only when the block did not raise
        row.update(seconds=seconds, peak_gb=peak[0] / 1e9, added_gb=(peak[0] - start_rss) / 1e9)
        self._rate(row)

    def score(self, method, draws, truth=None, ess=None, var_names=None):
        """Score a method's draws against the truth (the scoreboard's, unless ``truth`` is given).

        ``draws`` is a posterior with chain and draw dimensions (ESS is then computed), or a
        dict of arrays with samples on axis 0. Only the parameters named in the truth are
        scored (``var_names`` narrows them further). ``ess`` records an ESS computed elsewhere.
        """
        arrays, chains = _posterior(draws)
        truth = self.truth if truth is None else dict(truth)
        names = [n for n in truth if var_names is None or n in var_names]
        missing = [n for n in names if n not in arrays]
        if missing:
            raise KeyError(f"no draws for {missing}; available: {sorted(arrays)}")
        row = self._row(method)
        if names:
            stats = [interval_stats(arrays[n], truth[n], self.ci_prob) for n in names]
            covered, width, error = (np.concatenate([np.ravel(s[i]) for s in stats]) for i in range(3))
            row.update(rmse=float(np.sqrt(np.mean(error**2))), coverage=float(covered.mean()), width=float(width.mean()))
        if ess is None and chains is not None and chains.sizes["chain"] >= 2:
            import arviz as az

            scored = chains[names] if names else chains
            ess = min(float(v.min()) for v in az.ess(scored, method="bulk").data_vars.values())
        if ess is not None:
            row["ess"] = float(ess)
        self._rate(row)
        return self

    def add(self, method, **values):
        """Record numbers measured elsewhere (a closed form, a run reported from a saved result)."""
        unknown = set(values) - set(COLUMNS)
        if unknown:
            raise KeyError(f"unknown columns {sorted(unknown)}; the scoreboard has {COLUMNS}")
        row = self._row(method)
        row.update({k: float(v) for k, v in values.items()})
        self._rate(row)
        return self

    @staticmethod
    def _rate(row):
        if np.isnan(row["ess_per_s"]) and row["seconds"] > 0 and not np.isnan(row["ess"]):
            row["ess_per_s"] = row["ess"] / row["seconds"]

    def table(self):
        """One row per method, in the order the methods were first seen."""
        table = pd.DataFrame.from_dict(self._rows, orient="index", columns=list(COLUMNS))
        table.index.name = "method"
        return table

    def plot(self, columns=PLOT_COLUMNS, figsize=None, color="C0", highlight=None):
        """Horizontal bars, one panel per requested column that holds at least one number.

        Time and ESS are on log axes; the coverage panel marks the nominal level.
        ``highlight`` names methods to draw in a second colour.
        """
        import matplotlib.pyplot as plt
        from matplotlib.ticker import NullFormatter

        table = self.table()
        columns = [c for c in columns if table[c].notna().any()]
        if not columns:
            raise ValueError("nothing to plot: no method has been tracked or scored")
        fig, axes = plt.subplots(
            1, len(columns), figsize=figsize or (2.6 * len(columns) + 1.5, 0.5 * len(table) + 1.4), sharey=True, squeeze=False
        )
        y = np.arange(len(table))[::-1]
        colors = ["C1" if m in (highlight or ()) else color for m in table.index]
        for ax, col in zip(axes[0], columns):
            values = table[col]
            log = col in _LOG_COLUMNS and (values.dropna() > 0).all()
            ax.barh(y, values, color=colors)
            if log:
                ax.set_xscale("log")
                ax.set_xlim(values.min() / 4, values.max() * 8)
                ax.xaxis.set_minor_formatter(NullFormatter())
            else:
                ax.set_xlim(0, max(values.max(), self.ci_prob if col == "coverage" else 0) * 1.3)
            for yi, v in zip(y, values):
                if np.isnan(v):
                    ax.text(0.03, yi, "not measured", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color="0.45")
                else:
                    ax.annotate(f"{v:.3g}", (v, yi), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
            if col == "coverage":
                ax.axvline(self.ci_prob, color="k", ls="--", lw=1)
            ax.set_title(_LABELS[col] + (f" (nominal {self.ci_prob:g})" if col == "coverage" else ""), fontsize=9)
            ax.tick_params(labelsize=8)
        axes[0][0].set_yticks(y, table.index, fontsize=9)
        return fig
