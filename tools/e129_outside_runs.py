"""Fits quoted in E129 as 'run once outside the notebook'.

    PYTHONPATH=src .venv/bin/python tools/memguard.py --max-gb 3 -- \
        .venv/bin/python tools/e129_outside_runs.py states | coal | packaged200 | packaged

Same data and model code as the notebook (the random stream is replayed in the same order).
Results are written to results/E129/outside_runs.json, whose numbers the notebook holds as the
constants OUTSIDE_STATES and OUTSIDE_COAL. `packaged` at 800 steps is expected to be killed by
the guard: that is the result the notebook reports.
"""
import json
import os
import sys
import time
import warnings

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import arviz as az
import numpy as np
import pandas as pd
import psutil
import pymc as pm
import pytensor.tensor as pt
from pymc.blocking import DictToArrayBijection
from scipy import special
from scipy.linalg import cho_solve_banded, cholesky_banded

from pymc_challenges import data
from pymc_extras.marginal import marginalize

warnings.filterwarnings("ignore")
RANDOM_SEED = 129
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "E129", "outside_runs.json")
which = sys.argv[1]


def save(key, value):
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    results[key] = value
    json.dump(results, open(OUT, "w"), indent=1)
    print(key, json.dumps(value, indent=1))


def simulate_ar1(n, mu, rho, sigma, rng):
    x = np.empty(n)
    x[0] = rng.normal(0, sigma / np.sqrt(1 - rho**2))
    shocks = rng.normal(0, sigma, n)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + shocks[t]
    return mu + x


def diagnostics(idata, names):
    ds = idata.posterior.to_dataset()[names]
    ess = min(float(v.min()) for v in az.ess(ds, method="bulk").data_vars.values())
    rhat = max(float(v.max()) for v in az.rhat(ds).data_vars.values())
    return ess, rhat, int(idata.sample_stats["diverging"].sum())


COUNT_PRIOR = {"mu": (0.0, 3.0), "rho": (5.0, 1.5), "sigma": 1.0}


def count_priors():
    return pm.Normal("mu", *COUNT_PRIOR["mu"]), pm.Beta("rho", *COUNT_PRIOR["rho"]), pm.HalfNormal("sigma", COUNT_PRIOR["sigma"])


def dense_precision(n, rho, sigma):
    diagonal = pt.concatenate([pt.ones(1), pt.full((n - 2,), 1 + rho**2), pt.ones(1)]) / sigma**2
    off = pt.full((n - 1,), -rho / sigma**2)
    return pt.diag(diagonal) + pt.diag(off, 1) + pt.diag(off, -1)


def packaged_laplace(y):
    with pm.Model() as model:
        mu, rho, sigma = count_priors()
        Q = dense_precision(len(y), rho, sigma)
        x = pm.MvNormal("x", mu=mu * pt.ones(len(y)), tau=Q)
        pm.Poisson("y", pt.exp(x), observed=y)
    return marginalize(model, laplace_approx={"x": Q})


def time_gradient(model, repeats=5):
    f = model.logp_dlogp_function(ravel_inputs=True)
    start = model.initial_point()
    at = DictToArrayBijection.map({v.name: start[v.name] for v in model.value_vars}).data
    f(at)
    t0 = time.perf_counter()
    for _ in range(repeats):
        f(at)
    return (time.perf_counter() - t0) / repeats


if which == "states":
    rng = np.random.default_rng(RANDOM_SEED)
    MIX = {"w": np.array([0.5, 0.3, 0.2]), "mu": np.array([-2.0, 0.5, 3.0]), "sigma": np.array([1.0, 0.6, 1.2])}
    label_true = rng.choice(3, size=20_000, p=MIX["w"])
    size = rng.normal(MIX["mu"][label_true], MIX["sigma"][label_true])
    T = 20_160
    state_true = simulate_ar1(T, 2.0, 0.95, 0.3, rng)
    reading = state_true + rng.normal(0, 1.0, T)
    # the closed-form log-likelihood at the truth, to compare with the notebook's printed value (same data?)
    band = np.empty((2, T)); band[1] = (1 + 0.95**2) / 0.3**2; band[1, [0, -1]] = 1 / 0.3**2; band[0] = -0.95 / 0.3**2
    band[1] += 1.0; chol = cholesky_banded(band); r = reading - 2.0; mean = cho_solve_banded((chol, False), r)
    ll = -0.5 * T * np.log(2 * np.pi) + 0.5 * (np.log(1 - 0.95**2) - 2 * T * np.log(0.3)) - np.log(chol[1]).sum() - 0.5 * (r @ r - r @ mean)
    print(f"closed-form log-likelihood at the truth: {ll:.6f}")
    with pm.Model() as model:
        mu = pm.Normal("mu", 0, 5); rho = pm.Beta("rho", 5, 1.5); sigma = pm.HalfNormal("sigma", 1); s = pm.HalfNormal("s", 2)
        x = pm.AR("x", rho=pt.stack([mu * (1 - rho), rho]), sigma=sigma, constant=True,
                  init_dist=pm.Normal.dist(mu, sigma / pt.sqrt(1 - rho**2)), steps=T - 1)
        pm.Normal("y", x, s, observed=reading)
        t0 = time.perf_counter()
        idata = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
        seconds = time.perf_counter() - t0
    names = ["mu", "rho", "sigma", "s"]
    ess, rhat, div = diagnostics(idata, names)
    post = {k: (float(idata.posterior[k].mean()), float(idata.posterior[k].std())) for k in names}
    proc = psutil.Process()
    save("states_20k_nuts", {"loglik_at_truth": ll, "seconds": seconds, "ess": ess, "rhat": rhat, "divergences": div,
                             "gradients": int(idata.sample_stats["n_steps"].sum()), "rss_gb_after": proc.memory_info().rss / 1e9,
                             "posterior": post})

if which == "coal":
    coal = data.load("coal")
    years = np.arange(1851, 1963)
    disasters = pd.Series(np.floor(coal["date"]).astype(int)).value_counts().reindex(years, fill_value=0).to_numpy().astype(float)
    model = packaged_laplace(disasters)
    ms = 1e3 * time_gradient(model)
    t0 = time.perf_counter()
    with model:
        idata = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
    seconds = time.perf_counter() - t0
    names = ["mu", "rho", "sigma"]
    ess, rhat, div = diagnostics(idata, names)
    post = {k: (float(idata.posterior[k].mean()), float(idata.posterior[k].std())) for k in names}
    save("coal_packaged_laplace", {"gradient_ms": ms, "seconds": seconds, "ess": ess, "rhat": rhat, "divergences": div,
                                   "gradients": int(idata.sample_stats["n_steps"].sum()), "posterior": post})

if which.startswith("packaged"):
    n = int(which.replace("packaged", ""))
    local = np.random.default_rng(RANDOM_SEED)
    x = simulate_ar1(2000, 1.5, 0.95, 0.25, local)
    counts = local.poisson(np.exp(x)).astype(float)
    model = packaged_laplace(counts[:n])
    ms = 1e3 * time_gradient(model)
    save(f"packaged_gradient_{n}", {"gradient_ms": ms, "rss_gb_after": psutil.Process().memory_info().rss / 1e9})
