# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E146 · Weeks, months and guesses: an MMM on data of mixed granularity
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: a retailer's weekly sales in **12 regions** over **three years** (156 weeks). **National TV** is bought weekly for the whole country, **paid search** and **local radio** weekly per region. The **demand index** arrives as a national monthly figure, the **regional price index** as a monthly figure per region, and **competitor spend** only as a vendor's monthly national estimate that captures about 70% of it with 25% noise. Only a simulation knows the weekly values behind the monthly ones and the true return on every channel |
# | **You will learn** | How to put monthly controls into a weekly model: a **day-weighted calendar matrix** for weeks that straddle months, why **forward filling** a monthly value leaves confounding behind, **interpolation** as a Gaussian-process conditional mean, and a **joint model** in which the weekly path is a latent HSGP observed through its monthly averages · what no interpolation can recover (promotion weeks), why a weekly proxy added as a regressor only moves the error, and **promotion-aware disaggregation** that uses it inside the interpolation · a vendor estimate as **measurement error**: regression dilution, an **exposure model** in the spirit of Chow-Lin, a sign symmetry that makes the posterior bimodal and its fix, and how much the answer depends on the vendor's accuracy · why **national media** are identified only by time variation, and what **week effects** buy and cost · grading every model against the true return on spend |

# %%
import os

for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v_] = "1"  # nutpie runs chains as threads: a BLAS pool per chain would fight over the cores

import logging
import sys
import time
import warnings

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

RANDOM_SEED = 146
rng = np.random.default_rng(RANDOM_SEED)
az.style.use("arviz-variat")
logging.getLogger("pymc").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
sys.modules.pop("jax", None)  # arviz leaves a lazy jax stub that makes matplotlib import all of JAX
pd.set_option("display.width", 160)
T_START = time.time()

BLUE, ORANGE, AQUA, PURPLE, RED = "#2a78d6", "#eb6834", "#1baf7a", "#8c5ac8", "#c8384e"
INK, MUTED, LIGHT = "#222222", "#8a8984", "#d9d8d3"
print(f"PyMC {pm.__version__}, ArviZ {az.__version__}")

# %% [markdown]
# ## The setting
#
# A retailer's measurement team is building its first marketing mix model. Sales come out of the
# till system every week for each of its 12 regions, and the media plans are weekly too: national
# TV is bought for the whole country, paid search and local radio region by region. Everything
# else is coarser. The demand index that the planning team trusts, a blend of consumer confidence
# and footfall, is published once a month for the country. The regional price index comes from
# finance, monthly. And nobody knows what the competitors spend: a media-monitoring vendor sells a
# monthly national estimate, and its own documentation says it captures most but not all of the
# spend and is accurate to about a quarter either way.
#
# The analyst's first instinct is the one most MMM pipelines encode: repeat each monthly value for
# every week of its month, plug the vendor's estimate in as if it were the truth, and fit. This
# notebook asks what that costs, and what to do instead. Three separate problems hide in it. A
# monthly control repeated weekly is a **mismeasured confounder**: its within-month movement is
# gone, and whatever in the media plan moves with that movement takes the credit (the
# errors-in-variables literature calls what remains residual confounding; Carroll et al. 2006, ch.
# 2). Turning a low-frequency series into a high-frequency one is an old problem in official
# statistics, **temporal disaggregation**, solved by smooth interpolation (Denton 1971) or by
# regression on a related high-frequency indicator (Chow & Lin 1971); a Bayesian model can do both
# and carry the uncertainty along. A vendor estimate is **measurement error**, and an error-prone
# covariate attenuates its own coefficient towards zero (regression dilution; Fuller 1987) and
# leaks bias into the coefficients of everything it correlates with. The third problem is about
# granularity of the media themselves: national TV hits every region in the same week, so a
# regional panel says nothing about it that a national time series does not already say, and
# whatever the model's baseline gets wrong over time, TV inherits (Jin et al. 2017 and Chan &
# Perry 2017 on the identification limits of MMMs; Wang et al. 2017 on geo-level models).
#
# The data are simulated, because the point is to grade each choice against the weekly values and
# the true returns that a real retailer never sees. The market is built so that the problems are
# realistic rather than rigged: planners spend more on TV and search when demand is high, search
# also reacts to local prices, local radio supports promotion weeks, and competitors spend into
# the same season.
#
# | part | question | tool |
# |---|---|---|
# | A | What does the market look like at each variable's own granularity? | the simulation, a weekly-versus-monthly picture |
# | B | How do weeks map onto months? | a day-weighted calendar matrix |
# | C | What does forward filling cost? | the MMM in PyMC, a prior predictive check, return on spend against the truth |
# | D | How should monthly controls enter a weekly model? | GP interpolation, the promotion calendar, promotion-aware disaggregation, a joint latent HSGP |
# | E | What do we do with a guessed competitor spend? | measurement error, an exposure model, a bimodal posterior and its fix, sensitivity to the vendor's accuracy |
# | F | What can a regional panel say about national TV? | week effects, delivery differences between regions |
# | G | Which model would we use? | every model graded against the truth, a posterior predictive check |

# %% [markdown]
# ## A · A market at three granularities
#
# ### The truth, week by week
#
# Sales per thousand residents in region $g$ and week $t$ are
#
# $$y_{gt} = \mu_g + s_t + 2\,d_t - 1.5\,p_{gt} - 1\cdot\tilde c_t + \sum_{j} \beta_j\left(1 - e^{-\lambda_j a_{jgt}}\right) + \varepsilon_{gt}, \qquad \varepsilon_{gt} \sim N(0, 0.8^2),$$
#
# where $\mu_g$ is the region's level, $s_t$ a yearly season, $d_t$ the national demand index,
# $p_{gt}$ the regional price index, $\tilde c_t$ the centred log of competitor spend, and the
# sum runs over TV, search and radio. Each channel's spend per thousand residents is carried over
# by a geometric **adstock** $a_{jgt} = \sum_{l=0}^{7} w_l\, x_{jg,t-l}$ with weights
# $w_l \propto \alpha_j^l$ that sum to one, then saturates with ceiling $\beta_j$ and rate
# $\lambda_j$ (Jin et al. 2017). The demand index is a smooth path with a length scale of about four
# weeks, so it moves within a month as well as between months. The price index is smooth too,
# except in **promotion weeks**, about one week in eight in each region, when it drops by 0.8.
#
# Media follow the planners. TV runs in flights, more heavily when demand is high, and each
# region receives the national buy in proportion to its **delivery index** (the share of the
# country's ratings it delivers per resident, between 0.6 and 1.4). Search spend follows local
# demand and low prices, as search spend does when it is bought on clicks. Radio is on in about 30%
# of weeks at random and in every promotion week. Competitor spend rises with demand and with the
# season. Every one of these dependencies is a channel through which a mismeasured control can move
# credit onto media.

# %%
G, T = 12, 156
CHANNELS = ["TV", "Search", "Radio"]
L_ADSTOCK = 8
START = pd.Timestamp("2023-01-02")  # a Monday
weeks = pd.date_range(START, periods=T, freq="7D")
days = pd.date_range(START, periods=7 * T, freq="D")
months = days.to_period("M").unique()
M = len(months)
tt = np.arange(T)


def smooth_path(n, ell, size=()):
    """A smooth random path with unit variance and a squared-exponential correlation of length ell."""
    k = 60
    w = rng.normal(0, 1 / ell, size=size + (k,))
    b = rng.uniform(0, 2 * np.pi, size=size + (k,))
    a = rng.normal(0, 1, size=size + (k,))
    return (a[..., None] * np.cos(w[..., None] * np.arange(n) + b[..., None])).sum(-2) * np.sqrt(2 / k)


def adstock(x, alpha, L=L_ADSTOCK):
    """Geometric adstock along the last axis, weights alpha**l normalised to sum to one."""
    w = alpha ** np.arange(L)
    w = w / w.sum()
    out = np.zeros_like(x)
    for lag in range(L):
        out[..., lag:] += w[lag] * x[..., : x.shape[-1] - lag]
    return out


TRUTH = dict(alpha=np.array([0.6, 0.1, 0.4]), beta=np.array([3.0, 2.5, 1.2]),
             lam=np.array([0.25, 0.35, 0.40]), b_dem=2.0, b_price=-1.5, b_comp=-1.0, sigma=0.8)

season = 1.2 * np.sin(2 * np.pi * tt / 52.18) + 0.6 * np.cos(4 * np.pi * tt / 52.18)
demand = smooth_path(T, 4.0)                                     # national demand index, weekly
promo = (rng.uniform(size=(G, T)) < 0.12).astype(float)          # regional promotion weeks
price = 0.6 * smooth_path(T, 4.0, (G,)) - 0.8 * promo            # regional price index, weekly
pop = rng.lognormal(0, 0.6, G)
pop = pop / pop.mean()                                           # relative population
level = rng.normal(20, 2, G)
delivery = rng.uniform(0.6, 1.4, G)                              # TV delivery index per region

flight = (rng.uniform(size=T) < 0.55).astype(float)
tv_national = flight * np.exp(0.6 * demand + rng.normal(0, 0.2, T)) * 5.0
local_demand = demand[None] - 0.5 * price + 0.3 * rng.normal(size=(G, T))
radio_on = np.clip((rng.uniform(size=(G, T)) < 0.3) + promo, 0, 1)
SPEND = {
    "TV": tv_national[None] * delivery[:, None],
    "Search": np.exp(0.5 * local_demand + rng.normal(0, 0.15, (G, T))) * 2.0,
    "Radio": radio_on * np.exp(rng.normal(0, 0.3, (G, T))) * 3.0,
}
comp_true = np.exp(0.5 * demand + 0.33 * season + 0.3 * smooth_path(T, 6.0)) * 10.0   # national, weekly
log_comp_c = np.log(comp_true) - np.log(comp_true).mean()

contrib = {c: TRUTH["beta"][i] * (1 - np.exp(-TRUTH["lam"][i] * adstock(SPEND[c], TRUTH["alpha"][i])))
           for i, c in enumerate(CHANNELS)}
mu_true = (level[:, None] + season[None] + TRUTH["b_dem"] * demand[None] + TRUTH["b_price"] * price
           + TRUTH["b_comp"] * log_comp_c[None] + sum(contrib.values()))
y = mu_true + rng.normal(0, TRUTH["sigma"], (G, T))

ROI_TRUE = {c: (contrib[c] * pop[:, None]).sum() / (SPEND[c] * pop[:, None]).sum() for c in CHANNELS}
print("True return on spend (sales per $ of media, all regions, three years):")
print({c: round(v, 2) for c, v in ROI_TRUE.items()})
print(f"media share of sales: {sum((contrib[c] * pop[:, None]).sum() for c in CHANNELS) / (y * pop[:, None]).sum():.1%}")

# %% [markdown]
# Every dollar of search returns about 0.58 dollars of sales, TV about 0.45, radio about 0.33; media
# drive about a seventh of sales. These three numbers are what every model below is graded on. The
# return on spend is the average over all regions and weeks, weighted by population, so it does not
# depend on how a model splits a channel's effect between its ceiling and its rate.
#
# ### What the analyst actually receives
#
# The analyst never sees the weekly demand, price or competitor spend. They see monthly averages
# of the first two and a vendor's monthly estimate of the third, which we generate the way such
# estimates go wrong: a capture rate of 70% (the vendor monitors most outlets, not all) and
# multiplicative noise with a standard deviation of 0.25 on the log scale.

# %%
# monthly value = average over the calendar days of the month that the 156 weeks cover
week_of_day = np.repeat(tt, 7)
month_of_day = np.searchsorted(months.astype(str), days.to_period("M").astype(str))
A = np.zeros((M, T))
np.add.at(A, (month_of_day, week_of_day), 1.0)
A = A / A.sum(1, keepdims=True)

demand_m = A @ demand                                     # (M,)   national, monthly
price_m = price @ A.T                                     # (G, M) regional, monthly
comp_m = np.exp(np.log(A @ comp_true) + np.log(0.7) + rng.normal(0, 0.25, M))   # vendor estimate

print(f"{T} weeks, {M} months, {G} regions")
print(f"calendar matrix A: {A.shape}, rows sum to one; weeks straddling two months: "
      f"{int(((A > 0).sum(0) == 2).sum())}")

# %%
fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
nat_sales = (y * pop[:, None]).sum(0) / pop.sum()
ax = axes[0]
ax.plot(weeks, nat_sales, color=INK, lw=1.2, label="sales per 1,000 residents (weekly)")
ax2 = ax.twinx()
ax2.bar(weeks, tv_national, width=6, color=BLUE, alpha=0.35, label="national TV (weekly)")
ax2.set_ylabel("TV, $ per 1,000")
ax.set_ylabel("sales")
ax.set_title("Weekly: national sales and national TV", loc="left")
ax.set_ylim(top=ax.get_ylim()[1] + 3)
ax2.set_ylim(top=ax2.get_ylim()[1] * 1.3)
ax.legend(loc="upper left", frameon=False)
ax2.legend(loc="upper right", frameon=False)
ax = axes[1]
for g_ in range(3):
    ax.plot(weeks, SPEND["Search"][g_], lw=1, label=f"search, region {g_ + 1}")
ax.set_ylabel("$ per 1,000")
ax.set_title("Weekly: paid search in three of the twelve regions", loc="left")
ax.legend(loc="upper left", frameon=False, ncol=3)
ax = axes[2]
ax.plot(weeks, demand, color=MUTED, lw=1, ls="--", label="demand index, weekly (never seen)")
ax.step(months.to_timestamp(), demand_m, where="post", color=ORANGE, lw=2, label="demand index, monthly (received)")
ax.set_ylabel("index")
ax.set_title("Monthly: the controls", loc="left")
ax.legend(loc="upper left", frameon=False, ncol=2)
ax = axes[3]
ax.plot(weeks, comp_true, color=MUTED, lw=1, ls="--", label="competitor spend, weekly (never seen)")
ax.step(months.to_timestamp(), comp_m, where="post", color=RED, lw=2,
        label="vendor estimate, monthly average (received)")
ax.set_ylabel("$k per week")
ax.set_title("Guessed: competitor spend", loc="left")
ax.legend(loc="upper left", frameon=False, ncol=2)
ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(bymonth=(1, 7)))
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
fig.tight_layout();

# %% [markdown]
# The first panel is what the model has at full resolution: weekly sales and a TV plan that comes
# in flights. The second shows how search spend in three regions tracks demand week by week. The
# third and fourth panels are the problem. The dashed demand index moves up and down inside most
# months, and the monthly figure keeps only its average; the vendor's estimate sits below the true
# competitor spend (the 70% capture) and wanders around it month to month.

# %% [markdown]
# ## B · Weeks do not fit into months
#
# Before a monthly figure can enter a weekly model, we need the map between the two calendars. A
# week that starts on Monday 27 March has five days in March and two in April. The common shortcut
# assigns each week to the month of its first day; the more careful version keeps the days. We
# write the relation as a matrix $A$ with one row per month and one column per week, whose entry
# is the share of the month's covered days that fall in that week. Then for any weekly series $x$,
#
# $$\bar x_m = \sum_t A_{mt}\, x_t$$
#
# is its monthly average, which is exactly what the monthly figures report (we treat a weekly value
# as constant over its seven days, so a monthly average is a day-weighted average of weeks). The
# matrix is the whole of the calendar problem: every model below uses $A$ or its forward-fill
# shortcut, and nothing else about dates.

# %%
fill_month = month_of_day[::7]   # forward fill: each week takes the month of its Monday
fig, ax = plt.subplots(figsize=(11, 2.8))
show_w, show_m = 22, 5
ax.imshow(A[:show_m, :show_w], aspect="auto", cmap="Blues", vmin=0, vmax=A.max())
for m_ in range(show_m):
    for t_ in range(show_w):
        if A[m_, t_] > 0:
            ax.text(t_, m_, f"{A[m_, t_]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if A[m_, t_] > 0.15 else INK)
    sel = np.where(fill_month[:show_w] == m_)[0]
    ax.plot(sel, [m_] * len(sel), "o", mfc="none", mec=ORANGE, ms=15, mew=1.2)
ax.set_yticks(range(show_m), [str(m) for m in months[:show_m]])
ax.set_xticks(range(0, show_w, 2), [w.strftime("%d %b") for w in weeks[:show_w:2]], fontsize=8)
ax.set_title("Calendar matrix A, first five months (weights of each week in its months' averages);"
             " circles: forward-fill assignment", loc="left", fontsize=10)
fig.tight_layout();

# %% [markdown]
# Shaded cells are the matrix, the orange circles the forward-fill assignment. They agree on most
# weeks and disagree on the weeks that straddle a month end, 29 of the 156. For a monthly figure
# that changes little from month to month this is a rounding detail. It is not the main cost of
# forward filling, as the next part shows.

# %% [markdown]
# ## C · Forward fill, and what it costs
#
# ### The model
#
# The model mirrors the truth's structure, with the baseline written the way an analyst would
# write it without knowing the truth: a level per region, a linear trend and three yearly Fourier
# pairs for the season,
#
# $$y_{gt} \sim N\Big(\mu_g + \tau\, t + \textstyle\sum_k \gamma_k f_k(t) + \beta_d\, d_t + \beta_p\, p_{gt} + \beta_c\, c_t + \sum_j \beta_j \big(1 - e^{-\lambda_j a_{jgt}(\alpha_j)}\big),\ \sigma^2\Big).$$
#
# The adstock rate gets a Beta(2, 2) prior, the ceiling a half-normal with scale 3 (sales per
# thousand residents, against weekly sales of about 22), the saturation rate a log-normal centred
# on 0.3 per dollar per thousand. The controls get Normal(0, 3) coefficients. One function builds
# every variant in this notebook: what changes is how the demand, price and competitor series are
# supplied, and whether the national part of the baseline is smooth or a free effect per week.
# The adstock is computed as a tensor product of a precomputed lag stack with the weights, so the
# model stays fast.

# %%
def lag_stack(x, L=L_ADSTOCK):
    out = np.zeros(x.shape + (L,))
    for lag in range(L):
        out[..., lag:, lag] = x[..., : x.shape[-1] - lag]
    return out


LAG = {c: lag_stack(SPEND[c]) for c in CHANNELS}
FOURIER = np.column_stack([f(2 * np.pi * k * tt / 52.18) for k in (1, 2, 3) for f in (np.sin, np.cos)])
TREND = (tt - tt.mean()) / T
log_comp_m = np.log(comp_m) - np.log(comp_m).mean()

# HSGP basis over weeks, used when a control is a latent weekly path (part D)
M_BASIS, L_BOX = 45, 1.3 * T / 2
SQRT_EIG = np.pi * np.arange(1, M_BASIS + 1) / (2 * L_BOX)
PHI = np.sin(SQRT_EIG[None] * ((tt - tt.mean())[:, None] + L_BOX)) / np.sqrt(L_BOX)


def latent_weekly(name, n_paths=None):
    """A weekly path c + HSGP(ExpQuad) whose monthly averages are observed (almost) exactly."""
    ell = pm.LogNormal(f"ell_{name}", np.log(6.0), 0.4)
    eta = pm.HalfNormal(f"eta_{name}", 1.0)
    spd = eta**2 * np.sqrt(2 * np.pi) * ell * pt.exp(-0.5 * (ell * SQRT_EIG) ** 2)
    shape = (M_BASIS,) if n_paths is None else (n_paths, M_BASIS)
    z = pm.Normal(f"z_{name}", 0, 1, shape=shape)
    c0 = pm.Normal(f"c0_{name}", 0, 2, shape=() if n_paths is None else (n_paths, 1))
    return c0 + pt.dot(z * pt.sqrt(spd), PHI.T)


def build_mmm(dem, prc, comp="plugin", promo_flag=False, baseline="smooth", tau=None,
              comp_sign="free"):
    """dem: (T,) array or "latent"; prc: (G, T) array or "latent";
    comp: "true" (weekly truth), "plugin" (vendor estimate, forward filled) or "me" (measurement error);
    baseline: "smooth" (trend + Fourier + national controls) or "week" (a free effect per week)."""
    coords = dict(region=range(G), week=weeks, channel=CHANNELS, fourier=range(FOURIER.shape[1]))
    with pm.Model(coords=coords) as model:
        mu_g = pm.Normal("mu_g", 20, 5, dims="region")
        if isinstance(prc, str):
            prc = latent_weekly("price", G) - pm.HalfNormal("promo_dip", 1.0) * promo
            pm.Normal("price_obs", pt.dot(prc, A.T), 0.01, observed=price_m)
        b_price = pm.Normal("b_price", 0, 3)
        regional = b_price * prc
        if promo_flag:
            regional = regional + pm.Normal("b_promo", 0, 3) * promo
        if baseline == "smooth":
            if isinstance(dem, str):
                dem = pm.Deterministic("demand_w", latent_weekly("demand"), dims="week")
                pm.Normal("demand_obs", pt.dot(A, dem), 0.01, observed=demand_m)
            if comp == "true":
                lc = log_comp_c
            elif comp == "plugin":
                lc = log_comp_m[fill_month]
            else:
                # exposure model: weekly log spend follows demand and season, plus a monthly residual;
                # the vendor reports the month with log-normal error tau (its capture rate -> the intercept)
                k_dem = pm.Normal("k_dem", 0, 1)
                k_s = pm.Normal("k_season", 0, 1, dims="fourier")
                sd_c = pm.HalfNormal("sd_c", 0.3)
                resid = pm.Normal("z_comp", 0, 1, shape=M) * sd_c
                lc = pm.Normal("c0_comp", 0, 1) + k_dem * dem + pt.dot(FOURIER, k_s) + resid[fill_month]
                tau = pm.LogNormal("tau", np.log(0.25), 0.3) if tau is None else tau
                pm.Normal("comp_obs", pt.log(pt.dot(A, pt.exp(lc))), tau, observed=log_comp_m)
                lc = pm.Deterministic("log_comp_w", lc, dims="week")
            if comp_sign == "negative":
                b_comp = pm.Deterministic("b_comp", -pm.HalfNormal("neg_b_comp", 3))
            else:
                b_comp = pm.Normal("b_comp", 0, 3)
            national = (pt.dot(FOURIER, pm.Normal("gamma", 0, 1, dims="fourier"))
                        + pm.Normal("trend", 0, 2) * TREND + pm.Normal("b_dem", 0, 3) * dem + b_comp * lc)
        else:
            national = pm.ZeroSumNormal("week_effect", 5, dims="week")
        alpha = pm.Beta("alpha", 2, 2, dims="channel")
        beta = pm.HalfNormal("beta", 3, dims="channel")
        lam = pm.LogNormal("lam", np.log(0.3), 0.5, dims="channel")
        media = 0
        for i, c in enumerate(CHANNELS):
            w = alpha[i] ** pt.arange(L_ADSTOCK)
            w = w / w.sum()
            media = media + beta[i] * (1 - pt.exp(-lam[i] * pt.tensordot(LAG[c], w, axes=[[2], [0]])))
        mu = mu_g[:, None] + national[None] + regional + media
        pm.Normal("y", mu, pm.HalfNormal("sigma", 2), observed=y, dims=("region", "week"))
    return model


def roi_draws(alpha, beta, lam):
    """Return on spend per channel for arrays of draws (n, 3) -> (n, 3)."""
    out = np.zeros_like(alpha)
    for i, c in enumerate(CHANNELS):
        w = alpha[:, i, None] ** np.arange(L_ADSTOCK)
        w = w / w.sum(1, keepdims=True)
        ad = np.einsum("gtl,nl->ngt", LAG[c], w)
        resp = beta[:, i, None, None] * (1 - np.exp(-lam[:, i, None, None] * ad))
        out[:, i] = (resp * pop[:, None]).sum((1, 2)) / (SPEND[c] * pop[:, None]).sum()
    return out


def roi_posterior(idata, n=500):
    post = idata.posterior
    idx = np.linspace(0, post.sizes["chain"] * post.sizes["draw"] - 1, n).astype(int)
    pick = lambda v: post[v].stack(s=("chain", "draw")).transpose("s", ...).values[idx]
    return roi_draws(pick("alpha"), pick("beta"), pick("lam"))


FITS, ROI, TIMES = {}, {}, {}


def fit(name, model, **kw):
    t0 = time.time()
    with model:
        idata = pm.sample(random_seed=RANDOM_SEED, progressbar=False, **kw)
    TIMES[name] = time.time() - t0
    ROI[name] = roi_posterior(idata)
    div = int(idata.sample_stats["diverging"].sum())
    keep = [v for v in ("alpha", "beta", "lam", "b_dem", "b_price", "b_promo", "b_comp", "sigma") if v in idata.posterior]
    rhat = float(az.summary(idata, var_names=keep)["r_hat"].max())
    lo, md, hi = np.percentile(ROI[name], [5, 50, 95], axis=0)
    print(f"{name}: {TIMES[name]:.0f} s, {div} divergences, max r_hat {rhat:.3f}")
    print("  return on spend, median [90%]:  " + "   ".join(
        f"{c} {md[i]:.2f} [{lo[i]:.2f}, {hi[i]:.2f}] (true {ROI_TRUE[c]:.2f})" for i, c in enumerate(CHANNELS)))
    return idata

# %% [markdown]
# ### Prior predictive check
#
# Before fitting, we check that the priors produce sales in the right range.

# %%
dem_ff = demand_m[fill_month]
prc_ff = price_m[:, fill_month]
m_ff = build_mmm(dem_ff, prc_ff)
with m_ff:
    prior = pm.sample_prior_predictive(draws=500, random_seed=RANDOM_SEED)
prior_y = prior.prior_predictive["y"].values.reshape(500, -1)
prior_roi = roi_draws(*(prior.prior[v].values.reshape(500, 3) for v in ("alpha", "beta", "lam")))
print("prior predictive sales, 5/50/95%:", np.percentile(prior_y, [5, 50, 95]).round(1))
print("observed sales, min/median/max:  ", np.round([y.min(), np.median(y), y.max()], 1))
print("prior return on spend, 5/50/95% (all channels):", np.percentile(prior_roi, [5, 50, 95]).round(2))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
axes[0].hist(prior_y[:, ::20].ravel(), bins=80, range=(-30, 70), color=LIGHT, density=True, label="prior predictive")
axes[0].hist(y.ravel(), bins=40, color=BLUE, alpha=0.7, density=True, label="observed")
axes[0].set_xlabel("weekly sales per 1,000 residents")
axes[0].legend(frameon=False)
axes[1].hist(prior_roi.ravel(), bins=60, range=(0, 3), color=LIGHT, density=True)
for i, c in enumerate(CHANNELS):
    axes[1].axvline(ROI_TRUE[c], color=[BLUE, ORANGE, AQUA][i], lw=2, label=f"true {c}")
axes[1].set_xlabel("return on spend implied by the prior")
axes[1].legend(frameon=False)
fig.tight_layout();

# %% [markdown]
# The prior predictive covers the observed range with room to spare; the returns on spend it
# implies run from nearly zero to above one dollar per dollar, a range wide enough not to decide
# the answer and narrow enough to rule out absurd ones.
#
# ### Fit 1: forward fill everything
#
# The first fit is the pipeline default: demand and price forward filled to weeks, the vendor's
# estimate plugged in as the competitor series. For reference, the second fit is an **oracle** that
# has the true weekly demand, price and competitor spend: the best any of our models can do with
# this specification and this much data.

# %%
idata_ff = fit("forward fill", m_ff)
idata_oracle = fit("oracle (weekly truth)", build_mmm(demand, price, comp="true"))

# %% [markdown]
# The oracle recovers all three returns, so the model and the data are good enough when the
# controls are measured weekly. Forward filling is not: it more than triples the return on search,
# gives TV about a quarter less than it earns, and rates both wrong answers with confident
# intervals that exclude the truth. Radio comes out close.
#
# ### Why search takes the credit
#
# The monthly figure keeps the average of the demand index and throws away its movement inside the
# month. That movement still drives sales, so it ends up in the residual, and the media plan is
# correlated with it: the planners bought search on clicks, and clicks follow demand week by week.
# A regression credits search with the part of demand it can no longer see. The figure plots the
# fill error (true weekly demand minus the forward-filled value) against national search spend in
# the same week.

# %%
fill_error = demand - dem_ff
search_nat = (SPEND["Search"] * pop[:, None]).sum(0) / pop.sum()
r_err = np.corrcoef(fill_error, search_nat)[0, 1]
print(f"sd of the weekly demand index {demand.std():.2f}; root-mean-square forward-fill error {np.sqrt(np.mean(fill_error**2)):.2f}")
print(f"correlation of the fill error with national search spend: {r_err:.2f}")
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(fill_error, search_nat, s=14, color=BLUE, alpha=0.7)
ax.set_xlabel("demand the monthly figure missed (true weekly - forward filled)")
ax.set_ylabel("search, $ per 1,000 residents")
ax.set_title(f"Within-month demand and search spend, r = {r_err:.2f}", loc="left")
fig.tight_layout();

# %% [markdown]
# Forward filling leaves a weekly error about a third the size of the demand index's own
# variation, and that error moves with search spend. This is the general rule for any monthly control in a
# weekly model: what matters is not how much of the control's variation is lost, but whether the
# lost part is correlated with a media plan. A control that only moves between months (a tax
# change, a store count) can be forward filled without harm; a control that moves within the month
# and that planners react to cannot.
#
# > **The choice.** Kept: forward fill as the baseline every other model is compared with.
# > Considered: aggregating sales and media to months and fitting a monthly model, which removes the
# > mismatch at the price of a quarter as many observations and an adstock that cannot be resolved
# > below a month. Rejected here because the media and the KPI are weekly and the problem is the
# > controls; it would be the right call if the KPI itself were monthly.

# %% [markdown]
# ## D · Monthly controls in a weekly model
#
# ### Interpolation as a conditional mean
#
# A smooth weekly path whose monthly averages match the monthly figures is the classic answer of
# temporal disaggregation (Denton 1971). The Bayesian version makes the smoothness explicit: give
# the weekly path a Gaussian-process prior with a squared-exponential kernel $K$, observe its
# monthly averages $\bar x = A x$, and take the conditional mean
#
# $$\hat x = m + K A^\top (A K A^\top + \epsilon I)^{-1} (\bar x - m).$$
#
# The length scale is an assumption. A monthly series has no information about how fast its
# weekly path wiggles, so we pick six weeks, a guess that is a little slower than the truth's four
# and a value an analyst might choose for a macro index without knowing better. The conditional
# mean is computed once, in NumPy, and plugged in: a **two-stage** approach.

# %%
def gp_interpolate(x_m, ell=6.0, nugget=1e-4):
    K = np.exp(-0.5 * ((tt[:, None] - tt[None]) / ell) ** 2)
    m0 = x_m.mean()
    return m0 + K @ A.T @ np.linalg.solve(A @ K @ A.T + nugget * np.eye(M), x_m - m0)


dem_gp = gp_interpolate(demand_m)
prc_gp = np.stack([gp_interpolate(p) for p in price_m])
rms = lambda e: np.sqrt(np.mean(e**2))
err = pd.DataFrame({
    "forward fill": [rms(demand - dem_ff), rms(price - prc_ff), rms((price - prc_ff)[promo == 1])],
    "GP interpolation": [rms(demand - dem_gp), rms(price - prc_gp), rms((price - prc_gp)[promo == 1])],
}, index=["demand index", "price index, all weeks", "price index, promotion weeks"])
print("Root-mean-square error of the weekly series rebuilt from monthly figures:")
print(err.round(2))

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
sl = slice(40, 92)
axes[0].plot(weeks[sl], demand[sl], color=INK, lw=1.8, label="true weekly")
axes[0].plot(weeks[sl], dem_ff[sl], color=ORANGE, lw=1.3, drawstyle="steps-post", label="forward fill")
axes[0].plot(weeks[sl], dem_gp[sl], color=BLUE, lw=1.6, ls="--", label="GP interpolation")
axes[0].set_ylabel("demand index")
axes[0].legend(frameon=False, ncol=3, loc="upper left")
g0 = 0
axes[1].plot(weeks[sl], price[g0, sl], color=INK, lw=1.8)
axes[1].plot(weeks[sl], prc_ff[g0, sl], color=ORANGE, lw=1.3, drawstyle="steps-post")
axes[1].plot(weeks[sl], prc_gp[g0, sl], color=BLUE, lw=1.6, ls="--")
for t_ in np.where(promo[g0, sl] == 1)[0]:
    axes[1].axvspan(weeks[sl][t_] - pd.Timedelta(days=3), weeks[sl][t_] + pd.Timedelta(days=3), color=RED, alpha=0.15, lw=0)
axes[1].set_ylabel(f"price index, region {g0 + 1}")
axes[1].set_title("Shaded: promotion weeks", loc="left", fontsize=10)
fig.tight_layout();

# %% [markdown]
# The interpolated demand index follows the true weekly path closely, with about a quarter of the
# forward-fill error. Price is a different story. Its smooth part is recovered just as well, but
# a promotion week is a one-week dip, and its monthly average spreads it over the whole month as a
# shallow dent. No smooth interpolation, and no other method that sees only monthly figures, can
# put the dip back in its week. In the promotion weeks the interpolation misses by almost as much as
# forward filling.

# %%
idata_gp = fit("GP interpolation", build_mmm(dem_gp, prc_gp))

# %% [markdown]
# Interpolation repairs most of the damage: TV is back near the truth and search falls from more
# than three times its true return to about a third too high. What is left of the search bias is the
# promotion weeks. Search also follows low prices, a promotion week is a week of very low price, and
# its sales lift is now missing from the price term.
#
# ### The promotion calendar: a weekly proxy beats any interpolation
#
# The fix is not a better interpolation but a different piece of data. Retailers that report
# prices monthly almost always have the **promotion calendar** weekly, because it is a plan rather
# than a measurement. Adding a promotion indicator to the model lets the model attribute the lift
# of a promotion week to the promotion.

# %%
idata_promo = fit("GP interpolation + promotion indicator", build_mmm(dem_gp, prc_gp, promo_flag=True))

# %% [markdown]
# Half a fix. Search moves closer to the truth, but radio now falls below its interval. The
# interpolated price still carries the promotion as a shallow dent across the whole month, so the
# price term predicts a lift in ordinary weeks of a promotion month and too little in the promotion
# week itself; the indicator mops up what it can, and radio, which ran in every promotion week,
# shares in the correction. Adding the proxy as one more regressor does not repair a control that
# was rebuilt without it.
#
# ### Promotion-aware disaggregation
#
# The proxy belongs inside the disaggregation. If the weekly price is a smooth regular price minus
# a dip $\delta$ in promotion weeks, $p_{gt} = s_{gt} - \delta\, \text{promo}_{gt}$, then its
# monthly average is $A s_g - \delta\, A\, \text{promo}_g$, and the monthly share of promotion
# weeks is known. Two steps follow. First estimate the dip from the monthly figures alone, by
# regressing each region's monthly price on its monthly promotion share (the smooth regular price
# is the noise in that regression). Then interpolate the regular price from
# $\bar p_m + \hat\delta\, \overline{\text{promo}}_m$ and subtract the dip in the promotion
# weeks. This is Chow & Lin's (1971) recipe in miniature: a related weekly indicator carries the
# within-month structure that a smooth interpolation cannot invent.

# %%
promo_m = promo @ A.T                                         # share of promotion days, (G, M)
xc = promo_m - promo_m.mean(1, keepdims=True)
yc = price_m - price_m.mean(1, keepdims=True)
dip_hat = -(xc * yc).sum() / (xc * xc).sum()                  # within-region regression slope
prc_pa = np.stack([gp_interpolate(p + dip_hat * s) for p, s in zip(price_m, promo_m)]) - dip_hat * promo
print(f"estimated promotion dip {dip_hat:.2f} (truth 0.80)")
print(f"root-mean-square price error: all weeks {rms(price - prc_pa):.2f}, "
      f"promotion weeks {rms((price - prc_pa)[promo == 1]):.2f}")
idata_pa = fit("promotion-aware interpolation", build_mmm(dem_gp, prc_pa, promo_flag=True))

# %% [markdown]
# The estimated dip, 0.95 against a true 0.80, is rough, because the smooth regular price is a
# noisy background for a regression on 432 region-months. It is good enough: the rebuilt price
# misses the promotion weeks by a fifth of what plain interpolation did, and all three returns now
# sit inside their intervals, search within about 10% of the truth and radio back where it belongs.
#
# ### A joint model: the weekly path as a latent variable
#
# The two-stage approach plugs in one weekly path as if it were known. The fully Bayesian
# alternative makes the weekly demand and price paths parameters: each is a Hilbert-space Gaussian
# process (Solin & Särkkä 2020; Riutort-Mayol et al. 2023) with 45 basis functions over the three
# years, its length scale learned with a log-normal prior centred on six weeks, and its monthly
# averages observed through $A$ with a tiny noise. The price paths also get the promotion dip
# $\delta$ as a parameter, so the joint model does the promotion-aware disaggregation in one step. The sales data now inform the weekly paths too:
# if a dip in sales in the middle of a month is best explained by a dip in demand, the latent path
# can move there, within what the monthly averages allow.

# %%
idata_joint = fit("joint latent HSGP", build_mmm("latent", "latent", promo_flag=True))
dem_draws = idata_joint.posterior["demand_w"].stack(s=("chain", "draw")).values
print(f"posterior length scale of the demand path: {float(idata_joint.posterior['ell_demand'].median()):.1f} weeks "
      f"(prior median 6, truth 4)")
print(f"root-mean-square error of the posterior mean demand path {rms(dem_draws.mean(1) - demand):.3f}, "
      f"of the GP interpolation {rms(dem_gp - demand):.3f}")
print(f"promotion dip in the price index: {float(idata_joint.posterior['promo_dip'].median()):.2f} (truth 0.80)")

# %%
fig, ax = plt.subplots(figsize=(11, 3.4))
qs = np.percentile(dem_draws - demand[:, None], [5, 50, 95], axis=1)
ax.axhline(0, color=INK, lw=1)
ax.fill_between(weeks, qs[0], qs[2], color=BLUE, alpha=0.25, lw=0, label="joint model, 90% band")
ax.plot(weeks, qs[1], color=BLUE, lw=1.2, label="joint model, median")
ax.plot(weeks, dem_gp - demand, color=ORANGE, lw=1.2, ls="--", label="two-stage GP interpolation")
ax.set_ylabel("error in the demand index")
ax.legend(frameon=False, ncol=3, loc="upper left")
ax.set_title("Weekly demand rebuilt from monthly averages: error against the truth", loc="left")
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
fig.tight_layout();
del dem_draws

# %% [markdown]
# The joint model learns a length scale of about three and a half weeks, close to the true four:
# the monthly figures cannot say how fast demand moves, but weekly sales can. Its demand path is
# about four times closer to the truth than the interpolation. Both are nearly exact in the middle
# of the series; the interpolation's errors pile up at the ends, where the last month is only
# partly covered and the guessed six-week length scale overshoots, while the joint model's band
# widens there instead. It also recovers the promotion dip almost exactly (0.78 against 0.80), where the
# monthly regression said 0.95. The returns on spend move less than the paths do: all three stay
# inside their intervals, with search now a little below the truth instead of a little above. The
# price is time, about thirty times the two-stage fit. With a control this smooth, the two-stage
# answer is close enough; the joint model earns its cost when the length scale or the dip is hard
# to guess, and as a check on the guesses.
#
# > **The choice.** Kept: promotion-aware two-stage interpolation as the working model, because it
# > is cheap and its returns agree with the joint model's within their intervals. Kept as a check: the
# > joint model, whose learned length scale tells us whether the guessed one was reasonable.
# > Considered: linear interpolation between month midpoints, which is the GP answer with a cruder
# > kernel and does not preserve the monthly averages. What would change our mind: a control with
# > within-month structure that is not smooth and has no weekly proxy (paydays, weather), where the
# > joint model's ability to learn from sales becomes the only source of weekly information.

# %% [markdown]
# ## E · Competitor spend that is only guessed
#
# ### Regression dilution
#
# The vendor's estimate is wrong in three ways: it captures 70% of the spend, it has month-to-month
# noise, and it is monthly. The first is harmless on the log scale, because a constant factor
# becomes a constant shift that the intercept absorbs: we can only ever learn the effect per
# **vendor-measured** dollar, and in logs that is the same thing. The other two dilute the
# coefficient. Compare the competitor coefficient across the fits so far.

# %%
print("competitor effect b_comp per unit of log spend (truth -1.0); demand effect b_dem (truth 2.0):")
for name, idata_ in [("oracle (weekly truth)", idata_oracle), ("forward fill", idata_ff),
                     ("promotion-aware interpolation", idata_pa)]:
    b = idata_.posterior["b_comp"].values.ravel()
    d = idata_.posterior["b_dem"].values.ravel()
    print(f"  {name:38s} b_comp {np.median(b):6.2f} [{np.percentile(b, 5):.2f}, {np.percentile(b, 95):.2f}]"
          f"   b_dem {np.median(d):5.2f} [{np.percentile(d, 5):.2f}, {np.percentile(d, 95):.2f}]")

# %% [markdown]
# With the vendor's figure plugged in, the competitor effect is less than half its true size, and
# confidently so. It also leaks: competitor spend rises with demand, so whatever part of its
# effect the noisy series cannot carry moves to the demand coefficient, which is underestimated in
# every fit without the weekly truth. The media returns are not much affected here, because no
# media plan in this market follows competitor spend directly; a brand that answers its
# competitors' bursts would have its own media biased as well.
#
# ### A measurement-error model with an exposure model
#
# The textbook fix treats the true series as a latent variable with two parts (Carroll et al. 2006;
# Gustafson 2004). A **measurement model** says how the vendor's figure relates to the truth: the
# log of the month's average, observed with log-normal noise of standard deviation $\tau$. An
# **exposure model** says what the latent series looks like, and it is where weekly information
# comes in. Competitors spend into the season and into demand, so the latent weekly log spend is
#
# $$\ell_t = c_0 + k_d\, \hat d_t + \textstyle\sum_k \kappa_k f_k(t) + r_{m(t)}, \qquad \log \textstyle\sum_t A_{mt}\, e^{\ell_t} \sim N(\log \text{vendor}_m - \text{shift},\ \tau^2),$$
#
# with the GP-interpolated weekly demand $\hat d_t$, the same Fourier terms, and a monthly residual
# $r_m$; the shift is the centring of the vendor's log series, which the intercept absorbs. This
# is Chow & Lin's (1971) idea of disaggregating a low-frequency series with a related
# high-frequency indicator, inside the MMM. The vendor quoted an accuracy of about 25%, so $\tau$
# gets a log-normal prior with median 0.25 and a log-scale spread of 0.3.
#
# #### Failure: a posterior with two modes
#
# Fitted as written, with a symmetric Normal(0, 3) prior on the competitor coefficient:

# %%
idata_me_free = fit("measurement error, symmetric prior", build_mmm(dem_gp, prc_pa, comp="me", promo_flag=True))
b_free = idata_me_free.posterior["b_comp"].values
print("b_comp median by chain:", np.median(b_free, axis=1).round(2))

# %% [markdown]
# Three of the four chains settle on a positive effect of about 3.5 and one near the truth, and
# the r-hat says so. The model has a symmetry: the latent series enters
# the sales equation only through the product $\beta_c \ell_t$, and the vendor's figure pins down
# its monthly level but only loosely, so a chain can explain the sales-relevant part with a
# positive coefficient and a latent series that moves the other way. The fix is knowledge we have
# and did not use: more competitor spend does not raise our sales. Constraining $\beta_c \le 0$ (a
# negative half-normal with scale 3) removes the mirror mode.

# %%
idata_me = fit("measurement error, b_comp <= 0", build_mmm(dem_gp, prc_pa, comp="me", promo_flag=True,
                                                            comp_sign="negative"))
b_me = idata_me.posterior["b_comp"].values.ravel()
tau_post = idata_me.posterior["tau"].values.ravel()
print(f"b_comp {np.median(b_me):.2f} [{np.percentile(b_me, 5):.2f}, {np.percentile(b_me, 95):.2f}] (truth -1.0)")
print(f"vendor noise tau {np.median(tau_post):.2f} [{np.percentile(tau_post, 5):.2f}, {np.percentile(tau_post, 95):.2f}] (truth 0.25)")

# %% [markdown]
# The competitor coefficient moves from less than half its size towards the truth, with an interval
# more than three times as wide as the plug-in's that just contains it; the vendor's noise level
# is learned close to its true 0.25. That width is the honest price of a guessed
# covariate: the plug-in's narrow interval was narrow because it pretended the vendor's figure was
# exact.
#
# ### How much does the answer depend on the vendor's accuracy?
#
# The vendor's noise level is mostly a prior assumption: the data say something about it, but not
# much. We refit with $\tau$ fixed at 0.10, 0.25 and 0.50 to see what the assumption decides.

# %%
TAU_GRID = [0.10, 0.25, 0.50]
tau_rows = []
for tau_ in TAU_GRID:
    name_ = f"measurement error, tau fixed at {tau_:.2f}"
    idata_t = fit(name_, build_mmm(dem_gp, prc_pa, comp="me", promo_flag=True, tau=tau_, comp_sign="negative"))
    b = idata_t.posterior["b_comp"].values.ravel()
    roi_md = np.median(ROI[name_], axis=0)
    tau_rows.append(dict(tau=tau_, b_comp=np.median(b), lo=np.percentile(b, 5), hi=np.percentile(b, 95),
                         **{f"ROI {c}": roi_md[i] for i, c in enumerate(CHANNELS)}))
    del idata_t
tau_table = pd.DataFrame(tau_rows).set_index("tau")
print(tau_table.round(2))

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
ax = axes[0]
for name, idata_, col in [("plug-in vendor estimate", idata_pa, ORANGE),
                          ("measurement error, symmetric prior", idata_me_free, MUTED),
                          ("measurement error, b_comp <= 0", idata_me, BLUE)]:
    ax.hist(idata_.posterior["b_comp"].values.ravel(), bins=90, range=(-3, 6), density=True,
            histtype="step" if col == MUTED else "stepfilled", color=col, alpha=0.9 if col == MUTED else 0.55,
            lw=1.5, label=name)
ax.axvline(-1, color=INK, ls="--", lw=1.2, label="truth")
ax.set_xlabel("competitor effect per unit of log spend")
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
ax.errorbar(tau_table.index, tau_table["b_comp"], yerr=[tau_table["b_comp"] - tau_table["lo"], tau_table["hi"] - tau_table["b_comp"]],
            fmt="o-", color=BLUE, capsize=4)
ax.axhline(-1, color=INK, ls="--", lw=1.2)
ax.axvspan(np.percentile(tau_post, 5), np.percentile(tau_post, 95), color=AQUA, alpha=0.15, lw=0, label="posterior of tau, 90%")
ax.set_xlabel("assumed vendor noise tau")
ax.set_ylabel("b_comp, median and 90%")
ax.legend(frameon=False)
fig.tight_layout();

# %% [markdown]
# The left panel shows the three versions side by side: the plug-in's narrow posterior far from the
# truth, the symmetric model's two modes, and the constrained model's wide posterior that contains
# the truth. The right panel shows that the assumed vendor accuracy moves the competitor effect a
# great deal (the run with $\tau$ fixed at 0.5 also reports a handful of divergences: the more
# loosely the vendor pins the latent series, the harder it is to sample). A vendor believed to be
# accurate to 10% gives nearly the plug-in answer, one believed
# to be off by half gives a competitor effect that is larger and much less certain. The media returns
# in the table hardly move across the three assumptions. That is the useful separation: the
# competitor coefficient is a question about the vendor's accuracy, which a validation study
# (comparing the vendor's figures with a competitor's published spend, or with our own spend as the
# vendor measures it) can answer; the media returns are not hostage to it in this market.

# %% [markdown]
# ## F · National TV in a regional panel
#
# ### What identifies a national medium
#
# Search and radio vary across regions in the same week, so a regional panel can compare a region
# that spent with one that did not while the national calendar is held fixed. TV cannot be compared
# that way: the national buy reaches every region the same week, and its only regional variation is
# the delivery index, a fixed multiplier per region. Every model so far identified TV from its
# movement over time against a smooth baseline of trend, season, demand and competitors. If that
# baseline is wrong in a way that lines up with the TV flights, TV absorbs the error, and the
# regions do not help.
#
# The robust alternative replaces the whole national part of the baseline with a free **effect per
# week** (a zero-sum normal over the 156 weeks). Week effects absorb everything that is common to
# all regions in a week: the season, the trend, and the national demand index and competitor spend,
# so their monthly granularity and the vendor's guesswork stop mattering at all. The price is TV.
# With week effects, TV is identified only through the delivery index: regions with more TV
# delivery should rise more in TV weeks, and with saturation the response is not even proportional.

# %%
idata_week = fit("week effects", build_mmm(None, prc_pa, promo_flag=True, baseline="week"),
                 target_accept=0.95, draws=2000)
print(az.summary(idata_week, var_names=["alpha", "beta", "lam"], round_to=2)[["mean", "sd", "r_hat", "ess_bulk"]])

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for i, c in enumerate(CHANNELS):
    ax = axes[i]
    rng_ = (0, 1.6)
    ax.hist(prior_roi[:, i], bins=60, range=rng_, density=True, color=LIGHT, label="prior")
    ax.hist(ROI["promotion-aware interpolation"][:, i], bins=60, range=rng_, density=True, color=ORANGE,
            alpha=0.6, label="smooth national baseline")
    ax.hist(ROI["week effects"][:, i], bins=60, range=rng_, density=True, color=BLUE,
            alpha=0.6, label="week effects")
    ax.axvline(ROI_TRUE[c], color=INK, ls="--", lw=1.2, label="truth")
    ax.set_title(c, loc="left")
    ax.set_xlabel("return on spend")
    ax.set_yticks([])
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout();

# %% [markdown]
# The summary shows where the strain is: TV's ceiling has an r-hat near 1.08 and an effective
# sample size of about 50, because with week effects TV's ceiling, rate and carryover are tied
# together by a few region-level contrasts. That is too few draws to trust the tails of TV's
# interval to two decimals; a longer run would firm them up, but would not narrow them. Search and radio barely notice the change of baseline: their
# information comes from differences between regions, and week effects do not touch it. TV's
# interval for the return on spend is more than three times as wide. It
# still contains the truth and still learns something beyond the prior, all of it from the delivery
# index. The two fits answer different questions about TV. The smooth baseline asks the data to
# believe in its trend, season and controls, and in return gives a narrow interval; the week-effects
# model believes in nothing national and gives an interval wide enough to be honest about how
# little a regional panel can say about a national medium. If the two disagreed, we would trust the
# week effects. Here they agree, which is the best evidence we have that the smooth baseline is
# not misleading TV.
#
# > **The choice.** Kept: both, as a pair. The smooth baseline is the main model for all three
# > channels; the week-effects fit is its robustness check for TV and the cleanest estimate for the
# > regional channels. Considered: a national TV experiment (a regional holdout, where TV is
# > switched off in some regions for some weeks), which would turn TV into a regional medium for a
# > few weeks and is the real fix; a model cannot create variation the media plan did not.

# %% [markdown]
# ## G · Every model against the truth
#
# ### The scoreboard
#
# Every fit returns the same three numbers, so we can grade them on one figure.

# %%
order = ["forward fill", "GP interpolation", "GP interpolation + promotion indicator", "promotion-aware interpolation",
         "joint latent HSGP", "measurement error, b_comp <= 0", "week effects", "oracle (weekly truth)"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for i, c in enumerate(CHANNELS):
    ax = axes[i]
    for k, name in enumerate(order):
        lo, md, hi = np.percentile(ROI[name][:, i], [5, 50, 95])
        col = BLUE if lo <= ROI_TRUE[c] <= hi else RED
        ax.plot([lo, hi], [k, k], color=col, lw=3, solid_capstyle="round")
        ax.plot(md, k, "o", color="white", mec=col, mew=2, ms=7)
    ax.axvline(ROI_TRUE[c], color=INK, ls="--", lw=1.2)
    ax.set_title(f"{c}  (true {ROI_TRUE[c]:.2f})", loc="left")
    ax.set_xlabel("median and 90% interval")
axes[0].set_yticks(range(len(order)), order)
axes[0].invert_yaxis()
fig.suptitle("Blue: the 90% interval contains the true return; red: it does not", x=0.01, ha="left", fontsize=10)
fig.tight_layout();

score = pd.DataFrame({name: {**{f"{c} error": np.median(ROI[name][:, i]) / ROI_TRUE[c] - 1 for i, c in enumerate(CHANNELS)},
                             "covered of 3": sum(np.percentile(ROI[name][:, i], 5) <= ROI_TRUE[c] <= np.percentile(ROI[name][:, i], 95)
                                                 for i, c in enumerate(CHANNELS)),
                             "seconds": TIMES[name]} for name in order}).T
print(score.round(2))

# %% [markdown]
# Forward filling misses TV and search, search by a factor of three. Plain interpolation fixes TV
# but still overstates search by about a third, and the promotion indicator as an extra regressor
# trades that error for one in radio. Promotion-aware interpolation is the first model to cover
# all three returns, and every model built on it (the joint model, the measurement-error model,
# week effects) covers them too. The oracle row is the floor: with the weekly truth in hand, the
# intervals are hardly narrower than the promotion-aware model's.
#
# ### Posterior predictive check of the working model
#
# The working model is the measurement-error fit: GP-interpolated controls, the promotion calendar,
# the competitor series as a latent variable. We check that its predictions cover national weekly
# sales and the regional weeks one by one.

# %%
with build_mmm(dem_gp, prc_pa, comp="me", promo_flag=True, comp_sign="negative"):
    ppc = pm.sample_posterior_predictive(idata_me, random_seed=RANDOM_SEED, progressbar=False)
y_rep = ppc.posterior_predictive["y"].stack(s=("chain", "draw")).values          # (G, T, S)
nat_rep = (y_rep * pop[:, None, None]).sum(0) / pop.sum()
lo, hi = np.percentile(y_rep, [5, 95], axis=2)
print(f"share of region-weeks inside the 90% predictive interval: {((y >= lo) & (y <= hi)).mean():.1%}")
fig, ax = plt.subplots(figsize=(11, 3.4))
q = np.percentile(nat_rep, [5, 50, 95], axis=1)
ax.fill_between(weeks, q[0], q[2], color=BLUE, alpha=0.25, lw=0, label="90% predictive")
ax.plot(weeks, q[1], color=BLUE, lw=1)
ax.plot(weeks, nat_sales, color=INK, lw=1, label="observed")
ax.set_ylabel("sales per 1,000 residents")
ax.legend(frameon=False, loc="upper left")
ax.set_title("National weekly sales: observed and posterior predictive", loc="left")
fig.tight_layout();
del ppc, y_rep

# %% [markdown]
# The predictive band follows national sales through the seasons and the TV flights, and the
# share of individual region-weeks inside their 90% interval is close to 90%. A predictive check
# cannot tell us whether search's return is right: a model can fit sales closely while dividing
# the credit wrongly between a control and a media plan that move together. That is why the
# grading above needed a simulation, and why, with real data, the check that matters is an
# experiment.

# %%
print(f"total run time {time.time() - T_START:.0f} s")

# %% [markdown]
# ## Summary
#
# - **Forward filling a monthly control is a confounding problem, not a rounding problem.** Repeating
#   the monthly demand index for every week left a weekly error correlated with search spend, and
#   search's return came out at three times its true value with an interval far from the truth. The
#   rule: a monthly control hurts when its within-month movement drives sales and a media plan
#   follows it.
# - **A day-weighted calendar matrix is the whole calendar problem.** One matrix maps any weekly
#   series to monthly averages, handles weeks that straddle months, and serves interpolation, the
#   joint model and the competitor's measurement model alike.
# - **Interpolation recovers what is smooth, not what is spiky.** GP interpolation (a conditional
#   mean given the monthly averages) cut the demand error by about three quarters and fixed TV, but
#   could not put promotion weeks back. The weekly promotion calendar could, but only inside the
#   disaggregation: as an extra regressor it moved the error from search to radio, while
#   promotion-aware interpolation brought all three returns inside their intervals.
# - **The joint latent model learned what the two-stage model had to guess.** It found a length
#   scale of about 3.5 weeks (6 guessed, 4 true), a demand path four times closer to the truth and
#   the promotion dip almost exactly, at about thirty times the cost; the returns stayed within the
#   two-stage model's intervals.
# - **A guessed covariate dilutes its own coefficient.** The vendor's estimate gave a competitor
#   effect less than half its true size with a confident interval. A measurement-error model with
#   an exposure model moved it towards the truth with an honest, wider interval, after a sign
#   constraint removed a mirror mode. The vendor's capture rate does not matter on the log scale; its
#   noise level does, and only a validation study can pin it down.
# - **A regional panel cannot see a national medium.** Week effects make the national controls'
#   granularity irrelevant and keep search and radio precise, but leave TV identified only by
#   differences in delivery between regions, with an interval more than three times wider and
#   slowly mixing TV parameters. Agreement between
#   the smooth-baseline and week-effects fits is the evidence that the smooth baseline is not
#   misleading TV; a regional TV holdout is the real fix.
#
# ## Try it yourself
#
# 1. Make the demand index rougher (a length scale of two weeks instead of four) and refit the
#    two-stage and joint models. At what point does the guessed six-week length scale start to
#    bias search, and does the joint model's learned length scale catch it?
# 2. Make competitors answer our TV: add 0.3 times the log of one plus national TV spend to the log
#    of the true competitor spend. Which media returns does the plug-in vendor estimate now bias,
#    and does the measurement-error model fix them?
# 3. Give TV regional variation for a few weeks: switch it off in four regions for eight weeks (a
#    holdout) and refit the week-effects model. How much narrower does TV's interval get, and how
#    does that compare with the gain from three more years of data without a holdout?
#
# ## References
#
# - Carroll, R. J., Ruppert, D., Stefanski, L. A. & Crainiceanu, C. M. (2006). *Measurement Error in Nonlinear Models*, 2nd ed. Chapman & Hall/CRC.
# - Chan, D. & Perry, M. (2017). Challenges and opportunities in media mix modeling. Google Inc.
# - Chow, G. C. & Lin, A. (1971). Best linear unbiased interpolation, distribution, and extrapolation of time series by related series. *Review of Economics and Statistics* 53(4), 372-375.
# - Denton, F. T. (1971). Adjustment of monthly or quarterly series to annual totals: an approach based on quadratic minimization. *Journal of the American Statistical Association* 66(333), 99-102.
# - Fuller, W. A. (1987). *Measurement Error Models*. Wiley.
# - Gustafson, P. (2004). *Measurement Error and Misclassification in Statistics and Epidemiology*. Chapman & Hall/CRC.
# - Jin, Y., Wang, Y., Sun, Y., Chan, D. & Koehler, J. (2017). Bayesian methods for media mix modeling with carryover and shape effects. Google Inc.
# - Riutort-Mayol, G., Bürkner, P.-C., Andersen, M. R., Solin, A. & Vehtari, A. (2023). Practical Hilbert space approximate Bayesian Gaussian processes for probabilistic programming. *Statistics and Computing* 33, 17.
# - Solin, A. & Särkkä, S. (2020). Hilbert space methods for reduced-rank Gaussian process regression. *Statistics and Computing* 30, 419-446.
# - Wang, Y., Jin, Y., Sun, Y., Chan, D. & Koehler, J. (2017). A hierarchical Bayesian approach to improve media mix models using category data. Google Inc.
