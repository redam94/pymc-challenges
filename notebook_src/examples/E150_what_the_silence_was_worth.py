# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E150 · What the silence was worth: dark weeks and total ROI in a Bayesian marketing mix model
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth, on the design of Quintero & Lesaffre (2026, arXiv 2612.22312): an iced-tea brand selling in **10 regions** over **104 weeks**, with three media channels whose sales response saturates and carries over. The same yearly budget is laid out on three calendars: **always-on**, a **four-week annual blackout**, and a **two-on/two-off pulse**. More than **2,100** data sets are simulated and fitted in all, some with 30 regions, some summed to a national series, some with a season the model was not told about. Only a simulation knows what a channel's sales would have been at zero spend |
# | **You will learn** | Why **total ROI** depends on response at zero spend while **marginal ROI** does not, and what an always-on budget can say about each · the paper's Bayesian MMM in PyMC: normalised geometric **adstock**, **tanh saturation**, priors on scaled data · what those priors imply for ROI before any data · why good fit and good coverage of sales say nothing about total ROI · **Rao-Blackwellised importance sampling**: integrating the linear part out so that a full posterior takes a fraction of a second, checked against NUTS · bias, RMSE and coverage over replicate data sets, beside the paper's numbers · how the **saturation prior** picks the sign of the bias · the **price of dark weeks** against the decisions they improve · dark weeks in the slow season: confounding with demand, and a **staggered** design with **week effects** that removes it |

# %%
import os

for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v_] = "1"  # chains and replicate fits run as threads: one BLAS pool each would fight over the cores

import logging
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import gamma as gamma_dist

RANDOM_SEED = 150
az.style.use("arviz-variat")
logging.getLogger("pymc").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="arviz")
warnings.filterwarnings("ignore", category=UserWarning, message="PyTensor could not link to a BLAS")
sys.modules.pop("jax", None)  # arviz leaves a lazy jax stub that makes matplotlib import all of JAX
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)
T_START = time.time()

BLUE, ORANGE, AQUA, PURPLE, RED = "#2a78d6", "#eb6834", "#1baf7a", "#8c5ac8", "#c8384e"
INK, MUTED, LIGHT = "#222222", "#8a8984", "#d9d8d3"
CAL_COL = {"always-on": BLUE, "blackout": ORANGE, "pulse": AQUA}
print(f"PyMC {pm.__version__}, ArviZ {az.__version__}")

# %% [markdown]
# ## The setting
#
# An iced-tea brand has bought paid social every week for as long as anyone in the marketing team
# can remember. The spend goes up and down with the plan, but it never stops, and the same is true
# of online video and display. In December the finance director asks a simple question about social:
# over the last two years, how many dollars of sales came back for each dollar spent? The brand
# keeps a third of every sales dollar as margin, so the channel has to return \$3.00 in sales per
# dollar to pay for itself. Above three it stays in next year's budget. Below three it goes, and
# roughly \$155,000 a year across the ten sales regions goes somewhere else.
#
# The team runs a Bayesian marketing mix model, gets a number, and has reason to feel good about it:
# the chains mix, the residuals look like noise, the fitted line follows sales. The truth in this
# story is that social returns \$3.76. If the model says 2.9, the brand cuts a channel that was
# earning about 25 cents of profit on every dollar and will find out, slowly, from a sales line that
# sags and has a dozen other explanations.
#
# What makes the question hard is hidden in the word "return". Total ROI compares sales with the
# channel against sales **without** it, and nobody at the brand has seen a week without it. The data
# record what happens when weekly spend in a region moves between about \$100 and \$650. The
# question asks about zero. Everything in between is an extrapolation by a saturation curve, and a
# Bayesian model will do it without complaint, using whatever its prior believes about curvature.
#
# Marginal ROI, the return on the next one percent of spend, is a different matter. It asks about
# the slope of the curve where the data are. E33 and E135 in this collection live on that side of
# the problem: one moves budget between channels at the margin, the other looks for the spend level
# where the curve goes flat. E142 watches a planner who always spends where the model says and so
# stops learning about the rest of the curve. An always-on channel is the same trap laid by habit.
#
# **Quintero & Lesaffre (2026), "Spending patterns, panel size, and ROI recovery in Bayesian
# marketing mix models: A simulation study" (arXiv 2612.22312)** measure how much this matters. They
# simulate brands from the very model they fit, so nothing is misspecified, and vary the spending
# calendar, the number of regions, the length of the panel and the priors. Their headline: with
# always-on spending, total ROI comes out 9.7% low on average while marginal ROI is off by only
# 2.0%. Four dark weeks a year cut the bias in total ROI to 3.6%, about what tripling the number of
# regions buys. They also find that the prior on saturation decides the size, and even the sign, of
# the always-on bias, and they warn that dark weeks cost sales and can be confounded with demand.
#
# We rebuild that study, then take it to the finance director's desk. What does the silence cost,
# when does it pay for itself, and what goes wrong when a planner puts the dark weeks where planners
# like to put them, in the slow season?
#
# | part | question | tool |
# |---|---|---|
# | A | What do three calendars do to the same budget? | the paper's simulator; true total and marginal ROI |
# | B | What does the model say for one brand, and how can we tell if it is wrong? | PyMC: prior predictive, NUTS, posterior predictive |
# | C | How do we fit it a thousand times? | importance sampling with the linear part integrated out |
# | D | Was the brand typical, and is a blackout worth twenty more regions? | 100 brands per calendar, 30 regions, national totals |
# | E | Who decides the always-on answer? | four saturation priors |
# | F | What does silence cost and what does it buy? | dark-week doses, a keep-or-cut decision |
# | G | What if the dark weeks fall in the slow season? | an unmodelled season, staggering, week effects in PyMC |
#
# ## A · One budget, three calendars
#
# ### The brand
#
# Sales in region $g$ and week $t$ are a regional baseline, a gentle national trend, three channel
# contributions and noise:
#
# $$y_{gt} = b_{0g} + 10\,t + \sum_{m=1}^{3} \beta\,\tanh\!\Big(\frac{\log 3}{2}\,\frac{x^*_{gmt}}{K}\Big) + \varepsilon_{gt}, \qquad b_{0g} \sim N(5000, 500^2), \quad \varepsilon_{gt} \sim N(0, 500^2).$$
#
# The tanh curve is the logistic saturation function common in media mix software. At exposure $K$
# it reaches half of its ceiling $\beta$, so $K$ is the **half-saturation point**. Exposure $x^*$ is
# spend after **adstock**: a weighted average of this week and the seven before, with weights
# proportional to $\alpha^l$ and scaled to sum to one, so a channel that spends a constant amount
# has exposure equal to its spend. We take the paper's hardest saturation setting for all three
# channels, $K = 150$, with $\alpha = 0.3$ and $\beta = 1500$. Planned spend follows an
# autoregression on the log scale around \$300 per region-week, twice the half-saturation point,
# with a coefficient of variation of one half. It is drawn independently of demand. That last
# assumption is generous to every model in this notebook until part G.
#
# ### The calendars
#
# The **always-on** calendar is the plan as drawn. The **blackout** calendar picks four consecutive
# weeks in each year for each channel, sets their spend to zero in every region, and moves the money
# in proportion to the four weeks before and the four after. The **pulse** calendar runs two weeks
# on and two weeks off, scaled up so that each region spends the same total. The paper describes the
# blackout's timing as common to all regions. For the pulse we first gave all regions the same cycle
# and got wider intervals than the paper reports; letting each region start at its own point of the
# cycle reproduces the paper's interval widths, so that is what we use, and we say so because we
# chose it after seeing the comparison.
#
# With the simulator we can compute the truth. **Total ROI** is the summed contribution against zero
# spend in all weeks, divided by spend. **Marginal ROI** is the change in contribution when the
# whole plan is scaled up by one percent, divided by the extra spend.

# %%
LOG3 = np.log(3.0)
LAGS = 8
CHANNELS = ["social", "video", "display"]
TRUTH = dict(alpha=0.3, K=150.0, beta=1500.0)


def adstock_weights(alpha):
    """Normalised geometric weights over LAGS weeks; alpha may have any shape."""
    w = np.asarray(alpha)[..., None] ** np.arange(LAGS)
    return w / w.sum(-1, keepdims=True)


def lagged(x):
    """(region, week, channel) spend -> (region, week, channel, lag); nothing was spent before week 1."""
    out = np.zeros(x.shape + (LAGS,))
    for l in range(LAGS):
        out[:, l:, :, l] = x[:, : x.shape[1] - l]
    return out


def contribution(x, alpha=TRUTH["alpha"], K=TRUTH["K"], beta=TRUTH["beta"]):
    """Weekly sales caused by each channel, and the adstocked exposure behind it."""
    e = lagged(x) @ adstock_weights(alpha)
    return beta * np.tanh(LOG3 * e / (2 * K)), e


def draw_brand(rng, G=10, T=104):
    """Everything about a brand that does not depend on the calendar: planned spend, intercepts, noise."""
    s2 = np.log(1 + 0.5 ** 2)                    # weekly spend has a coefficient of variation of 0.5
    z = np.empty((G, T, 3))
    z[:, 0] = rng.normal(size=(G, 3))
    for t in range(1, T):
        z[:, t] = 0.7 * z[:, t - 1] + np.sqrt(1 - 0.7 ** 2) * rng.normal(size=(G, 3))
    omega = rng.uniform(0.9, 1.1, size=(G, 1, 3))
    return dict(x0=300 * omega * np.exp(np.sqrt(s2) * z - s2 / 2),
                b0=rng.normal(5000, 500, size=G), eps=rng.normal(0, 500, size=(G, T)))


def blackout(x0, rng, weeks=4, starts=None, regions=None):
    """Each year, `weeks` consecutive weeks go dark and their spend moves to the 4 weeks on either side.

    By default one random block per channel and year, the same in all regions. `starts`
    (region x channel x year) sets the blocks by hand; `regions` limits the dark weeks to the first few."""
    G, T, C = x0.shape
    x = x0.copy()
    for c in range(C):
        for yr in range(T // 52):
            s = np.full(G, rng.integers(4, 52 - weeks - 3)) if starts is None else starts[:, c, yr]
            for g in range(G if regions is None else regions):
                a = 52 * yr + s[g]
                dark = np.arange(a, a + weeks)
                near = np.r_[np.arange(a - 4, a), np.arange(a + weeks, a + weeks + 4)]
                x[g, near, c] *= 1 + x[g, dark, c].sum() / x[g, near, c].sum()
                x[g, dark, c] = 0
    return x


def pulse(x0, rng):
    """Two weeks on, two weeks off, all year; each region and channel starts at its own point of the cycle."""
    G, T, C = x0.shape
    phase = rng.integers(0, 4, size=(G, 1, C))
    x = x0 * (((np.arange(T)[None, :, None] + phase) % 4) < 2)
    return x * x0.sum(1, keepdims=True) / x.sum(1, keepdims=True)


CALENDARS = {"always-on": lambda x0, rng: x0, "blackout": blackout, "pulse": pulse}


def run_calendar(brand, x, beta=TRUTH["beta"], season=0.0):
    """Sales under a spend plan, with the plan's true total and marginal ROI by channel."""
    con, e = contribution(x, beta=beta)
    con_up, _ = contribution(1.01 * x, beta=beta)
    y = brand["b0"][:, None] + 10 * np.arange(x.shape[1]) + con.sum(2) + season + brand["eps"]
    spend = x.sum((0, 1))
    return dict(x=x, y=y, e=e, con=con, roi=con.sum((0, 1)) / spend,
                mroi=(con_up - con).sum((0, 1)) / (0.01 * spend))


rows = []
for i in range(200):
    brand_ = draw_brand(np.random.default_rng([RANDOM_SEED, 0, i]))
    for cal, fn in CALENDARS.items():
        s_ = run_calendar(brand_, fn(brand_["x0"], np.random.default_rng([RANDOM_SEED, 1, i])))
        low = [np.quantile(s_["e"][..., 0], q) / TRUTH["K"] for q in (0.0, 0.01, 0.5)]
        rows.append((cal, s_["roi"].mean(), s_["mroi"].mean(), (s_["x"] == 0).mean(), *low))
true_tab = pd.DataFrame(rows, columns=["calendar", "true ROI", "true marginal ROI", "share of dark weeks", "lowest exposure / K",
                                       "1% exposure / K", "median exposure / K"]).groupby("calendar", sort=False).mean()
true_tab.insert(1, "ROI in the paper", [3.71, 3.57, 3.09])
print(true_tab.round(3).T)

# %%
brand = draw_brand(np.random.default_rng(RANDOM_SEED))
cal_rng = {k: np.random.default_rng([RANDOM_SEED, 7]) for k in CALENDARS}
year = {k: run_calendar(brand, fn(brand["x0"], cal_rng[k])) for k, fn in CALENDARS.items()}

fig = plt.figure(figsize=(12, 5.2))
gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1])
wk = np.arange(1, 105)
for j, (k, s_) in enumerate(year.items()):
    ax = fig.add_subplot(gs[j, 0])
    ax.bar(wk, s_["x"][0, :, 0], color=CAL_COL[k], width=1.0, alpha=0.85)
    ax.set_ylabel("spend (\\$)")
    ax.set_ylim(0, 1500)
    ax.set_title(f"{k}: social spend in region 1", fontsize=10)
    if j == 2:
        ax.set_xlabel("week")
ax = fig.add_subplot(gs[:, 1])
grid = np.linspace(0, 1000, 300)
ax.plot(grid, TRUTH["beta"] * np.tanh(LOG3 * grid / (2 * TRUTH["K"])), color=INK, lw=2)
ax.axvline(TRUTH["K"], color=MUTED, ls=":", lw=1)
ax.text(TRUTH["K"] + 10, 60, "half-saturation K", color=MUTED, fontsize=9)
bins = np.linspace(0, 1000, 51)
for j, (k, s_) in enumerate(year.items()):
    h, _ = np.histogram(s_["e"][..., 0], bins=bins)
    base = -260 * (j + 1)
    ax.bar(bins[:-1], h / h.max() * 200, width=20, align="edge", bottom=base, color=CAL_COL[k], alpha=0.85)
    ax.text(995, base + 110, k, ha="right", fontsize=9, color=CAL_COL[k])
ax.set_yticks([0, 500, 1000, 1500])
ax.set_xlabel("adstocked exposure (\\$ per region-week)")
ax.set_ylabel("weekly sales caused by the channel (\\$)")
ax.set_title("The true response curve, and where each calendar puts the data", fontsize=10);

# %% [markdown]
# The simulator lands on the paper's true ROIs: **3.70, 3.57 and 3.06** against the reported 3.71,
# 3.57 and 3.09. Two things in the table set up the rest of the notebook. The first is the price.
# Moving money out of four weeks and into the eight around them pushes it up a flattening curve, so
# the same budget returns 3.57 per dollar instead of 3.70. The pulse, which crams everything into
# half of the weeks, returns 3.06.
#
# The second is the last three rows. Under the always-on calendar the lowest exposure in a hundred
# is about two thirds of the half-saturation point, and the typical week sits at 1.8 times it. Under
# the blackout one week in a hundred is practically at zero. The right panel of the figure draws the
# consequence. The blue histogram sits on the shoulder of the curve, and the steep part to its left,
# which carries most of the drop to zero, has almost no data under it. The orange histogram looks
# nearly the same except for a small spike at the far left. The rest of this notebook is about what
# that spike is worth.
#
# ## B · One brand, one fit
#
# ### The paper's model
#
# The model has the same form as the simulator. Following the paper, sales are divided by their
# maximum and each channel's spend by its own maximum, and the priors live on that scale:
#
# - adstock rate $\alpha_m \sim \text{Beta}(1, 3)$, favouring short carryover;
# - saturation rate $\lambda_m \sim \text{Gamma}(3, 1)$, where $\lambda_m = \log 3 \cdot x_{\max,m}
#   / K_m$: the larger $\lambda$, the earlier the channel saturates;
# - ceiling $b_m \sim \text{HalfNormal}(2)$, in units of the largest weekly sales;
# - regional intercepts $a_g \sim N(a_0, \tau^2)$ with $a_0 \sim N(0, 2^2)$ and $\tau \sim
#   \text{HalfNormal}(1)$, trend $\sim N(0, 2^2)$, noise $\sigma \sim \text{HalfNormal}(2)$.
#
# These look like the vague, unit-free defaults that most MMM software ships with. Before fitting we
# ask what they say in the units finance uses.

# %%
class ScaledPanel:
    """Outcome divided by its maximum, spend by each channel's maximum, as in the paper."""

    def __init__(self, y, x):
        self.x, self.G, self.T = x, *y.shape
        self.ymax, self.xmax = y.max(), x.max((0, 1))
        self.Y, self.X = y / self.ymax, lagged(x / self.xmax)
        self.t = (np.arange(self.T) - (self.T - 1) / 2) / self.T


def mmm(p, week_effects=False):
    """The paper's model for a panel; optionally with a common shock per week."""
    coords = {"region": np.arange(p.G), "week": np.arange(p.T), "channel": CHANNELS}
    with pm.Model(coords=coords) as m:
        alpha = pm.Beta("alpha", 1.0, 3.0, dims="channel")
        lam = pm.Gamma("lam", 3.0, 1.0, dims="channel")
        b = pm.HalfNormal("b", 2.0, dims="channel")
        a0 = pm.Normal("a0", 0.0, 2.0)
        tau = pm.HalfNormal("tau", 1.0)
        a = pm.Normal("a", a0, tau, dims="region")
        trend = pm.Normal("trend", 0.0, 2.0)
        sigma = pm.HalfNormal("sigma", 2.0)
        w = alpha[:, None] ** np.arange(LAGS)
        w = w / w.sum(axis=1, keepdims=True)
        f = pt.tanh(lam * (pt.as_tensor(p.X) * w).sum(axis=-1) / 2)     # region x week x channel
        mu = a[:, None] + trend * p.t + (f * b).sum(axis=-1)
        if week_effects:
            s_week = pm.HalfNormal("s_week", 1.0)
            mu = mu + pm.ZeroSumNormal("week_effect", sigma=s_week, dims="week")
        pm.Deterministic("K", LOG3 * p.xmax / lam, dims="channel")
        pm.Deterministic("beta", b * p.ymax, dims="channel")
        pm.Deterministic("roi", b * p.ymax * f.sum(axis=(0, 1)) / p.x.sum((0, 1)), dims="channel")
        pm.Normal("y", mu, sigma, observed=p.Y, dims=("region", "week"))
    return m


panel = {k: ScaledPanel(year[k]["y"], year[k]["x"]) for k in ("always-on", "blackout")}
models = {k: mmm(p) for k, p in panel.items()}
with models["always-on"]:
    prior = pm.sample_prior_predictive(2000, random_seed=RANDOM_SEED)
pr = prior.prior
q_ = [0.05, 0.5, 0.95]
print("prior 5/50/95%  total ROI, social:          ", np.quantile(pr["roi"].values[..., 0], q_).round(1))
print("prior 5/50/95%  half-saturation K, social: $", np.quantile(pr["K"].values[..., 0], q_).round(0))
print("prior 5/50/95%  adstock rate alpha, social: ", np.quantile(pr["alpha"].values[..., 0], q_).round(2))
yprior = prior.prior_predictive["y"].values.ravel() * panel["always-on"].ymax
print("prior predictive 5/50/95% weekly sales, $k: ", (np.quantile(yprior, q_) / 1e3).round(1),
      "| observed:", (np.quantile(year["always-on"]["y"], q_) / 1e3).round(1))
lam_true = LOG3 * panel["always-on"].xmax[0] / TRUTH["K"]
print(f"the true curve is lam = {lam_true:.1f} on the model's scale; prior P(lam > {lam_true:.1f}) ="
      f" {gamma_dist.sf(lam_true, 3.0):.3f}")

# %% [markdown]
# On sales the prior is as loose as it looks: weekly sales anywhere from minus \$40,000 to \$78,000
# against an observed range of \$7,200 to \$10,100. On total ROI it is also loose, and centred in a
# strange place, with a median of 16 dollars per dollar. No marketer believes that, but a prior this
# wide should be easy for data to overrule wherever data exist.
#
# The line that matters is the one about $K$. For this brand the prior puts the half-saturation
# point of social between \$177 and \$1,394, with a median of \$416. The true value, 150, lies
# outside that 90% range: the prior gives a curve that saturates at least as early as the true one a
# probability of 0.02. Nobody wrote "we believe this channel is far from saturated" into the model.
# It follows from dividing spend by its maximum, which is a noisy, extreme number, and then choosing
# a tidy distribution for the ratio. Whether this matters depends on whether the data can argue
# back.
#
# ### Fitting it
#
# We fit the same brand twice, with identical baselines, planned spend and noise, once on each
# calendar. The posterior has a ridge in it: raise the intercepts and lower the contributions and
# sales hardly change. A first draft with nutpie's default diagonal mass matrix crawled along that
# ridge with more than 40 leapfrog steps per draw and an effective sample size below 300. The
# low-rank adaptation learns the direction of the ridge and needs about seven.

# %%
def diagnose(label, idata, names):
    s = az.summary(idata, var_names=names, round_to=4)
    print(f"{label}: tuning {idata.posterior.attrs.get('tuning_steps')}, divergences "
          f"{int(idata.sample_stats['diverging'].sum())}, max r_hat {s['r_hat'].max():.3f},"
          f" min bulk ESS {s['ess_bulk'].min():.0f}")


NAMES = ["alpha", "lam", "b", "a0", "tau", "a", "trend", "sigma", "roi"]
fits = {}
for k in ("always-on", "blackout"):
    with models[k]:
        fits[k] = pm.sample(random_seed=RANDOM_SEED, chains=4, target_accept=0.9,
                            nuts={"adaptation": "low_rank"}, progressbar=False)
    diagnose(k, fits[k], NAMES)

# %%
def flat(idata, name):
    """Stack chains and draws: (draw, ...)."""
    v = idata.posterior[name].values
    return v.reshape(-1, *v.shape[2:])


with models["always-on"]:
    ppc = pm.sample_posterior_predictive(fits["always-on"], random_seed=RANDOM_SEED, progressbar=False)
yrep = ppc.posterior_predictive["y"].values.reshape(-1, 10, 104) * panel["always-on"].ymax
yobs = year["always-on"]["y"]
lo, hi = np.quantile(yrep, [0.025, 0.975], axis=0)
fit_mean = yrep.mean(0)
print(f"always-on: 95% predictive intervals cover {((yobs >= lo) & (yobs <= hi)).mean():.1%} of region-weeks;"
      f" R^2 of the fitted means {1 - ((yobs - fit_mean) ** 2).sum() / ((yobs - yobs.mean()) ** 2).sum():.3f}")

# do the draws that call the channel weak fit worse than the draws that call it strong?
ro = flat(fits["always-on"], "roi")[:, 0]
order = np.argsort(ro)
fa, fl, fb = (flat(fits["always-on"], n) for n in ("alpha", "lam", "b"))
Xf = panel["always-on"].X


def draw_r2(d):
    f = np.tanh(fl[d] * (Xf * adstock_weights(fa[d])).sum(-1) / 2)
    mu = flat(fits["always-on"], "a")[d][:, None] + flat(fits["always-on"], "trend")[d] * panel["always-on"].t + f @ fb[d]
    return 1 - ((panel["always-on"].Y - mu) ** 2).sum() / ((yobs - yobs.mean()) ** 2).sum() * panel["always-on"].ymax ** 2


for lab, sel in (("lowest", order[:200:5]), ("highest", order[-200::5])):
    print(f"draws with the {lab} 5% of social ROI: mean ROI {ro[sel].mean():.2f},"
          f" mean R^2 {np.mean([draw_r2(d) for d in sel]):.3f}")

tab = []
for k in ("always-on", "blackout"):
    for c, ch in enumerate(CHANNELS):
        r_ = flat(fits[k], "roi")[:, c]
        tab.append((k, ch, year[k]["roi"][c], r_.mean(), *np.quantile(r_, [0.025, 0.975]), (r_ > 3).mean(),
                    flat(fits[k], "K")[:, c].mean()))
print(pd.DataFrame(tab, columns=["calendar", "channel", "true ROI", "posterior mean", "2.5%", "97.5%", "P(ROI > 3)",
                                 "mean K"]).set_index(["calendar", "channel"]).round(2))

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), width_ratios=[1.15, 1.15, 0.9])
grid = np.linspace(0, 900, 181)
for ax, k in zip(axes[:2], ("always-on", "blackout")):
    Kd, bd = flat(fits[k], "K")[:, 0], flat(fits[k], "beta")[:, 0]
    curves = bd[:, None] * np.tanh(LOG3 * grid / (2 * Kd[:, None]))
    ref = np.searchsorted(grid, 300)
    curves = curves - curves[:, [ref]]
    true = TRUTH["beta"] * np.tanh(LOG3 * grid / (2 * TRUTH["K"]))
    lo, hi = np.quantile(curves, [0.025, 0.975], axis=0)
    ax.fill_between(grid, lo, hi, color=CAL_COL[k], alpha=0.25, lw=0, label="95% band")
    ax.plot(grid, curves.mean(0), color=CAL_COL[k], lw=2, label="posterior mean")
    ax.plot(grid, true - true[ref], color=INK, lw=1.5, ls="--", label="truth")
    ex = year[k]["e"][..., 0].ravel()
    ax.plot(ex, np.full(ex.size, -2050) + np.random.default_rng(0).uniform(-60, 60, ex.size), ".", color=CAL_COL[k],
            ms=2, alpha=0.4)
    ax.set_ylim(-2200, 600)
    ax.set_xlim(0, 900)
    ax.set_xlabel("exposure (\\$ per region-week)")
    ax.set_title(f"{k}: social, against a \\$300 week", fontsize=10)
    ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.08))
axes[0].set_ylabel("change in weekly sales (\\$)")
ax = axes[2]
bins = np.linspace(0, 12, 91)
ax.hist(pr["roi"].values[..., 0].ravel(), bins=bins, density=True, color=LIGHT, label="prior (long tail to the right)")
for k in ("always-on", "blackout"):
    ax.hist(flat(fits[k], "roi")[:, 0], bins=bins, density=True, histtype="step", lw=2, color=CAL_COL[k], label=k)
    ax.axvline(year[k]["roi"][0], color=CAL_COL[k], ls="--", lw=1.2)
ax.axvline(3, color=RED, lw=1.5)
ax.text(2.9, 1.3, "break-even", color=RED, fontsize=8, ha="right")
ax.set_ylim(0, 2.5)
ax.set_xlabel("total ROI of social")
ax.set_ylabel("density")
ax.legend(fontsize=8, loc="upper right")
ax.set_title("What finance would be told (dashed: truth)", fontsize=10);

# %% [markdown]
# ### What the usual checks say
#
# Both fits are clean: 800 tuning steps, no divergences, $\hat R$ no higher than 1.005 and a bulk
# ESS above 1,600 on four chains of 1,000 draws. On the always-on data the 95% posterior predictive
# intervals cover 94.8% of region-weeks, and the fitted means explain 70% of the variance of sales,
# about what the noise allows. A model review that stopped here would sign off.
#
# The next two lines of output explain why the checks cannot help. We take the always-on posterior
# draws with the lowest 5% of social ROI and those with the highest 5%. The first group says social
# returns 2.28 per dollar, the second 4.67. Their $R^2$ is 0.689 and 0.691. Two answers that send
# social to opposite sides of the hurdle describe the observed sales equally well, because they
# differ mainly in what they say about weeks that never happened. No residual plot, no
# cross-validation score on always-on weeks and no predictive check can choose between them.
#
# ### What finance would be told
#
# Under the always-on calendar the posterior mean for social is **3.27** against a truth of 3.76,
# with a 95% interval from 2.32 to 4.52 and a probability of 0.67 that the channel clears the
# hurdle. The other two channels are also low, 3.48 and 3.20 against 3.66 and 3.73, and all three
# posterior means of $K$ sit above 150. The intervals do contain the truth. They are also so wide,
# and so close to 3 on the low side, that a cautious finance director could cut any of the three.
#
# Under the blackout the same brand with the same noise gives **3.63** for social against a truth of
# 3.61, with an interval from 3.18 to 4.11 that clears the hurdle whole. The intervals are about
# half as wide for all three channels. Eight dark weeks per channel, out of 104, did that.
#
# The figure shows where the difference comes from. The left panel draws the curve as sales lost or
# gained relative to a \$300 week, the comparison the data are good at. Between \$200 and \$600 the
# band is a thin line on top of the truth. Toward the left edge of the dots it opens like a fan, and
# at zero the always-on posterior allows anything from a loss of about \$750 a week to a loss of
# about \$1,450, with a mean that is too small. In the middle panel a scatter of dots at zero, two
# blocks of four weeks in two years, closes the fan. The two curves agree about everything to the
# right of \$200.
#
# One brand is an anecdote. The always-on miss could be the luck of this draw, and the paper's claim
# is about averages. We need many brands, and at several seconds per NUTS fit, a study with more
# than two thousand of them would take hours.
#
# ## C · A thousand posteriors
#
# ### Integrate out what is linear
#
# Fix the adstock rates, the saturation rates, the noise scale and the between-region scale, and
# what is left of the model is a Gaussian linear regression: intercepts, trend and channel ceilings
# enter linearly with Gaussian priors, once we set aside for a moment that the ceilings must be
# positive. For a panel of $G$ regions by $T$ weeks,
#
# $$\mathbf y \mid \boldsymbol\eta \sim N(\mathbf 0, \Sigma_\eta), \qquad \boldsymbol\eta = (\text{logit}\,\alpha_{1:3}, \log\lambda_{1:3}, \log\sigma, \log\tau),$$
#
# and $\Sigma_\eta$ has a simple structure. In a balanced panel the $GT$ observations split into
# four orthogonal pieces: the grand mean, the differences between regions, the differences between
# weeks and everything else. Regional intercepts add variance only to the second piece and a common
# weekly shock only to the third, so $\Sigma_\eta^{-1}$ needs no matrix inversion at all. The whole
# likelihood reduces to a few sums per draw plus a $3 \times 3$ solve for the channels. The trend,
# and any other national regressor, lives in the week piece and is removed by a small correction.
#
# That leaves an eight-dimensional density we can evaluate for a thousand values of
# $\boldsymbol\eta$ at once. We find its mode, propose from a multivariate $t$ with the curvature at
# the mode, and refit the proposal twice to the weighted draws (adaptive importance sampling, with
# each draw weighted against the mixture of all proposals used so far). For every retained
# $\boldsymbol\eta$ the ceilings are drawn from their exact Gaussian conditional, and draws with a
# negative ceiling are thrown away, which is precisely what the HalfNormal prior asks for. Drawing
# part of the parameters from their exact conditional is known as Rao-Blackwellisation. The result
# targets the same posterior as the PyMC model, with the effective sample size of the weights as its
# health check. A fit whose effective size comes out below 300 is run again with four times the
# draws.

# %%
class FastMMM:
    """The model of part B, sampled by adaptive importance sampling with the linear part integrated out.

    Given eta = (logit alpha, log lam, log sigma, log tau[, log s_week]) the panel is a Gaussian linear model.
    In a balanced panel its covariance is diagonal over four orthogonal pieces (region means, week means, the
    grand mean and the rest), so the intercepts, trend, week shocks and any national regressors `H` integrate
    out exactly from a few sums. The coefficients b are then drawn from their Gaussian conditional and kept
    if positive."""

    def __init__(self, y, x, H=None, week=False, K_prior=None):
        p = self.p = ScaledPanel(y, x)
        self.C, self.week, self.K_prior = x.shape[2], week, K_prior
        self.Xl = [p.X[:, :, c].reshape(-1, LAGS).T.copy() for c in range(self.C)]
        H = p.t[:, None] if H is None else np.c_[p.t, H]
        self.H = (H - H.mean(0)) * np.sqrt(p.G)
        self.dim = 2 * self.C + 2 + int(week)

    def log_post(self, eta, full=False):
        p, C = self.p, self.C
        G, T, N, S = p.G, p.T, p.G * p.T, len(eta)
        alpha, lam = expit(eta[:, :C]), np.exp(eta[:, C:2 * C])
        W = adstock_weights(alpha)
        cols = [np.tanh((W[:, c] @ self.Xl[c]) * (lam[:, c] / 2)[:, None]) for c in range(C)]
        sig2, tau2 = np.exp(2 * eta[:, 2 * C]), np.exp(2 * eta[:, 2 * C + 1])
        sw2 = np.exp(2 * eta[:, 2 * C + 2]) if self.week else np.zeros(S)
        # cross-products of (media columns, y): overall, between regions, between weeks, grand mean
        D, yf = C + 1, p.Y.ravel()
        tot, reg, wk = np.empty((S, D, D)), np.empty((S, D, G)), np.empty((S, D, T))
        for i in range(C):
            f = cols[i].reshape(S, G, T)
            reg[:, i], wk[:, i] = f.sum(2) / np.sqrt(T), f.sum(1) / np.sqrt(G)
            tot[:, i, C] = tot[:, C, i] = cols[i] @ yf
            for j in range(i, C):
                tot[:, i, j] = tot[:, j, i] = np.einsum("sn,sn->s", cols[i], cols[j])
        reg[:, C], wk[:, C], tot[:, C, C] = p.Y.sum(1) / np.sqrt(T), p.Y.sum(0) / np.sqrt(G), yf @ yf
        g = reg.sum(2) / np.sqrt(G)
        gg = g[:, :, None] * g[:, None, :]
        RR, WW = reg @ reg.swapaxes(1, 2) - gg, wk @ wk.swapaxes(1, 2) - gg
        v_reg, v_wk = sig2 + T * tau2, sig2 + G * sw2
        v_all = sig2 + T * tau2 + G * sw2 + 4.0 * N
        e_ = lambda v: v[:, None, None]
        Q = (tot - RR - WW - gg) / e_(sig2) + RR / e_(v_reg) + WW / e_(v_wk) + gg / e_(v_all)
        logdet = (N - G - T + 1) * np.log(sig2) + (G - 1) * np.log(v_reg) + (T - 1) * np.log(v_wk) + np.log(v_all)
        # trend and other national regressors: Normal(0, 2) coefficients
        q = self.H.shape[1]
        A, B = self.H.T @ self.H / e_(v_wk) + np.eye(q) / 4, wk @ self.H / e_(v_wk)
        Q = Q - B @ np.linalg.solve(A, B.swapaxes(1, 2))
        logdet = logdet + np.linalg.slogdet(A)[1]
        # media coefficients: Normal(0, 2) before truncation
        P, v = Q[:, :C, :C] + np.eye(C) / 4, Q[:, :C, C]
        m = np.linalg.solve(P, v[..., None])[..., 0]
        lp = -0.5 * (logdet + np.linalg.slogdet(P)[1] + Q[:, C, C] - (v * m).sum(1))
        # priors with the Jacobians of the unconstrained scale
        lp += (np.log(alpha) + 3 * np.log1p(-alpha)).sum(1)
        if self.K_prior is None:
            lp += (3 * eta[:, C:2 * C] - lam).sum(1)                              # lam ~ Gamma(3, 1)
        else:                                                                     # K ~ LogNormal in dollars
            mu, sd = self.K_prior
            lp += (-0.5 * ((np.log(LOG3 * p.xmax / lam) - mu) / sd) ** 2).sum(1)
        lp += 0.5 * np.log(sig2) - sig2 / 8 + 0.5 * np.log(tau2) - tau2 / 2
        if self.week:
            lp += 0.5 * np.log(sw2) - sw2 / 2
        return (lp, m, P) if full else lp

    def mode(self):
        C, d, h = self.C, self.dim, 1e-4
        x0 = np.r_[np.full(C, -1.0), np.full(C, np.log(5.0)), np.full(d - 2 * C, np.log(0.05))]
        if self.K_prior is not None:
            x0[C:2 * C] = np.log(LOG3 * self.p.xmax) - self.K_prior[0]

        def f(e):
            lp = self.log_post(np.vstack([e, e + h * np.eye(d), e - h * np.eye(d)]))
            return -lp[0], -(lp[1:d + 1] - lp[d + 1:]) / (2 * h)

        bounds = [(-8, 8)] * C + [(-4, 6)] * C + [(-8, 2)] * (d - 2 * C)
        x = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80}).x
        I, hh = np.eye(d) * 1e-2, 1e-2
        ij = [(i, j) for i in range(d) for j in range(i, d)]
        pts = np.array([x + a * I[i] + b * I[j] for i, j in ij for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))])
        lp = self.log_post(pts).reshape(-1, 4)
        hess = np.zeros((d, d))
        for k, (i, j) in enumerate(ij):
            hess[i, j] = hess[j, i] = -(lp[k, 0] - lp[k, 1] - lp[k, 2] + lp[k, 3]) / (4 * hh * hh)
        val, vec = np.linalg.eigh(hess)
        return x, (vec / np.clip(val, 0.3, None)) @ vec.T

    def sample(self, rng, n=(600, 1000, 1600), keep=1000, again=False):
        """Three rounds of multivariate-t proposals, each refitted to the weighted draws so far."""
        d, C, nu = self.dim, self.C, 5.0
        mu, cov = self.mode()
        cov = 1.5 * cov
        E, LP, M, PP, props = [], [], [], [], []
        for k, nk in enumerate(n):
            L = np.linalg.cholesky(cov)
            e = mu + (rng.normal(size=(nk, d)) / np.sqrt(rng.chisquare(nu, nk) / nu)[:, None]) @ L.T
            lp, m, P = self.log_post(e, full=True)
            for store, val in zip((E, LP, M, PP, props), (e, lp, m, P, (mu, L, nk))):
                store.append(val)
            Ea = np.vstack(E)
            lq = [np.log(nk_) - np.log(np.diag(L_)).sum()
                  - 0.5 * (nu + d) * np.log1p((np.linalg.solve(L_, (Ea - mu_).T) ** 2).sum(0) / nu)
                  for mu_, L_, nk_ in props]
            lw = np.concatenate(LP) - np.logaddexp.reduce(lq, axis=0)
            w = np.exp(lw - lw.max())
            w /= w.sum()
            if k < len(n) - 1:                       # tempered weights keep the next proposal wide
                wt = np.minimum(w, 30 / len(w))
                wt /= wt.sum()
                mu = wt @ Ea
                cov = 1.15 * ((Ea - mu).T * wt) @ (Ea - mu) + 1e-6 * np.eye(d)
        ess = 1 / (w ** 2).sum()
        if ess < 300 and not again:                  # a rare awkward posterior: spend four times the draws on it
            return self.sample(rng, tuple(4 * nk for nk in n), keep, again=True)
        pick = np.minimum(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(keep)) / keep), len(w) - 1)
        L = np.linalg.cholesky(np.concatenate(PP)[pick])
        b = np.vstack(M)[pick] + np.linalg.solve(L.swapaxes(1, 2), rng.normal(size=(keep, C, 1)))[..., 0]
        ok = (b > 0).all(1)
        eta, b = Ea[pick][ok], b[ok]
        return SimpleNamespace(alpha=expit(eta[:, :C]), K=LOG3 * self.p.xmax / np.exp(eta[:, C:2 * C]),
                               beta=b * self.p.ymax, sigma=np.exp(eta[:, 2 * C]) * self.p.ymax, ess=ess)


def roi_draws(post, x):
    """Posterior draws (draw x channel) of total and marginal ROI of any spend plan x."""
    W, X, C = adstock_weights(post.alpha), lagged(x), x.shape[2]
    roi, mroi = np.empty(post.beta.shape), np.empty(post.beta.shape)
    for c in range(C):
        u = (W[:, c] @ X[:, :, c].reshape(-1, LAGS).T) * (LOG3 / (2 * post.K[:, c]))[:, None]
        base, up = np.tanh(u).sum(1), np.tanh(1.01 * u).sum(1)
        spend = x[..., c].sum()
        roi[:, c] = post.beta[:, c] * base / spend
        mroi[:, c] = post.beta[:, c] * (up - base) / (0.01 * spend)
    return roi, mroi


t_ = time.time()
chk = []
for k in ("always-on", "blackout"):
    fast = FastMMM(year[k]["y"], year[k]["x"]).sample(np.random.default_rng(RANDOM_SEED), n=(800, 1500, 4000), keep=4000)
    r_fast = roi_draws(fast, year[k]["x"])[0]
    r_nuts = flat(fits[k], "roi")
    for c, ch in enumerate(CHANNELS):
        for lab, r_ in (("NUTS", r_nuts[:, c]), ("fast", r_fast[:, c])):
            chk.append((k, ch, lab, r_.mean(), r_.std(), *np.quantile(r_, [0.025, 0.975])))
print(pd.DataFrame(chk, columns=["calendar", "channel", "sampler", "mean", "sd", "2.5%", "97.5%"])
      .set_index(["calendar", "channel", "sampler"]).unstack("sampler").round(2).to_string())
print(f"effective sample size of the last run {fast.ess:.0f}; both runs took {time.time() - t_:.1f} s")

# %% [markdown]
# The two samplers agree. Posterior means differ by at most 0.02 and standard deviations by at most
# 0.03 across the six channel-calendar pairs, and the largest gap in an interval endpoint is 0.08,
# in the long upper tail of the always-on social posterior, where both carry the most Monte Carlo
# error. The two importance-sampling runs together take about a second. From here on the fast
# sampler does the counting, and NUTS returns in part G for the model we would hand over.
#
# ## D · A hundred brands per calendar
#
# ### Bias, spread and coverage
#
# We draw 100 brands, run each on the three calendars and fit all 300 data sets. The three channels
# of a brand share a baseline and a noise series, so standard errors are computed from brand
# averages. Errors are in percent of the true ROI of that channel on that calendar.

# %%
N_THREADS = min(4, os.cpu_count() or 1)


def one_fit(job):
    """Simulate brand i, run a calendar, fit, and score total and marginal ROI for three channels."""
    seed, i, plan, opt = job
    d = draw_brand(np.random.default_rng([seed, i]), G=opt.get("G", 10))
    s = run_calendar(d, plan(d["x0"], np.random.default_rng([seed, i, 1])), season=opt.get("season", 0.0))
    y, x = s["y"], s["x"]
    if opt.get("national"):
        y, x = y.sum(0, keepdims=True), x.sum(0, keepdims=True)
    post = FastMMM(y, x, **opt.get("model", {})).sample(np.random.default_rng([seed, i, 2]),
                                                        n=opt.get("rounds", (600, 1000, 1600)))
    out = []
    for name, draws in zip(("total ROI", "marginal ROI"), roi_draws(post, x)):
        tr = s["roi" if name == "total ROI" else "mroi"]
        lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
        for c in range(3):
            out.append((i, c, name, tr[c], 100 * (draws[:, c].mean() / tr[c] - 1), 100 * (np.median(draws[:, c]) / tr[c] - 1),
                        lo[c] <= tr[c] <= hi[c], 100 * (hi[c] - lo[c]) / tr[c], post.sigma.mean(),
                        100 * (post.K[:, c].mean() / TRUTH["K"] - 1), post.ess))
    return out


def study(label, n, plan, seed=1500, **opt):
    with ThreadPoolExecutor(N_THREADS) as ex:
        res = list(ex.map(one_fit, [(seed, i, plan, opt) for i in range(n)]))
    df = pd.DataFrame([r for rs in res for r in rs], columns=["brand", "channel", "target", "truth", "err", "err_median", "covered",
                                                             "width", "sigma", "K_err", "ess"])
    df["study"] = label
    return df


def score(df):
    """Bias, RMSE, coverage and width in % of the truth; standard errors from brand-level averages."""
    out = {}
    for key, g in df.groupby(["study", "target"], sort=False):
        by = g.groupby("brand")
        bias_se = by.err.mean().std() / np.sqrt(len(by))
        mse = by.err.apply(lambda e: np.mean(e ** 2))
        rmse = np.sqrt(mse.mean())
        out[key] = {"brands": len(by), "bias": g.err.mean(), "(se)": bias_se, "RMSE": rmse,
                    "(se) ": mse.std() / np.sqrt(len(by)) / (2 * rmse), "coverage": g.covered.mean(),
                    "(se)  ": by.covered.mean().std() / np.sqrt(len(by)), "width": g.width.mean()}
    return pd.DataFrame(out).T


t_ = time.time()
main = pd.concat([study(k, 100, fn) for k, fn in CALENDARS.items()])
paper = {("always-on", "total ROI"): (-9.7, 18.1, 0.82, 52), ("always-on", "marginal ROI"): (-2.0, 8.4, 0.90, 29),
         ("blackout", "total ROI"): (-3.6, 7.4, 0.90, 26), ("blackout", "marginal ROI"): (2.1, 6.8, 0.95, 27),
         ("pulse", "total ROI"): (-2.6, 6.5, 0.96, 24), ("pulse", "marginal ROI"): (1.7, 8.3, 0.98, 35)}
tab = score(main).join(pd.DataFrame(paper, index=["paper bias", "paper RMSE", "paper cov.", "paper width"]).T)
print(tab.round({c: 1 for c in tab.columns if "cov" not in c and c != "(se)  "} | {"coverage": 2, "(se)  ": 2}).to_string())
print(f"300 fits in {time.time() - t_:.0f} s; smallest importance-sampling ESS {main.ess.min():.0f}")
a_ = main[(main.study == "always-on") & (main.target == "total ROI")]
print(f"always-on: error in half-saturation K {a_.K_err.mean():+.0f}% (blackout"
      f" {main[(main.study == 'blackout') & (main.target == 'total ROI')].K_err.mean():+.0f}%);"
      f" posterior mean below 3 in {(a_.truth * (1 + a_.err / 100) < 3).mean():.0%} of channels;"
      f" correlation of the ROI error with the residual sd {np.corrcoef(a_.err, a_.sigma)[0, 1]:+.2f}")
b_ = main[(main.study == "blackout") & (main.target == "total ROI")]
print(f"blackout: posterior mean below 3 in {(b_.truth * (1 + b_.err / 100) < 3).mean():.0%} of channels")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
jit = np.random.default_rng(1)
for ax, tg in zip(axes, ("total ROI", "marginal ROI")):
    ax.axhline(0, color=INK, lw=1)
    for j, k in enumerate(CALENDARS):
        e = main[(main.study == k) & (main.target == tg)].err.values
        ax.plot(j + jit.uniform(-0.28, 0.28, e.size), e, ".", color=CAL_COL[k], ms=4, alpha=0.35)
        ax.plot([j - 0.33, j + 0.33], [e.mean()] * 2, color=CAL_COL[k], lw=3)
        ax.plot(j + 0.4, paper[(k, tg)][0], "D", color=INK, ms=6, label="mean error in the paper" if j == 0 else None)
        ax.text(j, 62, f"RMSE {np.sqrt(np.mean(e ** 2)):.0f}%", ha="center", fontsize=9, color=CAL_COL[k])
    ax.set_xticks(range(3), list(CALENDARS))
    ax.set_title(f"{tg}: error of the posterior mean, 300 channels per calendar", fontsize=10)
axes[0].set_ylabel("error (% of the true value)")
axes[0].set_ylim(-55, 72)
axes[0].legend(fontsize=8, loc="lower right");

# %% [markdown]
# The paper's result comes back. Under always-on spending total ROI is **8.2% low** on average
# (standard error 0.8) with an RMSE of **15.9%**, while marginal ROI is off by $-0.8\%$ with an RMSE
# of 7.2%. The same data, the same posterior, and one of the two numbers is twice as noisy as the
# other. With four dark weeks a year the bias in total ROI drops to $-2.5\%$ and the RMSE to 7.4%,
# half of the always-on figure and as good as the marginal one. The pulse does slightly better still
# (RMSE 6.1%), at a much higher price in sales. The error in the saturation point points the same
# way: always-on fits place $K$ 17% too high on average, blackout fits 6%. The paper reports 15.4%
# and 7.1%.
#
# Side by side with the paper, the interval widths agree to within about two points in all six rows,
# and the biases to within about one and a half. The differences we can see are these. Our always-on
# RMSE is lower (15.9 against 18.1, with a standard error of 0.5 on ours) and our always-on coverage
# higher (0.88 with a standard error of 0.02, against 0.82). Our pulse shows a slightly larger bias
# in marginal ROI (3.3 against 1.7). The paper's figures rest on 100 data sets too and carry errors
# of their own, but the RMSE gap looks larger than chance. We have not traced it; details that a
# summary table does not settle, such as how the first weeks' carryover is handled, are the likely
# place to look. The reading is the same in both: a nominal 95% interval for total ROI covers less
# than it says when the channel never stops.
#
# For the finance director the averages hide the painful part. Every channel here truly returns
# about 3.7. Under the always-on calendar the posterior mean falls **below 3 in 21% of channels**:
# one brand team in five would be told to cut a channel that earns its keep. Under the blackout it
# is 1%. And there is no warning light. Across the 300 always-on fits, the correlation between the
# error in ROI and the estimated residual noise is 0.01, so the brands whose ROI is badly wrong have
# models that fit exactly as well as the others.
#
# ### More regions, or fewer weeks?
#
# The usual answer to an uncertain model is more data. The paper compares the blackout with a larger
# panel and finds that ten regions with dark weeks do about as well as thirty without. We check
# that, and also run the case many brands are actually in, where only national totals exist and the
# ten regions are summed into one weekly series.

# %%
t_ = time.time()
BIG = (2000, 4000, 8000)
size = pd.concat([study("always-on, 30 regions", 60, CALENDARS["always-on"], seed=1501, G=30),
                  study("always-on, national sum", 100, CALENDARS["always-on"], national=True, rounds=BIG),
                  study("blackout, national sum", 100, CALENDARS["blackout"], national=True, rounds=BIG)])
s_size = pd.concat([score(main).loc[["always-on", "blackout"]], score(size)])
print(s_size.xs("total ROI", level=1).round({"bias": 1, "(se)": 1, "RMSE": 1, "(se) ": 1, "coverage": 2, "(se)  ": 2, "width": 0}).to_string())
for lab in ("always-on, national sum", "blackout, national sum"):
    g = size[(size.study == lab) & (size.target == "total ROI")]
    print(f"{lab}: median channel error of the posterior mean {g.err.median():+.0f}%, of the posterior median"
          f" {g.err_median.median():+.0f}%")
print(f"{time.time() - t_:.0f} s; smallest ESS by study:", size.groupby("study", sort=False).ess.min().round(0).to_dict())

# %% [markdown]
# Tripling the always-on panel to 30 regions brings the bias to **$-3.1\%$** and the RMSE to
# **8.4%**. Ten regions with a blackout have $-2.5\%$ and 7.4%. The paper has $-3.2\%$ for the first
# and $-3.6\%$ for the second. So the claim holds here with a little to spare: eight dark weeks
# spread over two years do the work of twenty additional regions, which most brands could not add if
# they wanted to.
#
# The national sums show the problem without a safety net. With one series, the independent ups and
# downs of ten regions average out, spend barely varies, and the always-on model has almost nothing
# to say about total ROI. Its 95% intervals are on average nearly nine times as wide as the ROI
# itself. They cover the truth every time, which is the coverage of a shrug. The posterior mean is
# dragged upwards by a long right tail (97% too high on average, against 73% in the paper), while
# the posterior median of a typical channel is 14% low (the paper's table lists a median of
# $-18.8\%$). When mean and median of a posterior disagree about the sign of the error, the prior is
# doing the talking. Add the dark weeks, the same ones in every region, and the national model
# recovers: bias $-1.1\%$, RMSE 9.5%, coverage 0.94. For a brand that has only national data, a
# synchronised blackout decides whether total ROI can be measured at all.
#
# ## E · Who decides the always-on answer?
#
# If the always-on data say little about response at zero, then the ROI must come from somewhere,
# and part B named the suspect. We refit the same 60 brands under three alternative priors, written
# directly on the half-saturation point in dollars, with nothing else changed: LogNormal with a
# log-sd of 0.5, centred at \$100 (this channel saturates early), \$300 (at the average spend) and
# \$900 (this channel has room to grow). The truth is \$150. These three priors are ours. The paper
# runs a similar exercise with its own alternatives.

# %%
t_ = time.time()
K_PRIORS = {"K ~ LogNormal(log 100, 0.5)": (np.log(100.0), 0.5), "K ~ LogNormal(log 300, 0.5)": (np.log(300.0), 0.5),
            "K ~ LogNormal(log 900, 0.5)": (np.log(900.0), 0.5)}
pri = []
for cal in ("always-on", "blackout"):
    d_ = main[(main.study == cal) & (main.brand < 60)].copy()
    d_["prior"] = "lam ~ Gamma(3, 1), the default"
    pri.append(d_.assign(calendar=cal))
    for lab, kp in K_PRIORS.items():
        pri.append(study(lab, 60, CALENDARS[cal], model={"K_prior": kp}).assign(prior=lab, calendar=cal))
pri = pd.concat(pri)
pt_ = []
for (cal, lab), g in pri[pri.target == "total ROI"].groupby(["calendar", "prior"], sort=False):
    by = g.groupby("brand").err.mean()
    pt_.append((cal, lab, g.err.mean(), by.std() / np.sqrt(len(by)), np.sqrt(np.mean(g.err ** 2)), g.covered.mean()))
pt_ = pd.DataFrame(pt_, columns=["calendar", "prior", "bias", "(se)", "RMSE", "coverage"]).set_index(["prior", "calendar"])
print(pt_.unstack("calendar").round(2).to_string())
mr_ = pri[pri.target == "marginal ROI"].groupby(["prior", "calendar"], sort=False).err.mean().unstack("calendar")
print("\nbias of marginal ROI:")
print(mr_.round(1).to_string())
xm = 1230
print(f"\nthe default prior in dollars, spend maximum ${xm}: K 5/50/95% ="
      f" {[int(round(LOG3 * xm / gamma_dist.ppf(q, 3.0))) for q in (0.95, 0.5, 0.05)]}; {time.time() - t_:.0f} s,"
      f" smallest ESS {pri.ess.min():.0f}")

# %%
fig, ax = plt.subplots(figsize=(9, 3.8))
labs = ["K ~ LogNormal(log 100, 0.5)", "K ~ LogNormal(log 300, 0.5)", "lam ~ Gamma(3, 1), the default", "K ~ LogNormal(log 900, 0.5)"]
nice = ["K near \\$100\n(low)", "K near \\$300\n(mean spend)", "default\n(median K about \\$500)", "K near \\$900\n(high)"]
for off, cal, mk in ((-0.12, "always-on", "o"), (0.12, "blackout", "s")):
    b_ = np.array([pt_.loc[(l, cal), "bias"] for l in labs])
    r_ = np.array([pt_.loc[(l, cal), "RMSE"] for l in labs])
    sd = np.sqrt(np.maximum(r_ ** 2 - b_ ** 2, 0))
    ax.errorbar(np.arange(4) + off, b_, yerr=sd, fmt=mk, color=CAL_COL[cal], ms=8, capsize=4, lw=2, label=f"{cal} (bar: one sd of the error)")
ax.axhline(0, color=INK, lw=1)
ax.set_xticks(range(4), nice)
ax.set_ylabel("error in total ROI (%)")
ax.legend(fontsize=8, loc="lower left")
ax.set_title("Four opinions about saturation, two calendars", fontsize=10);

# %% [markdown]
# Read the always-on column from low to high. A prior that expects early saturation gives a total
# ROI **4.6% too high**. Centring the prior on average spend gives $-3.6\%$, the default $-9.0\%$,
# and a prior that expects plenty of headroom $-12.2\%$. The data are the same in all four rows, and
# the average answer moves by 17 points. The paper finds the same flip, from $-9.7\%$ under its
# default to $+5.3\%$ under a low-centred prior. The mechanism is visible in the fan of part B. All
# of these curves agree on the slope inside the data. A curve that saturates early must have climbed
# steeply before the data begin, so it assigns more sales to the first dollars; a curve that
# saturates late climbs more gently and assigns fewer.
#
# The blackout column moves by about three points over the same range of priors, from 0.0% to
# $-3.2\%$. Marginal ROI stays within two points of the truth under every prior and either calendar.
#
# It would be easy to conclude that the low-centred prior is the right one and move on. In this
# simulation it is, because we know $K = 150$ and chose a prior near it. A real team has no such
# knowledge, and an analyst who tries four priors and reports the one whose ROI looks sensible has
# answered the finance question with their own expectations. The practical lesson is a test. Refit
# with two defensible saturation priors, one low and one high. If total ROI stays put, report it. If
# it moves across the hurdle, the data have not answered the question, and what is missing is weeks
# with no spend.
#
# ## F · What silence costs and what it buys
#
# ### A dose of dark weeks
#
# A media planner will object that dark weeks lose sales, and part A says the planner is right. So
# we price them. The channels of the earlier parts all return 3.7, and a decision is only
# interesting when the answer could go either way, so here every channel gets its own ceiling,
# $\beta \sim \text{Uniform}(600, 1800)$, which spreads true ROI from about 1.5 to 4.5 around the
# hurdle of 3. We take 150 such brands and give each of them five calendars: always-on, two, four or
# eight dark weeks a year, and four dark weeks in only five of the ten regions. After two years of
# data the team estimates what the **always-on plan** returns, since that is the plan finance will
# be asked to renew, and keeps the channel if the posterior mean exceeds 3.
#
# Two sums of money come out of this. **Regret** is the profit lost per year to wrong decisions: a
# profitable channel cut, or a losing one kept. The **price** is the margin on the sales that the
# dark weeks gave up while the data were being collected.

# %%
MARGIN = 1 / 3
PLANS = {"always-on": lambda x0, r: x0, "2 dark weeks": lambda x0, r: blackout(x0, r, weeks=2),
         "4 dark weeks": lambda x0, r: blackout(x0, r, weeks=4), "8 dark weeks": lambda x0, r: blackout(x0, r, weeks=8),
         "4 dark weeks, 5 regions": lambda x0, r: blackout(x0, r, weeks=4, regions=5)}


def decide(job):
    """Channels of unknown worth: fit under a plan, then judge the always-on plan finance will be asked to renew."""
    i, name = job
    beta = np.random.default_rng([1502, i, 3]).uniform(600, 1800, size=3)
    d = draw_brand(np.random.default_rng([1502, i]))
    s0 = run_calendar(d, d["x0"], beta=beta)
    s = run_calendar(d, PLANS[name](d["x0"], np.random.default_rng([1502, i, 1])), beta=beta)
    post = FastMMM(s["y"], s["x"]).sample(np.random.default_rng([1502, i, 2]))
    est = roi_draws(post, d["x0"])[0].mean(0)
    spend = d["x0"].sum((0, 1)) / 2                                         # dollars per year
    return [(name, i, beta[c], s0["roi"][c], est[c], (s0["con"] - s["con"]).sum((0, 1))[c] / 2, spend[c], post.ess) for c in range(3)]


t_ = time.time()
N_DEC = 150
with ThreadPoolExecutor(N_THREADS) as ex:
    res = list(ex.map(decide, [(i, k) for k in PLANS for i in range(N_DEC)]))
dec = pd.DataFrame([r for rs in res for r in rs], columns=["plan", "brand", "beta", "roi", "est", "lost_sales", "spend", "ess"])
dec["profit"] = (MARGIN * dec.roi - 1) * dec.spend / 1e3                    # $k a year if the channel is kept
dec["keep"] = dec.est > 3
dec["regret"] = np.where(dec.keep, np.maximum(-dec.profit, 0), np.maximum(dec.profit, 0))
dec["price"] = MARGIN * dec.lost_sales / 1e3                                # $k a year of margin lost to dark weeks
base = dec[dec.plan == "always-on"].groupby("brand").regret.mean()
out = {}
for name, g in dec.groupby("plan", sort=False):
    by = g.groupby("brand").regret.mean()
    saved = base - by
    out[name] = {"RMSE of ROI": np.sqrt(np.mean((g.est - g.roi) ** 2)), "winners cut": (~g.keep[g.profit > 0]).mean(),
                 "losers kept": g.keep[g.profit < 0].mean(), "regret $k/yr": by.mean(), "saved $k/yr": saved.mean(),
                 "(se)": saved.std() / np.sqrt(len(saved)), "price $k/yr": g.price.mean(),
                 "price % of sales": 100 * g.lost_sales.sum() / (g.roi * g.spend).sum()}
dec_tab = pd.DataFrame(out).T
dec_tab["break-even years"] = 2 * dec_tab["price $k/yr"] / dec_tab["saved $k/yr"].where(dec_tab["saved $k/yr"] > 0)
print(dec_tab.round(2).to_string())
print("break-even years if the ten test regions decide for fifty:", (dec_tab["break-even years"] / 5).round(1).dropna().to_dict())
print(f"mean spend per channel ${dec.spend.mean() / 1e3:.0f}k a year; {N_DEC} brands, {len(dec) // len(PLANS)} channels per plan,"
      f" {time.time() - t_:.0f} s, smallest ESS {dec.ess.min():.0f}")
al = dec[dec.plan == "always-on"]
grp = pd.cut(al.beta, [600, 1000, 1400, 1800])
print("always-on error in % by the channel's true ceiling beta:",
      (100 * (al.est / al.roi - 1)).groupby(grp, observed=True).mean().round(1).to_dict())

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
for name, c, mk in (("always-on", BLUE, "o"), ("4 dark weeks", ORANGE, "s")):
    g = dec[dec.plan == name]
    ax.plot(g.roi, g.est, mk, color=c, ms=4, alpha=0.45, label=name)
ax.plot([1.3, 4.8], [1.3, 4.8], color=INK, lw=1)
ax.axhline(3, color=RED, lw=1.2)
ax.axvline(3, color=RED, lw=1.2)
ax.fill_between([3, 4.8], 0, 3, color=RED, alpha=0.07, lw=0)
ax.text(4.75, 0.15, "winners finance would cut", ha="right", color=RED, fontsize=9)
ax.set_xlim(1.3, 4.8)
ax.set_ylim(0, 5.8)
ax.set_xlabel("true ROI of the always-on plan")
ax.set_ylabel("estimated ROI")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("Which channels survive the 3.0 hurdle", fontsize=10)
ax = axes[1]
yrs = np.linspace(0, 8, 50)
for name, c, ls in (("2 dark weeks", PURPLE, "-"), ("4 dark weeks", ORANGE, "-"), ("8 dark weeks", MUTED, "-"),
                    ("4 dark weeks, 5 regions", ORANGE, "--")):
    r_ = dec_tab.loc[name]
    ax.plot(yrs, yrs * r_["saved $k/yr"] - 2 * r_["price $k/yr"], color=c, ls=ls, lw=2, label=name)
ax.axhline(0, color=INK, lw=1)
ax.set_xlabel("years the keep-or-cut decision stands")
ax.set_ylabel("net gain per channel (\\$k)")
ax.legend(fontsize=8, loc="lower right")
ax.set_title("Two years of dark weeks, paid back by better decisions", fontsize=10);

# %% [markdown]
# The always-on team cuts **32% of the profitable channels** and keeps 4% of the losing ones. The
# asymmetry is the bias of part D at work, and it is worse where it hurts most: the error averages
# $-27\%$ for the weakest third of channels and $-9\%$ for the strongest. (The paper also finds the
# bias growing as the signal weakens, from $-9.3\%$ at $\beta = 1500$ to $-26.8\%$ at 750.) With
# four dark weeks a year the share of winners cut falls to 13% and the RMSE of ROI from 0.59 to
# 0.31.
#
# Now the ledger. Wrong decisions cost the always-on team about \$3,300 per channel per year, on
# spend of \$155,000. Four dark weeks save \$2,400 of that (standard error 400). They also cost
# \$5,700 a year in margin, for two years, because 3.7% of the channel's sales disappear. If the
# decision they inform stands for less than about **five years**, the blackout loses money. Eight
# weeks are worse: they more than halve the remaining regret and cost two and a half times as much.
# This was not the result we expected to write down. In the terms of this simulation, a brand of ten
# regions that goes dark everywhere to answer one keep-or-cut question pays more for the answer than
# it is worth over any ordinary planning horizon.
#
# The way out is in two other rows. Two dark weeks everywhere, or four weeks in half of the regions,
# save \$1,300 and \$1,900 a year for \$2,100 and \$2,800, and break even after about three years.
# The standard error of the savings is about 400, so these two cannot be ranked. The general point
# behind them is that the price is paid only where the channel goes dark, while the decision applies
# everywhere the channel runs. If our ten regions were the test bed of a brand with fifty similar
# ones, the same dark weeks would inform five times the budget, and every break-even time in the
# table divides by five: under a year for the smaller doses and for the four-week blackout. That is
# arithmetic on an assumption, that the other forty regions respond the same way, but it is the
# assumption the model already makes for the ten.
#
# So the recommendation has a shape. Go dark in a sample of regions, for two to four weeks, as a
# test with an end date. Do not make the silence a permanent feature of the calendar, and do not buy
# it at all if the only decision on the table is a small shift in budget, because always-on data
# already answer that one through marginal ROI.
#
# ## G · Dark weeks in the slow season
#
# ### The planner's version
#
# We hand the recommendation to the media planner, who agrees at once and proposes to go dark in
# late winter and early spring. Nobody buys iced tea in February, so that is when silence is
# cheapest. It sounds like good sense, and it is the one thing the paper warns against without
# simulating it: if spend stops when demand is low anyway, the model sees sales fall in the dark
# weeks and credits all of the fall to the missing ads.
#
# Until now the brand had no season. Now it gets one, common to all regions: a wave with an
# amplitude of \$700 per region-week, about 8% of sales, peaking in late August, plus a sharp dip of
# \$500 around week ten, when the big retailers reset their shelves. All channels again have $\beta
# = 1500$, and the season does not interact with the ads. The planner's calendar puts the three
# channels' dark blocks into weeks 5 to 16, one channel after the other, in an order that is
# reshuffled each year.
#
# We compare eight ways to run and analyse this. Two ignore the season, with random and with
# slow-quarter timing. Two add the smooth annual waves (Fourier terms) that most MMMs carry. The
# others use **week effects**, one free common shock per week with a scale learned from the data, on
# the synchronised calendar, on two calendars where each region draws its own dark weeks, and on the
# always-on plan.

# %%
woy = np.arange(104) % 52
SEASON = 700 * np.cos(2 * np.pi * (woy - 34) / 52) - 500 * np.exp(-0.5 * ((woy - 9.5) / 1.5) ** 2)


def by_slots(n_slots, staggered):
    """Dark blocks in consecutive 4-week slots from week 5 on: each channel draws its own slot every year.

    With 3 slots the blocks fill the slow quarter (weeks 5-16); with 6 they spread over weeks 5-28.
    If `staggered`, every region draws for itself."""
    def plan(x0, rng):
        G = x0.shape[0]
        draw = lambda: [rng.permutation(n_slots)[:3] for _ in range(2)]
        slots = np.array([draw() for _ in range(G)] if staggered else [draw()] * G)
        return blackout(x0, rng, starts=4 + 4 * slots.swapaxes(1, 2))
    return plan


def fourier(k):
    a = 2 * np.pi * np.arange(104)[:, None] * np.arange(1, k + 1) / 52
    return np.c_[np.cos(a), np.sin(a)]


SEASONAL = {
    "random dark weeks, season ignored": (blackout, {}),
    "slow quarter, season ignored": (by_slots(3, False), {}),
    "slow quarter, one annual wave": (by_slots(3, False), {"H": fourier(1)}),
    "slow quarter, three annual waves": (by_slots(3, False), {"H": fourier(3)}),
    "slow quarter, week effects": (by_slots(3, False), {"week": True}),
    "3 slots staggered by region, week effects": (by_slots(3, True), {"week": True}),
    "6 slots staggered by region, week effects": (by_slots(6, True), {"week": True}),
    "always-on, week effects": (CALENDARS["always-on"], {"week": True}),
}
t_ = time.time()
sea = pd.concat([study(lab, 60, plan, seed=1503, season=SEASON, model=mod) for lab, (plan, mod) in SEASONAL.items()])
st = score(sea).xs("total ROI", level=1)
print(st.round({"bias": 1, "(se)": 1, "RMSE": 1, "(se) ": 1, "coverage": 2, "(se)  ": 2, "width": 0}).to_string())
print(f"{time.time() - t_:.0f} s, smallest ESS {sea.groupby('study', sort=False).ess.min().round(0).to_dict()}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), width_ratios=[1, 1.5])
ax = axes[0]
ax.plot(np.arange(1, 53), SEASON[:52], color=INK, lw=2)
ax.axvspan(5, 17, color=ORANGE, alpha=0.18, lw=0)
ax.text(11, 640, "slow quarter:\ndark weeks go here", ha="center", va="top", fontsize=8.5, color=ORANGE)
ax.axhline(0, color=MUTED, lw=1)
ax.set_xlabel("week of the year")
ax.set_ylabel("seasonal sales (\\$ per region-week)")
ax.set_title("The season the model was not told about", fontsize=10)
ax = axes[1]
for j, lab in enumerate(SEASONAL):
    e = sea[(sea.study == lab) & (sea.target == "total ROI")].err.values
    c = AQUA if "6 slots" in lab else BLUE if "always" in lab else ORANGE if "ignored" in lab else PURPLE
    ax.plot(e, j + np.random.default_rng(j).uniform(-0.25, 0.25, e.size), ".", color=c, ms=4, alpha=0.4)
    ax.plot([e.mean()] * 2, [j - 0.36, j + 0.36], color=c, lw=3)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(range(len(SEASONAL)), list(SEASONAL), fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("error in total ROI (% of the truth); bar: mean")
ax.set_title("Eight ways to measure a seasonal brand", fontsize=10);

# %% [markdown]
# The planner's calendar with a model that ignores the season is a disaster: total ROI is **63% too
# high** and not one interval in 180 covers the truth. Always-on spending was cutting winners. This
# keeps losers, and it does so with narrow intervals. Random timing is no cure either. Its average
# error is a modest $-9\%$, but individual channels are off by 32% (RMSE) in both directions,
# because a random block falls sometimes in February and sometimes in August. Coverage is 0.38. An
# unmodelled season is a problem for every calendar, and randomising dates over two years with two
# blocks each does not average it away.
#
# Smooth waves repair most of the damage, since a wave cannot switch off for exactly four weeks. One
# annual wave leaves $+5\%$, three leave $-6\%$, with coverage of 0.77 and 0.81. What remains is the
# shelf reset, which is too sharp for either.
#
# ### A false start with staggering
#
# Week effects can follow a season of any shape. Under the synchronised calendar they cannot help
# much, though: when a channel is dark everywhere in the same week, its absence and that week's
# shock look nearly alike. The estimate is 23% high and wide. The textbook answer is to **stagger**:
# let regions go dark at different times, so that in any week some regions act as controls for the
# others.
#
# Our first staggered design did exactly that within the slow quarter. Each region put its three
# channels into the three 4-week slots of weeks 5 to 16 in its own order. It fails almost as badly,
# **21% too high**, with coverage of 0.48. The reason took us a moment. Three channels in three
# slots means that in every week of the quarter, every region has exactly one channel dark.
# Comparing regions within a week then says whether losing social hurts more than losing video, and
# it never shows a region that has lost nothing. The common part of the three effects is still tied
# to the season.
#
# The repair is to leave room. With six slots, weeks 5 to 28, each region still darkens three, so at
# any time about half of the regions are running everything. The bias falls to **$-1.4\%$**, the
# RMSE to **7.9%** and coverage is 0.92, close to what the blackout achieved in part D with no
# season at all. The two designs have the same number of dark weeks at the same price. We settled on
# six slots after trying three to six, so read the last few tenths of a percent with that in mind.
#
# ### The model we would hand over
#
# The final model is the PyMC model of part B plus a zero-sum effect for each week, $w_t \sim N(0,
# s_w^2)$ with $\sum_t w_t = 0$ and $s_w \sim \text{HalfNormal}(1)$ on the scaled outcome. The
# paper's own model has no such term. We fit it to our brand with a season and the six-slot
# staggered calendar, next to the original model on the planner's calendar.

# %%
stag = run_calendar(brand, by_slots(6, True)(brand["x0"], np.random.default_rng([RANDOM_SEED, 9])), season=SEASON)
slow = run_calendar(brand, by_slots(3, False)(brand["x0"], np.random.default_rng([RANDOM_SEED, 9])), season=SEASON)
final = {}
for lab, s_, we in (("same dark weeks everywhere, season ignored", slow, False), ("staggered dark weeks, week effects", stag, True)):
    p_ = ScaledPanel(s_["y"], s_["x"])
    with mmm(p_, week_effects=we) as m_:
        id_ = pm.sample(random_seed=RANDOM_SEED, chains=4, target_accept=0.9,
                        nuts={"adaptation": "low_rank"}, progressbar=False)
        pp_ = pm.sample_posterior_predictive(id_, random_seed=RANDOM_SEED, progressbar=False)
    diagnose(lab, id_, NAMES + (["s_week", "week_effect"] if we else []))
    rep = pp_.posterior_predictive["y"].values.reshape(-1, 10, 104)
    lo, hi = np.quantile(rep, [0.025, 0.975], axis=0)
    dark = (s_["x"][..., 0] == 0)
    nat_lo, nat_hi = np.quantile(rep.mean(1), [0.025, 0.975], axis=0)
    natl = p_.Y.mean(0)
    print(f"   95% predictive coverage: region-weeks {((p_.Y >= lo) & (p_.Y <= hi)).mean():.2f},"
          f" weekly averages over regions {((natl >= nat_lo) & (natl <= nat_hi)).mean():.2f}")
    r_ = flat(id_, "roi")
    print(pd.DataFrame({"true ROI": s_["roi"], "mean": r_.mean(0), "2.5%": np.quantile(r_, 0.025, 0),
                        "97.5%": np.quantile(r_, 0.975, 0), "P(ROI > 3)": (r_ > 3).mean(0)}, index=CHANNELS).round(2))
    final[lab] = dict(idata=id_, sim=s_, panel=p_, rep=rep.mean(1) * p_.ymax, natl=natl * p_.ymax)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4), width_ratios=[1.6, 1])
ax = axes[0]
lab0, lab1 = list(final)
we_ = flat(final[lab1]["idata"], "week_effect") * final[lab1]["panel"].ymax
tr_ = SEASON - SEASON.mean()
ax.fill_between(np.arange(1, 105), *np.quantile(we_, [0.025, 0.975], axis=0), color=AQUA, alpha=0.3, lw=0, label="week effects, 95% band")
ax.plot(np.arange(1, 105), tr_, color=INK, lw=1.5, ls="--", label="true season (mean removed)")
ax.set_xlabel("week")
ax.set_ylabel("common weekly shock (\\$)")
ax.legend(fontsize=8, loc="lower right")
ax.set_title("The staggered model finds the season by itself", fontsize=10)
ax = axes[1]
for j, (lab, c) in enumerate(zip(final, (ORANGE, AQUA))):
    r_ = flat(final[lab]["idata"], "roi")
    for ch in range(3):
        y_ = 3 * j + 0.8 * ch
        ax.plot(np.quantile(r_[:, ch], [0.025, 0.975]), [y_] * 2, color=c, lw=5, alpha=0.5)
        ax.plot(r_[:, ch].mean(), y_, "o", color=c)
        ax.plot(final[lab]["sim"]["roi"][ch], y_, "|", color=INK, ms=16, mew=2)
ax.axvline(3, color=RED, lw=1.2)
ax.set_yticks([0, 0.8, 1.6, 3, 3.8, 4.6], CHANNELS * 2)
ax.text(6.55, -0.42, "season ignored", ha="right", color=ORANGE, fontsize=9)
ax.text(6.55, 2.58, "staggered, week effects", ha="right", color=AQUA, fontsize=9)
ax.set_xlim(2, 6.6)
ax.set_ylim(5.1, -0.8)
ax.set_xlabel("total ROI (black tick: truth; red: break-even)")
ax.set_title("One brand, two designs", fontsize=10)
print(f"notebook ran in {(time.time() - T_START) / 60:.1f} minutes");

# %% [markdown]
# Both fits are clean (no divergences, $\hat R \leq 1.005$, bulk ESS above 3,300). On the planner's
# calendar the season-blind model reports 5.31, 5.84 and 5.71 for three channels whose true ROI is
# between 3.5 and 3.6, with no interval reaching below 4.7. On the staggered calendar the model with
# week effects gives 3.36, 3.41 and 3.56, each interval contains the truth, and each channel clears
# the hurdle with a probability of at least 0.92. The left panel shows the week effects tracing the
# season, shelf reset included, without having been told its shape.
#
# The checks are worth a second look, because here one of them works. Coverage of individual
# region-weeks is 0.96 for the season-blind model, a pass. Coverage of the **weekly average over
# regions** is 0.67, a clear fail; with week effects it is 1.00, as it should be when every week has
# its own term. Averaging over regions removes the independent noise and leaves the common shock, so
# this check is sharp exactly where the model is blind. It should be routine for any panel MMM. It
# would still say nothing about the always-on problem of part B, where the model describes the data
# correctly and the trouble lies outside them.
#
# ## What goes to the finance director
#
# The first report, from the always-on years, would have said that social returns about \$3.30 per
# dollar, with a 95% range from 2.3 to 4.5. The right cover note for that number is that the data
# cannot answer the question. The way to show it is to put two versions side by side, one under a
# prior that expects early saturation and one under a prior that expects headroom, and let the
# finance director see the answer move. The same model's marginal ROI can be used with a clear
# conscience for the smaller question of whether to nudge the budget.
#
# Then the offer. Give us dark weeks in some of the regions, at staggered dates with room between
# them, for two to four weeks a year. In ten regions, four dark weeks everywhere cost about \$5,700
# per channel and year in margin, and half of that if five regions go dark. For a decision about ten
# regions that is a poor trade. For a channel that runs in fifty, it repays itself within the first
# year or so. With four dark weeks in every test region, what comes back is a total ROI with a
# typical error of about 8% where the always-on figure had 16%, and one that hardly depends on what
# the analyst believed about saturation.
#
# Three assumptions travel with that promise. Response is the same in every region; the paper shows
# that intervals from a common-effect model cover too little when it is not. Carryover fades within
# weeks, so that a four-week silence really shows life without the channel; slow brand effects would
# outlast the test and be missed. And spend was planned without looking at demand, except in the one
# place where we broke that rule and saw what it costs.
#
# ## Summary
#
# - **Always-on budgets answer the marginal question and leave the total one to the prior.** Over
#   100 simulated brands total ROI is 8.2% low with an RMSE of 15.9%, marginal ROI 0.8% low with
#   7.2%. One channel in five with a true ROI near 3.7 is reported below the break-even of 3. The
#   paper has $-9.7\%$ and $-2.0\%$.
# - **Fit does not warn you.** Predictive coverage of sales is on target, posterior draws with an
#   ROI near 2.3 and near 4.7 fit equally well, and the error in ROI is uncorrelated with the
#   residual noise.
# - **Eight dark weeks in two years do the work of twenty regions.** Ten regions with a blackout
#   reach a bias of $-2.5\%$ and an RMSE of 7.4%; thirty always-on regions $-3.1\%$ and 8.4%. On
#   national totals the blackout is the difference between a 9.5% error and no answer.
# - **The saturation prior picks the sign.** Moving the prior centre of the half-saturation point
#   from \$100 to \$900 moves always-on ROI from $+4.6\%$ to $-12.2\%$, and blackout ROI by three
#   points.
# - **Silence is expensive for a small decision and cheap for a large one.** Four dark weeks a year
#   cost 3.7% of the channel's sales and need nearly five years to repay a ten-region decision; two
#   weeks, or half of the regions, need about three, and a fifty-region rollout divides those times
#   by five. The savings carry a standard error of about \$400 on \$1,300 to \$2,900.
# - **Dark weeks in the slow season overstate ROI by 63% if the season is ignored.** Week effects
#   with regions staggered over six slots bring the error back to $-1.4\%$; staggering over three
#   slots, where every region always has something dark, does not.
# - **Main limit.** The model is the truth in every experiment except the seasonal one.
#   Region-specific response, spend that follows demand and effects slower than eight weeks would
#   all make total ROI harder than this.
#
# ## Try it yourself
#
# 1. **Close the loop on design.** Add four- and five-slot staggered calendars to `SEASONAL`, and a
#    version in which half of the regions go dark in year one and the other half in year two. Which
#    gives the lowest RMSE per dollar of lost margin?
# 2. **Put the prior on ROI.** Replace the HalfNormal ceiling by a LogNormal prior on total ROI
#    itself, centred at 3, and solve for $\beta$ inside the PyMC model. Repeat the two-prior test of
#    part E. Does the always-on answer now follow the ROI prior instead of the saturation prior?
# 3. **Let carryover linger.** Simulate with $\alpha = 0.8$ and keep the four-week blackout. Look at
#    the lowest exposure the data reach, then find how long the silence has to be before total ROI
#    recovers.
