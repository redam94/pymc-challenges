# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E142 · The loop that stops learning: exploration in a weekly MMM budget loop
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: a **three-channel media market** (TV, paid social, CTV) with S-shaped saturation curves and carryover, **two years** of a planner's weekly spend, then **one year** of a weekly fit-optimise-spend loop. Three markets (**stationary**, a **hidden gem** the model is wrong about, a **mid-year shock**), seven budget policies and 20 seeds each: 420 simulated years and 21,840 posterior updates. A scaled-down replication of the simulation study of Orduz & De Rosa (2026, arXiv 2612.13736). Only a simulation knows the oracle split that every policy is graded against |
# | **You will learn** | Why a **greedy** (certainty-equivalence) MMM budget loop stops learning, and what "stops learning" looks like in a posterior · the **earning and learning** trade-off from dynamic pricing and bandits, written in media terms · **capped exploration**: a biased coin and a menu of budget moves inside guardrails · four ways to pick a move: at random, **directed** at the largest disagreement between posterior curves, **Thompson sampling** and **UCB** · an **exact grid posterior** for a Hill-curve MMM built from sufficient statistics, checked against **PyMC NUTS** · regret and identification as two currencies, and the price of one exploration week · when exploring pays: a stationary market, a misspecified one, a moving one |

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
import nutpie
import pandas as pd
import pymc as pm

RANDOM_SEED = 142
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
print(f"PyMC {pm.__version__}, ArviZ {az.__version__}, nutpie {nutpie.__version__}")

# %% [markdown]
# ## The setting
#
# The MMM lead at a mid-sized retailer runs the media budget as a loop. Every Monday the model is
# refit on everything observed so far, an optimizer reads the fitted saturation curves and splits
# next week's \$100k across TV, paid social and CTV, and the buying team spends that split. Nobody
# overrides it, because the split looks sensible and has barely moved in months. At the quarterly
# review a data scientist makes an uncomfortable suggestion: roughly one week in ten, move a slice
# of the budget away from the recommendation on purpose, so that the model sees spend at levels it
# has not seen before. Finance asks the obvious questions. What will that cost us, and what do we
# get for it?
#
# The question is older than marketing mix models. A decision rule that always acts on its current
# best estimate is called **certainty-equivalent** or **greedy**, and it is known to learn
# incompletely: the actions it takes are the ones its estimate already likes, so the data it
# collects say little about the alternatives (Keskin & Zeevi 2018). Revenue management calls the
# tension **earning and learning**, since every price a seller posts both earns revenue and reveals
# demand (Harrison, Keskin & Zeevi 2012; den Boer 2015). The multi-armed bandit literature has the
# standard tools for it: Thompson's (1933) rule of acting on a random draw from the posterior,
# optimism through upper confidence bounds (Auer, Cesa-Bianchi & Fischer 2002), and
# information-directed choices (Russo & Van Roy 2018); Russo et al. (2018) give a readable tutorial.
# The MMM loop adds two features of its own: the action is a whole budget split, and the quantity
# that needs learning is the shape of each channel's saturation curve, the object that
# [E135](E135_where_spend_stops_paying.ipynb) built confidence bands for when it asked where spend
# stops paying.
#
# **Orduz & De Rosa (2026), "Earning and Learning in Marketing Mix Models" (arXiv 2612.13736)** run
# that loop in a six-channel simulated market. They fit a PyMC-Marketing model of the same form as
# the market every week for a year, with carryover and noise treated as known, and compare eight
# budget policies over 20 seeds. A greedy loop keeps each channel at one point on its curve, spend
# stops varying, and the uncertainty about where each curve bends (its half-saturation point) stops
# shrinking. In a stationary market, directed exploration costs about 0.4 percentage points of
# revenue relative to greedy and removes 52% of the starting uncertainty about the flagship
# channel's half-saturation point, against 30% for greedy. When the model starts out wrong about a
# barely funded channel that is truly the best (their "hidden gem"), greedy forfeits 34% of the
# attainable revenue for the whole year and directed exploration 4%. Their recommendation is a
# small, aimed, always-on exploration budget.
#
# This notebook repeats the study at a smaller scale and with one change of engine. The market has
# three channels instead of six, with S-shaped Hill curves, known carryover and known noise.
# Refitting NUTS 52 times for each of seven policies, 20 seeds and three markets would take hours,
# so the loop runs on an **exact grid posterior** of the same Bayesian model, which costs a few
# milliseconds per refit; PyMC supplies the prior predictive check, a NUTS fit that shows the grid
# and the sampler agree, and a NUTS refit at the end of each policy's year to confirm what it
# learned. The numbers will differ from the paper's in places, and where they do we say so and why.
#
# | part | question | tool |
# |---|---|---|
# | A | What does the market look like, and what would an oracle spend? | Hill curves with carryover, three markets, the oracle split |
# | B | What does the model believe before the loop starts? | the model in PyMC, prior predictive, an exact grid posterior, NUTS on the same data |
# | C | How does the loop work, and what does exploring look like? | the optimizer, the coin, the menu, seven policies, one year traced |
# | D | In a stationary market, what does learning cost? | 20 seeds per policy: regret and the uncertainty that remains |
# | E | What if the model is confidently wrong about a channel? | the hidden gem, a look inside one menu, final-week NUTS refits |
# | F | What if the market changes mid-year? | a shock at week 26 |

# %% [markdown]
# ## A · A market with known curves
#
# ### Curves, carryover and the oracle
#
# Channel $j$ in week $t$ contributes
#
# $$c_{jt} = \beta_j \, \frac{a_{jt}^2}{a_{jt}^2 + \lambda_j^2}, \qquad a_{jt} = 0.3\, a_{j,t-1} + 0.7\, s_{jt},$$
#
# where $s_{jt}$ is the week's spend, $a_{jt}$ its adstock (the carryover of past spend), $\beta_j$
# the **ceiling** the channel approaches at saturation and $\lambda_j$ the **half-saturation
# point**, the adstocked spend at which it delivers half of that ceiling. The exponent 2 makes the
# curve S-shaped: the first few thousand dollars do little, the middle of the range does most of the
# work, and the top flattens. This is the Hill-and-adstock form of Jin et al. (2017) with the shape
# exponent and the carryover rate fixed and known. The adstock weights sum to one, so a split held
# for several weeks has adstock equal to its spend and the optimizer can reason in steady weekly
# spend.
#
# The **oracle** knows the true curves and spends the best constant split every week, subject to the
# same guardrails as everybody else: each channel gets between \$2k and \$75k a week, in steps of
# \$1k. Every policy is graded by its **regret**, the media-driven revenue it forfeits over the 52
# weeks relative to the oracle, as a percentage of the oracle's media revenue. Orduz & De Rosa
# express regret as a share of oracle revenue without spelling out whether a baseline is included;
# we leave the baseline out, so a percentage here is a share of what the media budget can earn.
#
# We build two markets. In the **stationary** market the curves are fixed and the planner who ran
# the last two years had already found a split close to the best one. In the **hidden-gem** market
# CTV truly earns more than either other channel at any weekly spend up to about
# \$60k, but the planner has kept it at \$2k as a token line item. A third market, the **shock**, is
# used in part F.

# %%
CHANNELS = ["TV", "Paid social", "CTV"]
BUDGET = 100.0            # weekly media budget, $k
ALPHA = 0.3               # carryover: adstock a_t = 0.3 a_{t-1} + 0.7 s_t (known to the model)
HILL = 2.0                # S-shaped Hill curve, shape known to the model
SIGMA = 25.0              # weekly noise sd of each channel's measured contribution, $k (known)
LO, HI = 2.0, 75.0        # guardrails: every channel gets between $2k and $75k a week
WEEKS_HIST, WEEKS_LOOP = 104, 52


def hill(a, lam):
    """Share of the ceiling reached at adstocked spend a for half-saturation lam."""
    a2 = np.maximum(a, 0.0) ** HILL
    return a2 / (a2 + lam ** HILL)


MARKETS = {
    "stationary": dict(
        beta=np.array([250.0, 150.0, 110.0]), lam=np.array([40.0, 25.0, 18.0]),   # true ceilings, half-saturation
        plan=np.array([0.50, 0.30, 0.20]),                                        # the planner's split in history
        pb=np.log([150.0, 150.0, 150.0]), pbs=np.array([0.5, 0.5, 0.5]),          # prior: log ceiling
        pl=np.log([30.0, 30.0, 30.0]), pls=np.array([0.5, 0.5, 0.5])),            # prior: log half-saturation
    "hidden gem": dict(
        beta=np.array([250.0, 150.0, 200.0]), lam=np.array([40.0, 25.0, 22.0]),
        plan=np.array([0.63, 0.35, 0.02]),
        pb=np.log([150.0, 150.0, 50.0]), pbs=np.array([0.5, 0.5, 0.8]),
        pl=np.log([30.0, 30.0, 50.0]), pls=np.array([0.5, 0.5, 0.6])),
}
# the shock market: CTV is weak, and the model knows it, until week 26 of the loop, when it becomes the gem
MARKETS["shock"] = dict(MARKETS["hidden gem"], beta=np.array([250.0, 150.0, 50.0]), lam=np.array([40.0, 25.0, 50.0]),
                        shock=(26, 200.0, 22.0))

s_ = np.arange(LO, HI + 1e-9, 1.0)
S1_, S2_ = np.meshgrid(s_, s_, indexing="ij")
ok_ = (BUDGET - S1_ - S2_ >= LO - 1e-9) & (BUDGET - S1_ - S2_ <= HI + 1e-9)
SPLITS = np.stack([S1_[ok_], S2_[ok_], (BUDGET - S1_ - S2_)[ok_]], -1)   # every guardrailed split in $1k steps


def best_split(beta, lam):
    rev = (beta * hill(SPLITS, lam)).sum(-1)
    return SPLITS[np.argmax(rev)], rev.max()


for name in ("stationary", "hidden gem"):
    mk = MARKETS[name]
    so, ro = best_split(mk["beta"], mk["lam"])
    plan_rev = (mk["beta"] * hill(mk["plan"] * BUDGET, mk["lam"])).sum()
    print(f"{name:11s} oracle split {so.astype(int)} -> media revenue {ro:5.1f} $k/week; "
          f"planner's split {(mk['plan'] * BUDGET).astype(int)} -> {plan_rev:5.1f} ({100 * (1 - plan_rev / ro):.1f}% short)")

# %% [markdown]
# In the stationary market the planner's 50/30/20 split earns within 0.1% of the oracle's 49/29/22,
# so a loop that learned nothing at all would lose almost nothing. Whatever the loop does there is a
# question of what learning costs. In the hidden-gem market the planner's split (63/35/2) is 19%
# short of the oracle's 43/26/31, because the oracle moves almost a third of the budget into CTV.
#
# The figure shows the curves, the oracle's split (filled dots) and the planner's split (open
# squares). The CTV square in the right panel sits at the foot of its S, where the curve is nearly
# flat: a channel run at \$2k produces data that are consistent with almost any ceiling.
#
# ### Two years of the planner's spend
#
# The history is two years of weekly spend around the planner's split, with week-to-week variation
# of about 10% (log-normal), the kind of jitter that pacing, flighting and price changes produce. As
# in Orduz & De Rosa, the loop **observes each channel's contribution separately**, with noise of sd
# \$25k per channel per week, rather than one revenue line that the model would have to split
# between channels. That sets the attribution problem aside, which flatters every policy, greedy
# included; the first exercise at the end puts it back.

# %%
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
ss = np.linspace(0, 100, 201)
for ax, name in zip(axs, ("stationary", "hidden gem")):
    mk = MARKETS[name]
    so, _ = best_split(mk["beta"], mk["lam"])
    for j, c in enumerate([BLUE, ORANGE, AQUA]):
        ax.plot(ss, mk["beta"][j] * hill(ss, mk["lam"][j]), color=c, lw=2.2, label=CHANNELS[j])
        ax.plot(so[j], mk["beta"][j] * hill(so[j], mk["lam"][j]), "o", color=c, ms=9, mec="white")
        pj = mk["plan"][j] * BUDGET
        ax.plot(pj, mk["beta"][j] * hill(pj, mk["lam"][j]), "s", color=c, ms=7, mfc="white", mew=2)
    ax.set_title(f"{name} market: true curves")
    ax.set_xlabel("steady weekly spend ($k)")
axs[0].set_ylabel("weekly contribution ($k)")
axs[0].plot([], [], "o", color=MUTED, label="oracle split"); axs[0].plot([], [], "s", color=MUTED, mfc="white", label="planner's split")
axs[0].legend(loc="upper left");

# %%
def simulate_history(mk, seed):
    """Two years of the planner's spend (its split, +-10% week to week), adstock and measured contributions."""
    r = np.random.default_rng(seed)
    plan = np.clip(mk["plan"] * BUDGET * np.exp(0.10 * r.standard_normal((WEEKS_HIST, 3))), 0.5, None)
    A = np.empty_like(plan)
    prev = plan[0]
    for t in range(WEEKS_HIST):
        prev = ALPHA * prev + (1 - ALPHA) * plan[t]
        A[t] = prev
    Y = mk["beta"] * hill(A, mk["lam"]) + SIGMA * r.standard_normal(A.shape)
    return plan, A, Y


HIST = {name: simulate_history(MARKETS[name], RANDOM_SEED) for name in ("stationary", "hidden gem")}
for name, (plan, A, Y) in HIST.items():
    print(f"{name:11s} history: weekly spend range by channel "
          + ", ".join(f"{c} {plan[:, j].min():.1f}-{plan[:, j].max():.1f}" for j, c in enumerate(CHANNELS)))

# %% [markdown]
# In two years the planner's TV spend stayed between about \$39k and \$65k a week in the
# stationary market, and never more than \$2.8k on CTV in the hidden-gem one. That range is all the
# model has to learn the curves from before the loop takes over.

# %% [markdown]
# ## B · One model, in PyMC and on a grid
#
# ### The model and its priors
#
# The model has the same form as the market, as in the paper: each channel's measured contribution
# is $c_{jt} + \varepsilon_{jt}$ with $\varepsilon_{jt} \sim N(0, 25^2)$, adstock rate and Hill
# exponent known, and log-normal priors on the two unknowns per channel,
#
# $$\log \beta_j \sim N(m^\beta_j, (s^\beta_j)^2), \qquad \log \lambda_j \sim N(m^\lambda_j, (s^\lambda_j)^2).$$
#
# In the stationary market every channel gets the same generic prior: a ceiling around
# \$150k a week and a half-saturation point around \$30k, both with a log-scale sd of 0.5 (a factor
# of about 2.7 either way at two sd). In the hidden-gem market TV and paid social keep that prior,
# while **CTV carries a prior from an older benchmark** that called it weak and expensive: a ceiling
# around \$50k (log sd 0.8) and a half-saturation point around \$50k (log sd 0.6). Orduz & De Rosa
# say only that their model "starts convinced that the channel is weak and expensive and, because
# the team has barely funded it, very unsure about it"; whether that conviction came from the prior
# or from the history is not stated, and putting it in the prior is our reading.
#
# PyMC writes the model in a few lines. The priors are non-centred
# ($\log\beta_j = m^\beta_j + s^\beta_j z_j$ with $z_j \sim N(0,1)$) and their locations are
# `pm.Data`, so one compiled nutpie model serves both markets and every refit. We draw from the
# prior predictive to see what curves it allows before any data arrive.

# %%
def mmm_model(A, Y, mk):
    """Measured contribution of each channel = ceiling x Hill(adstocked spend; half-saturation) + noise.
    Priors are log-normal on the ceiling and the half-saturation point, written non-centred so that
    nutpie's start follows the prior when its location is swapped with with_data."""
    with pm.Model(coords={"channel": CHANNELS}) as m:
        A_ = pm.Data("A", A)
        Y_ = pm.Data("Y", Y)
        pb, pbs = pm.Data("pb", mk["pb"]), pm.Data("pbs", mk["pbs"])
        pl, pls = pm.Data("pl", mk["pl"]), pm.Data("pls", mk["pls"])
        zb = pm.Normal("zb", 0.0, 1.0, dims="channel")
        zl = pm.Normal("zl", 0.0, 1.0, dims="channel")
        beta = pm.Deterministic("beta", pm.math.exp(pb + pbs * zb), dims="channel")
        lam = pm.Deterministic("lam", pm.math.exp(pl + pls * zl), dims="channel")
        mu = beta * A_ ** HILL / (A_ ** HILL + lam ** HILL)
        pm.Normal("y", mu=mu, sigma=SIGMA, observed=Y_, shape=mu.shape)
    return m


_, A_gem, Y_gem = HIST["hidden gem"]
with mmm_model(A_gem, Y_gem, MARKETS["hidden gem"]):
    prior = pm.sample_prior_predictive(500, random_seed=RANDOM_SEED)
pb_ = prior.prior["beta"].to_numpy().reshape(-1, 3)
pl_ = prior.prior["lam"].to_numpy().reshape(-1, 3)
for j, c in enumerate(CHANNELS):
    at = np.array([10.0, 25.0, 50.0])
    q = np.quantile(pb_[:, j, None] * hill(at, pl_[:, j, None]), [0.05, 0.5, 0.95], axis=0)
    tr = MARKETS["hidden gem"]["beta"][j] * hill(at, MARKETS["hidden gem"]["lam"][j])
    print(f"{c:12s} prior contribution at $10k/$25k/$50k: median {q[1].round(0)}, 90% [{q[0].round(0)} .. {q[2].round(0)}]; truth {tr.round(0)}")

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for j, ax in enumerate(axs):
    for d in range(60):
        ax.plot(ss, pb_[d, j] * hill(ss, pl_[d, j]), color=LIGHT, lw=0.8)
    ax.plot(ss, np.median(pb_[:, j, None] * hill(ss, pl_[:, j, None]), 0), color=MUTED, lw=2, label="prior median")
    mk = MARKETS["hidden gem"]
    ax.plot(ss, mk["beta"][j] * hill(ss, mk["lam"][j]), color=[BLUE, ORANGE, AQUA][j], lw=2.5, label="truth")
    ax.set_title(f"{CHANNELS[j]}: prior curves")
    ax.set_xlabel("steady weekly spend ($k)")
axs[0].set_ylabel("weekly contribution ($k)")
axs[0].set_ylim(0, 420)
axs[0].legend(loc="upper left");

# %% [markdown]
# For TV and paid social the prior is honest: the true contribution at \$25k and \$50k a week sits
# inside the 90% prior range, at or above the median, and the grey curves in the figure fan out
# around the truth. For CTV it is not. At \$25k a week the prior median is \$10k of contribution and
# its 95th percentile \$61k, while the truth is \$113k. A planner who reads this prior would never
# move money into CTV, and two years at \$2k a week will not change the prior's mind, because at the
# foot of the S curve a weak channel and a strong one look the same.
#
# ### An exact posterior on a grid
#
# The loop needs a posterior every week for 21,840 simulated weeks. NUTS takes about a third of a
# second per fit here, which is fine for a handful of fits; 21,840 of them would take two hours. The
# model's structure offers a way out. Because each channel's contribution is observed separately,
# the posterior factorises over channels. For one channel and a fixed half-saturation point
# $\lambda$, write $f_t(\lambda) = a_t^2 / (a_t^2 + \lambda^2)$; the log-likelihood of the ceiling
# is then a quadratic,
#
# $$\log p(y \mid \beta, \lambda) = -\frac{\beta^2 S_{ff}(\lambda) - 2\beta\, S_{fy}(\lambda)}{2\sigma^2} + \text{const}, \qquad S_{ff}(\lambda) = \sum_t f_t(\lambda)^2, \quad S_{fy}(\lambda) = \sum_t f_t(\lambda)\, y_t,$$
#
# so the data enter only through two **sufficient statistics** for each value of $\lambda$. We lay a
# grid of 81 values of $\log\lambda$ and 121 values of $\log\beta$ over $\pm 4$ prior standard
# deviations, weight each cell by its prior density times the likelihood, and normalise. A new week
# adds one term to each of the 81 pairs of sums, so a refit costs about a millisecond and no
# approximation enters beyond the grid's spacing. The same sums give everything the policies need:
# the posterior mean and variance of a channel's contribution at any spend, and exact draws of whole
# curves.

# %%
GL, GB, SPAN = 81, 121, 4.0      # grid points for log half-saturation and log ceiling, +-4 prior sd
Z94 = 1.8807936                   # half-width of a 94% normal interval in sd


class ChannelGrid:
    """Exact posterior of one channel's (log half-saturation, log ceiling) on a fixed quadrature grid.
    The likelihood touches the data only through sum f^2 and sum f*y at each half-saturation value."""

    def __init__(self, mb, sb, ml, sl):
        zl, zb = np.linspace(-SPAN, SPAN, GL), np.linspace(-SPAN, SPAN, GB)
        self.loglam, self.sl = ml + sl * zl, sl
        self.lam, self.beta = np.exp(self.loglam), np.exp(mb + sb * zb)
        self.logprior = (-0.5 * zl ** 2)[:, None] + (-0.5 * zb ** 2)[None, :]
        self.sff, self.sfy = np.zeros(GL), np.zeros(GL)
        self.update()

    def add(self, a, y):
        f = hill(np.atleast_1d(a)[:, None], self.lam[None, :])
        self.sff += (f ** 2).sum(0)
        self.sfy += (f * np.atleast_1d(y)[:, None]).sum(0)
        self.update()

    def update(self):
        b = self.beta[None, :]
        lw = self.logprior - (b ** 2 * self.sff[:, None] - 2 * b * self.sfy[:, None]) / (2 * SIGMA ** 2)
        w = np.exp(lw - lw.max())
        self.w = w / w.sum()
        self.p_lam = self.w.sum(1)
        self.m1, self.m2 = (self.w * self.beta).sum(1), (self.w * self.beta ** 2).sum(1)

    def width94(self):
        """94% interval of log half-saturation, as a share of the prior's 94% width."""
        cdf = np.concatenate([[0.0], np.cumsum(self.p_lam)])
        dx = self.loglam[1] - self.loglam[0]
        edges = np.concatenate([self.loglam - dx / 2, [self.loglam[-1] + dx / 2]])
        lo, hi = np.interp([0.03, 0.97], cdf, edges)
        return (hi - lo) / (2 * Z94 * self.sl)

    def mean_var(self, s):
        """Posterior mean and variance of this channel's mean contribution at steady spends s."""
        f = hill(np.asarray(s, float)[:, None], self.lam[None, :])
        m = (self.m1 * f).sum(1)
        return m, (self.m2 * f ** 2).sum(1) - m ** 2

    def draw(self, r):
        i = r.choice(self.w.size, p=self.w.ravel())
        return self.lam[i // GB], self.beta[i % GB]


class GridMMM:
    def __init__(self, mk):
        self.ch = [ChannelGrid(mk["pb"][j], mk["pbs"][j], mk["pl"][j], mk["pls"][j]) for j in range(3)]

    def add(self, A, Y):
        for j, c in enumerate(self.ch):
            c.add(A[:, j], Y[:, j])

    def mean_var(self, S):
        mv = [c.mean_var(S[:, j]) for j, c in enumerate(self.ch)]
        return np.stack([m for m, _ in mv], -1), np.stack([v for _, v in mv], -1)

    def recommend(self):
        """The optimizer: the guardrailed split with the highest expected revenue under the posterior."""
        g = np.stack([c.mean_var(np.arange(BUDGET + 1))[0] for c in self.ch])
        si = SPLITS.astype(int)
        return SPLITS[np.argmax(g[0, si[:, 0]] + g[1, si[:, 1]] + g[2, si[:, 2]])]

    def draw(self, r):
        d = [c.draw(r) for c in self.ch]
        return np.array([x[0] for x in d]), np.array([x[1] for x in d])

    def widths(self):
        return np.array([c.width94() for c in self.ch])


t0 = time.time()
grid_gem = GridMMM(MARKETS["hidden gem"])
grid_gem.add(A_gem, Y_gem)
print(f"grid posterior on {WEEKS_HIST} weeks: {1000 * (time.time() - t0):.0f} ms")

# %% [markdown]
# The check is NUTS on exactly the same model and data: the hidden-gem history, four chains of 1,000
# draws after 500 warm-up steps. If the grid is right, its quantiles and the sampler's should agree
# to within Monte Carlo error.

# %%
t0 = time.time()
COMPILED = nutpie.compile_pymc_model(mmm_model(A_gem, Y_gem, MARKETS["hidden gem"]))
print(f"compiled in {time.time() - t0:.0f} s")


def nuts_fit(A, Y, mk, seed=RANDOM_SEED):
    values = dict(A=A, Y=Y, pb=mk["pb"], pbs=mk["pbs"], pl=mk["pl"], pls=mk["pls"])
    return nutpie.sample(COMPILED.with_data(**values), chains=4, tune=500, draws=1000, seed=seed, progress_bar=False)


def diagnostics(tr):
    rh = max(float(az.rhat(tr.posterior[v]).max()) for v in ("zb", "zl"))
    es = min(float(az.ess(tr.posterior[v]).min()) for v in ("zb", "zl"))
    return rh, es, int(tr.sample_stats["diverging"].sum())


t0 = time.time()
tr_hist = nuts_fit(A_gem, Y_gem, MARKETS["hidden gem"])
rh, es, dv = diagnostics(tr_hist)
print(f"NUTS on the history: {time.time() - t0:.1f} s, r_hat max {rh:.3f}, smallest bulk ESS {es:.0f}, divergences {dv}")


def grid_quantiles(c, which, qs):
    if which == "lam":
        p, x = c.p_lam, c.lam
    else:
        p, x = c.w.sum(0), c.beta
    return np.interp(qs, np.cumsum(p) - p / 2, x)


rows = []
for j, c in enumerate(grid_gem.ch):
    for v in ("lam", "beta"):
        nq = np.quantile(tr_hist.posterior[v].to_numpy()[..., j].ravel(), [0.03, 0.5, 0.97])
        gq = grid_quantiles(c, v, [0.03, 0.5, 0.97])
        rows.append([CHANNELS[j], {"lam": "half-saturation", "beta": "ceiling"}[v], *gq.round(1), *nq.round(1)])
print(pd.DataFrame(rows, columns=["channel", "parameter", "grid 3%", "grid 50%", "grid 97%",
                                  "NUTS 3%", "NUTS 50%", "NUTS 97%"]).to_string(index=False))

# %%
fig, axs = plt.subplots(2, 3, figsize=(13, 6))
for j, c in enumerate(grid_gem.ch):
    for i, v in enumerate(("lam", "beta")):
        ax = axs[i, j]
        draws = np.log(tr_hist.posterior[v].to_numpy()[..., j].ravel())
        ax.hist(draws, bins=50, density=True, color=LIGHT, label="NUTS draws")
        x = np.log(c.lam if v == "lam" else c.beta)
        p = c.p_lam if v == "lam" else c.w.sum(0)
        ax.plot(x, p / (x[1] - x[0]), color=BLUE, lw=2, label="exact grid")
        mk = MARKETS["hidden gem"]
        ax.axvline(np.log(mk[v][j]), color=RED, ls="--", lw=1.5, label="truth")
        ax.set_xlabel(f"log {'half-saturation' if v == 'lam' else 'ceiling'} ($k)")
        if i == 0:
            ax.set_title(CHANNELS[j])
axs[0, 0].legend(loc="upper left", fontsize=8)
fig.suptitle("After two years of history (hidden-gem market): NUTS and the grid agree");

# %% [markdown]
# The sampler is healthy ($\hat R$ at most 1.01, smallest bulk ESS above 800, no divergences) and
# the two posteriors agree: TV's half-saturation point has a 94% interval of \$24k to \$58k on the
# grid and \$23k to \$58k under NUTS, CTV's ceiling \$11k to \$239k on the grid and \$11k to \$242k
# under NUTS, and every quantile in
# the table matches to within about 6%, which is the Monte Carlo error of 4,000 draws in the
# tails. The histograms of the draws sit on the grid's densities.
#
# The figure also shows what two years of history taught the model. TV and paid social are pinned
# down well, with the truth near the middle of each posterior. CTV's posterior is barely different
# from its prior: its half-saturation point anywhere from \$15k to \$150k, its ceiling from
# \$11k to \$240k, and the true ceiling of \$200k out in the upper tail. The model has no evidence
# that CTV is strong, and a greedy optimizer acts on the posterior mean, which is low.

# %% [markdown]
# ## C · The loop, and seven ways to run it
#
# ### The optimizer and the greedy loop
#
# Each week the optimizer takes the current posterior and picks the guardrailed split with the
# highest **expected** media revenue,
#
# $$s^\star = \arg\max_{s} \sum_j E\big[\beta_j f(s_j; \lambda_j) \mid \text{data}\big], \qquad \sum_j s_j = 100,\ \ 2 \le s_j \le 75,$$
#
# searched over every split in \$1k steps (3,867 of them). Because the objective is a sum over
# channels, each channel's expected curve is computed once on a grid of spends and the search is a
# table look-up. The paper does not state whether its optimizer works on the posterior mean curve or
# on expected revenue; we use expected revenue, which is the risk-neutral choice.
#
# **Greedy** spends $s^\star$ every week. The other six policies differ in what they spend instead.
#
# ### The coin and the menu
#
# Five of the policies are **capped**, as in the paper. Each week the loop computes $s^\star$ and
# flips a coin that comes up "explore" with probability 0.1. On the other weeks it spends $s^\star$.
# On an explore week it picks one move from a **menu**: take a slice of 10% or 25% of the weekly
# budget (\$10k or \$25k) from one channel and give it to another, keeping the total fixed and both
# channels inside their guardrails. With three channels the menu has at most 12 moves. The capped
# policies differ only in how they choose from it.
#
# - **Random shifts** pick a move at random.
# - **Directed** exploration picks the move about which the posterior curves disagree most, relative
#   to the noise. If channel $j$ would get spend $s_j$, let $r_j(s_j) = \beta_j f(s_j;\lambda_j)$ be
#   its mean contribution; the score is
#   $\sum_j \log\!\big(1 + \mathrm{Var}[r_j(s_j)]/\sigma^2\big)$. For a Gaussian posterior that is
#   twice the expected information one week's observation carries about the curves at that split, so
#   directed exploration buys information and ignores revenue. The paper's appendix writes the score
#   for one channel; summing it over the three channels, each of which is observed, is our reading.
# - **Thompson, matched** draws one complete set of curves from the posterior and picks the move
#   that earns the most under that draw.
# - **UCB, matched** scores each move by the posterior mean of its revenue plus 1.5 posterior sd, an
#   optimistic estimate.
#
# Two further policies drop the coin. **Thompson, aggressive** draws one set of curves every week
# and spends the best split under that draw, which is Thompson sampling in its textbook form.
# **Spread** ignores the model and rotates the budget through 60/20/20, 20/60/20 and 20/20/60, a
# measurement ceiling that no media team would run. The paper's eighth policy, an annealed version
# of directed exploration whose coin becomes rarer through the year, is left out.
#
# All policies in one seed share the same history, the same weekly noise and the same coin flips, so
# their differences are paired comparisons rather than luck. Learning is measured as in the paper:
# the width of the 94% interval for TV's half-saturation point (TV is our flagship channel), as a
# share of the prior's 94% width.

# %%
P_EXPLORE, SLICES, UCB_K = 0.10, (10.0, 25.0), 1.5
MENU = [(d, r, sl) for d in range(3) for r in range(3) if d != r for sl in SLICES]
ROTATION = np.array([[60.0, 20.0, 20.0], [20.0, 60.0, 20.0], [20.0, 20.0, 60.0]])
POLICIES = ["greedy", "random shifts", "directed", "Thompson, matched", "UCB, matched", "Thompson, aggressive", "spread"]
PCOL = dict(zip(POLICIES, [INK, MUTED, BLUE, ORANGE, PURPLE, AQUA, RED]))


def menu_splits(rec):
    """Every move of a 10% or 25% slice from a donor to a recipient that keeps both inside the guardrails."""
    out = []
    for d, r, sl in MENU:
        s = rec.copy()
        s[d] -= sl
        s[r] += sl
        if s[d] >= LO - 1e-9 and s[r] <= HI + 1e-9:
            out.append(s)
    return np.array(out)


def choose(policy, post, rec, week, explore, r):
    if policy == "spread":
        return ROTATION[week % 3]
    if policy == "Thompson, aggressive":                 # re-solve the whole budget under one posterior draw
        lam, b = post.draw(r)
        return SPLITS[np.argmax((b * hill(SPLITS, lam)).sum(-1))]
    if policy == "greedy" or not explore:
        return rec
    cand = menu_splits(rec)
    if policy == "random shifts":
        return cand[r.integers(len(cand))]
    if policy == "Thompson, matched":
        lam, b = post.draw(r)
        return cand[np.argmax((b * hill(cand, lam)).sum(-1))]
    M, V = post.mean_var(cand)
    if policy == "directed":                             # information: how much the curves disagree, vs the noise
        return cand[np.argmax(np.log1p(V / SIGMA ** 2).sum(-1))]
    return cand[np.argmax(M.sum(-1) + UCB_K * np.sqrt(V.sum(-1)))]   # UCB: optimism about revenue


def run_loop(mk, policy, seed, keep=False):
    """Fit on two years of history, then 52 weeks of: recommend, (maybe) explore, spend, observe, refit."""
    _, A_h, Y_h = simulate_history(mk, seed)
    post = GridMMM(mk)
    post.add(A_h, Y_h)
    noise = SIGMA * np.random.default_rng(seed + 53).standard_normal((WEEKS_LOOP, 3))     # common to all policies
    coins = np.random.default_rng(seed + 65).random(WEEKS_LOOP) < P_EXPLORE              # common to all policies
    r = np.random.default_rng(seed + 1000 * (POLICIES.index(policy) + 1))
    beta_t, lam_t = np.tile(mk["beta"], (WEEKS_LOOP, 1)), np.tile(mk["lam"], (WEEKS_LOOP, 1))
    if "shock" in mk:
        wk, b3, l3 = mk["shock"]
        beta_t[wk:, 2], lam_t[wk:, 2] = b3, l3
    a, a_or = A_h[-1].copy(), A_h[-1].copy()
    out = dict(spend=[], rec=[], rev=[], orev=[], explored=[], widths=[post.widths()], A=[], Y=[])
    for k in range(WEEKS_LOOP):
        rec = post.recommend()
        s = choose(policy, post, rec, k, coins[k], r)
        a = ALPHA * a + (1 - ALPHA) * s
        contrib = beta_t[k] * hill(a, lam_t[k])
        post.add(a[None], (contrib + noise[k])[None])
        out["A"].append(a); out["Y"].append(contrib + noise[k])
        s_or, _ = best_split(beta_t[k], lam_t[k])                   # the oracle's constant split (moving in the shock)
        a_or = ALPHA * a_or + (1 - ALPHA) * s_or
        out["spend"].append(s); out["rec"].append(rec); out["rev"].append(contrib.sum()); out["explored"].append(not np.allclose(s, rec))
        out["orev"].append((beta_t[k] * hill(a_or, lam_t[k])).sum()); out["widths"].append(post.widths())
    out = {k: np.array(v) for k, v in out.items()}
    out["regret"] = 1 - out["rev"].sum() / out["orev"].sum()
    out["A"], out["Y"] = np.vstack([A_h, out["A"]]), np.vstack([Y_h, out["Y"]])   # everything the loop saw
    if keep:
        out["post"] = post
    return out


# %% [markdown]
# ### One year, traced
#
# Before running 420 years we watch two. Seed 0 of the stationary market, greedy against directed:

# %%
t0 = time.time()
demo = {p: run_loop(MARKETS["stationary"], p, seed=0) for p in ("greedy", "directed")}
print(f"two loops of 52 weekly refits: {time.time() - t0:.2f} s")
for p, o in demo.items():
    print(f"{p:9s} regret {100 * o['regret']:.2f}%, explore weeks {int(o['explored'].sum())}, "
          f"TV half-saturation width {o['widths'][0, 0]:.2f} -> {o['widths'][-1, 0]:.2f} of the prior width")

# %%
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4))
for p, o in demo.items():
    axs[0].step(np.arange(1, WEEKS_LOOP + 1), o["spend"][:, 0], where="mid", color=PCOL[p], lw=1.8, label=p)
    axs[1].plot(np.arange(WEEKS_LOOP + 1), o["widths"][:, 0], color=PCOL[p], lw=2, label=p)
so_, _ = best_split(MARKETS["stationary"]["beta"], MARKETS["stationary"]["lam"])
axs[0].axhline(so_[0], color=RED, ls="--", lw=1.2, label="oracle")
axs[0].set_xlabel("week of the loop"); axs[0].set_ylabel("TV spend ($k)"); axs[0].set_title("What the loop spends on TV")
axs[0].legend(loc="lower right")
axs[1].set_xlabel("week of the loop"); axs[1].set_ylabel("94% width / prior 94% width")
axs[1].set_title("How unsure the model is about TV's half-saturation"); axs[1].legend();

# %% [markdown]
# The coin came up seven times in this seed, and on each of those weeks directed exploration moved a
# \$25k slice out of TV, so TV spend drops from the low forties to the high teens for one week, and
# its adstock takes another two weeks to recover (left panel). Greedy's TV spend stays between \$43k
# and \$47k all year. Its recommendation moves by a thousand dollars here and there as the posterior
# wobbles, and that is all the variation it produces.
#
# The right panel is the paper's central picture in miniature. Greedy's uncertainty about TV's
# half-saturation point falls from 0.42 to about 0.37 of the prior width in the first dozen weeks,
# while the recommendation is still settling, and then flattens: another forty weeks of data at the
# same spend add almost nothing. Directed exploration takes it to 0.23, and each step down in its
# curve lines up with an explore week. The price on this seed was 2.6 percentage points of revenue
# (3.0% regret against 0.3% for greedy). Part of that is the seven explore weeks, more than the
# coin's expected five; part is that directed's recommendation settled a little lower on TV
# (\$43k to \$45k) than greedy's (\$47k), a reminder that a narrower posterior is not automatically
# a better-centred one in any one seed. Twenty seeds will say which effects are systematic.

# %% [markdown]
# ## D · A stationary market: the price of learning
#
# ### What one exploration week costs
#
# Before the simulation, a calculation the MMM lead can do on the back of an envelope: start from
# the oracle's split, move one slice for one week, return to the oracle, and add up the revenue lost
# that week and in the weeks after, while the carryover unwinds. Under the true curves of the
# stationary market:

# %%
def cost_of_one_move(mk, d, r, sl, weeks=8):
    """Revenue lost by moving sl $k from channel d to r for ONE week, starting from the oracle's steady state,
    counted over that week and the carryover that follows, as a share of one week of oracle revenue."""
    so, ro = best_split(mk["beta"], mk["lam"])
    a_or, a_mv, lost = so.copy(), so.copy(), 0.0
    for k in range(weeks):
        s = so.copy()
        if k == 0:
            s[d] -= sl; s[r] += sl
        a_mv = ALPHA * a_mv + (1 - ALPHA) * s
        lost += ro - (mk["beta"] * hill(a_mv, mk["lam"])).sum()
    return lost / ro


rows = [{"move": f"{CHANNELS[d]} -> {CHANNELS[r]}", "10% slice": 100 * cost_of_one_move(MARKETS["stationary"], d, r, 10.0),
         "25% slice": 100 * cost_of_one_move(MARKETS["stationary"], d, r, 25.0)}
        for d in range(3) for r in range(3) if d != r]
print("cost of one exploration week, % of one week of oracle media revenue (stationary market, true curves):")
print(pd.DataFrame(rows).round(1).to_string(index=False))

# %% [markdown]
# A \$10k move for one week costs 1.3% to 2.7% of one week's media revenue, and a \$25k move 9% to
# 13%. The cost grows faster than the slice because the curves are concave around the optimum: the
# first dollars moved are taken from where the marginal return is lowest. Orduz & De Rosa report
# 1.3% and 14% for their two slice sizes, close to ours. The coin comes up about five times a year,
# so a policy that always moves \$25k should cost something like $5 \times 11\% / 52 \approx
# 1$ percentage point of annual revenue more than greedy, and one that always moves \$10k about a
# fifth of that.
#
# ### Twenty seeds per policy

# %%
SEEDS = range(20)


def run_market(name):
    mk = MARKETS[name]
    res = {p: [run_loop(mk, p, s) for s in SEEDS] for p in POLICIES}
    return res


def table(res, widths=True):
    """Median regret (% of the oracle's media revenue) and its IQR over seeds, the paired median difference
    from greedy (percentage points) and how many seeds beat greedy, explore weeks, the share of explore weeks
    that moved a 25% slice, and the width of TV's half-saturation interval (share of the prior's width)."""
    g = np.array([o["regret"] for o in res["greedy"]])
    rows = []
    for p, runs in res.items():
        reg = np.array([o["regret"] for o in runs])
        moved = np.concatenate([np.abs(o["spend"] - o["rec"]).max(1)[o["explored"]] for o in runs])
        row = {"policy": p, "regret %": 100 * np.median(reg),
               "IQR": f"{100 * np.quantile(reg, 0.25):.1f}-{100 * np.quantile(reg, 0.75):.1f}",
               "vs greedy, pts": 100 * np.median(reg - g), "beats greedy": int((reg < g - 1e-9).sum()),
               "explore weeks": np.median([o["explored"].sum() for o in runs]),
               "25% slices": (f"{100 * np.mean(moved > 17.5):.0f}%"
                              if p in POLICIES[1:5] and moved.size else "")}
        if widths:
            w0 = np.array([o["widths"][0, 0] for o in runs]); w1 = np.array([o["widths"][-1, 0] for o in runs])
            row.update({"TV width, wk 52": np.median(w1), "TV uncertainty removed %": 100 * np.median(1 - w1 / w0)})
        rows.append(row)
    return pd.DataFrame(rows).round(2)


t0 = time.time()
RES = {"stationary": run_market("stationary")}
print(f"7 policies x 20 seeds x 52 weekly refits: {time.time() - t0:.0f} s")
print(table(RES["stationary"]).to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(8.5, 5))
for p, runs in RES["stationary"].items():
    reg = 100 * np.array([o["regret"] for o in runs])
    rem = 100 * np.array([1 - o["widths"][-1, 0] / o["widths"][0, 0] for o in runs])
    ax.errorbar(np.median(reg), np.median(rem), xerr=[[np.median(reg) - np.quantile(reg, 0.25)], [np.quantile(reg, 0.75) - np.median(reg)]],
                yerr=[[np.median(rem) - np.quantile(rem, 0.25)], [np.quantile(rem, 0.75) - np.median(rem)]],
                fmt="o", ms=9, color=PCOL[p], capsize=3, label=p)
ax.set_xscale("log")
ax.set_xlabel("revenue forfeited vs oracle, % (median and IQR over 20 seeds, log scale)")
ax.set_ylabel("share of TV's starting uncertainty removed, %")
ax.set_title("Stationary market: what each policy pays and what it learns")
ax.legend(fontsize=8);

# %% [markdown]
# Greedy forfeits a median of **0.8%** of the oracle's revenue, the same figure the paper reports,
# and it is not zero because the model is still a little wrong about the curves and greedy acts on
# its errors. It also keeps learning a little: it removes **33%** of TV's starting uncertainty over
# the year (the paper: 30%), on the seed traced above almost all of it in the first dozen weeks.
#
# **Directed** exploration removes **46%** (the paper: 52%) and costs **1.0 percentage point** more
# than greedy (paired median; it beat greedy in none of the 20 seeds). It took the
# \$25k slice on every explore week, as it did on 97% of explore weeks in the paper, which matches
# the envelope estimate above. The paper's directed policy cost 0.3 to 0.4 points; ours costs about
# three times as much, which comes from our smaller market: with three channels a \$25k
# slice is a quarter of the whole plan moved between two channels, and both of them sit where their
# S curves are steep.
#
# The other capped policies hardly explore in the sense that matters. **Matched Thompson** took the
# small slice on all but 1% of its explore weeks, and **random shifts** spread their moves over all
# directions and both sizes; both ended with TV's uncertainty where greedy left it (32% to 33%
# removed) at a cost of 0.03 and 0.2 points. **UCB** chose the \$10k slice every time; it removed
# 38% for 0.4 points. **Aggressive Thompson**, which changes the split every week by a little,
# removed 36% for 0.8 points, a worse trade than directed exploration's in this market. **Spread**
# shows the ceiling: 65% of the uncertainty removed, at a price of 10.5% of revenue.
#
# The figure plots the two currencies against each other. Every policy except directed and spread
# sits in a cloud with greedy, and the seed-to-seed spread of greedy's own learning (roughly 20% to
# 40% removed between its quartiles) is as large as the differences between them. Directed is the
# only capped policy that moves up the chart by more than the noise, and it moves right by a
# predictable amount to get there.

# %% [markdown]
# ## E · The hidden gem
#
# Now the model starts confidently wrong. CTV has been run at \$2k a week for two years, its prior
# says it is weak, and the truth is that it deserves almost a third of the budget. The question for
# each policy is whether, and how fast, it finds out.

# %%
t0 = time.time()
RES["hidden gem"] = run_market("hidden gem")
print(f"{time.time() - t0:.0f} s")
print(table(RES["hidden gem"]).to_string(index=False))
gem_w = pd.DataFrame({p: [np.median([o["widths"][0, 2] for o in runs]), np.median([o["widths"][-1, 2] for o in runs]),
                          np.mean([o["spend"][-8:, 2].mean() for o in runs]),
                          sum(o["spend"][-8:, 2].mean() > 15 for o in runs)]
                      for p, runs in RES["hidden gem"].items()},
                     index=["CTV width, start", "CTV width, week 52", "CTV spend, last 8 weeks ($k)", "seeds funding CTV > $15k"]).T
print(gem_w.round(2).to_string())

# %%
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.3, 1]})
so_gem, _ = best_split(MARKETS["hidden gem"]["beta"], MARKETS["hidden gem"]["lam"])
for p, runs in RES["hidden gem"].items():
    if p == "spread":
        continue
    sp = np.array([o["spend"][:, 2] for o in runs])
    axs[0].plot(np.arange(1, WEEKS_LOOP + 1), sp.mean(0), color=PCOL[p], lw=2, label=p)
axs[0].axhline(so_gem[2], color=RED, ls="--", lw=1.2, label="oracle")
axs[0].set_xlabel("week of the loop"); axs[0].set_ylabel("CTV spend ($k), mean of 20 seeds")
axs[0].set_title("Who finds the hidden gem"); axs[0].legend(fontsize=8)
for i, (p, runs) in enumerate(RES["hidden gem"].items()):
    reg = 100 * np.array([o["regret"] for o in runs])
    axs[1].scatter(reg, i + 0.15 * np.random.default_rng(i).standard_normal(len(reg)), s=14, color=PCOL[p], alpha=0.7)
    axs[1].plot(np.median(reg), i, "|", color=INK, ms=18, mew=2.5)
axs[1].set_yticks(range(len(POLICIES)), POLICIES)
axs[1].invert_yaxis()
axs[1].set_xlabel("revenue forfeited vs oracle, % (20 seeds; bar = median)")
axs[1].set_title("Hidden-gem market: regret per seed");

# %% [markdown]
# **Greedy never finds the gem.** It forfeits a median **19%** of the attainable revenue, and in 19
# of 20 seeds it ends the year still spending \$2k to \$3k a week on CTV, with CTV's uncertainty
# exactly where the prior left it (width 1.01 of the prior's). Two years of history and a year of
# loop weeks at \$2k carry no information about the rest of the curve, and a greedy optimizer never
# asks for any. The paper's greedy loop forfeits 34%; our gap is smaller because our gem deserves a
# smaller share of a smaller market.
#
# **Directed exploration** finds it in 19 of 20 seeds, typically within the first ten to fifteen
# weeks, and forfeits **4.0%**: the same number the paper reports. Its explore weeks move \$25k into
# CTV, the menu entry where the posterior curves disagree most, and once the response comes back far
# above what the model expected, the recommendation itself starts moving money into CTV. From then
# on the loop's ordinary greedy weeks do the earning. **Aggressive Thompson** does slightly better
# (**3.2%**, 20 of 20 seeds; the paper: 3.5%), because every week it acts on a draw, and draws from
# a posterior that wide put CTV high often enough. Both also end the year knowing TV's
# half-saturation point better than greedy (71% and 70% of the starting uncertainty removed against
# 21%), because putting CTV right forces TV's spend to move.
#
# Three results differ from the paper's. **Random shifts** forfeit 7.3% (the paper: about 33%),
# because with three channels, and CTV unable to give money away from its floor, half of the
# feasible random moves put money into CTV; with six channels a random move rarely hits the one that
# matters. **Matched Thompson** forfeits **19%** (the paper: 14%), funding CTV in only 5 seeds.
# **UCB** also forfeits **19%** at the median (the paper: 3.9%), with a bimodal spread: in 8 seeds
# it found the gem and did about as well as directed exploration, in the others it never tried. The
# figure's left panel shows the difference in behaviour, and the next cell shows why, on the menu of
# the first week of the loop.

# %% [markdown]
# ### Inside one menu: why optimism was not enough
#
# We take the posterior after the two years of history (the NUTS-checked one from part B), compute
# the optimizer's split, and score every move on the menu as each policy would: the expected change
# in weekly revenue, its posterior sd, UCB's optimistic score (expected revenue plus 1.5 sd,
# relative to the recommendation) and directed exploration's information score. The last column is
# the true change, which no policy can see.

# %%
rec0 = grid_gem.recommend()
cand0 = menu_splits(rec0)
M0, V0 = grid_gem.mean_var(cand0)
Mr, Vr = grid_gem.mean_var(rec0[None])
mk = MARKETS["hidden gem"]
true_rev = lambda S: (mk["beta"] * hill(S, mk["lam"])).sum(-1)
ucb0 = M0.sum(-1) + UCB_K * np.sqrt(V0.sum(-1))
rows = []
for s_, m_, v_, u_ in zip(cand0, M0, V0, ucb0):
    mv = s_ - rec0
    rows.append({"move": f"{CHANNELS[int(np.argmin(mv))]} -> {CHANNELS[int(np.argmax(mv))]} ${mv.max():.0f}k",
                 "expected change": m_.sum() - Mr.sum(), "posterior sd": np.sqrt(v_.sum()),
                 "UCB vs rec": u_ - (Mr.sum() + UCB_K * np.sqrt(Vr.sum())),
                 "directed score": np.log1p(v_ / SIGMA ** 2).sum(), "true change": true_rev(s_) - true_rev(rec0)})
print(f"optimizer's split after the history: {rec0.astype(int)}; UCB at the recommendation: "
      f"mean {Mr.sum():.0f} + 1.5 x sd {np.sqrt(Vr.sum()):.0f}")
print(pd.DataFrame(rows).round(1).to_string(index=False))

# %% [markdown]
# After two years of history the optimizer recommends 60/38/2, and the model is sure about what that
# split earns: \$278k a week with a posterior sd of only \$5k, because it is the split the planner
# has been running. Every move on the menu is expected to lose money, and the model expects the CTV
# moves to lose most. Moving \$25k from TV to CTV is expected to cost \$42k a week; in truth it
# would gain \$54k. That move also has the largest posterior sd on the menu, \$32k, so directed
# exploration ranks it first (score 1.1, against at most 0.6 for any move that leaves CTV alone).
#
# UCB adds 1.5 times that sd to the expected loss and ends about
# \$1k below the recommendation's own optimistic score, while moving \$10k from TV to paid social,
# expected to lose only \$5k and with an sd of \$12k, comes out
# \$5k above it. So UCB spends its explore weeks shuffling a little money between two channels it
# already knows, and each of those weeks teaches it almost nothing about CTV. The margin is thin: on
# this menu a weight of 2 instead of 1.5 would already have put the CTV move first, which is why UCB
# found the gem in some seeds and not in others, and why its result is sensitive to a setting that
# neither the paper nor we tuned. Matched Thompson needs a single posterior draw in which CTV's gain
# beats the cost of moving TV money, and a prior with a median ceiling of \$50k
# rarely supplies one. Both policies score moves in revenue, and revenue is exactly where a wrong
# prior misleads them; directed exploration scores moves in ignorance, which the prior cannot hide.

# %% [markdown]
# ### What each policy learned: a NUTS refit at week 52
#
# The grid posterior is exact for this model, but a reader should not have to take that on trust for
# 156 weeks of adaptively collected data. For seed 0 we refit every policy's full data (history plus
# loop) with NUTS and compare the CTV half-saturation point with the grid's, then plot CTV's learned
# curve.

# %%
FINAL = {}
t0 = time.time()
for p in POLICIES:
    o = run_loop(MARKETS["hidden gem"], p, seed=0, keep=True)
    tr = nuts_fit(o["A"], o["Y"], MARKETS["hidden gem"])
    rh, es, dv = diagnostics(tr)
    lam_n = tr.posterior["lam"].to_numpy()[..., 2].ravel(); beta_n = tr.posterior["beta"].to_numpy()[..., 2].ravel()
    curves = beta_n[:, None] * hill(ss[None, :], lam_n[:, None])
    g = o["post"].ch[2]
    gq, nq = grid_quantiles(g, "lam", [0.03, 0.5, 0.97]), np.quantile(lam_n, [0.03, 0.5, 0.97])
    FINAL[p] = dict(curves=np.quantile(curves, [0.03, 0.5, 0.97], axis=0), regret=o["regret"])
    print(f"{p:22s} regret {100 * o['regret']:5.1f}%  NUTS r_hat {rh:.3f}, ESS {es:4.0f}, div {dv};  CTV half-saturation "
          f"grid {gq.round(1)} NUTS {nq.round(1)} (truth 22); CTV spend up to ${o['spend'][:, 2].max():.0f}k")
print(f"{time.time() - t0:.0f} s")

# %%
fig, axs = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
mk = MARKETS["hidden gem"]
for ax, p in zip(axs, ("greedy", "UCB, matched", "directed", "Thompson, aggressive")):
    f = FINAL[p]
    ax.fill_between(ss, f["curves"][0], f["curves"][2], color=PCOL[p], alpha=0.25, lw=0)
    ax.plot(ss, f["curves"][1], color=PCOL[p], lw=2, label="posterior median, 94% band")
    ax.plot(ss, mk["beta"][2] * hill(ss, mk["lam"][2]), color=RED, ls="--", lw=1.8, label="truth")
    ax.set_title(f"{p}\nregret {100 * f['regret']:.1f}%", fontsize=10)
    ax.set_xlabel("CTV steady weekly spend ($k)")
axs[0].set_ylabel("CTV weekly contribution ($k)")
axs[0].legend(loc="upper left", fontsize=8);

# %% [markdown]
# All seven refits are clean ($\hat R$ at most 1.01, bulk ESS above 800, no divergences) and the
# grid and NUTS quantiles agree to within a few per cent, so the loop's weekly posteriors were the
# posteriors of the model. Adaptive data collection does not change the likelihood, so a Bayesian
# refit at the end of the year needs no correction for the way the spend was chosen; what it cannot
# do is invent information about spend levels the loop never visited.
#
# The curves make that concrete. After a year of greedy (and of matched UCB on this seed) CTV's
# posterior is the prior again: a median curve that never passes
# \$40k a week of contribution, a band that reaches the truth only at its upper edge, and the
# half-saturation point anywhere between \$16k
# and \$153k. Directed exploration's curve lies on the truth up to \$40k and slightly under it
# beyond (half-saturation \$13k to \$24k, truth
# \$22k), because the loop spent its CTV dollars between \$2k and
# \$58k and has no data above that. Aggressive Thompson's band is wider at the top for the same
# reason, with a median that runs above the truth past \$50k.
# Both curves are right where the decision lives, around the oracle's \$31k.

# %% [markdown]
# ## F · A market that moves
#
# The third market starts where the model is right. CTV really is weak at first (ceiling
# \$50k, half-saturation \$50k, exactly the benchmark prior's medians), so the planner's
# \$2k and the optimizer's reluctance are correct. At week 26 of the loop, say because a streaming
# partner changes how its inventory is sold, CTV becomes the gem of part E (ceiling \$200k,
# half-saturation \$22k) and the oracle moves 31% of the budget into it. The model still assumes the
# curves never change, and weighs a week from two years ago as heavily as last week's.

# %%
t0 = time.time()
RES["shock"] = run_market("shock")
print(f"{time.time() - t0:.0f} s")
tab = table(RES["shock"], widths=False)
g_post = np.array([1 - o["rev"][26:].sum() / o["orev"][26:].sum() for o in RES["shock"]["greedy"]])
tab["regret after the shock %"] = [100 * np.median([1 - o["rev"][26:].sum() / o["orev"][26:].sum() for o in runs])
                                   for runs in RES["shock"].values()]
tab["CTV spend, last 8 weeks"] = [np.mean([o["spend"][-8:, 2].mean() for o in runs]) for runs in RES["shock"].values()]
print(tab.round(2).to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(9, 4.2))
for p, runs in RES["shock"].items():
    if p == "spread":
        continue
    sp = np.array([o["spend"][:, 2] for o in runs])
    ax.plot(np.arange(1, WEEKS_LOOP + 1), sp.mean(0), color=PCOL[p], lw=2, label=p)
ax.axvline(26.5, color=MUTED, ls=":", lw=1.5)
pre_, _ = best_split(MARKETS["shock"]["beta"], MARKETS["shock"]["lam"])
post_, _ = best_split(np.array([250.0, 150.0, 200.0]), np.array([40.0, 25.0, 22.0]))
ax.step([1, 26.5, 52], [pre_[2], post_[2], post_[2]], where="post", color=RED, ls="--", lw=1.2, label="oracle")
ax.set_xlabel("week of the loop"); ax.set_ylabel("CTV spend ($k), mean of 20 seeds")
ax.set_title("Shock market: CTV becomes the best channel at week 27"); ax.legend(fontsize=8);

# %% [markdown]
# Greedy forfeits 19% of the oracle's revenue after the shock and never notices it: it ends the year
# at
# \$3k a week on CTV, as in Orduz & De Rosa, where greedy caught the surge in none of 20 runs. The
# explorers notice it, but slowly. Directed exploration ends the year at \$20k
# a week on CTV on average and forfeits 15.4% after the shock against greedy's 19.0%, while
# aggressive Thompson and random shifts reach about
# \$15k. Over the whole year the gains are small: directed is ahead of greedy by a median of 0.6
# points and in only 10 of 20 seeds, because it also paid for its explore weeks in the first half,
# when there was nothing to find. Matched Thompson and UCB barely move. Here our results part from
# the paper's, where the reallocating policies gained \$12M
# to \$15M a year in their shock market, and aggressive Thompson and UCB did best.
#
# The reason is visible in the figure: after the shock, the posterior has to average 130 weeks of
# "CTV is weak" against a handful of weeks of "CTV is strong", and each explore week only shifts
# that average a little. Exploration supplies the evidence; a model that never forgets cannot act on
# it quickly. Only spread, which puts \$60k into CTV every third week, learns fast enough to forfeit
# just 7% after the shock, and it paid 15% over the year as a whole for the privilege. In a market
# that moves, the loop needs a model that discounts old weeks (a time-varying ceiling, or simply a
# likelihood that down-weights the past) before more exploration will pay; the second exercise below
# tries this. Orduz & De Rosa make a related point in their drift experiments, where neither
# exploration nor greedy wins everywhere and the refit cadence matters as much as the policy.

# %% [markdown]
# ## What goes back to the MMM lead
#
# The lead asked what a little exploration costs and what it buys. In money, with this market's
# \$100k weekly budget:

# %%
for name in ("stationary", "hidden gem"):
    _, ro = best_split(MARKETS[name]["beta"], MARKETS[name]["lam"])
    year = 52 * ro / 1000                      # $M of media revenue a year at the oracle split
    g = np.array([o["regret"] for o in RES[name]["greedy"]])
    d = np.array([o["regret"] for o in RES[name]["directed"]])
    print(f"{name:11s} oracle ${year:5.2f}M a year; greedy earns ${year * (1 - np.median(g)):5.2f}M; "
          f"directed minus greedy, paired median: ${-year * np.median(d - g) * 1000:+6.0f}k a year")

# %% [markdown]
# In a market the model already understands, directed exploration costs about
# \$160k of media revenue a year against a greedy loop that earns about \$15.6M, which is the price
# of five weeks in which a quarter of the budget sits somewhere the model thinks is worse. What it
# buys is a model that knows TV's curve about 20% better at the end of the year (an interval 0.27 of
# the prior's width against 0.34). That is worth something only if the knowledge is ever needed, and
# in a stationary market it is not.
#
# In a market where the model is wrong about a channel nobody funds, the same policy recovers about
# \$2.7M a year that greedy leaves on the table, and the greedy loop would never have revealed that
# the money was there: its own posterior for CTV stays as wide as the prior, and its recommendation
# never changes. Seen from the lead's desk the two markets look identical, a loop whose split has
# not moved in months. That is the case for paying the stationary premium as insurance, and the case
# for the paper's advice to keep a small, aimed exploration budget switched on. Two refinements
# follow from our results. The move should be aimed: random moves were nearly free in the stationary
# market and helped in the hidden-gem one only because our market has three channels, while matched
# Thompson and UCB, which score moves in revenue, did not reliably go where the model was ignorant.
# And the monitoring signal is the one the paper suggests: if the half-saturation intervals of the
# channels stop shrinking quarter on quarter while some channel sits at its floor, the loop has
# stopped learning about the channel that matters most.

# %% [markdown]
# ## Summary
#
# - **A greedy MMM loop stops learning where it matters most.** In the stationary market greedy
#   forfeited 0.8% of the oracle's revenue (median of 20 seeds; the paper: 0.8%) and removed 33% of
#   the starting uncertainty about TV's half-saturation point, most of it while its recommendation
#   was still settling. In the hidden-gem market its posterior for the unfunded channel ended the
#   year exactly as wide as the prior. *Limit:* the loop observes each channel's contribution
#   separately, as in the paper, which is kinder than a real MMM.
# - **Directed exploration buys identification at a predictable price.** It always moved a
#   \$25k slice, cost 1.0 percentage point more than greedy in the stationary market (the paper: 0.3
# to 0.4) and removed 46% of TV's uncertainty (the paper: 52%). A one-week \$25k
#   move costs 9% to 13% of a week's revenue under the true curves, and five such weeks account for
#   the whole premium. *Limit:* three channels make each slice a larger share of the plan than in
#   the paper's six.
# - **When the model is confidently wrong, aimed exploration repays its cost fifteen times over.**
#   In the hidden-gem market greedy forfeited 19% (the paper: 34%); directed exploration 4.0% (the
#   paper: 4.0%), finding the gem in 19 of 20 seeds; aggressive Thompson 3.2% (the paper: 3.5%).
#   *Limit:* the size of greedy's loss depends on how much budget the gem deserves, which we chose.
# - **Scoring moves in revenue was not enough.** Matched Thompson and UCB forfeited 19% at the
#   median, finding the gem in 5 and 8 seeds; in the first week's menu the optimistic bonus of 1.5
#   posterior sd did not cover the expected cost of a \$25k move into a channel the model believed
#   was weak. The paper found UCB among the best. *Limit:* both depend on how uncertain the gem's
#   prior is in revenue terms, and UCB on the weight 1.5, which neither study tuned.
# - **A model that never forgets cannot exploit what exploration finds.** In the shock market every
#   policy except spread recovered slowly; directed exploration forfeited 15% after the shock
#   against greedy's 19%, and over the year was ahead by only 0.6 points. *Limit:* the paper's
#   explorers gained much more; ours are held back by a stationary model that averages 130 weeks of
#   old evidence.
# - **The grid and NUTS agree.** The exact grid posterior matched PyMC's NUTS on the history and on
#   every policy's week-52 data to within Monte Carlo error ($\hat R \le 1.01$, no divergences), at
#   about a millisecond per refit. *Limit:* it works because the posterior factorises over channels;
#   a single revenue line couples them and needs a joint grid.
#
# ## Try it yourself
#
# 1. **Put attribution back.** Make the loop observe only total revenue,
#    $y_t = \text{baseline} + \sum_j c_{jt} + \varepsilon_t$, with a baseline and a seasonal term
#    whose coefficients are unknown. The posterior no longer factorises: lay a joint grid over the
#    three half-saturation points (for example $25^3$ combinations) with the ceilings and baseline
#    coefficients conjugate Gaussian given them, and update $X^\top X$ blocks for each pair of
#    channels as weekly sufficient statistics. Does greedy learn even less when every channel's
#    spend is nearly constant and collinear with the baseline, and does directed exploration's
#    advantage grow?
# 2. **Forget the past.** In the shock market, multiply the sufficient statistics by a discount
#    factor $\delta$ (0.98, 0.95) before adding each new week, a likelihood that weights week $t-k$
#    by $\delta^k$. Which value lets directed exploration capture the shock without making the
#    stationary market's posterior noisier, and does the ranking of the policies change?
# 3. **Six channels and an annealed coin.** Add three more channels, make one of them the gem, and
#    add the paper's annealed directed policy (coin probability falling linearly from 1/7 to 1/50
#    over the year). Do random shifts lose their advantage, as the paper's 33% suggests, and how
#    many seeds does it take before the annealed and constant coins can be told apart?

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
