# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E148 · The markets that answer the auction: local average causal effects with a continuous treatment and a continuous instrument
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: **5,000 market-weeks** of a meal-kit brand's programmatic video: weekly spend per market $D$ (in \$10k) and weekly contribution profit $Y$, confounded by local demand that the market planners see and the analyst does not. A continuous **auction discount** $Z$ (clearing-price shocks from other advertisers' bidding and exchange floor changes; skewed, and steadier in big markets) moves spend, by very different amounts in different markets. Five worlds: the **planner's world**, a **separable** first stage, a first stage whose **sign flips** with market size, and two **weak** shocks. Every target is computed in closed form and checked against two million simulated market-weeks and their own derivatives, which no real data set records |
# | **You will learn** | What an instrument identifies when **treatment and instrument are both continuous** and nothing is additive: the **conditional local average causal effect** $\theta(z, x) = \partial_z\gamma_Y / \partial_z\gamma_D$ as a compliance-weighted average of marginal effects (Chernozhukov, Fernández-Val, Newey & Quintas-Martinez 2026, arXiv 2612.25527) · **LACE1** (a ratio of average derivatives) and **LACE2** (an average of ratios), and when LACE2 equals the unweighted **average marginal effect** · why **OLS** is confounded and what **linear 2SLS** weights instead (Angrist, Graddy & Imbens 2000) · a cross-fitted **partially linear (Model PLB)** DML estimator in NumPy with influence-function standard errors · the **Anderson-Rubin** set for LACE1, solved as a quadratic: an interval, two rays or the whole line · a **joint Bayesian first stage and reduced form** in PyMC with a QR parameterisation, LACE1 and LACE2 as deterministics, a variance check and a Bayesian bootstrap · what a near-zero first-stage slope does to an average of ratios, and **trimming** · bias and coverage over 1,000 simulated data sets |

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

RANDOM_SEED = 148
rng = np.random.default_rng(RANDOM_SEED)
az.style.use("arviz-variat")
logging.getLogger("pymc").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, message="divide by zero")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value")
sys.modules.pop("jax", None)  # arviz leaves a lazy jax stub that makes matplotlib import all of JAX
pd.set_option("display.width", 160)
T_START = time.time()

BLUE, ORANGE, AQUA, PURPLE, RED = "#2a78d6", "#eb6834", "#1baf7a", "#8c5ac8", "#c8384e"
INK, MUTED, LIGHT = "#222222", "#8a8984", "#d9d8d3"
print(f"PyMC {pm.__version__}, ArviZ {az.__version__}")

# %% [markdown]
# ## The setting
#
# A meal-kit brand buys programmatic video in about two hundred local markets, and every quarter its
# growth planner faces the same question: what does the next dollar of media earn? Weekly spend per
# market runs around \$40k. If an extra dollar returns more than a dollar of contribution profit
# (revenue after food, packaging and delivery), the budget should grow. If it returns less, the money
# belongs somewhere else. The planner wants one number, the **marginal ROI**, and wants it before the
# quarterly budget locks in three weeks.
#
# The obvious regression of weekly profit on weekly spend gives a number near 1.9, and nobody in the
# room believes it. Spend is not set at random. Every Monday the market planners move money towards
# markets where they see demand building: a local search spike, a cold snap, a rival closing its
# stores. They see things the analyst's tables do not record, and the hidden demand that pulls spend up
# also pulls profit up. The regression credits the media with the demand.
#
# The analytics team has a candidate instrument. The price of inventory moves for reasons that have
# nothing to do with our customers: a large advertiser's campaign ends, an exchange changes its floor
# prices, a rival's bidding algorithm is retuned. For each market-week the team builds an **auction
# discount** $Z$, how far the clearing price sat below its usual level, in standard units. Our bidders
# work to target prices, so cheaper inventory means more impressions won and more money spent. There
# is no treated group and no control group here, only a dose of spend that moves smoothly with a price.
#
# Two things make this harder than a textbook IV. Markets do not answer the price alike. Markets run on
# an automated, maximise-delivery strategy pour money into cheap inventory, while markets run against
# fixed reach goals barely move. And the markets that answer the price are the ones that end up buying
# the cheapest, least targeted impressions, so their return on the margin is lower. Whatever the
# instrument identifies, it sees the world through the markets that move with it.
#
# **Chernozhukov, Fernández-Val, Newey & Quintas-Martinez (2026), "Local Average Causal Effects with
# Continuous Treatment and Instrument" (arXiv 2612.25527)** say exactly what that is. They work in a
# fully non-additive structural model, $Y = f_Y(D, X, A, \varepsilon_Y)$, $D = f_D(Z, X, A,
# \varepsilon_D)$, $Z = f_Z(X, \varepsilon_Z)$, with an unobserved confounder $A$, so that $(A,
# \varepsilon_D, \varepsilon_Y)$ is independent of $Z$ given the covariates $X$, and a first stage
# that is monotone in $Z$ within each stratum. In that model the ratio of the $z$-derivatives of the
# reduced form and the first stage is a **local average causal effect** (LACE): an average of each
# unit's marginal effect $\partial_d Y$, weighted by how strongly that unit's treatment answers the
# instrument. Averaging over $(Z, X)$ gives two summaries, a ratio of averages (LACE1) and an average of
# ratios (LACE2). Both generalise Wright's (1928) ratio to a continuous treatment and instrument, as the
# LATE of Imbens & Angrist (1994) does for binary ones and the marginal treatment effect of Heckman &
# Vytlacil (2005) does for a binary treatment with a continuous instrument. The paper estimates both with
# debiased machine learning (Chernozhukov et al. 2018), gives weak-instrument-robust confidence sets for
# LACE1, and applies the method to gasoline demand in the US and Engel curves in the UK.
#
# We build the meal-kit world ourselves so that every answer is known, and put four questions to it.
# What do OLS and linear 2SLS estimate, and how far is each from what the planner needs? Do the paper's
# two LACEs land where the theory says they will? What happens when the shock is weak, or when it pushes
# spend up in some markets and down in others? And what does a Bayesian version of the same estimator
# add?
#
# | part | question | tool |
# |---|---|---|
# | A | What are the three targets, and how far apart are they? | the structural model; Lemma 3.1 and Theorem 3.2 in closed form and by brute force |
# | B | What do OLS and linear 2SLS estimate? | probability limits from two million draws; the Angrist-Graddy-Imbens weights |
# | C | Can we estimate LACE1 and LACE2? | cross-fitted Model PLB in NumPy; delta-method and Anderson-Rubin intervals |
# | D | What does a Bayesian version add? | a joint first stage and reduced form in PyMC, both LACEs as deterministics |
# | E | When do the targets separate, and when does one break? | a separable first stage; a first stage whose sign flips with market size |
# | F | What if the shock is weak? | Wald against Anderson-Rubin |
# | G | Do the intervals cover? | 200 data sets in each of five worlds |

# %% [markdown]
# ## A · A world with a known answer
#
# ### The structural model
#
# Each row is one market-week. Market size $X \sim U(-1, 1)$, a standardised index of population and
# baseline sales, is observed and is the only covariate. Hidden demand $A$ and a hidden **bidder type**
# $U$ (how automated the market's buying is) are standard normal and never observed. The auction
# discount is $Z = 0.3X + s(X)\,\varepsilon_Z$, where $\varepsilon_Z$ is a standardised Gamma(2) draw
# (most weeks prices drift a little, a few weeks bring a deep discount) and $s(X) = 1 - 0.4X$ makes
# prices steadier in big markets. Spend, in \$10k, is
#
# $$D = 4 + 0.5X + 0.8A + \kappa Z + 0.5\,\varepsilon_D, \qquad \kappa = h(X)\,w, \quad w = e^{\sigma U - \sigma^2/2}, \quad h(X) = 0.6 + 0.5X, \quad \sigma = 0.5,$$
#
# so each market-week has its own compliance slope $\partial_z D = \kappa$: larger in big markets, and
# much larger where the bidders are automated. Weekly contribution profit, also in \$10k, is
#
# $$Y = 1 + \sin(2.5X) + X^2 + 1.5A + b\,D - \tfrac{c}{2}D^2 + \varepsilon_Y, \qquad b = 2 + 0.6X - 0.6U + 0.2V, \quad c = 0.2,$$
#
# with $V$ another hidden standard normal. Profit is concave in spend, and the marginal ROI of a
# market-week is $\partial_d Y = b - cD$: higher in big markets, lower where the buying is automated
# ($-0.6U$), and lower the more is already spent. Demand $A$ raises both spend and profit, which is the
# confounding. The pair $(A, U)$ plays the role of the paper's unobserved $A$, since it enters both
# equations. Given $X$, everything hidden is independent of $Z$, and the first stage is monotone because
# $\kappa > 0$ for every unit. These are the paper's assumptions, and nothing else about the world is
# simple: the first stage is not additive in $Z$, the outcome is not additive in $D$, and the effects
# differ from unit to unit.
#
# ### Three targets
#
# Write $\gamma_D(z, x) = E[D \mid Z = z, X = x]$ and $\gamma_Y(z, x) = E[Y \mid Z = z, X = x]$. The
# paper's Lemma 3.1 differentiates them under the integral,
#
# $$\partial_z \gamma_D(z, x) = E[\partial_z D \mid z, x], \qquad \partial_z \gamma_Y(z, x) = E[\partial_d Y \cdot \partial_z D \mid z, x].$$
#
# The second is the chain rule, averaged: the instrument moves profit only by moving spend, one unit at
# a time. Dividing gives Theorem 3.2, the **conditional LACE**,
#
# $$\theta(z, x) = \frac{\partial_z \gamma_Y(z, x)}{\partial_z \gamma_D(z, x)} = E\left[\frac{\partial_z D}{\partial_z \gamma_D(z, x)}\,\partial_d Y \;\middle|\; Z = z, X = x\right].$$
#
# The weights $\partial_z D / \partial_z \gamma_D$ average to one within the stratum and are non-negative
# under monotonicity, so $\theta(z, x)$ is a proper weighted average of marginal effects, and a unit's
# weight is proportional to how much the auction moves its spend. The paper summarises it over the
# population in two ways,
#
# $$\text{LACE1} = \frac{E[\partial_z \gamma_Y(Z, X)]}{E[\partial_z \gamma_D(Z, X)]}, \qquad \text{LACE2} = E\left[\frac{\partial_z \gamma_Y(Z, X)}{\partial_z \gamma_D(Z, X)}\right] = E[\theta(Z, X)].$$
#
# LACE1 divides two average derivatives, so each unit's compliance is normalised by the **population**
# mean slope; it is an average with non-negative weights only if the first stage has the same sign
# everywhere. LACE2 averages the stratum ratios, so each stratum keeps its own normalisation and its
# sign does not matter. The planner's natural target is a third number, the **average marginal effect**
# $\text{AME} = E[\partial_d Y]$, with every market-week weighted equally. LACE2 equals it when the
# first stage is additively separable in $Z$, $D = \phi(Z, X) + \psi(X, A, \varepsilon_D)$, because then
# every unit in a stratum has the same slope and every weight is one.
#
# In our world all three have a closed form. The hidden variables are independent of $(Z, X)$, and $E[w]
# = 1$, $E[wU] = \sigma$ and $E[w^2] = e^{\sigma^2}$, so the conditional LACE is
#
# $$\theta(z, x) = 2 + 0.6x - 0.6\sigma - 0.2\,(4 + 0.5x) - 0.2\,e^{\sigma^2} h(x)\,z.$$
#
# The term $-0.6\sigma = -0.3$ is the price of compliance: the weights favour automated markets, whose
# return is lower. The last term is concavity: in a week of deep discounts the compliers already spend
# more, so their next dollar earns less. Averaging over $Z$ and $X$ with $E[Z \mid X] = 0.3X$ gives the
# three targets, which `targets` computes for each of the five worlds.

# %%
N_WEEKS = 5_000               # market-weeks in one data set
C_SAT = 0.2                   # curvature of weekly profit in spend
B0, BX = 2.0, 0.6             # average return on the first dollar, and its slope in market size
MD0, MD1 = 4.0, 0.5           # planned spend (in $10k) at an average CPM, and its slope in market size

# Each world changes only these knobs. sig: how unequal the markets' response to cheap inventory is
# (0 makes the first stage additive in Z); h0, h1: the average response h(x) = h0 + h1 x by market size;
# s: overall strength of the shock; bU: how much lower the return is in markets that respond most;
# ad, gy: how strongly hidden demand drives spend and profit; sy: profit noise.
BASE = dict(sig=0.5, h0=0.6, h1=0.5, s=1.0, bU=0.6, ad=0.8, gy=1.5, sy=1.0, zskew=True, zhet=0.4)
WORLDS = {
    "planner's world": BASE,
    "separable first stage": BASE | dict(sig=0.0),
    "sign flips by market": BASE | dict(h0=0.15, h1=0.75),
    "weak shock": BASE | dict(s=0.06),
    "weak shock, demand-chasing planner": BASE | dict(s=0.06, ad=1.6, gy=3.0, sy=0.5),
}


def h(x, w):
    """Average spend response to a one-unit cheaper auction in markets of size x."""
    return w["h0"] + w["h1"] * x


def z_sd(x, w):
    return 1.0 - w["zhet"] * x  # bigger markets have steadier clearing prices


def draw(n, rng, w):
    """n market-weeks: size x, auction discount z, spend D, profit Y, and each unit's two derivatives."""
    x = rng.uniform(-1, 1, n)
    e_z = (rng.gamma(2.0, 1.0, n) - 2) / np.sqrt(2) if w["zskew"] else rng.standard_normal(n)
    z = 0.3 * x + z_sd(x, w) * e_z
    a, u, v, e_d, e_y = rng.standard_normal((5, n))           # demand, bidder type, taste, noise
    k = w["s"] * h(x, w) * np.exp(w["sig"] * u - w["sig"] ** 2 / 2)   # dD/dz for this market-week
    D = MD0 + MD1 * x + w["ad"] * a + k * z + 0.5 * e_d
    b = B0 + BX * x - w["bU"] * u + 0.2 * v
    Y = 1 + np.sin(2.5 * x) + x ** 2 + w["gy"] * a + b * D - C_SAT / 2 * D ** 2 + w["sy"] * e_y
    return dict(x=x, z=z, D=D, Y=Y, slope=k, mroi=b - C_SAT * D)


def theta(z, x, w):
    """Conditional LACE theta(z, x) = E[dD/dz * dY/dD | z, x] / E[dD/dz | z, x], in closed form."""
    e = np.exp(w["sig"] ** 2)
    return (B0 + BX * x - w["bU"] * w["sig"] - C_SAT * (MD0 + MD1 * x)
            - C_SAT * w["s"] * h(x, w) * e * z)


def targets(w):
    """AME, LACE1 and LACE2 in closed form (X ~ U(-1, 1), E[Z | X] = 0.3 X)."""
    h0, h1, s, e, cU = w["h0"], w["h1"], w["s"], np.exp(w["sig"] ** 2), w["bU"] * w["sig"]
    ame = B0 - C_SAT * MD0 - C_SAT * s * 0.1 * h1                      # E[b - c D]
    lace2 = B0 - cU - C_SAT * MD0 - C_SAT * s * e * 0.1 * h1           # E[theta(Z, X)]
    E_h, E_hX, E_h2Z = h0, h1 / 3, 0.3 * 2 * h0 * h1 / 3
    lace1 = ((B0 - cU - C_SAT * MD0) * E_h + (BX - C_SAT * MD1) * E_hX - C_SAT * s * e * E_h2Z) / E_h
    return dict(AME=ame, LACE1=lace1, LACE2=lace2)


def trimmed_target(w, tau):
    """E[theta(Z, X) | |dz gamma_D(X)| > tau]: what LACE2 trimmed at tau estimates."""
    xs = np.linspace(-1, 1, 200_001)
    keep = np.abs(w["s"] * h(xs, w)) > tau
    return theta(0.3 * xs[keep], xs[keep], w).mean()


TRUTH = {name: targets(w) for name, w in WORLDS.items()}
print(pd.DataFrame(TRUTH).T.round(3))

# %% [markdown]
# The table already holds the planner's problem. In the planner's world the average market-week returns
# **\$1.19** on its next dollar, so the budget should grow. LACE1 says **\$1.01**, break-even. LACE2 says
# **\$0.89**, a loss on the margin. All three are right answers to different questions, and an
# instrument can only reach the last two.
#
# Before leaning on the algebra we check it the slow way: the AME and LACE1 from two million simulated
# market-weeks and their own derivatives $\partial_z D$ and $\partial_d Y$, and LACE2 by computing
# $\theta(z, x)$ at 3,000 random points from 20,000 latent draws each, without using the formula.

# %%
def brute_force(w, rng, n_big=2_000_000, n_outer=3_000, n_inner=20_000):
    """AME and LACE1 from 2 million units' own derivatives; LACE2 by averaging theta(z, x), each
    theta computed from 20,000 latent draws at that (z, x)."""
    big = draw(n_big, rng, w)
    ame = big["mroi"].mean()
    lace1 = np.mean(big["slope"] * big["mroi"]) / big["slope"].mean()
    a, u, v, e_d = rng.standard_normal((4, n_inner))
    wt = np.exp(w["sig"] * u - w["sig"] ** 2 / 2)
    xo = rng.uniform(-1, 1, n_outer)
    e_z = (rng.gamma(2.0, 1.0, n_outer) - 2) / np.sqrt(2) if w["zskew"] else rng.standard_normal(n_outer)
    zo = 0.3 * xo + z_sd(xo, w) * e_z
    th = np.empty(n_outer)
    for j in range(n_outer):
        k = w["s"] * h(xo[j], w) * wt
        D = MD0 + MD1 * xo[j] + w["ad"] * a + k * zo[j] + 0.5 * e_d
        th[j] = np.mean(k * (B0 + BX * xo[j] - w["bU"] * u + 0.2 * v - C_SAT * D)) / k.mean()
    err = np.max(np.abs(th - theta(zo, xo, w)))
    return dict(AME=ame, LACE1=lace1, LACE2=th.mean()), err


rows = []
for name in ["planner's world", "separable first stage", "sign flips by market"]:
    bf, err = brute_force(WORLDS[name], np.random.default_rng(RANDOM_SEED + 1))
    rows.append({"world": name} | {f"{k} exact": TRUTH[name][k] for k in bf}
                | {f"{k} brute force": bf[k] for k in bf} | {"max |theta error|": err})
print(pd.DataFrame(rows).set_index("world").round(3).T)

# %% [markdown]
# Brute force agrees with the closed form to within 0.002 for every target, and the formula for
# $\theta(z, x)$ is never more than 0.008 away from its simulated value, which is Monte Carlo noise in
# the inner averages. From here on every estimate is graded against these exact numbers.
#
# Now one data set of 5,000 market-weeks from the planner's world, about two hundred markets over half a
# year. We draw the rows independently. A real panel would carry market effects and correlation from week
# to week, and would need standard errors clustered by market.

# %%
W0 = WORLDS["planner's world"]
df = draw(N_WEEKS, rng, W0)
T0 = TRUTH["planner's world"]
q = df["slope"] > np.quantile(df["slope"], 0.75)
print(f"spend: mean {df['D'].mean():.2f} (x $10k), sd {df['D'].std():.2f};"
      f" weekly profit: mean {df['Y'].mean():.2f}, sd {df['Y'].std():.2f}")
print(f"corr(compliance slope, marginal ROI) = {np.corrcoef(df['slope'], df['mroi'])[0, 1]:.2f}")
print(f"mean marginal ROI: top quarter of slopes {df['mroi'][q].mean():.2f}, other three quarters"
      f" {df['mroi'][~q].mean():.2f}; share of slopes > 0: {np.mean(df['slope'] > 0):.3f}")
th_s = theta(df["z"], df["x"], W0)
print(f"theta(z, x) over the sample: 1% {np.quantile(th_s, 0.01):.2f}, median {np.median(th_s):.2f},"
      f" 99% {np.quantile(th_s, 0.99):.2f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
ax = axes[0]
sub = rng.choice(N_WEEKS, 2500, replace=False)
sc = ax.scatter(df["slope"][sub], df["mroi"][sub], c=df["x"][sub], cmap="viridis", s=6, alpha=0.6)
ax.axhline(1, color=MUTED, lw=1, ls="--")
ax.set_xscale("log")
ax.set_xlabel("compliance slope $\\partial_z D$ (log scale)")
ax.set_ylabel("marginal ROI $\\partial_d Y$")
fig.colorbar(sc, ax=ax, label="market size x")
ax.set_title("Markets that answer the price earn less on the margin")
ax = axes[1]
zg = np.linspace(-1.5, 3, 100)
for xv, col in ((-0.8, PURPLE), (0.0, BLUE), (0.8, AQUA)):
    ax.plot(zg, theta(zg, xv, W0), color=col, lw=2, label=f"$\\theta(z, x={xv})$")
for key, col, ls in (("AME", INK, "-"), ("LACE1", ORANGE, "--"), ("LACE2", RED, ":")):
    ax.axhline(T0[key], color=col, lw=1.5, ls=ls, label=f"{key} = {T0[key]:.2f}")
ax.axhline(1, color=MUTED, lw=0.8)
ax.set_xlabel("auction discount z (standard units)")
ax.set_ylabel("marginal ROI")
ax.legend(fontsize=8, ncols=2, loc="lower left")
ax.set_title("The conditional LACE, and the three averages")
fig.suptitle("The planner's world: who moves with the auction, and what they earn");

# %% [markdown]
# The left panel shows the difficulty in one picture. Each dot is a market-week, and the further right
# it sits, the more its spend jumps when the auction gets cheaper. The correlation between that slope
# and the marginal ROI is $-0.33$: the quarter of market-weeks that answer the price most strongly earn
# **\$0.84** on their next dollar, the other three quarters **\$1.32**. The colours show a second pattern
# that pulls the other way, since big markets both respond more and earn more. The right panel plots
# $\theta(z, x)$ for three market sizes. It falls with the discount (concavity) and rises with market
# size, and over this sample it runs from 0.35 to 1.46 around a median of 0.89. The AME, the black line,
# sits above most of it, because $\theta$ looks at the world through the compliers and the compliers
# earn less.

# %% [markdown]
# ## B · Two false starts
#
# The first regression anyone runs is OLS of profit on spend, with a cubic in market size as controls.
# The second is the textbook fix: two-stage least squares with the auction discount as the instrument
# for spend and the same controls. With a binary treatment and a binary instrument, 2SLS would estimate
# a LATE. With continuous ones, Angrist, Graddy & Imbens (2000) showed that it still estimates a weighted
# average of derivatives, but with weights set by the instrument's distribution. Within a stratum the
# weight on the effect at $z$ is proportional to $E[(Z - E[Z \mid X])\,1\{Z > z\} \mid X]$, and strata
# count in proportion to $\text{Var}(Z \mid X)$ times their first-stage slope. For a normal instrument
# with the same variance in every stratum, that weight is the density of $Z$ itself, and 2SLS lands on
# LACE1. Our discount is neither normal nor equally variable. We compute both estimators in the sample,
# in a population of two million draws, and once more in the same world with a normal, equal-variance
# shock.

# %%
def controls(x):
    return np.column_stack([np.ones_like(x), x, x ** 2, x ** 3])


def ols_2sls(Y, D, x, z):
    """OLS and just-identified 2SLS of Y on D with cubic controls in x; HC0 standard errors."""
    W = controls(x)
    Xo = np.column_stack([D, W])
    bo = np.linalg.lstsq(Xo, Y, rcond=None)[0]
    eo = Y - Xo @ bo
    XtXi = np.linalg.inv(Xo.T @ Xo)
    se_o = np.sqrt((XtXi @ (Xo.T * eo ** 2) @ Xo @ XtXi)[0, 0])
    Zi = np.column_stack([z, W])
    A = np.linalg.inv(Zi.T @ Xo)
    bi = A @ (Zi.T @ Y)
    ei = Y - Xo @ bi
    se_i = np.sqrt((A @ (Zi.T * ei ** 2) @ Zi @ A.T)[0, 0])
    return dict(ols=bo[0], se_ols=se_o, tsls=bi[0], se_tsls=se_i)


def plims(w, rng, n=2_000_000):
    big = draw(n, rng, w)
    r = ols_2sls(big["Y"], big["D"], big["x"], big["z"])
    return dict(ols=r["ols"], tsls=r["tsls"])


PLIM = {name: plims(w, np.random.default_rng(RANDOM_SEED + 2)) for name, w in WORLDS.items()}
naive = ols_2sls(df["Y"], df["D"], df["x"], df["z"])
print(f"this sample: OLS {naive['ols']:.3f} (se {naive['se_ols']:.3f}),"
      f" 2SLS {naive['tsls']:.3f} (se {naive['se_tsls']:.3f})")
P0 = PLIM["planner's world"]
print(f"population:  OLS {P0['ols']:.3f}, 2SLS {P0['tsls']:.3f};"
      f"  truth: AME {T0['AME']:.3f}, LACE1 {T0['LACE1']:.3f}, LACE2 {T0['LACE2']:.3f}")
sym = W0 | dict(zskew=False, zhet=0.0)
p_sym = plims(sym, np.random.default_rng(RANDOM_SEED + 3))
print(f"same world with a normal, equal-variance shock: 2SLS plim {p_sym['tsls']:.3f};"
      f" LACE1 {targets(sym)['LACE1']:.3f}")

# %% [markdown]
# OLS says **1.85** (standard error 0.06), and its population value is 1.86: two thirds of a dollar
# above the AME, with an interval that excludes every target by a wide margin. That is the demand the
# planners chase, credited to the media, and it would have sent the planner to the budget meeting asking
# for a large increase.
#
# Linear 2SLS says **0.97** (standard error 0.11) in this sample. Its population value is **0.81**,
# below all three targets: below LACE1 (1.01), below LACE2 (0.89), and far below the AME (1.19). The
# sample value happens to sit one and a half standard errors above it. Two features of the discount
# pull 2SLS down. The skew puts extra weight on deep-discount weeks, where concavity has already lowered
# the compliers' return, and the larger price swings in small markets put extra weight on the markets
# with the lowest return. Switch both off, with a normal shock of equal variance everywhere, and the
# 2SLS probability limit becomes **1.011** against a LACE1 of 1.013. Linear 2SLS is LACE1 seen through
# the shape of the instrument's distribution, which is a property of the auction and says nothing about the customers.

# %% [markdown]
# ## C · The ratio of average derivatives, estimated
#
# ### Model PLB
#
# The paper offers a fully nonparametric route (automatic debiased machine learning, with the Riesz
# representer learned by regression) and a lighter one that we use here, called Model PLB. Each
# conditional mean is partially linear in a low-dimensional, differentiable dictionary $B(z, x)$:
#
# $$\gamma_D(z, x) = B(z, x)'\beta_D + g_D(x), \qquad \gamma_Y(z, x) = B(z, x)'\beta_Y + g_Y(x),$$
#
# with $g_D$ and $g_Y$ unrestricted. Then $\partial_z \gamma(z, x) = \partial_z B(z, x)'\beta$ never
# involves $g$, and both LACEs are functions of $\beta_D$, $\beta_Y$ and the sample's $(Z, X)$:
#
# $$\widehat{\text{LACE1}} = \frac{\overline{\partial_z B}\,'\hat\beta_Y}{\overline{\partial_z B}\,'\hat\beta_D}, \qquad \widehat{\text{LACE2}} = \frac1n\sum_i \frac{\partial_z B(Z_i, X_i)'\hat\beta_Y}{\partial_z B(Z_i, X_i)'\hat\beta_D}.$$
#
# We use six terms, $B = (z, zx, zx^2, z^2, z^2x, z^2x^2)$. The world was built so that this dictionary
# contains the truth: $\gamma_D$ is linear in $z$ with a slope linear in $x$ (true coefficients 0.6 and
# 0.5 on $z$ and $zx$, zero on the rest), and $\gamma_Y$, because profit is quadratic in spend, is
# quadratic in $z$ with coefficients quadratic in $x$. A real analysis has no such guarantee, and the
# first exercise takes it away.
#
# The coefficients come from Robinson's (1988) partialling out, cross-fitted as in double machine
# learning. In five folds we regress $Y$, $D$ and each column of $B$ on a cubic spline in $x$ fitted on
# the other four folds, keep the out-of-fold residuals, and regress residualised $Y$ (and $D$) on
# residualised $B$. Partialling out makes $\hat\beta$ insensitive to small errors in the spline fits
# (Neyman orthogonality), and cross-fitting keeps each unit's own noise out of its own nuisance fit.
# Standard errors come from influence functions: $M^{-1}\tilde B_i \tilde e_i$ for the coefficients,
# plus a term for the sample average of $\partial_z B$ in LACE1 and for the average of ratios in LACE2,
# combined by the delta method. They are robust to heteroskedasticity by construction.
#
# ### The Anderson-Rubin set for LACE1
#
# A ratio is only as good as its denominator. The idea of Anderson & Rubin (1949) is to test each
# candidate value $\theta_0$ without dividing. Under $H_0\!: \text{LACE1} = \theta_0$ the combination
# $m(\theta_0) = E[\partial_z\gamma_Y] - \theta_0\,E[\partial_z \gamma_D]$ is zero, and its estimate has
# variance $v(\theta_0) = v_{NN} - 2\theta_0 v_{ND} + \theta_0^2 v_{DD}$, from the same influence
# functions. The 95% set is every $\theta_0$ with $\hat m(\theta_0)^2 \le 3.84\, v(\theta_0)$, a
# quadratic inequality in $\theta_0$ (Fieller 1954) that we solve exactly. It has three possible shapes:
# an interval when the first stage is clearly away from zero, two rays when it is not, and the whole
# line when the data rule out nothing. Its coverage does not depend on the strength of the first stage,
# which is why the paper provides it for LACE1.

# %%
Q95 = 3.841458820694124  # chi-square(1) 95% point
TERMS = ["z", "z x", "z x^2", "z^2", "z^2 x", "z^2 x^2"]


def dictionary(z, x):
    """B(z, x) and its z-derivative."""
    B = np.column_stack([z, z * x, z * x ** 2, z ** 2, z ** 2 * x, z ** 2 * x ** 2])
    dB = np.column_stack([np.ones_like(x), x, x ** 2, 2 * z, 2 * z * x, 2 * z * x ** 2])
    return B, dB


def spline_basis(x, knots):
    return np.column_stack([np.ones_like(x), x, x ** 2, x ** 3] + [np.clip(x - k, 0, None) ** 3 for k in knots])


def crossfit_resid(T, x, folds, K, lam=1e-4):
    """Columns of T minus a cross-fitted ridge spline regression of each on x."""
    S = spline_basis(x, np.quantile(x, np.linspace(0, 1, 10)[1:-1]))
    R = np.empty_like(T)
    for f in range(K):
        tr, te = folds != f, folds == f
        coef = np.linalg.solve(S[tr].T @ S[tr] + lam * tr.sum() * np.eye(S.shape[1]), S[tr].T @ T[tr])
        R[te] = T[te] - S[te] @ coef
    return R


def dml_lace(Y, D, z, x, rng, K=5, trim=None):
    """Cross-fitted partially linear (Model PLB) estimates of LACE1 and LACE2 with influence functions."""
    n = len(Y)
    B, dB = dictionary(z, x)
    folds = rng.permutation(n) % K
    R = crossfit_resid(np.column_stack([Y, D, B]), x, folds, K)
    ry, rd, RB = R[:, 0], R[:, 1], R[:, 2:]
    Minv = np.linalg.inv(RB.T @ RB / n)
    bY, bD = Minv @ (RB.T @ ry / n), Minv @ (RB.T @ rd / n)
    psiY = (RB * (ry - RB @ bY)[:, None]) @ Minv          # influence functions of the coefficients
    psiD = (RB * (rd - RB @ bD)[:, None]) @ Minv
    dbar = dB.mean(0)
    N, Dn = dbar @ bY, dbar @ bD                           # average derivatives of gamma_Y and gamma_D
    phiN = (dB - dbar) @ bY + psiY @ dbar
    phiD = (dB - dbar) @ bD + psiD @ dbar
    L1 = N / Dn
    if1 = (phiN - L1 * phiD) / Dn
    gY, gD = dB @ bY, dB @ bD                              # each unit's estimated slopes
    keep = np.ones(n, bool) if trim is None else np.abs(gD) > trim
    r = gY[keep] / gD[keep]
    L2 = r.mean()
    GY = (dB[keep] / gD[keep, None]).mean(0)
    GD = -(dB[keep] * (r / gD[keep])[:, None]).mean(0)
    if2 = np.zeros(n)
    if2[keep] = (r - L2) / keep.mean()
    if2 = if2 + psiY @ GY + psiD @ GD
    return dict(L1=L1, se1=np.sqrt(np.mean(if1 ** 2) / n), L2=L2, se2=np.sqrt(np.mean(if2 ** 2) / n),
                N=N, Dn=Dn, vNN=np.mean(phiN ** 2) / n, vND=np.mean(phiN * phiD) / n,
                vDD=np.mean(phiD ** 2) / n, bY=bY, bD=bD, gD=gD, kept=keep.mean())


def ar_set(o, q=Q95):
    """Invert the Anderson-Rubin test of N - theta Dn = 0: returns (kind, lo, hi)."""
    N, Dn, vNN, vND, vDD = o["N"], o["Dn"], o["vNN"], o["vND"], o["vDD"]
    a, b, c = Dn ** 2 - q * vDD, -2 * (N * Dn - q * vND), N ** 2 - q * vNN
    disc = b * b - 4 * a * c
    if a > 0:
        if disc < 0:
            return ("empty", np.nan, np.nan)
        return ("bounded", (-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a))
    if disc < 0:
        return ("whole line", -np.inf, np.inf)
    lo, hi = sorted([(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)])
    return ("two rays", lo, hi)


def ar_covers(ar, t):
    kind, lo, hi = ar
    return {"bounded": lo <= t <= hi, "two rays": not (lo < t < hi), "whole line": True, "empty": False}[kind]


est = dml_lace(df["Y"], df["D"], df["z"], df["x"], np.random.default_rng(RANDOM_SEED + 4))
ar0 = ar_set(est)
print(pd.DataFrame({"gamma_D coef": est["bD"], "gamma_Y coef": est["bY"]}, index=TERMS).round(3).T)
print(f"\naverage derivative of gamma_D {est['Dn']:.3f} (se {np.sqrt(est['vDD']):.3f}, t {est['Dn'] / np.sqrt(est['vDD']):.1f});"
      f" of gamma_Y {est['N']:.3f} (se {np.sqrt(est['vNN']):.3f})")
print(f"LACE1 {est['L1']:.3f}  95% Wald [{est['L1'] - 1.96 * est['se1']:.3f}, {est['L1'] + 1.96 * est['se1']:.3f}]"
      f"   AR set: {ar0[0]} [{ar0[1]:.3f}, {ar0[2]:.3f}]   truth {T0['LACE1']:.3f}")
print(f"LACE2 {est['L2']:.3f}  95% Wald [{est['L2'] - 1.96 * est['se2']:.3f}, {est['L2'] + 1.96 * est['se2']:.3f}]"
      f"   truth {T0['LACE2']:.3f};  AME (truth) {T0['AME']:.3f}")
print(f"smallest |estimated slope| in the sample {np.min(np.abs(est['gD'])):.4f};"
      f" share below 0.05: {np.mean(np.abs(est['gD']) < 0.05):.4f}")

# %%
def interval_plot(ax, items, truth_lines, xlim=None):
    for i, (lab, m, lo, hi, col) in enumerate(items):
        y = len(items) - 1 - i
        ax.plot([lo, hi], [y, y], color=col, lw=3, solid_capstyle="butt")
        ax.plot(m, y, "o", color=col, ms=7)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([it[0] for it in items][::-1])
    for lab, val, col, ls in truth_lines:
        ax.axvline(val, color=col, ls=ls, lw=1.6, label=lab)
    if xlim:
        ax.set_xlim(*xlim)


items = [("OLS", naive["ols"], naive["ols"] - 1.96 * naive["se_ols"], naive["ols"] + 1.96 * naive["se_ols"], MUTED),
         ("linear 2SLS", naive["tsls"], naive["tsls"] - 1.96 * naive["se_tsls"], naive["tsls"] + 1.96 * naive["se_tsls"], PURPLE),
         ("DML LACE1", est["L1"], est["L1"] - 1.96 * est["se1"], est["L1"] + 1.96 * est["se1"], ORANGE),
         ("DML LACE2", est["L2"], est["L2"] - 1.96 * est["se2"], est["L2"] + 1.96 * est["se2"], RED)]
fig, ax = plt.subplots(figsize=(10, 3.6))
interval_plot(ax, items, [("true AME", T0["AME"], INK, "-"), ("true LACE1", T0["LACE1"], ORANGE, "--"),
                          ("true LACE2", T0["LACE2"], RED, ":")])
ax.axvline(1, color=LIGHT, lw=6, zorder=0)
ax.set_xlabel("marginal ROI (profit per extra dollar of spend; grey band: break-even)")
ax.legend(fontsize=8, loc="lower right")
ax.set_title("Four answers to the planner's question, with 95% intervals, against three truths");

# %% [markdown]
# The first-stage coefficients come back at 0.61 and 0.51 on $z$ and $zx$, against a truth of 0.6 and
# 0.5, with the other four near zero. The average first-stage derivative is **0.60** with a standard
# error of 0.02, a $t$ of 28: a strong instrument. LACE1 is estimated at **1.03**, with a Wald interval
# of $[0.80, 1.27]$ and an Anderson-Rubin set of $[0.80, 1.26]$, almost the same, as they should be when
# the first stage is this strong. The true LACE1, 1.01, is inside. LACE2 is estimated at **0.94**, with a
# wider interval, $[0.60, 1.29]$, around a truth of 0.89. An average of ratios pays for every stratum's
# noise, and a few units have small estimated slopes: the smallest is 0.034, and 11 of the 5,000 are
# below 0.05.
#
# The figure puts the four answers side by side. OLS is alone on the right. The other three straddle
# break-even. Note what a single data set cannot do here: both LACE intervals also contain the AME of
# 1.19, so this sample alone cannot tell the planner that the instrument's answer differs from the one
# the budget needs. Part G shows, over 200 data sets, that the estimators are centred on the LACEs, with
# the AME out in the upper tail; the gap is real, but at this sample size it is smaller than the noise.

# %% [markdown]
# ## D · The same model in PyMC
#
# The DML estimator fits the two equations separately and joins them through influence functions. A
# Bayesian version fits them together,
#
# $$\begin{pmatrix} D_i \\ Y_i \end{pmatrix} \sim \text{N}\left(\begin{pmatrix} B_i'\beta_D + g_D(X_i) \\ B_i'\beta_Y + g_Y(X_i) \end{pmatrix}, \Sigma\right),$$
#
# with the same six-term dictionary, a cubic spline with seven interior knots for each $g$, and an
# LKJ(2) prior on the correlation inside $\Sigma$. That correlation matters. Hidden demand moves spend
# and profit together, so the two equations' residuals are correlated, and so are the posterior draws of
# $\beta_D$ and $\beta_Y$. LACE1 is a ratio of the two, and its uncertainty depends on how they move
# together. LACE1, LACE2 and a trimmed LACE2 (units with an estimated slope below 0.05 in absolute value
# dropped) are deterministic functions of the coefficients and the sample's $(Z, X)$, evaluated draw by
# draw.
#
# Two practical choices. The spline columns and the dictionary columns are strongly correlated (the
# dictionary is built from $z$ and $x$, and $z$ depends on $x$), so we sample in a QR parameterisation:
# the mean is $Q\phi$, with orthonormal columns rescaled to unit variance, and $\beta$ is recovered as
# $R^{-1}\phi$. The prior is $\phi \sim \text{N}(0, 5^2)$ on that scale, deliberately vague, because
# 5,000 rows will overwhelm it. And the likelihood is normal with constant variance, which our world is
# not: wherever compliance slopes differ, the spread of spend grows with the size of the discount. We fit
# it anyway, because this is what a first Bayesian model of the problem looks like, and then measure
# what the misspecification costs.

# %%
def plb_model(d, tau=0.05):
    """Joint first stage and reduced form, both linear in B(z, x) plus a spline g(x), correlated errors."""
    x, z = d["x"], d["z"]
    n = len(x)
    S = spline_basis(x, np.quantile(x, np.linspace(0, 1, 10)[1:-1]))
    B, dB = dictionary(z, x)
    Xf = np.column_stack([S, B])
    Qm, Rm = np.linalg.qr(Xf)
    Qs, Rinv = Qm * np.sqrt(n), np.linalg.inv(Rm / np.sqrt(n))   # orthonormal columns with unit variance
    p, nb = Xf.shape[1], B.shape[1]
    coords = {"eq": ["spend", "profit"], "term": TERMS, "col": np.arange(p)}
    with pm.Model(coords=coords) as m:
        phi = pm.Normal("phi", 0.0, 5.0, dims=("col", "eq"))
        chol, corr, sds = pm.LKJCholeskyCov("chol", n=2, eta=2.0, sd_dist=pm.HalfNormal.dist(5.0),
                                            compute_corr=True)
        pm.MvNormal("obs", mu=pt.dot(Qs, phi), chol=chol, observed=np.column_stack([d["D"], d["Y"]]))
        coef = pt.dot(Rinv, phi)
        bD = pm.Deterministic("beta_D", coef[-nb:, 0], dims="term")
        bY = pm.Deterministic("beta_Y", coef[-nb:, 1], dims="term")
        pm.Deterministic("sigma", sds, dims="eq")
        pm.Deterministic("rho", corr[0, 1])
        dbar = dB.mean(0)
        adD = pm.Deterministic("avg_dz_gamma_D", pt.dot(dbar, bD))
        adY = pm.Deterministic("avg_dz_gamma_Y", pt.dot(dbar, bY))
        pm.Deterministic("LACE1", adY / adD)
        gD, gY = pt.dot(dB, bD), pt.dot(dB, bY)
        pm.Deterministic("LACE2", pt.mean(gY / gD))
        keep = pt.abs(gD) > tau
        pm.Deterministic("LACE2_trim", pt.sum(pt.switch(keep, gY / gD, 0.0)) / pt.sum(keep))
        pm.Deterministic("min_abs_slope", pt.min(pt.abs(gD)))
    return m, dB


model, dB0 = plb_model(df)
with model:
    prior = pm.sample_prior_predictive(500, random_seed=RANDOM_SEED)
pr = prior.prior
po = prior.prior_predictive["obs"].values.reshape(-1, N_WEEKS, 2)
print("prior predictive spend, 5/50/95%:", np.round(np.quantile(po[..., 0], [0.05, 0.5, 0.95]), 1),
      "| observed:", np.round(np.quantile(df["D"], [0.05, 0.5, 0.95]), 1))
print("prior predictive profit, 5/50/95%:", np.round(np.quantile(po[..., 1], [0.05, 0.5, 0.95]), 1),
      "| observed:", np.round(np.quantile(df["Y"], [0.05, 0.5, 0.95]), 1))
for v in ("avg_dz_gamma_D", "LACE1", "LACE2"):
    print(f"prior {v:15s} 5/25/50/75/95%:", np.round(np.quantile(pr[v].values, [0.05, 0.25, 0.5, 0.75, 0.95]), 2))
del prior, po

# %% [markdown]
# The prior predictive is vague by an order of magnitude, as intended: spend between $-33$ and 33 (90% of
# draws) against an observed 2.2 to 6.1, and the same for profit. The prior on the average first-stage
# derivative runs from $-12$ to 11, so in half the prior draws a cheaper auction lowers spend. The
# implied prior on LACE1 is a ratio of two roughly normal quantities, heavy-tailed like a Cauchy: a
# median near zero and 90% of its mass between $-6$ and 7. Nothing in it leans towards a gain, break-even
# or a loss.

# %%
t_fit = time.time()
with model:
    idata = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
fit_time = time.time() - t_fit
summ = az.summary(idata, var_names=["beta_D", "beta_Y", "sigma", "rho", "avg_dz_gamma_D", "avg_dz_gamma_Y", "LACE1"],
                  round_to=3)
summ_phi = az.summary(idata, var_names=["phi"], round_to=3)
print(f"nutpie: {fit_time:.0f} s, tuning steps {idata.posterior.attrs.get('tuning_steps')},"
      f" divergences {int(idata.sample_stats['diverging'].sum())},"
      f" max r_hat {max(summ['r_hat'].max(), summ_phi['r_hat'].max()):.3f},"
      f" min bulk ESS {min(summ['ess_bulk'].min(), summ_phi['ess_bulk'].min()):.0f}")
print(summ[["mean", "sd", "eti89_lb", "eti89_ub", "ess_bulk", "r_hat"]])
post = idata.posterior
for v in ("LACE1", "LACE2", "LACE2_trim"):
    qv = np.quantile(post[v].values, [0.025, 0.5, 0.975])
    print(f"{v:10s} posterior median {qv[1]:.3f}, 95% [{qv[0]:.3f}, {qv[2]:.3f}], sd {float(post[v].std()):.3f}")
print(f"DML for comparison: LACE1 {est['L1']:.3f} (se {est['se1']:.3f}), LACE2 {est['L2']:.3f} (se {est['se2']:.3f})")
print(f"posterior min |slope| over the sample, 5/50/95%:",
      np.round(np.quantile(post["min_abs_slope"].values, [0.05, 0.5, 0.95]), 4))

# %% [markdown]
# nutpie samples in well under a minute, with its default 400 tuning steps, no divergences, $\hat R$ at most 1.004 and
# a bulk ESS of at least 1,700 for every parameter. The QR parameterisation does its job. The posterior
# means of the dictionary coefficients match the DML estimates to the second decimal (0.613 against
# 0.612 for the first-stage $z$ term), the residual correlation is 0.57, and the residual standard
# deviations are 1.00 for spend and 3.72 for profit.
#
# LACE1 has posterior median **1.03** and 95% interval $[0.81, 1.24]$, around the truth of 1.01 and close
# to the DML answer (1.03, standard error 0.12). LACE2 is a different story. Its median is a sensible
# 0.94, but its 95% interval runs from $-0.02$ to 1.54 and its posterior standard deviation is 1.17. The
# last line of the output says why. In half the posterior draws, some market-week's estimated slope
# $\partial_z B_i'\beta_D$ is within 0.008 of zero, and a ratio with a denominator that small can take
# any value. The DML point estimate escaped this only because its own smallest slope happened to be
# 0.034. Dropping units whose slope is below 0.05 in absolute value tames it: median **0.94**, 95%
# interval $[0.62, 1.23]$, around a truth of 0.89. Here trimming leaves the target alone, because every
# true stratum slope $h(x)$ in this world is at least 0.1.
#
# ### Posterior predictive check: the spread of spend

# %%
thin = idata.isel(draw=slice(None, None, 40))
with model:
    ppc = pm.sample_posterior_predictive(thin, random_seed=RANDOM_SEED, progressbar=False)
yrep = ppc.posterior_predictive["obs"].values.reshape(-1, N_WEEKS, 2)
edges = np.quantile(df["z"], np.linspace(0, 1, 6))
zbin = np.clip(np.digitize(df["z"], edges[1:-1]), 0, 4)
# residual spread of spend around a least-squares fit of the same mean, by quintile of the discount
Xf0 = np.column_stack([spline_basis(df["x"], np.quantile(df["x"], np.linspace(0, 1, 10)[1:-1])),
                       dictionary(df["z"], df["x"])[0]])
fitD = Xf0 @ np.linalg.lstsq(Xf0, df["D"], rcond=None)[0]
obs_sd = np.array([np.std((df["D"] - fitD)[zbin == b]) for b in range(5)])
rep_sd = np.array([[np.std((yrep[i, :, 0] - fitD)[zbin == b]) for b in range(5)] for i in range(len(yrep))])
print("spend residual sd by quintile of z:")
print(pd.DataFrame({"observed": obs_sd, "replicated 2.5%": np.quantile(rep_sd, 0.025, axis=0),
                    "replicated 97.5%": np.quantile(rep_sd, 0.975, axis=0)},
                   index=[f"q{b + 1}" for b in range(5)]).round(3))
del ppc, yrep, thin

# %% [markdown]
# The check looks at the one thing a constant-variance model is likely to get wrong. In the top quintile
# of the discount, the observed spread of spend around its fitted mean is 1.13, above anything the model
# replicates (0.96 to 1.05); in the middle quintile it is 0.92, below the replicated band. In
# deep-discount weeks spend is more dispersed than a constant-variance model can produce, because each
# market answers the discount by its own amount. The means are right, as the agreement with DML shows,
# but the posterior standard deviations come from a likelihood that ignores this pattern. Part G
# measures the cost: the posterior standard deviation of LACE1 is 0.11, the DML sandwich standard error
# 0.12, and the actual spread of the estimate across 200 data sets 0.13.
#
# ### Why the two equations are fitted together, and what the posterior leaves out

# %%
ext = az.extract(idata, var_names=["avg_dz_gamma_D", "avg_dz_gamma_Y", "beta_D", "beta_Y", "LACE1"],
                 num_samples=1000, random_seed=RANDOM_SEED)
adD, adY = ext["avg_dz_gamma_D"].values, ext["avg_dz_gamma_Y"].values
shuffled = adY / rng.permutation(adD)
print(f"posterior corr(avg dz gamma_D, avg dz gamma_Y) = {np.corrcoef(adD, adY)[0, 1]:.2f}")
print(f"LACE1 sd: joint posterior {np.std(adY / adD):.3f}; pairing broken (as if fitted separately)"
      f" {np.std(shuffled):.3f}")
# Bayesian bootstrap over the market-weeks: the posterior above conditions on this sample's (z, x)
bD_d, bY_d = ext["beta_D"].values.T, ext["beta_Y"].values.T            # (draws, terms)
wts = rng.dirichlet(np.ones(N_WEEKS), size=len(adD))                    # (draws, n)
wdB = wts @ dB0                                                         # weighted average of dB per draw
l1_bb = np.sum(wdB * bY_d, 1) / np.sum(wdB * bD_d, 1)
print(f"LACE1 with Bayesian-bootstrap weights over (z, x): median {np.median(l1_bb):.3f}, sd {np.std(l1_bb):.3f},"
      f" 95% [{np.quantile(l1_bb, 0.025):.3f}, {np.quantile(l1_bb, 0.975):.3f}]; DML se {est['se1']:.3f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
ax = axes[0]
bins = np.linspace(0.2, 1.8, 70)
ax.hist(post["LACE1"].values.ravel(), bins=bins, color=ORANGE, alpha=0.6, density=True, label="LACE1")
ax.hist(np.clip(post["LACE2"].values.ravel(), 0.2, 1.8), bins=bins, color=RED, alpha=0.45, density=True,
        label="LACE2 (tails piled at the edges)")
ax.hist(post["LACE2_trim"].values.ravel(), bins=bins, color=PURPLE, alpha=0.45, density=True,
        label="LACE2, slopes below 0.05 dropped")
ax.axvline(T0["LACE1"], color=ORANGE, ls="--", lw=1.6)
ax.axvline(T0["LACE2"], color=RED, ls=":", lw=1.8)
ax.axvline(T0["AME"], color=INK, lw=1.6, label="true AME")
ax.set_yticks([])
ax.set_xlabel("marginal ROI")
ax.legend(fontsize=8, loc="upper right")
ax.set_title("Posterior of the two local averages (dashed, dotted: truths)")
ax = axes[1]
ax.scatter(adD, adY, s=5, color=BLUE, alpha=0.4)
gx = np.linspace(0.95 * adD.min(), 1.02 * adD.max(), 10)
for t_, col, ls in ((0.8, MUTED, ":"), (1.0, MUTED, "-"), (1.2, MUTED, ":"), (T0["LACE1"], ORANGE, "--")):
    ax.plot(gx, t_ * gx, color=col, lw=1.3, ls=ls)
    if col == MUTED:
        ax.text(gx[-1], t_ * gx[-1], f" {t_:.1f}", va="center", fontsize=8, color=MUTED)
ax.set_xlabel("avg. derivative of $\\gamma_D$")
ax.set_ylabel("avg. derivative of $\\gamma_Y$")
ax.set_title("Each draw's LACE1 is the slope of its ray")
fig.suptitle("The joint PLB model in PyMC, planner's world");

# %% [markdown]
# The posterior correlation between the two average derivatives is 0.58: a draw with a larger first
# stage also has a larger reduced form. That makes their ratio steadier than either piece. Breaking the
# pairing, as if the two equations had been fitted in separate models and divided afterwards, raises
# the standard deviation of LACE1 from 0.110 to 0.133, an overstatement of a fifth. The right panel
# shows the geometry: each draw is a point, its LACE1 is the slope of the ray from the origin through
# it, and the cloud leans along the rays instead of across them.
#
# The posterior also conditions on this sample's $(Z, X)$, while LACE1 is defined over the population.
# Reweighting the market-weeks with Bayesian bootstrap weights (Rubin 1981) adds that uncertainty, and
# here it adds nothing visible: the standard deviation stays at 0.110. With 5,000 rows the covariate
# distribution is pinned down, so the remaining gap to the sampling spread comes from the variance model.

# %% [markdown]
# ## E · Three worlds, three verdicts
#
# The planner's world keeps all three targets apart. Two variations show when they come together and
# when one of them stops meaning anything.
#
# In the **separable** world every market of a given size answers the auction alike ($\sigma = 0$). The
# first stage becomes $\gamma_D = 4 + 0.5x + h(x)z$, additive in $z$, so LACE2 must equal the AME. LACE1
# still differs: it weights market sizes by their first-stage slope $h(x)$, and big markets both respond
# more and earn more.
#
# In the **sign-flip** world, $h(x) = 0.15 + 0.75x$. Small markets run against fixed impression goals,
# so a cheaper auction lets them reach the goal for less and their spend **falls**; big markets run on
# automated delivery and their spend rises. Within each stratum the slopes still share a sign, which is
# all LACE2 needs. LACE1 now divides by an average slope of 0.15 that mixes positive and negative strata.
# We compute all five estimators on one data set from each world; the planner's world reuses the sample
# above.

# %%
WSTR = ["separable first stage", "planner's world", "sign flips by market"]
TAU = 0.05
data = {"planner's world": df}
for i, name in enumerate(WSTR):
    if name not in data:
        data[name] = draw(N_WEEKS, np.random.default_rng(RANDOM_SEED + 10 + i), WORLDS[name])
res = {}
for name in WSTR:
    d = data[name]
    o = dml_lace(d["Y"], d["D"], d["z"], d["x"], np.random.default_rng(RANDOM_SEED + 4))
    ot = dml_lace(d["Y"], d["D"], d["z"], d["x"], np.random.default_rng(RANDOM_SEED + 4), trim=TAU)
    res[name] = dict(o=o, ot=ot, nv=ols_2sls(d["Y"], d["D"], d["x"], d["z"]), ar=ar_set(o))
tab = []
for name in WSTR:
    r, t = res[name], TRUTH[name]
    tab.append({"world": name, "AME": t["AME"], "LACE1": t["LACE1"], "LACE2": t["LACE2"],
                f"LACE2 trimmed {TAU}": trimmed_target(WORLDS[name], TAU), "2SLS plim": PLIM[name]["tsls"],
                "OLS est": r["nv"]["ols"], "2SLS est": r["nv"]["tsls"], "LACE1 est": r["o"]["L1"],
                "LACE1 se": r["o"]["se1"], "LACE2 est": r["o"]["L2"], "LACE2 se": r["o"]["se2"],
                "LACE2 trim est": r["ot"]["L2"], "LACE2 trim se": r["ot"]["se2"]})
print(pd.DataFrame(tab).set_index("world").round(3).T)
wf = WORLDS["sign flips by market"]
xs = np.linspace(-1, 1, 2001)
print(f"\nsign-flip world: first stage negative for x < {-wf['h0'] / wf['h1']:.2f}"
      f" ({np.mean(h(xs, wf) < 0):.0%} of markets); E[dz gamma_D] = {wf['h0'] * wf['s']:.3f}")
d_f = data["sign flips by market"]
th_f = theta(d_f["z"], d_f["x"], wf)
print(f"theta(z, x) in that sample: min {th_f.min():.3f}, max {th_f.max():.3f};"
      f" LACE1 = {TRUTH['sign flips by market']['LACE1']:.3f}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True)
for ax, name in zip(axes, WSTR):
    r, t = res[name], TRUTH[name]
    it = [("OLS", r["nv"]["ols"], r["nv"]["ols"] - 1.96 * r["nv"]["se_ols"], r["nv"]["ols"] + 1.96 * r["nv"]["se_ols"], MUTED),
          ("linear 2SLS", r["nv"]["tsls"], r["nv"]["tsls"] - 1.96 * r["nv"]["se_tsls"], r["nv"]["tsls"] + 1.96 * r["nv"]["se_tsls"], PURPLE),
          ("DML LACE1", r["o"]["L1"], r["o"]["L1"] - 1.96 * r["o"]["se1"], r["o"]["L1"] + 1.96 * r["o"]["se1"], ORANGE),
          ("DML LACE2", r["o"]["L2"], r["o"]["L2"] - 1.96 * r["o"]["se2"], r["o"]["L2"] + 1.96 * r["o"]["se2"], RED),
          (f"LACE2, |slope| > {TAU}", r["ot"]["L2"], r["ot"]["L2"] - 1.96 * r["ot"]["se2"], r["ot"]["L2"] + 1.96 * r["ot"]["se2"], AQUA)]
    interval_plot(ax, it, [("true AME", t["AME"], INK, "-"), ("true LACE1", t["LACE1"], ORANGE, "--"),
                           ("true LACE2", t["LACE2"], RED, ":")], xlim=(-1.5, 3.0))
    ax.axvline(1, color=LIGHT, lw=6, zorder=0)
    ax.set_title(name)
    ax.set_xlabel("marginal ROI")
    if ax is not axes[0]:
        ax.set_yticklabels([])
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("The same five estimators in three worlds (bars: 95% intervals, clipped to the axis)");

# %% [markdown]
# In the separable world the theory checks out: LACE2 and the AME are both 1.19, and DML estimates LACE2
# at 1.15 (standard error 0.18). LACE1 is 1.32, higher because it leans on the big markets, and DML finds
# 1.36 (0.11). An analyst who assumed "LACE2 is the average effect" would be right here and only here.
#
# The sign-flip world is where LACE1 loses its meaning. Its true value, **1.70**, is higher than the
# conditional LACE of every market-week in the sample, which runs from 0.10 to 1.52. No average with
# non-negative weights can sit outside the range of what it averages; LACE1 does, because it divides by
# a population slope of 0.15 that the small markets drag towards zero. DML estimates it faithfully (1.60,
# standard error 0.51), which is the uncomfortable part: a precise, well-behaved estimate of a number with
# no causal reading. Linear 2SLS is worse: **$-1.93$** in the sample and about $-1.2$ in the population,
# a claim that every extra dollar destroys profit. Its weights are larger in the small markets, where
# prices swing more, and negative there.
#
# LACE2 keeps its meaning (0.88), but the untrimmed estimator collapses: 0.36 with a standard error of
# 53. About 40% of markets have a negative slope, the strata near the crossing at $x = -0.2$ have slopes
# near zero, and the average of ratios cannot survive them. Trimmed at 0.05 it gives **0.91** (standard
# error 0.20) against a trimmed target of 0.887. OLS, for completeness, is above 2 in all three worlds.
#
# ### The sign-flip world in PyMC

# %%
model_f, _ = plb_model(d_f)
with model_f:
    idata_f = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
summ_f = az.summary(idata_f, var_names=["beta_D", "beta_Y", "LACE1"], round_to=3)
print(f"divergences {int(idata_f.sample_stats['diverging'].sum())}, max r_hat {summ_f['r_hat'].max():.3f},"
      f" min bulk ESS {summ_f['ess_bulk'].min():.0f}")
pf = idata_f.posterior
for v in ("avg_dz_gamma_D", "LACE1", "LACE2", "LACE2_trim"):
    qv = np.quantile(pf[v].values, [0.025, 0.25, 0.5, 0.75, 0.975])
    print(f"{v:15s} 2.5/25/50/75/97.5%: {np.round(qv, 3)}")
print(f"truth: LACE1 {TRUTH['sign flips by market']['LACE1']:.3f}, LACE2 {TRUTH['sign flips by market']['LACE2']:.3f},"
      f" trimmed target {trimmed_target(wf, TAU):.3f}")
print(f"posterior Pr(|LACE2| > 3) = {float((np.abs(pf['LACE2']) > 3).mean()):.3f}")
print("posterior smallest |slope| over the sample, 50/95/99.9%:",
      np.round(np.quantile(pf["min_abs_slope"].values, [0.5, 0.95, 0.999]), 5))

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
ax = axes[0]
l2f = pf["LACE2"].values.ravel()
ax.hist(np.sign(l2f) * np.log10(1 + np.abs(l2f)), bins=80, color=RED, alpha=0.6, density=True, label="LACE2")
l2t = pf["LACE2_trim"].values.ravel()
ax.hist(np.sign(l2t) * np.log10(1 + np.abs(l2t)), bins=40, color=AQUA, alpha=0.6, density=True,
        label=f"LACE2, |slope| > {TAU}")
tl = np.log10(1 + TRUTH["sign flips by market"]["LACE2"])
ax.axvline(tl, color=INK, lw=1.5, label="true LACE2")
ticks = np.array([-100, -10, -1, 0, 1, 10, 100])
ax.set_xticks(np.sign(ticks) * np.log10(1 + np.abs(ticks)))
ax.set_xticklabels(ticks)
ax.set_yticks([])
ax.set_xlabel("marginal ROI (signed log scale)")
ax.legend(fontsize=8)
ax.set_title("Posterior of LACE2 in the sign-flip world")
ax = axes[1]
xg = np.linspace(-1, 1, 200)
ax.plot(xg, h(xg, W0) / W0["h0"], color=BLUE, lw=2, label="planner's world")
ax.plot(xg, h(xg, wf) / wf["h0"], color=RED, lw=2, label="sign flips by market")
ax.axhline(0, color=MUTED, lw=1)
ax.set_xlabel("market size x")
ax.set_ylabel("LACE1 weight on stratum x")
ax.legend(fontsize=8)
ax.set_title("The weight LACE1 gives each market size")
fig.suptitle("When the first stage changes sign: a ratio of averages, and an average of ratios");

# %% [markdown]
# The Bayesian fit of the sign-flip world samples cleanly (no divergences, $\hat R \le 1.002$) and tells
# the same story more vividly. The average first-stage slope is 0.13, with a 95% interval of 0.10 to
# 0.17. LACE1 has a posterior median of 1.59 and a wide interval, $[0.48, 2.55]$, that contains its
# truth of 1.70. LACE2's posterior median is 0.88, almost exactly the truth, but its 95% interval runs
# from $-4.2$ to 7.7, and 11% of the draws put it beyond 3 in absolute value. The estimated slopes change sign among the small markets, so
# in every draw some market-week's slope sits next to zero, and its ratio lands anywhere. The trimmed version is well behaved:
# median **0.90**, 95% interval $[0.58, 1.21]$, around a target of 0.887.
#
# The right panel shows the weights LACE1 gives each market size, $h(x) / E[h(X)]$. In the planner's
# world they run from 0.2 to 1.8, all positive. In the sign-flip world they run from $-4$ for the
# smallest markets to 6 for the largest. That is what "LACE1 needs a common sign" means in practice.
# The paper's claim that LACE2 stays causal when the sign varies across strata holds exactly in the
# population. What does not survive is the plug-in estimate without trimming. Trimming is our addition,
# and it changes the target slightly (0.881 to 0.887), so a trimmed LACE2 should be reported with its
# threshold.

# %% [markdown]
# ## F · A weak shock: Wald against Anderson-Rubin
#
# In the planner's world the discount moves spend strongly, with a first-stage $t$ near 28. Suppose
# instead that this quarter's price movements were small: the compliance slopes are scaled by 0.06, the
# average slope drops to 0.036 and the first-stage $t$ to about 2. The second weak world adds a planner
# who chases demand harder, with hidden demand moving spend and profit twice as much as before and less
# profit noise. That raises the correlation between the reduced-form and first-stage estimates, and the
# size distortion of the Wald test with a weak instrument grows with that correlation (Staiger & Stock
# 1997; Stock & Yogo 2005). We draw one data set from each and compare the Wald interval with the
# Anderson-Rubin set.

# %%
weak = {}
for i, name in enumerate(["weak shock", "weak shock, demand-chasing planner"]):
    d = draw(N_WEEKS, np.random.default_rng(RANDOM_SEED + 20 + i), WORLDS[name])
    o = dml_lace(d["Y"], d["D"], d["z"], d["x"], np.random.default_rng(RANDOM_SEED + 4))
    weak[name] = o
    ar = ar_set(o)
    print(f"{name}: first-stage t {o['Dn'] / np.sqrt(o['vDD']):.2f}; LACE1 {o['L1']:.3f}"
          f" Wald 95% [{o['L1'] - 1.96 * o['se1']:.2f}, {o['L1'] + 1.96 * o['se1']:.2f}];"
          f" AR set {ar[0]} ({ar[1]:.2f}, {ar[2]:.2f}); truth {TRUTH[name]['LACE1']:.3f};"
          f" corr of the two average-derivative estimates {o['vND'] / np.sqrt(o['vNN'] * o['vDD']):.2f}")
print(f"planner's world for contrast: first-stage t {est['Dn'] / np.sqrt(est['vDD']):.1f}; AR set {ar0[0]}"
      f" [{ar0[1]:.3f}, {ar0[2]:.3f}] vs Wald [{est['L1'] - 1.96 * est['se1']:.3f}, {est['L1'] + 1.96 * est['se1']:.3f}]")

# %%
def ar_stat(o, th):
    return (o["N"] - th * o["Dn"]) ** 2 / (o["vNN"] - 2 * th * o["vND"] + th ** 2 * o["vDD"])


fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (name, o, lim) in zip(axes, [("planner's world", est, (0.4, 1.6)),
                                     ("weak shock", weak["weak shock"], (-15, 15)),
                                     ("weak shock, demand-chasing planner", weak["weak shock, demand-chasing planner"], (-15, 15))]):
    tg = np.linspace(*lim, 2000)
    ax.plot(tg, ar_stat(o, tg), color=BLUE, lw=2, label="AR statistic")
    ax.plot(tg, ((o["L1"] - tg) / o["se1"]) ** 2, color=ORANGE, lw=1.5, ls="--", label="Wald statistic")
    ax.axhline(Q95, color=INK, lw=1, ls=":", label="95% cut-off")
    ax.axvline(TRUTH[name]["LACE1"], color=RED, lw=1.5, label="true LACE1")
    ax.set_ylim(0, 3 * Q95)
    ax.set_xlim(*lim)
    ax.set_xlabel("hypothesised LACE1")
    ax.set_title(name, fontsize=10)
axes[0].set_ylabel("test statistic")
axes[0].legend(fontsize=8)
fig.suptitle("A confidence set is every value whose statistic stays under the line");

# %% [markdown]
# With the weak shock, the first-stage $t$ is 3.2 in this data set and LACE1 is estimated at 0.06, a
# long way from the truth of 1.04. The Wald interval, $[-2.5, 2.6]$, is symmetric around that estimate.
# The Anderson-Rubin set, $[-5.0, 2.1]$, is bounded but lopsided, because the AR statistic (middle
# panel) rises slowly to the left: a small first stage cannot rule out large negative values as firmly
# as large positive ones. Both contain the truth; neither would tell the planner whether to add or cut
# budget.
#
# With the demand-chasing planner, the first-stage $t$ is 1.5 and the estimate is 3.0. The Wald interval
# is $[0.66, 5.3]$, which a hurried reader would take as evidence that the margin is comfortably above
# break-even. It does contain the truth in this sample, but only just. The Anderson-Rubin set is the
# **whole line**. The right panel shows why: as $\theta_0$ grows in either direction, the AR statistic
# tends to the squared first-stage $t$, here about 2.2, which never crosses 3.84. A first stage that is
# not significant cannot bound a ratio, and the AR set says so where the Wald interval does not. The
# correlation between the two average-derivative estimates is 0.86 here, against 0.63 with the weak
# shock alone.

# %% [markdown]
# ## G · Two hundred replications per world
#
# One data set can mislead in either direction. We draw 200 data sets of 5,000 market-weeks in each of
# the five worlds and rerun the NumPy estimators: OLS, linear 2SLS, DML LACE1 with its Wald and
# Anderson-Rubin intervals, and DML LACE2 untrimmed and trimmed at 0.05 (in the two strong-shock worlds
# only, since trimming at 0.05 would drop nearly every unit of a weak shock). The PyMC model stays out,
# because a thousand fits would take most of an hour and the question here is the estimators' sampling
# behaviour. With 200 replications, a coverage estimate has a Monte Carlo standard error of about 0.015.

# %%
N_REP = 200


def replicate(name, n_rep, rng):
    w, t = WORLDS[name], TRUTH[name]
    tt = trimmed_target(w, TAU)
    strong = "weak" not in name    # trimming at 0.05 would drop almost every unit of a weak shock
    out = []
    for _ in range(n_rep):
        d = draw(N_WEEKS, rng, w)
        o = dml_lace(d["Y"], d["D"], d["z"], d["x"], rng)
        ot = dml_lace(d["Y"], d["D"], d["z"], d["x"], rng, trim=TAU) if strong else o
        nv = ols_2sls(d["Y"], d["D"], d["x"], d["z"])
        ar = ar_set(o)
        out.append(dict(L1=o["L1"], se1=o["se1"], wald1=abs(o["L1"] - t["LACE1"]) <= 1.96 * o["se1"],
                        ar1=ar_covers(ar, t["LACE1"]), ar_bounded=ar[0] == "bounded",
                        t_fs=o["Dn"] / np.sqrt(o["vDD"]),
                        L2=o["L2"], se2=o["se2"], wald2=abs(o["L2"] - t["LACE2"]) <= 1.96 * o["se2"],
                        L2t=ot["L2"], se2t=ot["se2"], wald2t=abs(ot["L2"] - tt) <= 1.96 * ot["se2"],
                        tsls=nv["tsls"], ols=nv["ols"]))
    return pd.DataFrame(out)


t_mc = time.time()
MC = {name: replicate(name, N_REP, np.random.default_rng(RANDOM_SEED + 100 + i)) for i, name in enumerate(WORLDS)}
print(f"{len(WORLDS) * N_REP} replications in {time.time() - t_mc:.0f} s")


def iqr_sd(v):
    return (np.quantile(v, 0.75) - np.quantile(v, 0.25)) / 1.349


rows = []
for name, r in MC.items():
    t = TRUTH[name]
    strong = "weak" not in name
    rows.append({"world": name, "median first-stage t": np.median(r.t_fs),
                 "LACE1 truth": t["LACE1"], "LACE1 median est": np.median(r.L1), "LACE1 sd": r.L1.std(),
                 "LACE1 robust sd": iqr_sd(r.L1), "LACE1 median se": np.median(r.se1),
                 "LACE1 Wald cover": r.wald1.mean(), "LACE1 AR cover": r.ar1.mean(),
                 "AR bounded share": r.ar_bounded.mean(),
                 "LACE2 truth": t["LACE2"] if strong else np.nan,
                 "LACE2 median est": np.median(r.L2) if strong else np.nan,
                 "LACE2 robust sd": iqr_sd(r.L2) if strong else np.nan,
                 "LACE2 median se": np.median(r.se2) if strong else np.nan,
                 "LACE2 1%-99%": f"{np.quantile(r.L2, 0.01):.2f} to {np.quantile(r.L2, 0.99):.2f}" if strong else "",
                 "LACE2 Wald cover": r.wald2.mean() if strong else np.nan,
                 "trimmed truth": trimmed_target(WORLDS[name], TAU) if strong else np.nan,
                 "trimmed median est": np.median(r.L2t) if strong else np.nan,
                 "trimmed sd": r.L2t.std() if strong else np.nan,
                 "trimmed median se": np.median(r.se2t) if strong else np.nan,
                 "trimmed Wald cover": r.wald2t.mean() if strong else np.nan,
                 "2SLS plim": PLIM[name]["tsls"], "2SLS median est": np.median(r.tsls),
                 "OLS mean est": r.ols.mean(), "AME": t["AME"]})
mc_tab = pd.DataFrame(rows).set_index("world")
print(mc_tab.T.to_string(float_format=lambda v: f"{v:.3f}"))

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
ax = axes[0]
r = MC["planner's world"]
bins = np.linspace(0.2, 1.8, 60)
bins = np.linspace(0.2, 1.8, 33)
for v_, col, lab in ((r.L1, ORANGE, "DML LACE1"), (np.clip(r.L2, 0.2, 1.8), RED, "DML LACE2 (clipped)"),
                     (r.L2t, AQUA, f"DML LACE2, |slope| > {TAU}"), (r.tsls, PURPLE, "linear 2SLS")):
    ax.hist(v_, bins=bins, color=col, histtype="step", lw=2, label=lab)
for key, col, ls in (("AME", INK, "-"), ("LACE1", ORANGE, "--"), ("LACE2", RED, ":")):
    ax.axvline(T0[key], color=col, ls=ls, lw=1.6)
ax.set_yticks([])
ax.set_xlabel("estimate of the marginal ROI")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("Planner's world: 200 data sets")
ax = axes[1]
labels = list(MC)
yy = np.arange(len(labels))[::-1]
ax.barh(yy + 0.2, mc_tab["LACE1 Wald cover"], height=0.35, color=ORANGE, label="LACE1, Wald")
ax.barh(yy - 0.2, mc_tab["LACE1 AR cover"], height=0.35, color=BLUE, label="LACE1, Anderson-Rubin")
se_mc = np.sqrt(0.95 * 0.05 / N_REP)
ax.axvspan(0.95 - 2 * se_mc, 0.95 + 2 * se_mc, color=LIGHT, alpha=0.7, lw=0, zorder=0)
ax.axvline(0.95, color=INK, lw=1)
ax.set_yticks(yy)
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlim(0.8, 1.0)
ax.set_xlabel("coverage of nominal 95% intervals (grey: Monte Carlo noise band)")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2)
ax.set_title("Coverage of the true LACE1")
fig.suptitle("Sampling distributions and coverage");

# %% [markdown]
# **LACE1 is estimated without visible bias wherever the instrument is strong.** Medians of 1.01, 1.33
# and 1.66 against truths of 1.01, 1.32 and 1.70, standard errors that match the actual spread (0.120
# against 0.128, 0.112 against 0.112, 0.45 against 0.43), and Wald and Anderson-Rubin coverage between
# 0.935 and 0.955, all inside the Monte Carlo band. In the planner's world the 200 estimates sit around
# 1.01, and the AME of 1.19 is in their upper tail (left panel): the instrument's answer and the
# planner's target really are different numbers, which the single data set could not show.
#
# **Untrimmed LACE2 is centred but unstable.** Its median is on target in the two worlds with a positive
# first stage (0.88 against 0.89, 1.19 against 1.19), but it is more spread out than the trimmed version (a robust standard deviation of
# 0.20 against 0.17 in the planner's world, with a few data sets far out in the clipped tails of the left
# panel), and in the sign-flip world its 1%-99% range is $-10.6$ to 5.9. Its Wald
# interval covered in all 200 data sets of the planner's world and the sign-flip world, because the
# standard error swells in the same samples where small denominators throw the estimate around:
# conservative in the bulk and useless in the tails. **Trimmed at 0.05**, LACE2 behaves like LACE1:
# median 0.89, 1.19 and 0.85 against targets of 0.89, 1.19 and 0.89, standard errors close to the
# spread, and coverage of 0.95 to 0.955.
#
# **With a weak shock, the Wald interval held up in one world and not in the other.** With moderate
# confounding (median first-stage $t$ of 1.9) the Wald interval covered LACE1 in 96.5% of data sets and
# the AR set in 95%; the Wald interval is, if anything, conservative there. With the demand-chasing
# planner (median $t$ of 1.1), Wald coverage fell to **0.905**, below the Monte Carlo band, while AR held
# at 0.96. The AR set was bounded in only 45% and 17% of these data sets: most of the time it reported
# that the data could not bound the ratio, which was true. The estimates themselves are useless in both
# weak worlds (standard deviations of 5.7 and 24). Linear 2SLS centres on its own probability limit in
# the two worlds with a positive first stage (0.81, 1.14) and on none of the targets, and OLS overshoots the AME by 0.7 to 1.7.

# %% [markdown]
# ## What goes to the planner
#
# The planner asked for the marginal ROI. OLS says 1.85, and it is measuring the planners' own skill at
# spotting demand. Linear 2SLS says 0.97 on this quarter's data and 0.81 in the long run, an average
# weighted by the shape of the auction's price swings, which answers no question the planner asked.
#
# What the instrument can deliver, with the paper's tools, is the return in the markets that answer the
# price, weighted by how strongly they answer it. On this data set that is **1.03** (95% interval 0.80
# to 1.27) for LACE1, with an almost identical
# Anderson-Rubin set, and **0.94** for the trimmed LACE2. Both straddle break-even. The PyMC model
# agrees on the centre, with a slightly narrower interval for LACE1 ($[0.81, 1.24]$) than the sampling
# spread warrants, because it assumes the noise in spend is constant.
#
# The honest conclusion is a sentence about who these numbers describe. The markets whose spend moves
# with cheap inventory, automated markets buying the cheapest impressions, earn about a dollar per extra
# dollar. If next quarter's extra budget would be spent the same way, by letting the automated bidders
# buy more when prices fall, then LACE is the right number, and the extra money roughly pays for itself.
# If the budget would be raised evenly across markets, the planner needs the AME, 1.19 in this world,
# and no analysis of this instrument can deliver it without an assumption the data cannot check:
# either that every market answers the price alike (the separable world), or that how strongly a market
# answers is unrelated to what it earns. A small randomised budget test across markets, with spend set
# by the experimenter and not by the auction, would identify the AME directly.

# %% [markdown]
# ## Summary
#
# - **Three targets, three numbers.** In the planner's world the average marginal ROI is 1.19, LACE1 is
#   1.01 and LACE2 is 0.89, because the markets that answer the auction earn 0.84 on the margin against
#   1.32 elsewhere. All three come in closed form and agree with brute force to 0.002. *Limit:* the
#   closed forms use our specific functional forms; the paper's definitions hold in general.
# - **OLS and 2SLS answer other questions.** OLS was 1.86 in the population (confounded by demand).
#   Linear 2SLS was 0.81, below every target, because a skewed, heteroskedastic instrument reweights the
#   effects; with a normal, equal-variance shock it was 1.011 against a LACE1 of 1.013. *Limit:* shown
#   for one instrument distribution.
# - **Model PLB with cross-fitting estimates LACE1 well.** On one data set: 1.03, Wald $[0.80, 1.27]$,
#   AR $[0.80, 1.26]$; over 200 data sets, median 1.01, coverage 0.94 for both intervals. *Limit:* the
#   six-term dictionary contains the true conditional means by construction.
# - **LACE2 needs trimming in practice.** Untrimmed, its posterior 95% interval ran from $-0.02$ to 1.54
#   in the planner's world and its sampling 1%-99% range from $-10.6$ to 5.9 in the sign-flip world.
#   Dropping units with an estimated slope below 0.05 gave coverage of 0.95 to 0.955 and a posterior
#   interval of $[0.62, 1.23]$. *Limit:* trimming is our addition and shifts the target (0.881 to 0.887
#   in the sign-flip world).
# - **LACE1 loses its meaning when the sign flips; LACE2 does not.** With 40% of markets cutting spend
#   when the auction gets cheaper, LACE1 was 1.70, above every conditional LACE in the sample (at most
#   1.52), and 2SLS was about $-1.2$. LACE2 stayed at 0.88. *Limit:* one sign-flip design.
# - **Anderson-Rubin earns its keep when the instrument is weak and confounding strong.** With a
#   first-stage $t$ near 1 and strong confounding, Wald covered 0.905 and AR 0.96, and the AR set was the
#   whole line in most data sets. With milder confounding Wald covered 0.965. *Limit:* 200 replications
#   per world, so coverage is known to about $\pm 0.03$.
# - **The joint Bayesian model matches DML on means and is slightly overconfident.** Posterior sd of
#   LACE1 0.11 against a sampling sd of 0.13; the posterior predictive check showed the spread of spend
#   growing with the discount, which the constant-variance likelihood misses. Fitting the two equations
#   separately would have overstated the uncertainty of LACE1 by a fifth. *Limit:* a heteroskedastic
#   likelihood was not tried.
#
# ## Try it yourself
#
# 1. **A dictionary that misses.** Drop the $z^2$ terms, so $B = (z, zx, zx^2)$ and $\gamma_Y$ is
#    misspecified, or replace the quadratic profit curve by $b \log(1 + D)$ so that no finite polynomial
#    is exact. How far do LACE1 and LACE2 move, does coverage in part G fall, and would the
#    Anderson-Rubin set have warned you?
# 2. **Compliance that does not predict return.** Set `bU=0`, so automated markets earn the same as the
#    others. Which of the three targets now coincide, which still differ because of concavity and market
#    size, and what does linear 2SLS still get wrong?
# 3. **A real panel.** Draw 200 markets with a persistent market effect in both $D$ and $Y$ and 25 weeks
#    each. Cluster the influence functions by market (sum them within a market before squaring) and
#    compare the coverage of the clustered and unclustered intervals for LACE1. Then give the PyMC model
#    a market random effect in each equation and see whether its interval follows.

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
