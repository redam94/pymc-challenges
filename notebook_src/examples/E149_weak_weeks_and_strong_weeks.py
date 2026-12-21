# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E149 · Weak weeks and strong weeks: quantile dose-response curves with ReLU least-squares weights
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth, continuing E135: **2,000 market-weeks** (40 markets over 50 weeks) of a grocery chain's local media spend and weekly sales, six market traits, a planner who spends more where demand is forecast high, one week in five on a national calendar, and a long left tail of bad weeks (stock-outs, failed deliveries) that spend partly protects against. The true quantile curves come from 400,000 simulated weeks, each given every spend level; no real data set records what a week would have sold at every budget |
# | **You will learn** | Why the **mean** spend-response curve of E135 hides what spend does to weak and strong weeks · the **quantile dose-response function** $Q_\tau(t)$ of a continuous treatment, and its conditional version · why quantile regression of sales on planned spend is confounded · inverse **generalised propensity** weights $1/f(t \mid x)$, and three ways to get them through a density (a Gaussian GPS, the right parametric family, a kernel conditional density) · the **ReLU least-squares weights** of **Jiang, Li, Ma & Zhang (2026, arXiv 2612.26083)**: a criterion whose minimiser is $1/f(t \mid x)$, fitted directly by a two-layer ReLU network in JAX and optax, one fit per dose under `vmap` · **weighted local-linear quantile regression** by the MM algorithm of Hunter & Lange (2000), checked against an exact linear program · a **multiplier bootstrap** · bias, variance and coverage over 40 simulated data sets, and a balance check that shows where the weights fall short · **conditional** quantile curves for fragile and sturdy markets · a **weighted asymmetric-Laplace** spline in PyMC, why it is a Gibbs pseudo-posterior, and how far its intervals undercover (Yang, Wang & He 2016) · reading a floor curve beside a mean curve for a budget decision |

# %%
import os

os.environ["JAX_PLATFORMS"] = "cpu"  # nothing here uses a GPU
for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v_] = "1"  # nutpie runs chains as threads: a BLAS pool per chain would fight over the cores

import logging
import time
import warnings

import arviz as az
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import nutpie
import optax
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from jax.scipy.stats import norm as jnorm
from scipy import optimize, stats
from scipy.optimize import linprog
from scipy.special import expit

jax.config.update("jax_enable_x64", True)
RANDOM_SEED = 149
rng = np.random.default_rng(RANDOM_SEED)
az.style.use("arviz-variat")
logging.getLogger("pymc").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 160)
T_START = time.time()

BLUE, ORANGE, AQUA, PURPLE, RED = "#2a78d6", "#eb6834", "#1baf7a", "#8c5ac8", "#c8384e"
INK, MUTED, LIGHT = "#222222", "#8a8984", "#d9d8d3"
print(f"PyMC {pm.__version__}, ArviZ {az.__version__}, nutpie {nutpie.__version__}, "
      f"JAX {jax.__version__}, optax {optax.__version__}")

# %% [markdown]
# ## The setting
#
# E135 left a grocery chain's media lead with a clear answer about the average week. In 40 markets,
# each with a weekly budget for local TV and online video set by a planner, the mean spend-response
# curve rose with diminishing returns to about \$30k a week and then stopped rising. Lifting the cap
# past \$30k did not pay for itself in an average week, and the evidence pointed to keeping the cap
# where it was.
#
# The finance director was not in that meeting, and asks a different question. Weekly sales in this
# chain are lopsided. Most weeks land near plan. About one week in six something goes wrong locally: a
# delivery fails, a shelf runs empty, a competitor's promotion lands, and sales fall by \$100k or more.
# Inventory, cash and the regional managers' targets are all planned around those weeks, and the
# director's working number is the **10th-percentile week**, the floor. The proposal on the director's
# desk is a version of the one E135 examined: lift the cap from \$30k to \$45k a week, \$15k more per
# market. If the extra spend keeps customers coming in on the weeks when something goes wrong, it may
# be worth buying as insurance even if it does not pay in an average week. If it only adds to weeks
# that were going well anyway, it is waste.
#
# A mean cannot answer that. A curve that rises by \$11k on average could be rising by \$22k on weak
# weeks and \$2k on strong ones, or the other way round, and the decision flips between the two. The
# object the director needs is the **quantile dose-response function**: for each spend level $t$, the
# $\tau$-quantile of the sales every market-week would have had if its spend had been $t$,
#
# $$Q_\tau(t) = \inf\{q : \Pr(Y^*(t) \le q) \ge \tau\}.$$
#
# At $\tau = 0.5$ this is the median week, at $\tau = 0.1$ the floor. Its slope in $t$ is a quantile
# treatment effect in the sense of Doksum (1974) and Lehmann (1975), a statement about how the whole
# distribution of weekly sales moves. It says what the 10th-percentile week looks like at each budget,
# and nothing directly about the particular weeks that happen to go badly.
#
# The planner's budgets are still confounded, as in E135: markets with a strong demand forecast get
# more money and sell more anyway. The standard fix for a continuous treatment is to weight each week
# by the inverse of its **generalised propensity score**, $1/f(t \mid x)$, the density of its spend
# given its market's traits (Hirano & Imbens 2004). Estimating that density and inverting it is where
# things break: a small density error at a rarely chosen budget becomes a huge weight. **Jiang, Li, Ma
# & Zhang (2026), "Causal Inference on Quantile Dose-response Functions via ReLU Least Squares Weights"
# (arXiv 2612.26083)** avoid the inversion. They write down a least-squares criterion whose minimiser
# is the weight function itself, fit it with a two-layer ReLU network separately at each dose, and plug
# the weights into a weighted local-linear quantile regression. They prove asymptotic normality, give a
# multiplier bootstrap for confidence bands, and report in simulations that their weights have the
# lowest error among kernel, mixture-density-network and covariate-balancing competitors, with
# bootstrap coverage close to 95% when there are 5 or 10 covariates and below it at $\tau = 0.75$ with
# 100.
#
# We rebuild the chain's world with a known truth and ask four things. Do the ReLU weights beat the
# density-based ones? Do the curves they produce recover the truth for weak weeks as well as strong
# ones? Does the bootstrap cover? And can a Bayesian quantile model in PyMC, the tool an MMM team would
# reach for, carry the uncertainty honestly?
#
# | part | question | tool |
# |---|---|---|
# | A | What does the truth look like, and what does a naive quantile regression say? | the simulated chain; true curves from 400,000 weeks; local-linear quantile regression by MM |
# | B | How should each week be weighted? | Gaussian, right-family and kernel GPS; ReLU least-squares weights in JAX; error against $1/f(t \mid x)$ |
# | C | What do the weighted curves say on one data set? | weighted local-linear quantile regression; multiplier bootstrap |
# | D | Do the results hold over repeated data sets? | 40 data sets: bias, variance, RMSE, coverage, the floor gain, a balance check |
# | E | Does the floor move differently in fragile markets? | conditional quantile curves with $Z$ = (1, fragile) |
# | F | Can PyMC do it, and is its uncertainty honest? | a weighted asymmetric-Laplace spline; coverage over 10 data sets |
# | G | What changes for the planner? | the mean against the floor, with bootstrap intervals |

# %% [markdown]
# ## A · Lopsided weeks
#
# ### The chain, simulated
#
# Each market-week has six standardised traits $X$, correlated with $\text{Corr}(X_j, X_k) =
# 0.2^{|j-k|}$ as in the paper's simulations. The first four enter a **demand score** $\lambda(X) =
# 0.4\,(X_1 + X_2 - X_3 - X_4)$, as in E135; $X_5$ is the fragility of the market's supply chain, and
# $X_6$ the intensity of local competition. Spend $T$ (in \$10k) comes from one of two processes. Four
# weeks in five the planner sets it, from a normal distribution truncated to $[0, 5]$ with mean $2.5 +
# \lambda(X) + 0.5\,X_5 X_6$ and an sd that runs from 0.6 to 1.2 with $X_1$. The product term is the
# planner's habit of spending more where a fragile supply chain meets heavy competition, and less where
# fragility meets a quiet market; it mirrors the product of covariate sums in the paper's own spend
# model. One week in five follows the national calendar, set months ahead, and its spend is uniform on
# $[0, 5]$. That keeps every budget possible for every market, the paper's positivity condition $f(t
# \mid x) \ge C > 0$, here with $C = 0.04$.
#
# Potential sales (in \$100k, relative to plan) at spend $t$ are
#
# $$Y^*(t) = 1.5\,\lambda(X) + 0.3\,X_6 + \theta(t) - B\, s(t)\,(0.3 + E) + 0.3\,\varepsilon,$$
#
# where $\theta(t)$ is E135's curve, $2\{1 - (1 - t/3)^2\}$ up to $t = 3$ and 2 beyond, $\varepsilon
# \sim N(0, 1)$, and the middle term is the bad week. $B$ is a coin with probability $\text{expit}(-1.8
# + X_5)$, about 18% on average and much higher in fragile markets; $E$ is exponential with mean one,
# so bad weeks have a long tail; and $s(t) = 3.5\,e^{-0.4 t}$ is how deep a bad week cuts, which
# shrinks as spend rises. A market that keeps advertising holds on to more of its customers when the
# shelves are half empty. A week's shocks $(B, E, \varepsilon)$ do not depend on spend, so each week
# has one coherent set of potential outcomes, and the truth $Q_\tau(t)$ is the quantile, across 400,000
# simulated weeks, of the sales each would have had at spend $t$.

# %%
P = 6                                    # market traits
SIGMA_X = 0.2 ** np.abs(np.subtract.outer(np.arange(P), np.arange(P)))
CHOL_X = np.linalg.cholesky(SIGMA_X)
B_, C_ = 0.0, 5.0                        # spend range, $10k per market-week
CAL = 0.2                                # share of weeks on the national calendar
N = 2000                                 # 40 markets x 50 weeks


def spend_rule(X):
    """Mean and sd of the planner's spend, before truncation to [0, 5]."""
    m = 2.5 + 0.4 * (X[:, 0] + X[:, 1] - X[:, 2] - X[:, 3]) + 0.5 * X[:, 4] * X[:, 5]
    s = 0.6 + 0.6 * expit(2 * X[:, 0])
    return m, s


def f_spend(t, X):
    """True generalised propensity score f(t | x) on a grid: rows are weeks, columns are doses."""
    m, s = spend_rule(X)
    t = np.atleast_1d(t)[None, :]
    a, b = ((B_ - m) / s)[:, None], ((C_ - m) / s)[:, None]
    return CAL / (C_ - B_) + (1 - CAL) * stats.truncnorm.pdf(t, a, b, loc=m[:, None], scale=s[:, None])


def theta(t):
    """E135's spend-response curve: rising with diminishing returns, flat from $30k."""
    t = np.asarray(t, float)
    return np.where(t < 3, 2 * (1 - (1 - t / 3) ** 2), 2.0)


def shortfall_scale(t):
    return 3.5 * np.exp(-0.4 * np.asarray(t))


def p_bad(X):
    """Chance that a week goes badly (stock-out, failed delivery), higher in fragile markets."""
    return expit(-1.8 + X[:, 4])


def potential_sales(t, X, U):
    """Y*(t): weekly sales ($100k, relative to plan) if the week had spend t."""
    demand = 0.4 * (X[:, 0] + X[:, 1] - X[:, 2] - X[:, 3])
    bad = U["u"] < p_bad(X)
    return 1.5 * demand + 0.3 * X[:, 5] + theta(t) - bad * shortfall_scale(t) * (0.3 + U["e"]) + 0.3 * U["z"]


def draw_weeks(n, rng):
    X = rng.normal(size=(n, P)) @ CHOL_X.T
    U = dict(u=rng.random(n), e=rng.exponential(size=n), z=rng.normal(size=n))
    return X, U


def simulate(n, rng):
    X, U = draw_weeks(n, rng)
    m, s = spend_rule(X)
    T = stats.truncnorm.rvs((B_ - m) / s, (C_ - m) / s, loc=m, scale=s, random_state=rng)
    T = np.where(rng.random(n) < CAL, rng.uniform(B_, C_, n), T)
    return X, T, potential_sales(T, X, U)


TAUS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
TG = np.round(np.arange(0.25, 4.751, 0.25), 3)          # doses where curves are estimated
IN = (TG >= 0.5) & (TG <= 4.5)                          # where they are scored
I30, I45 = int(np.argmin(abs(TG - 3.0))), int(np.argmin(abs(TG - 4.5)))

# The truth: 400,000 simulated market-weeks, each given every dose on the grid (common random numbers)
Xm, Um = draw_weeks(400_000, np.random.default_rng(RANDOM_SEED + 99))
YSTAR = np.stack([potential_sales(t, Xm, Um) for t in TG])
Q_TRUE = np.quantile(YSTAR, TAUS, axis=1).T              # (dose, tau)
MEAN_TRUE = YSTAR.mean(axis=1)
FRAGILE_M = Xm[:, 4] > 0
Q_TRUE_Z = {g: np.quantile(YSTAR[:, sel], TAUS, axis=1).T for g, sel in (("fragile", FRAGILE_M), ("sturdy", ~FRAGILE_M))}
del YSTAR

X, T, Y = simulate(N, rng)
demand = 0.4 * (X[:, 0] + X[:, 1] - X[:, 2] - X[:, 3])
print(f"spend: median ${np.median(T) * 10:.1f}k, 5-95% ${np.quantile(T, 0.05) * 10:.1f}k-${np.quantile(T, 0.95) * 10:.1f}k;"
      f" correlation with the demand score {np.corrcoef(T, demand)[0, 1]:.2f}")
print(f"weekly sales: mean {Y.mean():.2f}, median {np.median(Y):.2f}, skewness {stats.skew(Y):.2f};"
      f" 10/25/75/90% {np.round(np.quantile(Y, [0.1, 0.25, 0.75, 0.9]), 2)}")
print(f"share of weeks that went badly: {np.mean(p_bad(X)):.3f} on average,"
      f" {np.mean(p_bad(X)[X[:, 4] > 1]):.3f} in the most fragile sixth of markets")
tab = pd.DataFrame(Q_TRUE[:, [0, 2, 4]], columns=["q10", "median", "q90"], index=TG)
tab["mean"] = MEAN_TRUE
print("\ntrue curves (sales in $100k) at selected spend levels ($10k):")
print(tab.loc[[0.5, 1.5, 2.5, 3.0, 3.5, 4.5]].round(3))
gain_true = pd.Series({**{f"q{int(100 * t_)}": Q_TRUE[I45, k] - Q_TRUE[I30, k] for k, t_ in enumerate(TAUS)},
                       "mean": MEAN_TRUE[I45] - MEAN_TRUE[I30]})
print("\ntrue gain from $30k to $45k:", gain_true.round(3).to_dict())

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1, 1.3]})
ax = axes[0]
ax.hist(Y[Y > -8], bins=60, color=LIGHT, edgecolor="white")
for q_, ls in zip(np.quantile(Y, [0.1, 0.5]), (":", "-")):
    ax.axvline(q_, color=INK, lw=1.2, ls=ls)
ax.axvline(Y.mean(), color=RED, lw=1.5)
ax.text(np.quantile(Y, 0.1) - 0.1, ax.get_ylim()[1] * 0.92, "10th\npercentile", ha="right", va="top", fontsize=8)
ax.text(Y.mean() - 0.08, ax.get_ylim()[1] * 0.92, "mean", ha="right", va="top", fontsize=8, color=RED)
ax.text(np.median(Y) + 0.08, ax.get_ylim()[1] * 0.92, "median", ha="left", va="top", fontsize=8)
ax.set_xlabel("weekly sales ($100k, relative to plan)")
ax.set_yticks([])
ax.set_title(f"2,000 market-weeks ({np.sum(Y <= -8)} below -8 not shown)")
ax = axes[1]
cols = [RED, ORANGE, INK, AQUA, BLUE]
for k, (t_, c_) in enumerate(zip(TAUS, cols)):
    ax.plot(TG, Q_TRUE[:, k], color=c_, lw=2, label=f"{int(100 * t_)}th percentile")
ax.plot(TG, MEAN_TRUE, color=PURPLE, lw=2, ls="--", label="mean (E135's target)")
ax.axvspan(3.0, 4.5, color=LIGHT, alpha=0.5, lw=0)
ax.set_xlabel("weekly spend, the same in every market ($10k)")
ax.set_ylabel("sales ($100k)")
ax.set_title("True quantile dose-response curves")
ax.legend(fontsize=8, loc="lower right", ncols=2);

# %% [markdown]
# The planner's habits show in the first line: the median week gets \$24.8k, nine weeks in ten get
# between \$5k and \$45k, and spend correlates 0.44 with the demand score. Sales lean left. The mean
# week (1.36) sits below the median (1.60), the skewness is $-1.7$, and eight weeks of the 2,000 fell
# more than \$800k below plan. About 18% of weeks go badly on average, and 43% in the most fragile
# sixth of markets.
#
# The true curves on the right are what the finance director wants to see, and nobody will ever observe
# them. Up to \$30k every percentile rises, the floor fastest: from \$5k to \$30k the 10th percentile
# climbs by 2.36 (\$236k a week) and the 90th by 1.42. Past \$30k the curves part ways. The 90th
# percentile stops (3.56 to 3.58), the median nearly stops (1.82 to 1.88), and the floor keeps rising,
# from $-0.10$ to 0.12. The last \$15k of spend adds \$22k to a 10th-percentile week, \$6.5k to a
# median week, \$2.5k to a 90th-percentile week and \$11k to the mean. On the mean it does not pay,
# E135's answer again; on the floor it does. In this world the extra spend is insurance, and only a
# quantile curve can show it.
#
# ### The naive curve, and a solver for it
#
# The first thing anyone would try is a quantile regression of sales on spend, local in spend so that
# the curve can bend. At each dose $t$ we minimise the kernel-weighted check loss
#
# $$(\hat a, \hat b) = \arg\min_{a, b} \sum_i K_h(T_i - t)\, \rho_\tau\big(Y_i - a - b\,(T_i - t)\big), \qquad
# \rho_\tau(u) = u\,\{\tau - 1(u < 0)\},$$
#
# and read off $\hat Q_\tau(t) = \hat a$. The check loss has no derivative at zero, so the textbook
# solver is a linear program. We need tens of thousands of these fits (5 percentiles, 19 doses, 7
# weightings, 40 data sets, plus bootstraps), so we use the MM algorithm of Hunter & Lange (2000)
# instead. It replaces $|u|$ by the quadratic $u^2 / (2(\epsilon + |u_k|)) + \text{const}$, which
# touches it at the current residual $u_k$, so each step is a weighted least-squares fit with two
# unknowns. Two hundred steps with $\epsilon = 10^{-3}$, written in JAX, run for every dose and
# percentile at once under `vmap`.
#
# Two bandwidths are needed in this notebook. The weight fits of part B use a Gaussian kernel with
# Silverman's $h_0 = 0.9 \min(\text{sd}, \text{IQR}/1.34)\, N^{-1/5}$. The quantile curves use an
# Epanechnikov kernel with half-width $h = 2.5\,h_0$: the Epanechnikov kernel needs about 2.2 times a
# Gaussian bandwidth to smooth as much, and a 10th percentile needs more weeks under the window than a
# mean does. We settled on the factor in a pilot run with a different seed and did not change it after.

# %%
def epan(u):
    return jnp.where(jnp.abs(u) <= 1, 0.75 * (1 - u ** 2), 0.0)


def mm_quantile(y, x, w, tau, b0=None, eps=1e-3, iters=200):
    """min_b sum_i w_i rho_tau(y_i - x_i b) by the MM algorithm of Hunter & Lange (2000)."""
    xw = x * w[:, None]
    ridge = 1e-9 * jnp.eye(x.shape[1])
    if b0 is None:
        b0 = jnp.linalg.solve(xw.T @ x + ridge, xw.T @ y)
    lin = (2 * tau - 1) * xw.sum(0)

    def body(b, _):
        a = w / (eps + jnp.abs(y - x @ b))
        xa = x * a[:, None]
        return jnp.linalg.solve(xa.T @ x + ridge, xa.T @ y + lin), None

    return jax.lax.scan(body, b0, None, length=iters)[0]


@jax.jit
def local_fit(Yj, Tj, PI, tg, h, taus):
    """Weighted local-linear quantile (and mean) regressions of Y on spend at every dose of tg.

    PI[i, g] is the weight of week i at dose tg[g]. Returns (G, n_tau, 2) quantile coefficients
    (level, slope) and the (G,) local-linear mean."""
    def at_t(t, pi):
        x = jnp.column_stack([jnp.ones_like(Tj), Tj - t])
        w = jnp.maximum(pi, 0.0) * epan((Tj - t) / h) / h
        b = jax.vmap(lambda tau: mm_quantile(Yj, x, w, tau))(taus)
        xw = x * w[:, None]
        return b, jnp.linalg.solve(xw.T @ x, xw.T @ Yj)[0]
    return jax.vmap(at_t, in_axes=(0, 1))(tg, PI)


def curves(PI, Y=None, T=None, tg=TG, h=None, taus=TAUS):
    Y, T = (Y_MAIN, T_MAIN) if Y is None else (Y, T)
    b, m = local_fit(jnp.asarray(Y), jnp.asarray(T), jnp.asarray(PI), jnp.asarray(tg), H_Q if h is None else h,
                     jnp.asarray(taus))
    return np.asarray(b[..., 0]), np.asarray(m)


Y_MAIN, T_MAIN = Y, T
H0 = 0.9 * min(T.std(), stats.iqr(T) / 1.34) * N ** -0.2   # Silverman's rule for the weight fits
H_Q = 2.5 * H0                                             # Epanechnikov half-width for the curves
print(f"bandwidths: weights h0 = {H0:.3f} (Gaussian kernel), curves h = {H_Q:.3f} (Epanechnikov half-width)")

# Check the MM solver against an exact linear program at one dose
t_chk = 2.0
w_chk = np.asarray(epan((T - t_chk) / H_Q)) / H_Q
sel = w_chk > 0
x_chk = np.column_stack([np.ones(sel.sum()), T[sel] - t_chk])
for tau in (0.1, 0.5, 0.9):
    b_mm = np.asarray(mm_quantile(jnp.asarray(Y[sel]), jnp.asarray(x_chk), jnp.asarray(w_chk[sel]), tau))
    n_ = sel.sum()
    lp = linprog(np.r_[0, 0, tau * w_chk[sel], (1 - tau) * w_chk[sel]],
                 A_eq=np.column_stack([x_chk, np.eye(n_), -np.eye(n_)]), b_eq=Y[sel],
                 bounds=[(None, None)] * 2 + [(0, None)] * (2 * n_), method="highs")
    print(f"tau {tau}: MM level {b_mm[0]:.4f}, slope {b_mm[1]:.3f} | exact LP level {lp.x[0]:.4f}, slope {lp.x[1]:.3f}")

Q_NAIVE, M_NAIVE = curves(np.ones((N, TG.size)))

# %%
fig, ax = plt.subplots(figsize=(9, 4.2))
for k in (0, 2, 4):
    ax.plot(TG, Q_TRUE[:, k], color=cols[k], lw=2, label=f"true {int(100 * TAUS[k])}th percentile")
    ax.plot(TG, Q_NAIVE[:, k], color=cols[k], lw=1.5, ls="--")
ax.plot([], [], color=MUTED, ls="--", label="naive local quantile regression")
ax.set_xlabel("weekly spend ($10k)")
ax.set_ylabel("sales ($100k)")
ax.set_title("Naive quantile curves of sales on spend: every percentile climbs too steeply")
ax.legend(fontsize=8);

# %% [markdown]
# The solver agrees with an exact linear program to within 0.003 on the level (for example
# $-0.610$ against $-0.607$ at $\tau = 0.1$) and to about 0.01 on the slope, where the check loss is
# very flat. That is far below the sampling noise we will meet.
#
# The naive curves are what E135 found for the mean, now at every percentile. Cheap weeks are weak
# markets, so the low end sits too low; expensive weeks are strong markets, so the high end sits too
# high. At \$45k the naive median is about 2.8 against a true 1.9, and the naive floor rises past \$30k
# by 0.84 against a true 0.22. Read naively, the data would say the extra \$15k lifts every kind of
# week by more than it costs.
#
# ## B · Weights for a continuous treatment
#
# ### Why $1/f(t \mid x)$
#
# Under the paper's assumptions (no interference, positivity $f(t \mid x) \ge C > 0$, and
# unconfoundedness $Y^*(t) \perp T \mid X$), reweighting each week by the inverse of its generalised
# propensity score turns a local average around dose $t$ into an average over everyone at dose $t$:
#
# $$E\Big[\frac{K_h(T - t)}{f(T \mid X)}\, \rho_\tau(Y - q)\Big] \;\longrightarrow\; E\big[\rho_\tau(Y^*(t) - q)\big]
# \quad (h \to 0),$$
#
# and the right-hand side is minimised at $q = Q_\tau(t)$. So the weighted local quantile regression,
# the paper's equation (13),
#
# $$(\hat a, \hat b) = \arg\min_{a, b} \sum_i \hat\pi_t(X_i)\, K_h(T_i - t)\, \rho_\tau\big(Y_i - a - b\,(T_i -
# t)\big), \qquad \pi_t(x) = 1/f(t \mid x),$$
#
# estimates the curve, and everything rests on $\hat\pi_t$. A larger set of regressors $Z$ in place of
# the constant gives the conditional curve $Q_\tau(t, z)$; we return to that in part E.
#
# ### Three ways through a density
#
# The usual route estimates $f(t \mid x)$ and inverts it. We try three versions. The **Gaussian GPS**
# of Hirano & Imbens (2004): spend is normal with a mean linear in the six traits and a constant sd. It
# is what most analysts would fit, and it is wrong here three times over: it misses the calendar weeks,
# the product term and the changing sd. The **right-family GPS** is a mixture of a uniform and a
# truncated normal whose mean contains the product $X_5 X_6$ and whose sd moves with $X_1$, fitted by
# maximum likelihood. It is a benchmark that needs the planner's rule written down, which no analyst
# has. The **kernel GPS** is a Nadaraya-Watson estimate of the conditional density with product
# Gaussian kernels and rule-of-thumb bandwidths in all six traits. We also keep the **true weights**,
# computed from the simulation, to see what perfect knowledge would buy.

# %%
def kde_T(T, t):
    return stats.gaussian_kde(T)(t)


def gauss_gps_weights(X, T, tg):
    """IPW with the textbook GPS: spend ~ Normal(linear in the traits, constant sd)."""
    Xd = np.column_stack([np.ones(len(T)), X])
    b = np.linalg.lstsq(Xd, T, rcond=None)[0]
    sd = np.std(T - Xd @ b)
    return 1 / stats.norm.pdf(np.asarray(tg)[None, :], (Xd @ b)[:, None], sd)


def mix_pdf(prm, t, X, grid=True):
    """The planner's own family: calendar weeks uniform, the rest a truncated normal."""
    m = prm[0] + X[:, :4] @ prm[1:5] + prm[5] * X[:, 4] * X[:, 5]
    s = jnp.exp(prm[6]) + jnp.exp(prm[7]) * jax.nn.sigmoid(2 * X[:, 0])
    w = jax.nn.sigmoid(prm[8])
    if grid:
        m, s, t = m[:, None], s[:, None], t[None, :]
    z = jnorm.cdf((C_ - m) / s) - jnorm.cdf((B_ - m) / s)
    return w / (C_ - B_) + (1 - w) * jnorm.pdf((t - m) / s) / (s * z)


NLL = jax.jit(lambda p, T, X: -jnp.log(mix_pdf(p, T, X, grid=False)).sum())
GRAD_NLL = jax.jit(jax.grad(lambda p, T, X: -jnp.log(mix_pdf(p, T, X, grid=False)).sum()))


def right_gps_weights(X, T, tg):
    """IPW with a GPS from the right family, fitted by maximum likelihood."""
    Xj, Tj = jnp.asarray(X), jnp.asarray(T)
    Xd = np.column_stack([np.ones(len(T)), X])
    b = np.linalg.lstsq(Xd, T, rcond=None)[0]
    sd = np.std(T - Xd @ b)
    p0 = np.r_[b[:5], 0.0, np.log(0.5 * sd), np.log(0.3 * sd), -1.0]
    fit = optimize.minimize(lambda p: float(NLL(jnp.asarray(p), Tj, Xj)), p0,
                            jac=lambda p: np.asarray(GRAD_NLL(jnp.asarray(p), Tj, Xj)),
                            method="L-BFGS-B", bounds=[(-8, 8)] * 9)
    return 1 / np.asarray(mix_pdf(jnp.asarray(fit.x), jnp.asarray(tg), Xj)), fit


def kernel_gps_weights(X, T, tg):
    """IPW with a Nadaraya-Watson conditional density, product Gaussian kernels, rule-of-thumb bandwidths."""
    n, p = X.shape
    hx = 1.06 * n ** (-1 / (p + 4)) * X.std(0)
    ht = 1.06 * T.std() * n ** -0.2
    KX = np.exp(-0.5 * (((X[:, None, :] - X[None, :, :]) / hx) ** 2).sum(-1))
    KT = stats.norm.pdf((T[:, None] - np.asarray(tg)[None, :]) / ht) / ht
    return KX.sum(1, keepdims=True) / (KX @ KT)


W = {"true weights": 1 / f_spend(TG, X)}
W["Gaussian GPS"] = gauss_gps_weights(X, T, TG)
W["kernel GPS"] = kernel_gps_weights(X, T, TG)
W["right-family GPS"], GPS_FIT = right_gps_weights(X, T, TG)
print("right-family GPS: calendar share", round(float(expit(GPS_FIT.x[8])), 3),
      "| mean coefficients", np.round(GPS_FIT.x[:6], 2), "| converged:", GPS_FIT.success)

# %% [markdown]
# Given the right family, maximum likelihood finds the planner's rule: a calendar share of 0.18 against
# a true 0.20, and mean coefficients within 0.04 of the true $(2.5, 0.4, 0.4, -0.4, -0.4, 0.5)$.
#
# ### Weights without a density: the least-squares criterion
#
# Jiang et al. start from a distance between a candidate weight function $\pi$ and the true one at a
# fixed dose $t$, measured under the joint density of $(T, X)$ at $T = t$:
#
# $$\int \{\pi(x) - \pi_t(x)\}^2 f_{T,X}(t, x)\, dx = \underbrace{\int \pi(x)^2 f_{T,X}(t, x)\, dx}_{E[\pi(X)^2 \mid T = t]\, f_T(t)}
# - 2 \int \pi(x)\, \pi_t(x)\, f_{T,X}(t, x)\, dx + \text{const}.$$
#
# Because $\pi_t(x) f_{T,X}(t, x) = f_{T,X}(t,x)/f(t \mid x) = f_X(x)$, the middle integral is simply
# $E[\pi(X)]$. The unknown density has vanished from the cross term, and the first term only needs a
# kernel in $t$. The sample criterion is the paper's equation (10),
#
# $$\hat L_t(\pi) = \frac{1}{N h_0} \sum_i \pi(X_i)^2\, K\Big(\frac{T_i - t}{h_0}\Big) - \frac{2}{N} \sum_i
# \pi(X_i),$$
#
# a least-squares problem with no division anywhere. Weeks near dose $t$ pay for large weights through
# the first sum; every week rewards weight through the second. The minimiser balances the two exactly
# at $1/f(t \mid x)$.
#
# The paper minimises $\hat L_t$ over two-layer ReLU networks, $g(x) = g_0(x) + (B/r) \sum_{j=1}^r
# \gamma_j \,\text{relu}(\omega_j^\top \tilde x)$ with a linear part $g_0$, unit-norm $\omega_j$ and
# $|\gamma_j| \le 1$, one network per dose. Our version: $\tilde x = (x, 1)$, $r = 16$ hidden units, $B
# = 4$, $\gamma_j = \tanh(u_j)$, $\omega_j$ normalised inside the forward pass, and the network written
# for the stabilised weight, $\pi(x) = g(x) / \hat f_T(t)$, so that $g$ starts at 1 and stays near it.
# Each dose gets 1,000 full-batch Adam steps (learning rate 0.02) from its own random start. `jax.vmap`
# runs all 19 doses as one compiled program. Nothing forces $g$ to be positive; we count the negative
# weights and clip them to zero before they enter a quantile regression.

# %%
R_HID, B_SCALE, STEPS, LR = 16, 4.0, 1000, 0.02
OPT = optax.adam(LR)


def relu_fit_one(Xj, Tj, h0, t, f_t, key):
    """ReLU least-squares weights at one dose t, the sample criterion of Jiang et al. (2026), eq. 10.

    pi(x) = g(x) / f_T(t), g(x) = a + c'x + (B/r) sum_j tanh(u_j) relu(omega_j' [x, 1]), |omega_j| = 1."""
    n, p = Xj.shape
    Xa = jnp.column_stack([Xj, jnp.ones(n)])
    K = jnp.exp(-0.5 * ((Tj - t) / h0) ** 2) / jnp.sqrt(2 * jnp.pi)

    def g(prm):
        om = prm["om"] / jnp.linalg.norm(prm["om"], axis=1, keepdims=True)
        return prm["a"] + Xj @ prm["c"] + B_SCALE / R_HID * jax.nn.relu(Xa @ om.T) @ jnp.tanh(prm["u"])

    def loss(prm):
        pi = g(prm) / f_t
        return jnp.mean(pi ** 2 * K) / h0 - 2 * jnp.mean(pi)

    k1, k2 = jax.random.split(key)
    prm = dict(a=jnp.array(1.0), c=jnp.zeros(p), u=0.01 * jax.random.normal(k2, (R_HID,)),
               om=jax.random.normal(k1, (R_HID, p + 1)))

    def step(carry, _):
        prm, st = carry
        val, grd = jax.value_and_grad(loss)(prm)
        upd, st = OPT.update(grd, st, prm)
        return (optax.apply_updates(prm, upd), st), val

    (prm, _), path = jax.lax.scan(step, (prm, OPT.init(prm)), None, length=STEPS)
    return g(prm) / f_t, path


RELU_FIT = jax.jit(jax.vmap(relu_fit_one, in_axes=(None, None, None, 0, 0, 0)))


def relu_weights(X, T, tg, seed=0):
    n = len(T)
    h0 = 0.9 * min(T.std(), stats.iqr(T) / 1.34) * n ** -0.2
    keys = jax.random.split(jax.random.PRNGKey(seed), len(tg))
    pi, path = RELU_FIT(jnp.asarray(X), jnp.asarray(T), h0, jnp.asarray(tg), jnp.asarray(kde_T(T, tg)), keys)
    return np.asarray(pi).T, np.asarray(path)


t0 = time.time()
W["ReLU LS weights"], LOSS_PATH = relu_weights(X, T, TG, seed=RANDOM_SEED)
print(f"ReLU least-squares weights at {TG.size} doses in {time.time() - t0:.1f} s "
      f"(including compilation); share of negative weights {np.mean(W['ReLU LS weights'] < 0):.4f}")
print("criterion after 250 / 500 / 1000 Adam steps at spend 1.0, 2.5, 4.0:")
for t_ in (1.0, 2.5, 4.0):
    g_ = int(np.argmin(abs(TG - t_)))
    print(f"  {t_}: {np.round(LOSS_PATH[g_, [249, 499, 999]], 4)}")

F_T = kde_T(T, TG)
LABELS = ["Gaussian GPS", "kernel GPS", "right-family GPS", "ReLU LS weights", "true weights"]
rows = []
for lab in LABELS:
    PI = W[lab]
    lmse = np.log(np.mean((PI - W["true weights"]) ** 2, axis=0)) if lab != "true weights" else np.full(TG.size, np.nan)
    stab = PI * F_T[None, :]
    for t_ in (0.5, 2.5, 4.5):
        g_ = int(np.argmin(abs(TG - t_)))
        w_loc = np.maximum(PI[:, g_], 0) * np.asarray(epan((T - t_) / H_Q))
        rows.append({"weights": lab, "spend": t_, "log-MSE vs true": lmse[g_], "largest stabilised weight": stab[:, g_].max(),
                     "local ESS": w_loc.sum() ** 2 / (w_loc ** 2).sum()})
WT = pd.DataFrame(rows)
print(WT.pivot(index="weights", columns="spend").round(2).loc[LABELS].to_string())

# %%
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharex=True)
g_ = int(np.argmin(abs(TG - 4.0)))
truth_ = W["true weights"][:, g_] * F_T[g_]
for ax, lab, c_ in zip(axes, LABELS[:4], [ORANGE, RED, AQUA, BLUE]):
    est_ = W[lab][:, g_] * F_T[g_]
    ax.scatter(truth_, np.clip(est_, -1, 60), s=5, color=c_, alpha=0.5, rasterized=True)
    ax.plot([0, 4.5], [0, 4.5], color=INK, lw=1)
    ax.set_ylim(-1, 20)
    ax.set_title(f"{lab}\nlog-MSE {np.log(np.mean((W[lab][:, g_] - W['true weights'][:, g_]) ** 2)):.1f}", fontsize=10)
    ax.set_xlabel("true weight")
axes[0].set_ylabel("estimated weight (clipped at 20)")
fig.suptitle(r"Stabilised weights $f_T(t)/f(t\mid x)$ of all 2,000 weeks at a spend of \$40k");

# %% [markdown]
# The 19 networks train in a few seconds, and the criterion has settled: between step 500 and step
# 1,000 it changes by less than 0.4% at every dose we print. Just over 1% of the weights come out
# negative.
#
# The table measures each set of weights against the truth at three doses. The log-MSE is the paper's
# yardstick, the log of the mean squared difference from $1/f(t \mid x)$ over the 2,000 weeks. The
# **kernel GPS** is hopeless (log-MSE 17 to 25): in six dimensions most weeks have no neighbours whose
# spend is near $t$, the estimated density collapses towards zero, and the largest stabilised weight
# reaches a million. The **Gaussian GPS** is reasonable in the middle (2.8 at \$25k) and breaks at both
# ends (8.3 and 9.2), with weights up to 138 and 360 that leave a local effective sample of 47 and 37
# weeks. The scatter shows why: it does not know about the calendar weeks, so it gives the few weeks
# that reached \$40k only through the calendar (the vertical streak at the right of each panel, where
# the true weight is capped by the calendar's floor density) weights of 15 and more. The **right-family
# GPS** is nearly perfect, as it should be. The **ReLU weights** sit in between: log-MSE 2.5 to 3.9,
# well below the Gaussian GPS at the edges and a little better than it in the middle, with stabilised
# weights that stay below 10. They scatter around the diagonal by about one unit and never explode.
# Their local effective sample is larger than the true weights' (521 weeks against 412 at \$25k), a
# first sign that they are smoother than the truth.
#
# ## C · From weights to quantile curves
#
# Each set of weights goes into the same weighted local-linear quantile regression, with the same
# bandwidth, at 19 doses and five percentiles. We score the curves from \$5k to \$45k.

# %%
EST = {"naive (no weights)": (Q_NAIVE, M_NAIVE)}
for lab in LABELS:
    EST[lab] = curves(W[lab])
rows = []
for lab, (q_, m_) in EST.items():
    err = q_[IN] - Q_TRUE[IN]
    rows.append({"method": lab, **{f"RMSE q{int(100 * t_)}": np.sqrt(np.mean(err[:, k] ** 2)) for k, t_ in enumerate(TAUS)},
                 "RMSE mean": np.sqrt(np.mean((m_[IN] - MEAN_TRUE[IN]) ** 2)),
                 "q10 gain $30k->$45k": q_[I45, 0] - q_[I30, 0]})
print(pd.DataFrame(rows).set_index("method").round(3).to_string())
print(f"true q10 gain {gain_true['q10']:.3f}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
show = [("naive (no weights)", MUTED, ":"), ("Gaussian GPS", ORANGE, "--"), ("right-family GPS", AQUA, "-"),
        ("ReLU LS weights", BLUE, "-")]
for ax, k in zip(axes, (0, 2, 4)):
    ax.plot(TG[IN], Q_TRUE[IN, k], color=INK, lw=3, alpha=0.8, label="truth")
    for lab, c_, ls in show:
        ax.plot(TG[IN], EST[lab][0][IN, k], color=c_, lw=1.8, ls=ls, label=lab)
    ax.set_title(f"{int(100 * TAUS[k])}th percentile")
    ax.set_xlabel("weekly spend ($10k)")
axes[0].set_ylabel("sales ($100k)")
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Weighted local-linear quantile curves on one data set");

# %% [markdown]
# On this data set the ReLU weights give the best curves at every percentile: an RMSE of 0.18 for the
# floor against 0.35 for the right-family GPS and 0.39 for the true weights, and 0.06 to 0.14
# elsewhere. The naive fit is off by 0.5 to 0.7 everywhere, the Gaussian GPS by 0.27 to 0.54 with its
# worst errors at the ends (its floor curve dives to $-1.1$ at \$45k, its 90th percentile jumps to 3.9
# at \$10k), and the kernel GPS is little better than no weights at all.
#
# That the ReLU weights beat the true ones has a known explanation. True inverse densities vary
# a lot from week to week, and that variation is noise in a weighted average; smoother estimated
# weights trade a little bias for much less variance. Hirano, Imbens & Ridder (2003) showed the
# binary-treatment version: weighting by an estimated propensity score can be more efficient than
# weighting by the true one. The figure shows the other side of one data set: the right-family and
# true-weight curves wobble, and the right-family floor dips at \$30k. Their floor gain over the last
# \$15k comes out near 1.0, four times the truth, while the ReLU curve gives 0.26 against a true 0.22.
# One data set can flatter anyone; part D repeats this forty times.
#
# ### How sure is one data set? A multiplier bootstrap
#
# The paper's confidence bands come from a multiplier bootstrap: multiply each week's contribution to
# the criterion by an independent positive draw with mean and variance one, refit, repeat. We use
# exponential multipliers and 400 refits, warm-started at the point estimate with 40 MM steps each. To
# keep the cost down we hold the estimated ReLU weights fixed rather than refitting the 19 networks
# every time, which ignores the noise in the weights themselves; part D checks whether that matters.

# %%
TAUS_B = np.array([0.1, 0.5, 0.9])


@jax.jit
def boot_fit(Yj, Tj, PI, tg, h, taus, xi, b0):
    """Refit the local quantile curves with every week's weight multiplied by xi[b, i] ~ Exp(1)."""
    def one(xi_b):
        def at_t(t, pi, b0_t):
            x = jnp.column_stack([jnp.ones_like(Tj), Tj - t])
            w = jnp.maximum(pi, 0.0) * xi_b * epan((Tj - t) / h) / h
            return jax.vmap(lambda tau, b_: mm_quantile(Yj, x, w, tau, b0=b_, iters=40))(taus, b0_t)[:, 0]
        return jax.vmap(at_t, in_axes=(0, 1, 0))(tg, PI, b0)
    return jax.lax.map(one, xi)


def bootstrap(PI, Y, T, tg, h, n_boot, rng):
    b0, _ = local_fit(jnp.asarray(Y), jnp.asarray(T), jnp.asarray(PI), jnp.asarray(tg), h, jnp.asarray(TAUS_B))
    xi = jnp.asarray(rng.exponential(size=(n_boot, len(Y))))
    return np.asarray(boot_fit(jnp.asarray(Y), jnp.asarray(T), jnp.asarray(PI), jnp.asarray(tg), h,
                               jnp.asarray(TAUS_B), xi, b0)), np.asarray(b0[..., 0])


t0 = time.time()
BOOT, B_POINT = bootstrap(W["ReLU LS weights"], Y, T, TG, H_Q, 400, np.random.default_rng(RANDOM_SEED + 1))
print(f"400 bootstrap refits in {time.time() - t0:.1f} s")
lo_b, hi_b = np.quantile(BOOT, [0.05, 0.95], axis=0)
for k, tau in enumerate(TAUS_B):
    kk = int(np.where(TAUS == tau)[0][0])
    cov = np.mean((lo_b[IN, k] <= Q_TRUE[IN, kk]) & (Q_TRUE[IN, kk] <= hi_b[IN, k]))
    gain_b = BOOT[:, I45, k] - BOOT[:, I30, k]
    print(f"tau {tau}: median 90% interval width {np.median(hi_b[IN, k] - lo_b[IN, k]):.3f}; truth inside at "
          f"{cov:.0%} of the {IN.sum()} doses; gain $30k->$45k {B_POINT[I45, k] - B_POINT[I30, k]:.3f} "
          f"[{np.quantile(gain_b, 0.05):.3f}, {np.quantile(gain_b, 0.95):.3f}] (truth {Q_TRUE[I45, kk] - Q_TRUE[I30, kk]:.3f})")

# %% [markdown]
# The pointwise 90% intervals are about 0.6 wide for the floor and about 0.3 for the median and the
# 90th percentile, and they contain the true curve at 94%, 88% and 100% of the 17 doses. That is about
# right for one data set.
#
# The intervals for the gain over the last \$15k are the sobering part. The floor gain is estimated at
# 0.26 with a 90% interval from $-0.45$ to 0.67: anything from losing \$45k a week to gaining \$67k.
# The median and the 90th percentile are narrower but still run from below zero to above the \$15k
# cost. On 2,000 weeks the floor's shape past \$30k is a guess. The planner should hear that before
# anything else, and we come back to it in part G.
#
# ## D · Forty data sets
#
# One data set shows what each method does; forty show how often. We draw 40 new data sets from the
# same chain and, in each, fit all six weightings on nine doses from \$5k to \$45k, estimate the five
# percentile curves and the mean curve, run 100 bootstrap refits for the ReLU curves, and record two
# balance checks: how well each weighting rebuilds, near each dose, the bad-week risk and the spread of
# the demand score among all weeks. Forty data sets measure the coverage of a single contrast in steps
# of 2.5 points, enough to see a large shortfall and not a small one.

# %%
N_REP = 40
TG9 = np.round(np.arange(0.5, 4.51, 0.5), 3)
J30, J45 = int(np.argmin(abs(TG9 - 3.0))), int(np.argmin(abs(TG9 - 4.5)))
G9 = np.array([int(np.argmin(abs(TG - t_))) for t_ in TG9])
TRUTH9 = np.column_stack([Q_TRUE[G9], MEAN_TRUE[G9]])
MC_LABELS = ["naive (no weights)"] + LABELS
rng_mc = np.random.default_rng(RANDOM_SEED + 2)
mc_est = {lab: [] for lab in MC_LABELS}
mc_lmse = {lab: [] for lab in LABELS[:4]}
mc_bad = {lab: [] for lab in MC_LABELS}
mc_spread = {lab: [] for lab in MC_LABELS}
mc_cover, mc_gain_cover, KEEP = [], [], []
t0 = time.time()
for r in range(N_REP):
    Xr, Tr, Yr = simulate(N, rng_mc)
    Wr = {"naive (no weights)": np.ones((N, TG9.size)), "true weights": 1 / f_spend(TG9, Xr),
          "Gaussian GPS": gauss_gps_weights(Xr, Tr, TG9), "kernel GPS": kernel_gps_weights(Xr, Tr, TG9),
          "right-family GPS": right_gps_weights(Xr, Tr, TG9)[0], "ReLU LS weights": relu_weights(Xr, Tr, TG9, seed=r)[0]}
    h_r = 2.5 * 0.9 * min(Tr.std(), stats.iqr(Tr) / 1.34) * N ** -0.2
    pb = p_bad(Xr)
    dem = 0.4 * (Xr[:, 0] + Xr[:, 1] - Xr[:, 2] - Xr[:, 3])
    for lab in MC_LABELS:
        q_, m_ = curves(Wr[lab], Yr, Tr, TG9, h_r)
        mc_est[lab].append(np.column_stack([q_, m_]))
        wl = np.maximum(Wr[lab], 0) * np.asarray(epan((Tr[:, None] - TG9[None, :]) / h_r))
        mc_bad[lab].append((wl * pb[:, None]).sum(0) / wl.sum(0))
        mu_w = (wl * dem[:, None]).sum(0) / wl.sum(0)
        mc_spread[lab].append(np.sqrt((wl * (dem[:, None] - mu_w) ** 2).sum(0) / wl.sum(0)))
        if lab in mc_lmse:
            mc_lmse[lab].append(np.log(np.mean((Wr[lab] - Wr["true weights"]) ** 2, axis=0)))
    bt, bp = bootstrap(Wr["ReLU LS weights"], Yr, Tr, TG9, h_r, 100, rng_mc)
    lo_, hi_ = np.quantile(bt, [0.05, 0.95], axis=0)
    tq = TRUTH9[:, [0, 2, 4]]
    mc_cover.append((lo_ <= tq) & (tq <= hi_))
    gb = bt[:, J45] - bt[:, J30]
    tg_ = tq[J45] - tq[J30]
    mc_gain_cover.append((np.quantile(gb, 0.05, axis=0) <= tg_) & (tg_ <= np.quantile(gb, 0.95, axis=0)))
    if r < 10:
        KEEP.append((Xr, Tr, Yr, Wr["ReLU LS weights"]))
print(f"{N_REP} data sets in {time.time() - t0:.0f} s")

# %%
rows = []
for lab in MC_LABELS:
    E = np.array(mc_est[lab])                       # (rep, dose, 5 quantiles + mean)
    bias2 = ((E.mean(0) - TRUTH9) ** 2).mean(0)
    var = E.var(0).mean(0)
    for k, nm in enumerate([f"q{int(100 * t_)}" for t_ in TAUS] + ["mean"]):
        rows.append({"method": lab, "target": nm, "bias^2": bias2[k], "variance": var[k], "RMSE": np.sqrt(bias2[k] + var[k])})
MC = pd.DataFrame(rows)
print("RMSE averaged over 9 doses from $5k to $45k:")
print(MC.pivot(index="method", columns="target", values="RMSE")[["q10", "q25", "q50", "q75", "q90", "mean"]].loc[MC_LABELS].round(3).to_string())
print("\nbias^2 / variance for the 10th percentile and the median:")
print(MC[MC.target.isin(["q10", "q50"])].pivot(index="method", columns="target", values=["bias^2", "variance"]).loc[MC_LABELS].round(4).to_string())
print("\nlog-MSE of the weights against 1/f(t|x), mean (sd) over data sets:")
for lab in LABELS[:4]:
    L_ = np.array(mc_lmse[lab]).mean(1)
    print(f"  {lab:18s} {L_.mean():6.2f} ({L_.std():.2f})")
GAINS = pd.DataFrame({lab: (np.array(mc_est[lab])[:, J45] - np.array(mc_est[lab])[:, J30])[:, 0] for lab in MC_LABELS})
print("\nestimated gain of the 10th percentile from $30k to $45k (truth "
      f"{gain_true['q10']:.3f}): mean and sd over data sets")
print(GAINS.agg(["mean", "std"]).T.round(3).to_string())

# %%
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
ax = axes[0]
for lab, c_ in zip(LABELS[:4], [ORANGE, RED, AQUA, BLUE]):
    ax.plot(TG9, np.array(mc_lmse[lab]).mean(0), "o-", color=c_, lw=1.8, ms=4, label=lab)
ax.set_xlabel("spend t ($10k)")
ax.set_ylabel("log-MSE of the weights")
ax.set_title("Weight error against 1/f(t | x)")
ax.legend(fontsize=8)
ax = axes[1]
mc_cols = {"naive (no weights)": MUTED, "Gaussian GPS": ORANGE, "kernel GPS": RED, "right-family GPS": AQUA,
           "ReLU LS weights": BLUE, "true weights": INK}
for lab, c_ in mc_cols.items():
    E = np.array(mc_est[lab])
    ax.plot(TG9, E.mean(0)[:, 0] - TRUTH9[:, 0], "o-", color=c_, lw=1.5, ms=3, label=lab)
ax.axhline(0, color=INK, lw=0.8)
ax.set_ylim(-0.6, 0.6)
ax.set_xlabel("spend t ($10k)")
ax.set_ylabel("average error, 10th percentile ($100k)")
ax.set_title("Bias of the floor curve over 40 data sets")
ax.legend(fontsize=7, ncols=2)
ax = axes[2]
dem_pop_sd = np.std(0.4 * (Xm[:, 0] + Xm[:, 1] - Xm[:, 2] - Xm[:, 3]))
for lab, c_ in mc_cols.items():
    if lab in ("kernel GPS", "Gaussian GPS"):
        continue
    ax.plot(TG9, np.array(mc_spread[lab]).mean(0), "o-", color=c_, lw=1.5, ms=3, label=lab)
ax.axhline(dem_pop_sd, color=INK, lw=2, ls=":", label="all weeks")
ax.set_xlabel("spend t ($10k)")
ax.set_ylabel("weighted sd of the demand score")
ax.set_title("Do the weights rebuild the market mix?")
ax.legend(fontsize=7);
print("weighted share of bad-week risk near each dose (population "
      f"{np.mean(p_bad(Xm)):.3f}), averaged over data sets:")
for lab in MC_LABELS:
    print(f"  {lab:18s}", np.round(np.array(mc_bad[lab]).mean(0), 3))
print(f"weighted sd of the demand score near each dose (population {dem_pop_sd:.3f}):")
for lab in MC_LABELS:
    print(f"  {lab:18s}", np.round(np.array(mc_spread[lab]).mean(0), 3))

# %% [markdown]
# Over forty data sets the ranking holds. The ReLU weights give the lowest RMSE at every percentile and
# for the mean: 0.25 for the floor against 0.30 for both the right-family GPS and the true weights,
# 0.11 for the median against 0.12, and 0.09 for the mean against 0.13. The decomposition says how, and
# it matches the paper's report: squared bias is small next to variance (0.006 against 0.058 for the
# floor), and the variance is a third lower than with the true weights (0.058 against 0.090). The
# Gaussian GPS (RMSE 0.44 to 0.61) and the kernel GPS (0.43 to 0.59) are mostly bias, and the naive fit
# is worst. On the paper's own yardstick the ordering is the paper's too: a weight log-MSE of 2.8 for
# ReLU against 4.8 for the Gaussian GPS and 27 for the kernel. The right-family GPS, at $-0.4$, beats
# everyone, which is what knowing the planner's rule is worth.
#
# The middle panel is where the averages hide something. With the true weights and the right-family GPS
# the floor curve sits slightly below the truth at every dose, by 0.01 to 0.09: the smoothing bias of a
# local-linear fit to a concave curve. The ReLU floor curve sits 0.06 to 0.11 **above** the truth from
# \$10k to \$35k, and 0.03 below it at \$40k and \$45k. The right panel suggests why. Weeks near a
# given spend come from a narrow band of markets: the planner gave \$25k to middling-demand markets, so
# the unweighted spread of the demand score near \$25k is 0.68 against 0.82 across all weeks. Good
# weights must rebuild that spread, and the true weights do (0.80 to 0.84). The ReLU weights get only
# part of the way in the middle doses, 0.77 to 0.80. Our reading is that a bounded, smooth network
# cannot produce the few very large weights that the rare out-of-band weeks need. A market mix that is
# too narrow has too few very weak markets, so its 10th percentile is too high, and the shortfall is
# largest exactly where the planner's spend is most concentrated. The bad-week risk, by contrast, is
# rebuilt almost perfectly (0.177 to 0.180 against 0.180): fragility drives the bad weeks but barely
# drives spend.

# %%
fig, ax = plt.subplots(figsize=(10, 3.8))
order = ["naive (no weights)", "kernel GPS", "Gaussian GPS", "right-family GPS", "true weights", "ReLU LS weights"]
for k, lab in enumerate(order):
    v = GAINS[lab].values
    ax.scatter(v, k + np.random.default_rng(k).uniform(-0.15, 0.15, v.size), s=12, color=mc_cols[lab], alpha=0.7)
    ax.plot([v.mean()] * 2, [k - 0.3, k + 0.3], color=INK, lw=2)
ax.axvline(gain_true["q10"], color=RED, lw=2, label=f"true gain {gain_true['q10']:.2f}")
ax.axvline(gain_true["mean"], color=PURPLE, lw=1.5, ls="--", label=f"true gain of the mean {gain_true['mean']:.2f}")
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_yticks(range(len(order)), order)
ax.set_xlim(-2.5, 1.5)
ax.set_xlabel("estimated gain of the 10th percentile from \\$30k to \\$45k (\\$100k); bar = average")
ax.set_title("The floor gain in 40 data sets")
ax.legend(fontsize=8, loc="lower left");

# %% [markdown]
# A level bias that changes with dose becomes a bias in every slope, and the floor gain over the last
# \$15k is a slope. The true weights and the right-family GPS find it on average (0.21 and 0.20 against
# a true 0.22) but scatter widely, with an sd of 0.36 and 0.35: a single data set can give anything
# from $-0.6$ to 0.85. The ReLU weights scatter less (sd 0.23) around the wrong centre, **0.08**. On
# average they see about 40% of the floor gain, which puts them below the gain of the mean (0.11) and
# erases the very distinction the finance director asked about. Their RMSE for this contrast is still a
# little lower than that of the true weights (about 0.27 against 0.36), so by the paper's yardstick
# they still win.
#
# Here our results part ways with the paper's. The paper reports squared bias small next to variance,
# and for the curve levels we agree. For the contrast a planner would act on, the bias (0.14) is more
# than half the sd (0.23), and it points towards "the floor behaves like the mean". The naive and
# kernel estimates overstate the gain by a factor of two, and the Gaussian GPS turns it into a loss of
# \$105k, driven by its exploding weights at \$45k.

# %%
cov = np.array(mc_cover)              # (rep, dose, 3 taus)
gcov = np.array(mc_gain_cover)
print("ReLU weights + multiplier bootstrap (weights held fixed), nominal 90%:")
for k, tau in enumerate(TAUS_B):
    print(f"  tau {tau}: pointwise coverage {cov[:, :, k].mean():.2f} (by dose {np.round(cov[:, :, k].mean(0), 2)}); "
          f"gain $30k->$45k covered in {gcov[:, k].mean():.2f} of data sets")

# %% [markdown]
# The bootstrap holds up better than we feared. Even with the weights held fixed, its 90% pointwise
# intervals cover the true curve 88% of the time for the floor, 89% for the median and 90% for the 90th
# percentile. The floor's coverage dips to 80-85% between \$10k and \$30k, where the ReLU bias sits,
# and is 92-100% elsewhere. For the floor gain the intervals are so wide (they span about a unit) that
# they contain the truth in all 40 data sets despite the bias; the median's gain is covered in 82% and
# the 90th percentile's in 90%. This matches the paper's finding of near-nominal coverage with few
# covariates. The bootstrap is honest about the uncertainty it measures; the trouble is how large that
# uncertainty is.
#
# ## E · Fragile markets and sturdy ones
#
# The paper's main object is the **conditional** curve $Q_\tau(t, z)$, the quantile of potential sales
# among weeks with heterogeneity covariates $Z = z$. The supply-chain lead would like to know whether
# the floor responds differently in markets whose deliveries fail often. We take $Z = (1, F)$ with $F =
# 1(X_5 > 0)$, half the markets, and let both the level and the slope of the local fit depend on it:
#
# $$\min \sum_i \hat\pi_t(X_i)\, K_h(T_i - t)\, \rho_\tau\big(Y_i - (a_0 + a_1 F_i) - (b_0 + b_1 F_i)(T_i - t)\big),$$
#
# so $a_0$ estimates the sturdy markets' curve and $a_0 + a_1$ the fragile ones'. With a binary $Z$ the
# linear form is saturated, so nothing is assumed about how the curves differ. The weights do not
# change: $1/f(t \mid x)$ already balances all six traits, fragility included. The truth comes from the
# same 400,000 simulated weeks, split by the sign of $X_5$.

# %%
@jax.jit
def local_fit_z(Yj, Tj, Z, PI, tg, h, taus):
    """Conditional version: local-linear in spend with coefficients linear in Z = (1, fragile)."""
    def at_t(t, pi):
        d = Tj - t
        x = jnp.column_stack([jnp.ones_like(Tj), Z, d, d * Z])
        w = jnp.maximum(pi, 0.0) * epan(d / h) / h
        return jax.vmap(lambda tau: mm_quantile(Yj, x, w, tau))(taus)
    return jax.vmap(at_t, in_axes=(0, 1))(tg, PI)


FRAG = (X[:, 4] > 0).astype(float)
QZ = {}
for lab in ("naive (no weights)", "ReLU LS weights"):
    PI = np.ones((N, TG.size)) if lab.startswith("naive") else W[lab]
    bz = np.asarray(local_fit_z(jnp.asarray(Y), jnp.asarray(T), jnp.asarray(FRAG), jnp.asarray(PI), jnp.asarray(TG),
                                H_Q, jnp.asarray(TAUS)))
    QZ[lab] = {"sturdy": bz[..., 0], "fragile": bz[..., 0] + bz[..., 1]}
print("true 10th percentile at $5k / $30k / $45k: " + "; ".join(
    f"{g} {Q_TRUE_Z[g][I05_, 0]:.2f} / {Q_TRUE_Z[g][I30, 0]:.2f} / {Q_TRUE_Z[g][I45, 0]:.2f}"
    for g in ("sturdy", "fragile") for I05_ in [int(np.argmin(abs(TG - 0.5)))]))
for g in ("sturdy", "fragile"):
    for k in (0, 2):
        tr_ = Q_TRUE_Z[g][:, k]
        es_ = QZ["ReLU LS weights"][g][:, k]
        print(f"{g:8s} q{int(100 * TAUS[k])}: true gain $30k->$45k {tr_[I45] - tr_[I30]:.3f}, ReLU-weighted "
              f"{es_[I45] - es_[I30]:.3f}; RMSE over doses {np.sqrt(np.mean((es_[IN] - tr_[IN]) ** 2)):.3f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, k in zip(axes, (0, 2)):
    for g, c_ in (("sturdy", BLUE), ("fragile", RED)):
        ax.plot(TG[IN], Q_TRUE_Z[g][IN, k], color=c_, lw=2.5, label=f"{g} markets, truth")
        ax.plot(TG[IN], QZ["ReLU LS weights"][g][IN, k], color=c_, lw=1.5, ls="--", label=f"{g}, ReLU-weighted")
        ax.plot(TG[IN], QZ["naive (no weights)"][g][IN, k], color=c_, lw=1, ls=":", label=f"{g}, naive")
    ax.set_title(f"{int(100 * TAUS[k])}th percentile")
    ax.set_xlabel("weekly spend ($10k)")
axes[0].set_ylabel("sales ($100k)")
axes[0].legend(fontsize=7.5, loc="lower right")
fig.suptitle("Conditional quantile curves for markets with fragile and sturdy supply");

# %% [markdown]
# The truth is the story the supply-chain lead suspected. At \$5k a week the floor of a fragile market
# is about $-3.6$ (\$360k below plan) against $-1.4$ for a sturdy one, and spend closes most of that
# gap: by \$45k they are about 0.35 apart. Past \$30k the fragile floor still gains 0.35 while the
# sturdy floor gains 0.09, so whatever the extra \$15k does for the chain's floor, it does in fragile
# markets.
#
# The estimates show the shapes and miss the details. Both weighted curves follow the truth over most
# of the range, with an RMSE of about 0.26 for the floors and 0.14 to 0.17 for the medians, and they
# separate the two groups clearly at low spend. At \$45k each group has only about 150 weeks under the
# window, and the sturdy floor runs away upward: its estimated gain over the last \$15k is 0.86 against
# a true 0.09, and the fragile floor's is 0.12 against 0.35. The ranking of the two gains comes out
# backwards. Splitting 2,000 weeks in half makes the edge of the spend range twice as thin, and the
# conditional gains in this one data set should not be read at all.
#
# ## F · A Bayesian floor in PyMC
#
# An MMM team would want the curve inside a Bayesian model, with a posterior to pass downstream. The
# standard way to put a quantile into a likelihood is the **asymmetric Laplace** density (Yu & Moyeed
# 2001),
#
# $$p(y \mid q, \sigma) = \frac{\tau(1 - \tau)}{\sigma} \exp\Big\{-\rho_\tau\Big(\frac{y - q}{\sigma}\Big)\Big\},$$
#
# whose mode in $q$ is the $\tau$-quantile. We use one global curve instead of a local fit: $q(t)$ is
# piecewise linear with knots every \$5k, its first knot $N(0, 3)$, and the steps between knots a
# Gaussian random walk with a half-normal(0.5) step size, as in E135 but without the monotone
# constraint, since a quantile curve need not rise. The scale $\sigma$ is half-normal(1). For the
# confounding, each week enters the likelihood raised to its stabilised weight at its own spend, $w_i =
# \hat\pi_{T_i}(X_i)\, \hat f_T(T_i)$, read off the ReLU fits by interpolating across the 19 doses and
# normalised to average one. The weighted log-likelihood goes into a `pm.Potential`, one model is
# compiled with nutpie and refitted for each $\tau$ through `with_data`.
#
# Be clear about what this is. Nobody believes weekly sales follow an asymmetric Laplace; it is here as
# a device whose maximiser is the weighted quantile regression. With weights in the exponent the result
# is a **Gibbs posterior** (Bissiri, Holmes & Walker 2016), and nothing ties its spread to the sampling
# variability of the estimate. Yang, Wang & He (2016) show that for unweighted quantile regression the
# asymmetric-Laplace posterior has the right centre and the wrong covariance, and give a sandwich
# correction. Normalising the weights to average one is itself a choice of how much the data count, the
# "learning rate" of Syring & Martin (2019). So we fit it, and then check its intervals against the
# truth instead of trusting them.

# %%
KN = np.linspace(B_, C_, 11)               # knots every $5k


def own_dose_weights(PI, X, T, tg):
    """Stabilised weight of each week at its own spend: pi_{T_i}(X_i) f_T(T_i), interpolated across the dose grid."""
    w = np.array([np.interp(T[i], tg, PI[i]) for i in range(len(T))]) * kde_T(T, T)
    w = np.maximum(w, 0.0)
    return w / w.mean()


def knot_index(t):
    j = np.clip(np.searchsorted(KN, t, side="right") - 1, 0, KN.size - 2)
    return j.astype("int64"), (t - KN[j]) / (KN[j + 1] - KN[j])


W_OWN = own_dose_weights(W["ReLU LS weights"], X, T, TG)
J_KN, F_KN = knot_index(T)
JG, FG = knot_index(TG)
print(f"own-dose weights: min {W_OWN.min():.2f}, 1% {np.quantile(W_OWN, 0.01):.2f}, median {np.median(W_OWN):.2f}, "
      f"99% {np.quantile(W_OWN, 0.99):.2f}, max {W_OWN.max():.2f}; Kish ESS {W_OWN.sum() ** 2 / (W_OWN ** 2).sum():.0f}")

with pm.Model(coords={"knot": KN, "dose": TG}) as al_model:
    tau_d = pm.Data("tau", 0.1)
    w_d, y_d = pm.Data("w", W_OWN), pm.Data("y", Y)
    j_d, f_d = pm.Data("j", J_KN), pm.Data("f", F_KN)
    level0 = pm.Normal("level0", 0.0, 3.0)                     # the curve at zero spend
    step_sd = pm.HalfNormal("step_sd", 0.5)                    # typical change per $5k
    steps = pm.Normal("steps", 0.0, 1.0, shape=KN.size - 1)
    knots = pm.Deterministic("knots", pt.concatenate([pt.stack([level0]), level0 + pt.cumsum(step_sd * steps)]),
                             dims="knot")
    sigma = pm.HalfNormal("sigma", 1.0)                        # scale of the asymmetric Laplace
    q_i = knots[j_d] * (1 - f_d) + knots[j_d + 1] * f_d
    u = (y_d - q_i) / sigma
    check = u * (tau_d - pt.cast(u < 0, "float64"))
    # Weighted asymmetric-Laplace log density: a working likelihood, so this is a Gibbs posterior
    pm.Potential("weighted_al", (w_d * (pt.log(tau_d * (1 - tau_d)) - pt.log(sigma) - check)).sum())
    pm.Deterministic("q", knots[JG] * (1 - FG) + knots[JG + 1] * FG, dims="dose")

prior = pm.sample_prior_predictive(500, model=al_model, random_seed=RANDOM_SEED, var_names=["q"])
pq = prior.prior["q"].values.reshape(-1, TG.size)
print("prior: 5/50/95% of the curve's rise from $5k to $45k:",
      np.round(np.quantile(pq[:, I45] - pq[:, int(np.argmin(abs(TG - 0.5)))], [0.05, 0.5, 0.95]), 2))

t0 = time.time()
AL_COMPILED = nutpie.compile_pymc_model(al_model)
print(f"compiled in {time.time() - t0:.0f} s")


def fit_al(tau, w, y, t, chains=4, draws=1000, seed=RANDOM_SEED):
    j, f = knot_index(t)
    return nutpie.sample(AL_COMPILED.with_data(tau=np.array(tau), w=w, y=y, j=j, f=f), chains=chains, draws=draws,
                         tune=400, seed=seed, progress_bar=False)


AL, diag = {}, []
for tau in TAUS_B:
    t0 = time.time()
    tr = fit_al(tau, W_OWN, Y, T)
    AL[tau] = tr.posterior["q"].values.reshape(-1, TG.size)
    qm = AL[tau].mean(0)
    below = np.sum(W_OWN * (Y < np.interp(T, TG, qm))) / W_OWN.sum()
    diag.append({"tau": tau, "seconds": round(time.time() - t0, 1), "divergences": int(tr.sample_stats["diverging"].sum()),
                 "max r_hat": round(max(float(az.rhat(tr.posterior[v]).max()) for v in ("knots", "sigma", "step_sd")), 3),
                 "min bulk ESS": int(min(float(az.ess(tr.posterior[v]).min()) for v in ("knots", "sigma", "step_sd"))),
                 "weighted share below curve": round(below, 3)})
    del tr
print(pd.DataFrame(diag).to_string(index=False))
for tau in TAUS_B:
    kk = int(np.where(TAUS == tau)[0][0])
    lo_, hi_ = np.quantile(AL[tau], [0.05, 0.95], axis=0)
    g_ = AL[tau][:, I45] - AL[tau][:, I30]
    print(f"tau {tau}: RMSE of posterior mean {np.sqrt(np.mean((AL[tau].mean(0)[IN] - Q_TRUE[IN, kk]) ** 2)):.3f}; "
          f"90% intervals contain the truth at {np.mean((lo_[IN] <= Q_TRUE[IN, kk]) & (Q_TRUE[IN, kk] <= hi_[IN])):.0%} "
          f"of doses; median width {np.median(hi_[IN] - lo_[IN]):.3f}; gain $30k->$45k {g_.mean():.3f} "
          f"[{np.quantile(g_, 0.05):.3f}, {np.quantile(g_, 0.95):.3f}]")

# %%
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
for ax, tau in zip(axes, TAUS_B):
    kk = int(np.where(TAUS == tau)[0][0])
    k3 = int(np.where(TAUS_B == tau)[0][0])
    lo_, hi_ = np.quantile(AL[tau], [0.05, 0.95], axis=0)
    ax.fill_between(TG[IN], lo_[IN], hi_[IN], color=PURPLE, alpha=0.3, lw=0, label="weighted AL, 90% credible")
    ax.plot(TG[IN], AL[tau].mean(0)[IN], color=PURPLE, lw=1.8)
    ax.fill_between(TG[IN], lo_b[IN, k3], hi_b[IN, k3], color=BLUE, alpha=0.15, lw=0, label="local fit, 90% bootstrap")
    ax.plot(TG[IN], Q_TRUE[IN, kk], color=INK, lw=2.5, label="truth")
    ax.set_title(f"{int(100 * tau)}th percentile")
    ax.set_xlabel("weekly spend ($10k)")
axes[0].set_ylabel("sales ($100k)")
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("A weighted asymmetric-Laplace spline in PyMC against the local fit");

# %% [markdown]
# The own-dose weights are tame (median 0.90, 99th percentile 3.05, largest 6.1), with a Kish effective
# sample of about 1,470 of the 2,000 weeks. The prior is deliberately vague about shape: it puts the
# rise from \$5k to \$45k anywhere between $-2.2$ and 2.2 (90%). Sampling is uneventful under nutpie's
# default 400 warm-up steps: no divergences, $\hat R \le 1.01$, a bulk ESS of about 600 or more, a few
# seconds a fit. The weighted share of weeks below each fitted curve is 0.100, 0.503 and 0.900, as a
# quantile fit's must be; that check is passed by any weighted quantile fit, right or wrong.
#
# The fits themselves are close to the truth and to the local curves in the figure, with an RMSE of
# 0.26, 0.17 and 0.11 at the three percentiles (the local fit had 0.18, 0.14 and 0.09; the global
# spline, with a knot every \$5k, wobbles more near \$10k and \$40k). The intervals are the problem.
# The 90% credible bands are 0.39, 0.30 and 0.29 wide against 0.60, 0.32 and 0.36 for the bootstrap,
# and they contain the truth at only 53%, 53% and 82% of the 17 doses. Read as a posterior, the fit
# would tell the planner that the floor gains between \$7k and \$57k over the last \$15k and that the
# top weeks gain between \$3k and \$51k. The true gain of the top weeks is \$2.5k, outside that
# interval.
#
# ### Is the pseudo-posterior's spread honest?
#
# One data set could be unlucky. We refit the weighted asymmetric-Laplace model on the first ten of
# part D's data sets (two chains of 500 draws each, to save time), at all three percentiles, and
# compare two things: how often the 90% intervals contain the truth at the nine doses, and how the
# average posterior sd compares with the actual spread of the posterior mean across data sets. If the
# pseudo-posterior were calibrated, the two sds would match.

# %%
t0 = time.time()
rep_post = {tau: [] for tau in TAUS_B}
for r, (Xr, Tr, Yr, PIr) in enumerate(KEEP):
    wr = own_dose_weights(PIr, Xr, Tr, TG9)
    for tau in TAUS_B:
        tr = fit_al(tau, wr, Yr, Tr, chains=2, draws=500, seed=RANDOM_SEED + r)
        rep_post[tau].append(tr.posterior["q"].values.reshape(-1, TG.size)[:, G9])
        del tr
print(f"{len(KEEP)} data sets x 3 percentiles in {time.time() - t0:.0f} s")
for tau in TAUS_B:
    kk = int(np.where(TAUS == tau)[0][0])
    D = np.array(rep_post[tau])                          # (rep, draw, dose)
    lo_, hi_ = np.quantile(D, [0.05, 0.95], axis=1)
    tq = Q_TRUE[G9, kk]
    covr = np.mean((lo_ <= tq) & (tq <= hi_))
    post_sd = D.std(1).mean(0)
    rep_sd = D.mean(1).std(0, ddof=1)
    print(f"tau {tau}: 90% credible intervals cover {covr:.2f} of {D.shape[0] * D.shape[2]} dose-checks; "
          f"average posterior sd {post_sd.mean():.3f} vs sd of the posterior mean across data sets {rep_sd.mean():.3f} "
          f"(ratio {post_sd.mean() / rep_sd.mean():.2f})")

# %% [markdown]
# At the median the pseudo-posterior is about right: its sd matches the spread across data sets (ratio
# 1.04) and its intervals cover 88% of the time. In the tails it is not. At the 10th percentile the
# posterior sd is 0.17 against an actual spread of 0.31, little more than half, and the 90% intervals
# cover 58% of the time; at the 90th percentile the ratio is 0.66 and coverage 74%. Ten data sets make
# these numbers rough, but not rough enough to hide a factor of two.
#
# The theory says where the factor comes from. The asymmetric-Laplace posterior's spread is set by
# $\sigma$, which adapts to the average size of the check loss. The sampling variance of a quantile
# estimate goes as $\tau(1 - \tau)/f_Y(q_\tau)^2$, and in the long left tail of weekly sales the
# density $f_Y$ at the 10th percentile is small, so the real variance is large. The weights add more:
# they cost about a quarter of the effective sample, which the pseudo-posterior never sees because the
# weights sum to $N$. Yang, Wang & He's (2016) sandwich adjustment, or a bootstrap of the posterior
# mean, would repair the spread; used as it stands, a weighted asymmetric-Laplace posterior is too
# confident exactly where the finance director is looking.
#
# ## G · Back to E135: the mean against the floor
#
# We now put the pieces in front of the planner. For two spend moves, \$5k to \$30k and \$30k to \$45k,
# the table gives the change in the mean week (a weighted local-linear mean with the same ReLU weights,
# as E135's target) and in the 10th, 50th and 90th percentile weeks, each with a 90%
# multiplier-bootstrap interval, plus the difference between the floor's rise and the top's rise. The
# figure shows the true curves past \$20k and the estimated gains over the last \$15k.

# %%
_, M_RELU = EST["ReLU LS weights"]
I05 = int(np.argmin(abs(TG - 0.5)))
rng_g = np.random.default_rng(RANDOM_SEED + 3)
xi = rng_g.exponential(size=(400, N))
PI_R = np.maximum(W["ReLU LS weights"], 0)
m_boot = {}
for g_ in (I05, I30, I45):
    w_ = PI_R[:, g_] * np.asarray(epan((T - TG[g_]) / H_Q))
    x_ = np.column_stack([np.ones(N), T - TG[g_]])
    m_boot[g_] = np.array([np.linalg.lstsq(x_ * np.sqrt(w_ * xb)[:, None], Y * np.sqrt(w_ * xb), rcond=None)[0][0]
                           for xb in xi])
rows = []
for lab_c, (a_, b_) in (("$5k -> $30k", (I05, I30)), ("$30k -> $45k", (I30, I45))):
    gm = m_boot[b_] - m_boot[a_]
    rows.append({"spend move": lab_c, "target": "mean", "truth": MEAN_TRUE[b_] - MEAN_TRUE[a_],
                 "estimate": M_RELU[b_] - M_RELU[a_], "90% low": np.quantile(gm, 0.05), "90% high": np.quantile(gm, 0.95)})
    for k, tau in enumerate(TAUS_B):
        kk = int(np.where(TAUS == tau)[0][0])
        gb = BOOT[:, b_, k] - BOOT[:, a_, k]
        rows.append({"spend move": lab_c, "target": f"q{int(100 * tau)}", "truth": Q_TRUE[b_, kk] - Q_TRUE[a_, kk],
                     "estimate": B_POINT[b_, k] - B_POINT[a_, k],
                     "90% low": np.quantile(gb, 0.05), "90% high": np.quantile(gb, 0.95)})
    d_b = (BOOT[:, b_, 0] - BOOT[:, a_, 0]) - (BOOT[:, b_, 2] - BOOT[:, a_, 2])
    rows.append({"spend move": lab_c, "target": "q10 rise minus q90 rise",
                 "truth": (Q_TRUE[b_, 0] - Q_TRUE[a_, 0]) - (Q_TRUE[b_, 4] - Q_TRUE[a_, 4]),
                 "estimate": (B_POINT[b_, 0] - B_POINT[a_, 0]) - (B_POINT[b_, 2] - B_POINT[a_, 2]),
                 "90% low": np.quantile(d_b, 0.05), "90% high": np.quantile(d_b, 0.95)})
CONTRASTS = pd.DataFrame(rows).set_index(["spend move", "target"])
print("change in weekly sales ($100k), ReLU weights on one data set, 90% multiplier-bootstrap intervals:")
print(CONTRASTS.round(3).to_string())
GAIN_TAB = CONTRASTS.loc["$30k -> $45k"].drop("q10 rise minus q90 rise")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.4, 1]})
ax = axes[0]
for k, c_ in zip(range(5), cols):
    ax.plot(TG[IN], Q_TRUE[IN, k] - Q_TRUE[I30, k], color=c_, lw=2, label=f"{int(100 * TAUS[k])}th percentile")
ax.plot(TG[IN], MEAN_TRUE[IN] - MEAN_TRUE[I30], color=PURPLE, lw=2, ls="--", label="mean")
ax.axhline(0.15, color=MUTED, ls=":", lw=1.5)
ax.text(2.05, 0.165, "the extra \\$15k a week", color=MUTED, fontsize=8)
ax.axvspan(3.0, 4.5, color=LIGHT, alpha=0.5, lw=0)
ax.set_ylim(-0.4, 0.35)
ax.set_xlim(2.0, 4.5)
ax.set_xlabel("weekly spend ($10k)")
ax.set_ylabel("change from the \\$30k level (\\$100k)")
ax.set_title("True curves past \\$20k, relative to \\$30k")
ax.legend(fontsize=8, loc="lower right")
ax = axes[1]
yy = np.arange(len(GAIN_TAB))
ax.errorbar(GAIN_TAB["estimate"], yy, xerr=[GAIN_TAB["estimate"] - GAIN_TAB["90% low"], GAIN_TAB["90% high"] - GAIN_TAB["estimate"]],
            fmt="o", color=BLUE, capsize=3, label="ReLU weights, 90% bootstrap")
ax.scatter(GAIN_TAB["truth"], yy, marker="D", color=INK, zorder=3, label="truth")
ax.axvline(0.15, color=MUTED, ls=":", lw=1.5)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(yy, GAIN_TAB.index)
ax.invert_yaxis()
ax.set_xlabel("gain from \\$30k to \\$45k (\\$100k)")
ax.set_title("What the last $15k buys, by kind of week")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2);

# %% [markdown]
# Below \$30k the answer is clear even from one data set. Moving a market from \$5k to \$30k raises the
# floor week by an estimated 2.33 (\$233k; 90% interval \$196k to \$333k, truth \$236k) and the top
# week by 1.13 (\$85k to \$179k, truth \$142k). The difference, how much more the floor gains than the
# top, is 1.21 with an interval from 0.46 to 2.14 that excludes zero; the truth is 0.94. The mean (1.93
# against a true 1.81) and the median (1.64 against 1.50) sit in between.
#
# Past \$30k nothing in the table can be told apart from zero or from the \$15k cost. The left panel is
# what the planner would see with perfect knowledge: the floor keeps rising, crossing the cost line
# near \$40k, while the mean, the median and the top flatten. The right panel is what 2,000 weeks
# deliver: every interval runs from below zero to above the cost line, and the floor's is the widest of
# all.
#
# ## What goes to the planner
#
# The finance director asked whether more media protects the weak weeks. Up to \$30k a week it does,
# and more than it lifts the strong ones: in the weighted estimates, the floor rises by about \$230k
# between \$5k and \$30k while the 90th-percentile week rises by about \$110k, and the bootstrap
# interval for the difference stays above zero. Markets running well below \$30k are leaving their bad
# weeks unprotected, and part E says the fragile markets have the most to gain there.
#
# On the cap itself, the honest message is that 2,000 weeks of planned spend cannot settle it. In the
# world we built, the last \$15k adds \$22k to the floor week and \$11k to the mean, so it would be
# worth buying as insurance and not as an average return; E135's answer for the mean stands. But the
# 90% interval for the floor gain runs from a loss of \$45k to a gain of \$67k, and over forty data
# sets the ReLU weights, the best estimator here on every average measure, found only about 40% of the
# floor gain. Two things would change that. A test that randomises the cap across markets for a quarter
# would remove the confounding and the need for weights altogether. Short of that, more weeks would
# narrow the intervals, but would not by themselves remove the weights' bias.
#
# One warning for the team that builds the Bayesian version. A weighted asymmetric-Laplace posterior
# looks like a posterior, and nothing guarantees its spread. In our check its 90% intervals for the
# floor covered the truth 58% of the time, and on the main data set it would have told the planner,
# with apparent confidence, that the top weeks gain at least \$3k from the last \$15k when the truth is
# \$2.5k. Calibrate it, or report the bootstrap.
#
# Three things in this notebook are our own choices rather than the paper's: the network's size and
# training schedule, the two bandwidths, and holding the weights fixed in the bootstrap. Each is stated
# where it is made, and each was fixed in a pilot run with a different seed and not changed after.

# %% [markdown]
# ## Summary
#
# - **The mean hides what spend does to weak and strong weeks.** In a world where bad weeks (18% of all,
#   43% in fragile markets) cut less deep when spend is higher, the last \$15k past \$30k adds \$22k to
#   the 10th-percentile week, \$6.5k to the median, \$2.5k to the 90th percentile and \$11k to the mean.
#   Naive local quantile regression on planned spend put the floor gain at 0.84 (truth 0.22). *Limit:* the
#   floor gain is a change in a quantile of the distribution, not the gain of the weeks that go badly.
# - **ReLU least-squares weights beat every density-based weighting an analyst could fit.** Their
#   log-MSE against $1/f(t \mid x)$ averaged 2.8 over 40 data sets, against 4.8 for a Gaussian GPS and 27
#   for a kernel GPS; only a GPS from the right parametric family ($-0.4$) did better. Their stabilised
#   weights stayed below 10 where the Gaussian GPS reached 360. *Limit:* one design with six covariates
#   and a positivity floor from calendar weeks.
# - **They give the lowest RMSE for every curve, and a biased floor gain.** RMSE 0.25 for the floor curve
#   (0.30 with the true weights) and 0.09 for the mean (0.13), with squared bias small next to variance as
#   the paper reports. But the floor curve sat about 0.1 too high between \$10k and \$35k, because the
#   weights rebuilt only part of the spread of the market mix, and the floor gain past \$30k averaged 0.08
#   against a true 0.22 (sd 0.23). *Limit:* a 16-unit network with fixed bounds; a larger one may do better.
# - **The multiplier bootstrap was close to nominal.** Pointwise 90% intervals covered 88% to 90% of the
#   time over 40 data sets, with the weights held fixed. On one data set the floor-gain interval ran from
#   $-0.45$ to 0.67. *Limit:* coverage of the curve, not of a simultaneous band.
# - **Below \$30k the decision is clear; above it, it is not.** From \$5k to \$30k the floor rose 1.21 more
#   than the top on the main data set (90% interval 0.46 to 2.14; truth 0.94). Every interval for the last
#   \$15k straddled both zero and the cost. *Limit:* 2,000 weeks of planned spend.
# - **Conditional curves separated fragile from sturdy markets at low spend**, where the fragile floor is
#   2.1 lower, but the conditional gains past \$30k were unusable on one data set (sturdy 0.86 against a
#   true 0.09). *Limit:* half the data per group at the thin end of the spend range.
# - **A weighted asymmetric-Laplace spline in PyMC got the centre and missed the spread.** Clean sampling,
#   curves within 0.11 to 0.26 RMSE, and 90% intervals that covered 58% (floor), 88% (median) and 74% (top)
#   over ten data sets, with posterior sds 0.55 and 0.66 of the true spread in the tails. *Limit:* ten
#   data sets; no correction was tried.
#
# ## Try it yourself
#
# 1. **More weeks.** Set `N = 6000` (three years of the 40 markets), drop the kernel GPS (its $N \times N$
#    kernel matrix grows fast), and rerun part D for the ReLU and true weights. Does the bootstrap interval
#    for the floor gain stop straddling the \$15k cost, and does the ReLU weights' bias shrink or only their
#    variance?
# 2. **A bigger network, and a balance check as a stopping rule.** Try `R_HID = 64`, `B_SCALE = 8` and
#    3,000 steps. Watch the weighted spread of the demand score in part D's right panel: does it reach the
#    population's 0.82, and does the floor bias go with it? What does the extra flexibility cost in
#    variance and in the share of negative weights?
# 3. **Calibrate the pseudo-posterior.** Implement Yang, Wang & He's (2016) sandwich adjustment for the
#    spline coefficients of part F, or rescale the weights by a learning rate chosen so that the posterior
#    sd matches the bootstrap sd on one data set. Then repeat the ten-data-set check: does coverage at the
#    10th percentile reach 90%?

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
