# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E153 · Enough to make it go away: one dial for hidden selection in a staggered rollout, read for adopters, everyone and those not yet reached
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: a coffee chain of **5,000 cafes** followed for **five quarters**, with an ordering app launched in three waves (quarters 2, 3 and 4) and about 59% of cafes never reached. Four recorded traits, one hidden trait that pushes cafes into the rollout and whose payoff to sales drifts by quarter. The size, horizon, noise and selection strength follow the simulation in Bach, Chernozhukov, Klaassen, Kueck, Mattes & Spindler (2026, arXiv 2612.31299); the exact functional forms are ours. **2,000** replicate panels under our hidden payoff, **2,000** under one shaped like the paper's, **1,000** with a lottery wave |
# | **You will learn** | Cross-fitted **doubly robust ATT(g, t)** and event studies with cafe-level influence functions · the **omitted variable bias formula** and its three inputs · the **quasi-Gaussian calibration** that turns one number, $\mu^2$, into a treatment-side strength for the **ATT, ATE and ATU**, and why it breaks at $\mu^2 = 1/2$ · **stacking** for aggregates · **benchmarks**, **robustness values** and a contour plot · coverage of standard and sensitivity-adjusted bounds beside the paper's · what **pre-trends** can and cannot say about hidden selection · three PyMC models of the bias: one that fools itself, one where the prior decides, and one that lets **later waves reveal the hidden payoff** |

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
from scipy.optimize import brentq
from scipy.special import expit, log_ndtr, ndtr, ndtri

RANDOM_SEED = 153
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
print(f"PyMC {pm.__version__}, ArviZ {az.__version__}")

# %% [markdown]
# ## The setting
#
# A coffee chain has been rolling out an ordering app. Customers order and pay on their phones,
# collect points, and skip the queue. The app reached a first wave of cafes in quarter 2, a second
# in quarter 3 and a third in quarter 4. Of the 5,000 cafes, 2,956 have not been reached at all.
# Each launched cafe costs the chain about \$1,200 a quarter in licences, tablets and staff time,
# and the growth team wants the budget to finish the job.
#
# Their evidence is an event study. Relative to cafes without the app, sales in launched cafes rise
# by \$900 in the launch quarter, \$1,800 in the next and \$2,800 in the one after. It looks like
# the textbook picture of a product that people grow into. But nobody drew lots for the waves.
# Regional managers volunteered their cafes, and they volunteered the ones where they thought an
# app would catch on. The chief financial officer has seen enough pilots to know what that can do,
# looks at the earliest point on the chart, which sits below zero, and asks one question: **how
# much hidden selection would it take to make this go away?**
#
# The question deserves a number, and it is awkward to supply one. If the effect is real and the
# budget is refused, a few thousand cafes forgo sales a competitor will take. If the growth team
# has measured the neighbourhoods and credited the app, the chain signs up for about \$14m a year
# of running cost on 2,956 cafes that will not earn it back. And there are three effects in play.
# Finance has already paid for the adopters, so whether *that* money worked is the effect on the
# treated (ATT). The proposal concerns the cafes not yet reached (ATU). The board will want the
# average over everyone (ATE). A sensitivity analysis that answers each with its own private scale
# leaves the officer comparing three numbers that mean different things.
#
# **Bach, Chernozhukov, Klaassen, Kueck, Mattes & Spindler (2026), "Sensitivity Analysis for
# Treatment Effect Varieties with Application to Difference-in-Differences" (arXiv 2612.31299)**
# build one scale for all of them. They start from the omitted variable bias formula for debiased
# machine learning (Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis 2022), whose inputs are
# $R^2$-like strengths in the spirit of Cinelli & Hazlett (2020). Its treatment-side strength means
# something different for each target. They replace it with a single dial $\mu^2$, the share of the
# adoption decision that a hidden trait accounts for, and translate that dial into the right
# strength for the ATE, the ATT and the ATU. Then they carry the whole apparatus to staggered
# difference-in-differences, where every point of an event study averages over several two-group
# comparisons, by stacking the comparisons.
#
# We rebuild it on the coffee chain, where we wrote the truth ourselves and can check every step.
# We estimate the event study, take the bias formula apart, turn the dial, find the setting at
# which the app's effect disappears, and test the resulting bounds on 4,000 simulated chains. Then
# we go past the paper. The pre-launch quarters contain information about the hidden trait, and we
# ask in PyMC how much of the bias they can remove. That attempt goes wrong twice before it goes
# right, and the version that works has a weakness the data cannot show.
#
# Two older notebooks are close relatives. Part A3 of E63 asks how large a violation of parallel
# trends would flip a conclusion, by putting a normal prior on the violation itself; here the
# violation gets a mechanism and a scale that can be compared with recorded traits. E147 corrects
# for hidden traits with 60 periods of history. With at most three usable pre-launch quarters there
# is no such history here, so the bias has to be bounded instead.
#
# | part | question | tool |
# |---|---|---|
# | A | What did the rollout look like, and what is the true effect? | the simulated chain |
# | B | What does the event study say? | cross-fitted doubly robust ATT(g, t), influence functions |
# | C | Where does the bias come from? | the omitted variable bias formula, checked against exact values |
# | D | How can one dial serve three targets? | the quasi-Gaussian calibration |
# | E | What happens when cells are averaged? | stacking |
# | F | How much hidden selection makes it go away? | benchmarks, robustness values, contours |
# | G | Do the bounds cover? | 4,000 simulated chains, beside the paper's Table 5 |
# | H | What do the pre-launch quarters say about the dial? | implied strengths, pre-tests, three hidden payoffs |
# | I | Can a Bayesian model do better than a worst case? | three PyMC models, an exact check, calibration over 5,000 chains |
#
# ## A · The rollout and what nobody recorded
#
# Quarterly sales of cafe $i$ in quarter $t = 0, \dots, 4$, in thousands of dollars against plan,
# would have been
#
# $$Y_{it}(0) = \alpha_i + t + t\,\beta' X_i + L_t(X_i)\,A_i + \varepsilon_{it}, \qquad \varepsilon_{it} \sim N(0, 5^2),$$
#
# without the app. The four recorded traits $X_i$ (young customers, footfall, rival cafes nearby,
# the manager's tenure) are independent standard normals and push sales *growth*, so their
# influence builds over time: cafes with young customers pull ahead by \$800 per quarter for each
# standard deviation. The hidden trait $A_i \sim N(0, 1)$ is the neighbourhood's appetite for doing
# things by phone. The chain never recorded it. Its payoff $L_t = 3.8 \sin(0.3\,t - 1.75 +
# 0.25\,X_{i2})$ is a bounded sine that shifts slightly with footfall. A payoff that did not change
# would be harmless, since differencing removes it along with $\alpha_i$. Ours changes, and more so
# in the later quarters, when phone ordering takes off everywhere.
#
# Adoption depends on both. For each wave $g$, the odds of being in that wave against never being
# reached come from a latent index
#
# $$\Pr(G_i = g \mid X_i, A_i, G_i \in \{g, \text{never}\}) = \Phi\!\left(\frac{\Phi^{-1}(\pi_g(X_i)) + \mu A_i}{\sqrt{1 - \mu^2}}\right), \qquad \mu^2 = 0.15,$$
#
# so the hidden trait supplies 15% of the variance of what is left of the index once $X$ is known.
# This is the device that part D turns into a dial. The app's true effect is $0.5 + 0.5\,e +
# 0.3\,X_{i1}$ after $e$ quarters: \$500 at launch in an average cafe, growing by \$500 a quarter,
# larger where customers are young.
#
# The five quarters, the three waves, the 5,000 units, the noise of 5, the loading scale of 3.8 and
# $\mu^2 = 0.15$ are the paper's design. Its exact forms for the loadings and the adoption indices
# sit in an appendix we have not used, so the sine above, the coefficients and the clipping of the
# index are our own choices. So is the shape of the hidden payoff, which we picked so that the
# pre-launch estimates hint at trouble without announcing it. One more choice was made after
# looking. Among a dozen random panels, we kept one whose estimate sits near its expected value,
# because the subject here is bias, and a panel with an unlucky draw would muddle it with noise.
# Part G shows what happens over thousands of panels.

# %%
WAVES, T = (2, 3, 4), 5                                   # launch quarter of each wave; quarters 0..4
CELLS = [(g, t) for g in WAVES for t in range(T) if t != g - 1]   # wave, quarter; base quarter g - 1
EV = np.array([t - g for g, t in CELLS])                  # quarters since launch
POST = EV >= 0
GI = np.array([g - 2 for g, _ in CELLS])                  # wave index of each cell
TRAITS = ["young customers", "footfall", "rival cafes", "manager tenure"]
MU2, GAMMA = 0.15, 3.8                                    # selection strength and loading scale (the paper's)
B_IDX = np.array([[0.35, 0.20, -0.25, 0.10], [0.30, 0.25, -0.20, 0.15], [0.25, 0.30, -0.15, 0.20]])
C_IDX = np.full(3, -0.85)
BETA = np.array([0.8, -0.5, 0.6, 0.4])                    # traits' push on sales growth, per quarter
SD_EPS = 5.0
OUR_PATH = (0.30, -1.75)                                  # frequency and phase of the hidden payoff
COST = 1.2                                                # running cost per cafe and quarter, $ thousand


def payoff(t, x2, path=OUR_PATH):
    """Hidden trait's payoff in quarter t: a bounded sine whose phase shifts a little with footfall."""
    return GAMMA * np.sin(path[0] * t + path[1] + 0.25 * x2)


def effect(e, x1):
    return 0.5 + 0.5 * e + 0.3 * x1


def wave_probs(X, a, mu2=MU2):
    """P(wave g | X, A) for g = 2, 3, 4 and P(never). Each wave-against-never odds is quasi-Gaussian."""
    mu2 = np.broadcast_to(mu2, 3)
    z = (np.clip(C_IDX + X @ B_IDX.T, -1.6, 1.0) + np.sqrt(mu2) * np.asarray(a)[:, None]) / np.sqrt(1 - mu2)
    odds = np.exp(log_ndtr(z) - log_ndtr(-z))
    p0 = 1 / (1 + odds.sum(1))
    return odds * p0[:, None], p0


def simulate(rng, n=5000, path=OUR_PATH, mu2=MU2):
    X, A = rng.normal(size=(n, 4)), rng.normal(size=n)
    pg, p0 = wave_probs(X, A, mu2)
    G = np.array([0, *WAVES])[(rng.random(n)[:, None] > np.cumsum(np.c_[p0, pg], 1)[:, :3]).sum(1)]
    t = np.arange(T)
    level = rng.normal(size=n) + np.where(G > 0, 0.5 * (5 - G), 0.0)
    Y0 = (level[:, None] + t + (X @ BETA)[:, None] * t + payoff(t, X[:, [1]], path) * A[:, None]
          + SD_EPS * rng.normal(size=(n, T)))
    e = t - G[:, None]
    lift = np.where((G[:, None] > 0) & (e >= 0), effect(e, X[:, [0]]), 0.0)
    return dict(X=X, A=A, G=G, Y=Y0 + lift, Y0=Y0, lift=lift)


PANEL_SEED = 161
rng = np.random.default_rng(PANEL_SEED)
panel = simulate(rng)
X, G, Y, n = panel["X"], panel["G"], panel["Y"], len(panel["G"])
tab = pd.DataFrame({name: [m.sum(), *X[m].mean(0), panel["A"][m].mean()] for name, m in
                    [("wave 2", G == 2), ("wave 3", G == 3), ("wave 4", G == 4), ("not reached", G == 0)]},
                   index=["cafes", *TRAITS, "hidden trait"])
print(tab.round(2))
on = panel["lift"] != 0
print(f"mean true lift over the adopters' post-launch cafe-quarters: {panel['lift'][on].mean():.2f} $ thousand")
print("payoff of the hidden trait by quarter, at average footfall:", payoff(np.arange(T), 0.0).round(2))

# %% [markdown]
# The table shows the two kinds of selection side by side. Launched cafes have younger customers,
# more footfall and fewer rivals, all of which the chain records and can adjust for. The last row
# is the problem: they also sit about 0.4 standard deviations above average on the hidden trait,
# against $-0.26$ for cafes not reached. Over the launched cafe-quarters the app's true effect
# averages **\$920**. That is a real effect. It is also less than the \$1,200 a cafe costs to run,
# at least over these first few quarters.
#
# ## B · The event study
#
# ### Doubly robust, cell by cell
#
# A **cell** is a wave $g$ and a quarter $t$. Following Callaway & Sant'Anna (2021), we compare the
# change in sales from the last pre-launch quarter $g - 1$ to $t$ between wave $g$ and the cafes
# never reached. For every cell we fit two things on four fifths of the cafes and predict the
# remaining fifth: the expected change given traits (least squares, separately for launched and
# unlaunched cafes) and the propensity to be in the wave (logistic regression). The doubly robust
# score combines them (Sant'Anna & Zhao 2020). With $\Delta Y$ the change, $D$ the wave indicator,
# $e(X)$ the propensity and $p = \Pr(D = 1)$ within the cell,
#
# $$\hat\theta_{gt} = \hat E\left[\frac{D}{p}\{\Delta Y - g_0(X)\} - \frac{(1 - D)\,e(X)}{p\,(1 - e(X))}\{\Delta Y - g_0(X)\}\right].$$
#
# Pre-launch cells ($t < g - 1$) are included; with no hidden trait they should be zero. The
# event-study point at $e$ quarters since launch averages the cells with $t - g = e$, weighted by
# wave size, and "overall" averages all six post-launch cells.
#
# Uncertainty comes from influence functions. Each cafe has one row holding its contribution to all
# twelve cell estimates, to two further quantities per cell that parts C and D need ($\sigma_s^2$
# and $\nu_s^2$), and to the wave shares. The covariance of those rows gives standard errors for
# any combination, and it accounts for the fact that the same unreached cafes serve as the
# comparison in every cell.

# %%
FOLDS = 5
CLIP = 0.02


def logit_fit(X1, d, use, start=None, steps=10):
    """Logistic regression by Newton steps on the rows where use is 1, from a warm start if given."""
    b = np.zeros(X1.shape[1]) if start is None else start
    for _ in range(steps):
        p = expit(X1 @ b)
        step = np.linalg.solve((X1.T * (p * (1 - p) * use)) @ X1, X1.T @ ((d - p) * use))
        b = b + step
        if np.abs(step).max() < 1e-6:
            break
    return b


def fit_cells(X, G, Y, rng, targets=("ATT",)):
    """Cross-fitted doubly robust estimates for the 12 (wave, quarter) cells against the not-reached cafes.

    For each target: theta, sigma2 = E(dY - g_s)^2, nu2 = E alpha_s^2 per cell, and Sig, the covariance of
    all 36 estimates and the three wave shares, from cafe-level influence functions (zero for cafes outside
    a cell). A cafe that serves in many cells is one row, so Sig is clustered by cafe."""
    n, K = len(G), len(CELLS)
    X1, fold = np.c_[np.ones(n), X], rng.permutation(n) % FOLDS
    out = {tg: {q: np.zeros(K) for q in ("th", "s2", "v2")} for tg in targets}
    IF = {tg: np.zeros((n, 3 * K + 3)) for tg in targets}   # theta, sigma2, nu2 for each cell; wave shares
    pscore, clipped = {}, 0
    for g in WAVES:
        inc = np.flatnonzero((G == g) | (G == 0))
        x, d, f = X1[inc], (G[inc] == g).astype(float), fold[inc]
        ks = [k for k, c in enumerate(CELLS) if c[0] == g]
        dY = Y[inc][:, [CELLS[k][1] for k in ks]] - Y[inc][:, [g - 1]]
        e, g0, g1 = np.empty(len(inc)), np.empty(dY.shape), np.empty(dY.shape)
        start = logit_fit(x, d, np.ones(len(inc)))
        for j in range(FOLDS):                              # fit on the other folds, predict on fold j
            te, use = np.flatnonzero(f == j), (f != j).astype(float)
            e[te] = expit(x[te] @ logit_fit(x, d, use, start))
            for arm, pred in ((0, g0), (1, g1)):
                xw = x.T * (use * (d == arm))
                pred[te] = x[te] @ np.linalg.solve(xw @ x, xw @ dY)
        clipped += ((e < CLIP) | (e > 1 - CLIP)).sum()
        e = np.clip(e, CLIP, 1 - CLIP)
        pscore[g] = (e, d)
        D, E, p, scale = d[:, None], e[:, None], d.mean(), n / len(inc)
        res = dY - np.where(D == 1, g1, g0)
        s2 = (res**2).mean(0)
        for tg in targets:
            if tg == "ATT":
                th = (D * (dY - g0) - (1 - D) * E / (1 - E) * (dY - g0)).mean(0) / p
                i_th = (D * (dY - g0 - th) - (1 - D) * E / (1 - E) * (dY - g0)) / p
                q = (2 * d / (1 - e) - d - (1 - d) * (e / (1 - e)) ** 2) / p**2
                i_p = -2 * (d - p) / p
            elif tg == "ATU":
                th = ((1 - D) * (g1 - dY) + D * (1 - E) / E * (dY - g1)).mean(0) / (1 - p)
                i_th = ((1 - D) * (g1 - dY - th) + D * (1 - E) / E * (dY - g1)) / (1 - p)
                q = (2 * (1 - d) / e - (1 - d) - d * ((1 - e) / e) ** 2) / (1 - p) ** 2
                i_p = 2 * (d - p) / (1 - p)
            else:
                r = g1 - g0 + D / E * (dY - g1) - (1 - D) / (1 - E) * (dY - g0)
                th = r.mean(0)
                i_th = r - th
                q = 2 / (e * (1 - e)) - d / e**2 - (1 - d) / (1 - e) ** 2
                i_p = 0.0
            o, v2 = out[tg], q.mean()
            o["th"][ks], o["s2"][ks], o["v2"][ks] = th, s2, v2
            i_v2 = np.repeat((q - v2 + v2 * i_p)[:, None], len(ks), 1)
            for b, i_q in enumerate((i_th, res**2 - s2, i_v2)):
                IF[tg][inc[:, None], b * K + np.array(ks)] = scale * i_q
    for tg in targets:
        IF[tg][:, 3 * K:] = G[:, None] == np.array(WAVES)
        out[tg]["Sig"] = np.cov(IF[tg], rowvar=False) / n
    out["pscore"], out["clipped"] = pscore, clipped
    return out


def cell_weights(G, mask):
    """Wave-size weights over the cells in mask."""
    share = np.array([(G == g).mean() for g, _ in CELLS]) * mask
    return share / share.sum()


def aggregate(o, G, mask):
    """Stacked aggregate over cells: theta, sigma2 and nu2 are weighted sums, S = sqrt(sigma2 nu2).

    c_th and c_S are the coefficients of theta and S on the columns of Sig (delta method, including the
    estimated weights), so se(theta - k S) = sqrt(c' Sig c) with c = c_th - k c_S."""
    K, w = len(CELLS), cell_weights(G, mask)
    s = sum((G == g).mean() * mask[k] for k, (g, _) in enumerate(CELLS))
    r, c = {"w": w}, {}
    for b, q in enumerate(("th", "s2", "v2")):
        r[q] = w @ o[q]
        c[q] = np.zeros(3 * K + 3)
        c[q][b * K:(b + 1) * K] = w
        c[q][3 * K:] = np.bincount(GI, mask * (o[q] - r[q]), minlength=3) / s
    r["S"] = np.sqrt(r["s2"] * r["v2"])
    r["c_th"], r["c_S"] = c["th"], (r["v2"] * c["s2"] + r["s2"] * c["v2"]) / (2 * r["S"])
    r["se"] = np.sqrt(c["th"] @ o["Sig"] @ c["th"])
    r["Sig"] = o["Sig"]
    return r


def se_bound(r, k):
    """Standard error of theta - k S."""
    c = r["c_th"] - k * r["c_S"]
    return np.sqrt(c @ r["Sig"] @ c)


def pretrend_wald(pre):
    """Joint chi2(3) statistic of the three pre-launch event-study estimates."""
    C, th = np.array([r["c_th"] for r in pre]), np.array([r["th"] for r in pre])
    return th @ np.linalg.solve(C @ pre[0]["Sig"] @ C.T, th)


HORIZONS = [-4, -3, -2, 0, 1, 2]
MASK = {e: (EV == e).astype(float) for e in HORIZONS} | {"overall": POST.astype(float)}
fit = fit_cells(X, G, Y, rng, targets=("ATT", "ATE", "ATU"))
es = {k: aggregate(fit["ATT"], G, m) for k, m in MASK.items()}
true_es = {k: (cell_weights(G, m) @ [panel["lift"][G == g, t].mean() for g, t in CELLS]) for k, m in MASK.items()}
es_tab = pd.DataFrame({k: dict(estimate=r["th"], se=r["se"], low=r["th"] - 1.645 * r["se"],
                               high=r["th"] + 1.645 * r["se"], truth=true_es[k]) for k, r in es.items()})
print(es_tab.round(2))
print(f"joint test of the three pre-launch estimates: chi2(3) = "
      f"{pretrend_wald([es[e] for e in (-4, -3, -2)]):.1f}, 10% critical value 6.25")
print(f"propensities clipped at {CLIP}: {fit['clipped']} of {sum(len(v[0]) for v in fit['pscore'].values())}")

# %% [markdown]
# Overall the app seems to add **\$1,540** per cafe and quarter with a 90% interval from \$1,250 to
# \$1,820, comfortably above the running cost. The truth is \$920, and the interval does not come
# close to it. The gap widens with time since launch: \$910 against \$580 in the launch quarter,
# \$2,830 against \$1,610 two quarters later.
#
# The pre-launch estimates are the only warning. They run $-0.66$, $-0.35$, $-0.13$ on the way to
# launch, and the first excludes zero. A joint test of all three gives a chi-squared of 4.7 against
# a 10% critical value of 6.25, so by the usual convention this event study **passes**, and most
# slide decks would say so.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), width_ratios=[1.45, 1], layout="constrained")
ax = axes[0]
h_ = np.array(HORIZONS)
ax.axhline(0, color=INK, lw=0.8)
ax.axhline(COST, color=MUTED, lw=1.2, ls="--")
ax.text(-4.2, COST + 0.08, "running cost", color=MUTED, fontsize=9)
ax.set_xlim(-4.4, 2.4)
ax.axvspan(-1.5, -0.5, color=LIGHT, alpha=0.5, lw=0)
ax.text(-1, 3.45, "base", ha="center", fontsize=9, color=INK)
ax.errorbar(h_, es_tab.loc["estimate", HORIZONS], yerr=1.645 * es_tab.loc["se", HORIZONS].values.astype(float),
            fmt="o", color=BLUE, ms=6, capsize=3, label="event study, 90% interval")
ax.plot(h_, es_tab.loc["truth", HORIZONS], "D", color=RED, ms=6, mfc="none", mew=1.8, label="true effect")
ax.set_xlabel("quarters since the app reached the cafe")
ax.set_ylabel("extra quarterly sales\nper cafe ($ thousand)")
ax.set_title("The event study the CFO saw")
ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.92))
ax = axes[1]
tq = np.arange(T)
ax.plot(tq, payoff(tq, 0.0) - payoff(1, 0.0), "o-", color=PURPLE, lw=2)
ax.set_xticks(tq)
ax.set_xlabel("calendar quarter")
ax.set_ylabel("payoff relative to quarter 1\n($ thousand per sd)")
ax.set_title("The hidden trait's payoff");

# %% [markdown]
# The right panel is what the chart on the left cannot show. The hidden trait's payoff hardly moved
# between quarters 0 and 1 and then climbed. Launched cafes had more of that trait, so their
# untreated sales would have pulled away after launch, right on schedule, with or without the app.
#
# ## C · Where the bias comes from
#
# ### Three inputs
#
# Suppose that parallel trends holds once we condition on both $X$ and $A$. The estimate we *want*
# uses the long regression $g(D, X, A) = E[\Delta Y \mid D, X, A]$; the estimate we *have* uses the
# short one, $g_s(D, X)$. Every target of this kind can also be written as a weighted mean of
# outcomes, $\theta = E[\alpha\,\Delta Y]$, with weights $\alpha$ (the Riesz representer) built
# from the propensity. For the ATT these weights are $1/p$ on adopters and $-e/\{p(1 - e)\}$ on the
# comparison cafes. They too come in a long version, using $\Pr(D = 1 \mid X, A)$, and a short one
# $\alpha_s$. The bias of the short estimate is the covariance between what the two regressions
# disagree about and what the two sets of weights disagree about, and it can be scaled into
#
# $$\theta - \theta_s = \rho\,\sqrt{R^2_Y}\,\sqrt{\frac{1 - R^2_\alpha}{R^2_\alpha}}\;S, \qquad S = \sigma_s\,\nu_s.$$
#
# - $R^2_Y = E(g - g_s)^2 / \sigma_s^2$ is the **outcome side**: the share of the leftover variance
#   of sales changes, $\sigma_s^2 = E(\Delta Y - g_s)^2$, that the hidden trait would explain.
# - $R^2_\alpha = E\alpha_s^2 / E\alpha^2$ is the **treatment side**: how close the short weights
#   come to the long ones. It is 1 when the hidden trait has nothing to do with adoption and falls
#   towards 0 as it takes over.
# - $\rho$ is the correlation between the two disagreements. $|\rho| = 1$ is the worst case.
#
# $S$ is estimable, since $\nu_s^2 = E\alpha_s^2$ and $\sigma_s^2$ involve only what was recorded.
# The three inputs are not. In a simulation we can compute them exactly, and we do so by
# integrating $A$ out on 48 quadrature nodes for 40,000 draws of $X$. The paper computes its inputs
# from 500,000 simulated units, which amounts to the same thing. As a check we also compute the
# bias directly: the gap in the hidden trait between adopters and look-alike cafes, times the
# change in its payoff.

# %%
_x, _w = np.polynomial.hermite_e.hermegauss(48)
NODES, NODE_W = _x, _w / _w.sum()


def oracle(path=OUR_PATH, mu2=MU2, targets=("ATT",), n_x=40_000, seed=7):
    """Population inputs of the bias formula, cell by cell: A integrated out exactly on 48 nodes,
    X averaged over antithetic draws. Uses the true long regression and the true short CEFs."""
    x = np.random.default_rng(seed).normal(size=(n_x // 2, 4))
    x = np.r_[x, -x]
    pg_a, p0_a = zip(*[wave_probs(x, np.full(n_x, a), mu2) for a in NODES])
    P0 = np.array(p0_a).T * NODE_W
    PG = np.moveaxis(np.array(pg_a), 0, 2) * NODE_W                # cafe x wave x node
    M0 = P0.sum(1)
    EA0 = P0 @ NODES / M0
    VA0 = P0 @ NODES**2 / M0 - EA0**2
    rows = []
    for g, t in CELLS:
        P1 = PG[:, g - 2]
        M1 = P1.sum(1)
        EA1 = P1 @ NODES / M1
        VA1 = P1 @ NODES**2 / M1 - EA1**2
        mass = (M1 + M0).mean()                                     # probability of being in the cell
        p, e, q = M1.mean() / mass, M1 / (M1 + M0), P1 / (P1 + P0)  # share, short and long propensity
        dL = payoff(t, x[:, 1], path) - payoff(g - 1, x[:, 1], path)
        gap_y = (dL**2 * (M1 * VA1 + M0 * VA0)).mean() / mass       # E(g - g_s)^2
        tau = effect(t - g, x[:, 0]) * (t >= g)
        for tg in targets:
            wt = {"ATT": M1, "ATU": M0, "ATE": M1 + M0}[tg]
            l1, l0 = {"ATT": (1 / p, 0.0), "ATU": (0.0, 1 / (1 - p)), "ATE": (1.0, 1.0)}[tg]
            a1, a0 = l1 + l0 * (1 - q) / q, -(l0 + l1 * q / (1 - q))      # long Riesz representer
            s1, s0 = l1 + l0 * (1 - e) / e, -(l0 + l1 * e / (1 - e))      # short Riesz representer
            nu2_s = (M1 * s1**2 + M0 * s0**2).mean() / mass
            nu2 = ((P1 * a1**2).sum(1) + (P0 * a0**2).sum(1)).mean() / mass
            c1 = (P1 * (a1 - s1[:, None]) * (NODES - EA1[:, None])).sum(1)
            c0 = (P0 * (a0 - s0[:, None]) * (NODES - EA0[:, None])).sum(1)
            rows.append(dict(target=tg, wave=g, quarter=t, e=t - g, share=M1.mean(),
                             theta=(wt * tau).mean() / wt.mean(), sigma2=gap_y + 2 * SD_EPS**2, nu2_s=nu2_s,
                             nu2=nu2, gap_y=gap_y, cov=((c1 + c0) * dL).mean() / mass,
                             direct=(M1 * dL * (EA1 - EA0)).mean() / M1.mean()))
    return pd.DataFrame(rows)


def stack(orc, mask):
    """Stacked inputs of an aggregate: sigma2, nu2 and the products are weighted sums over cells."""
    w = orc.share.values * mask
    w = w / w.sum()
    s2, nu2_s, nu2, gap_y, cov, th = (w @ orc[c].values for c in ("sigma2", "nu2_s", "nu2", "gap_y", "cov", "theta"))
    R2Y, R2a, rho = gap_y / s2, nu2_s / nu2, cov / np.sqrt(gap_y * (nu2 - nu2_s))
    S = np.sqrt(s2 * nu2_s)
    return dict(theta=th, R2_Y=R2Y, R2_a=R2a, rho=rho, S=S, bias=-rho * np.sqrt(R2Y * (1 - R2a) / R2a) * S)


t_ = time.time()
ORC = oracle(targets=("ATT", "ATE", "ATU"))
att = ORC[ORC.target == "ATT"].reset_index(drop=True)
single = pd.DataFrame([stack(att, np.eye(len(CELLS))[k]) for k in range(len(CELLS))],
                      index=[f"wave {g}, quarter {t}" for g, t in CELLS])
single["direct bias"] = att.direct.values
print(single.round(3).to_string())
print(f"largest gap between the formula and the direct bias: {np.abs(single['bias'] - single['direct bias']).max():.1e}"
      f"  ({time.time() - t_:.0f} s)")

# %% [markdown]
# The formula reproduces the direct bias to machine precision in all twelve cells, as it should: it
# is an identity. What the table adds is a sense of size. The hidden trait explains between 0.1%
# and 5.5% of the leftover variance of sales changes, numbers nobody would find alarming, and its
# $R^2_\alpha$ is about 0.86. Yet $S$ is about 19.5, because quarterly sales are noisy and adopters
# are a minority. A small product times a large scale gives a bias of 1.2 for wave 2 in quarter 4.
# A sample of 5,000 cafes estimates that cell to within a third of a unit, so an influence too weak
# to notice in any variance decomposition is more than three standard errors wide.
#
# The identity concerns population quantities. Does the estimator, with its linear regressions and
# logits, converge to the short parameter the formula describes? One chain of half a million cafes
# answers that.

# %%
big = simulate(np.random.default_rng(RANDOM_SEED + 1), n=500_000)
big_fit = fit_cells(big["X"], big["G"], big["Y"], np.random.default_rng(0))["ATT"]
chk = pd.DataFrame({"half a million cafes": big_fit["th"],
                    "truth + bias formula": single.theta.values + single.bias.values,
                    "se": np.sqrt(np.diag(big_fit["Sig"])[:12])}, index=single.index)
chk["difference in se"] = (chk.iloc[:, 0] - chk.iloc[:, 1]) / chk.se
print(chk.round(3).to_string())
del big, big_fit

# %% [markdown]
# All twelve cells land within 1.3 standard errors of truth plus bias. Least squares and logistic
# regression are slightly misspecified here, since dropping $A$ bends both functions a little, but
# at this sample size the bend does not show. More data would only make the wrong answer more
# precise.
#
# ## D · One dial, three targets
#
# ### From a share of the adoption decision to $R^2_\alpha$
#
# The outcome side is easy to discuss with a finance team: would the hidden trait explain 2% of
# what is left in sales changes, or 10%? The treatment side is not. $R^2_\alpha$ compares second
# moments of weights, and the weights differ by target, so "0.86" for the ATT and "0.86" for the
# ATU describe different amounts of selection.
#
# The paper's device is a latent decision. A cafe adopts when an index crosses zero, and the part
# of the index not explained by $X$ is $\mu A + \sqrt{1 - \mu^2}\,\epsilon$, with $A$ and
# $\epsilon$ standard normal. Then
#
# $$\Pr(D = 1 \mid X, A) = \Phi\!\left(\frac{\Phi^{-1}(p(X)) + \mu A}{\sqrt{1 - \mu^2}}\right),$$
#
# which averages back to $p(X)$ whatever $\mu$ is (the sign of $A$ is a convention). So $\mu^2$ is
# the share of the remaining adoption decision that the hidden trait accounts for, it leaves the
# estimated propensity untouched, and it means the same thing for every target. Given $\mu^2$,
# integrating the long weights over $A$ gives $E\alpha^2$ and hence $R^2_\alpha$ for the ATT, ATE
# or ATU. The probit is an interpretation device. Nothing requires adoption to follow it, and the
# resulting bound is valid as long as the implied $R^2_\alpha$ is no larger than the true one.
#
# First we draw the paper's own illustration, five standard normal covariates with $p(X) =
# \text{logit}^{-1}(-1 + b'X)$ and $b = (0.8, -0.5, 0.3, 0.6, -0.4)$, then apply the same function
# to the propensities estimated in part B.

# %%
A_GRID = np.linspace(-14, 14, 701)


def nu2_dial(z, mu2, target, p=None, grid=A_GRID):
    """E alpha(Z, mu)^2 for cafes with probit index z = Phi^-1(p(X)), A integrated on a wide grid."""
    a_w = np.exp(-grid**2 / 2)
    a_w = a_w / a_w.sum()
    knots = np.linspace(z.min(), z.max(), 150)
    u = (knots[:, None] - np.sqrt(mu2) * grid) / np.sqrt(1 - mu2)
    odds = np.exp(log_ndtr(u) - log_ndtr(-u))
    p = ndtr(z).mean() if p is None else p
    val = {"ATT": odds / p**2, "ATU": 1 / odds / (1 - p) ** 2, "ATE": odds + 1 / odds + 2}[target]
    return np.interp(z, knots, val @ a_w).mean()


def r2_alpha(z, mu2, target):
    return nu2_dial(z, 0.0, target) / nu2_dial(z, mu2, target)


xf = np.random.default_rng(1).normal(size=(200_000, 5))
z_fig = ndtri(expit(-1 + xf @ np.array([0.8, -0.5, 0.3, 0.6, -0.4])))
mu_grid = np.r_[np.linspace(0, 0.44, 23), np.linspace(0.45, 0.495, 10)]
curves = {tg: np.array([r2_alpha(z_fig, m, tg) for m in mu_grid]) for tg in ("ATE", "ATT", "ATU")}
print("paper's example, share treated", ndtr(z_fig).mean().round(3))
print(pd.DataFrame({tg: np.interp([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.45], mu_grid, c) for tg, c in curves.items()},
                   index=pd.Index([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.45], name="mu2")).T.round(2))
print("E alpha^2 for the ATT when A is integrated over (-R, R):")
print(pd.DataFrame({f"mu2 = {m}": [nu2_dial(z_fig, m, "ATT", grid=np.linspace(-R, R, 1401)) for R in (6, 10, 14, 18)]
                    for m in (0.15, 0.40, 0.55)}, index=[f"R = {R}" for R in (6, 10, 14, 18)]).round(1))


def dial_table(fit, target, G, mask, mu2):
    """sqrt((1 - R2_a) / R2_a) for a stacked aggregate at dial mu2, from the estimated propensities."""
    w = cell_weights(G, mask)
    by_wave = {g: [nu2_dial(ndtri(e), m, target, p=e.mean()) for m in (0.0, mu2)]
               for g, (e, d) in fit["pscore"].items()}
    v = np.array([by_wave[g] for g, _ in CELLS])
    return np.sqrt(w @ v[:, 1] / (w @ v[:, 0]) - 1)


mu_small = np.r_[1e-6, np.linspace(0.005, 0.40, 40)]
DAMAGE = {tg: np.array([dial_table(fit, tg, G, MASK["overall"], m) for m in mu_small]) for tg in ("ATE", "ATT", "ATU")}
damage = lambda tg, m: np.interp(m, mu_small, DAMAGE[tg])
agg3 = {tg: aggregate(fit[tg], G, MASK["overall"]) for tg in ("ATT", "ATE", "ATU")}
rows = {}
for tg in ("ATT", "ATE", "ATU"):
    o_ = stack(ORC[ORC.target == tg], MASK["overall"])
    rows[tg] = {"estimate": agg3[tg]["th"], "se": agg3[tg]["se"], "truth": o_["theta"], "S": agg3[tg]["S"],
                "R2_a, dial at 0.15": 1 / (1 + damage(tg, 0.15) ** 2), "R2_a, true": o_["R2_a"],
                "multiplier at 0.15": damage(tg, 0.15), "R2_Y, true": o_["R2_Y"], "rho, true": o_["rho"],
                "bias, true": o_["bias"]}
print(pd.DataFrame(rows).round(3))

# %% [markdown]
# At any dial setting the ATT keeps the most of its $R^2_\alpha$, the ATE less and the ATU least:
# at $\mu^2 = 0.15$ they stand at 0.68, 0.50 and 0.41 in the paper's example, where 31% are
# treated. (We recompute this figure from its description, so we can confirm its construction but
# not compare digits.)
#
# The second table shows a wall. Integrate $A$ over a wider and wider range, and at $\mu^2 = 0.15$
# nothing changes. At 0.40 the answer needs a range of about 14 standard deviations before it
# settles, at a value more than a thousand times larger. At 0.55 it never settles. Once the hidden
# trait supplies more than half of the decision, some cafes are so nearly certain to adopt, or not
# to, that the weights have no finite variance. The dial has a natural end at $\mu^2 = 1/2$, and
# long before it the bounds stop saying anything useful.
#
# For our cafes the last table puts the three targets next to each other. The same hidden trait, at
# the same dial setting of 0.15, multiplies through as 0.41 for adopters, 0.92 for everyone and
# **1.05** for the cafes not yet reached. The reason is in the weights. To say what the app would
# do for an unreached cafe we rely on the few adopters that look like it, each carrying a large
# weight, and a hidden trait that decides who those few are does more damage. Against exact values,
# the calibrated $R^2_\alpha$ is almost right for the ATT (0.858 against 0.856) and somewhat low,
# hence cautious, for the ATE and ATU (0.54 against 0.58, 0.47 against 0.51). The mismatch arises,
# we think, because with three waves the trait is no longer exactly standard normal inside a
# two-group cell.
#
# A remark on the ATU and ATE. The paper develops all three targets for a general setting and uses
# the ATT in its difference-in-differences part. Reading an ATU off a difference-in-differences
# needs more: given $X$ and $A$, the unreached cafes would have to *respond* to the app as adopters
# do. That holds in our simulation by construction, and a real chain would have to argue for it.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
sty = {"ATT": (ORANGE, "-"), "ATE": (INK, "--"), "ATU": (BLUE, "-.")}
lab = {"ATT": "adopters (ATT)", "ATE": "everyone (ATE)", "ATU": "not yet reached (ATU)"}
for tg, (c, ls) in sty.items():
    axes[0].plot(mu_grid, curves[tg], color=c, ls=ls, lw=2, label=lab[tg])
    axes[1].plot(mu_small, DAMAGE[tg] * agg3[tg]["S"] * 0.15, color=c, ls=ls, lw=2, label=lab[tg])
axes[0].axvline(0.5, color=RED, lw=1, ls=":")
axes[0].text(0.492, 0.93, "no finite\nvariance", ha="right", fontsize=9, color=RED, va="top")
axes[0].set_xlabel(r"dial $\mu^2$ (share of the adoption index due to the hidden trait)")
axes[0].set_ylabel(r"treatment-side strength $R^2_\alpha$")
axes[0].set_title("The paper's example")
axes[0].legend(fontsize=9, loc="lower left")
axes[1].axvline(MU2, color=MUTED, lw=1, ls=":")
axes[1].text(MU2 + 0.004, 9.3, "true dial", fontsize=9, color=MUTED)
axes[1].set_ylim(0, 10)
axes[1].set_xlabel(r"dial $\mu^2$")
axes[1].set_ylabel("worst-case bias ($ thousand)")
axes[1].set_title(r"Our cafes, hidden trait with $R^2_Y$ = 2.25%");

# %% [markdown]
# The right panel holds the outcome side at the hidden trait's true 2.25% and turns the dial. At
# the true setting the worst-case bias is about \$1,200 for adopters and \$3,500 for the cafes not
# yet reached. Finance's question about money already spent is a good deal easier to defend than
# the growth team's proposal.
#
# ## E · Averages of cells
#
# ### Stacking
#
# The officer reads one number, the overall effect, and it averages six cells with six different
# biases. Bounding every cell and averaging the bounds is one way to go. The paper's way is to
# treat the average as a single estimate on stacked data: draw a cell $k$ with probability $w_k$,
# then a cafe from that cell. On the stacked population the short variance and the short weights
# satisfy $\sigma^2 = \sum_k w_k \sigma_k^2$ and $\nu^2 = \sum_k w_k \nu_k^2$, the bias formula
# applies unchanged, and the strengths of the aggregate are averages of the cell strengths:
# arithmetic for $R^2_Y$, weighted by $w_k \sigma_k^2$, and harmonic for $R^2_\alpha$, weighted by
# $w_k \nu_{sk}^2$. By Cauchy-Schwarz the stacked scale is never smaller than the averaged one,
#
# $$\sum_k w_k \sigma_k \nu_k \;\le\; \sqrt{\textstyle\sum_k w_k \sigma_k^2}\,\sqrt{\textstyle\sum_k w_k \nu_k^2},$$
#
# with equality when $\sigma_k$ and $\nu_k$ are proportional across cells. So at common strengths,
# stacked bounds are a little wider.
#
# We check both claims in two worlds. The first is our chain. The second gives the hidden trait a
# different path, chosen to come close to the event-study biases that the paper reports ($-1.50$,
# $-2.35$, $-0.91$, 0.07, 0.08, 0.70 from four quarters before launch to two after). With only a
# frequency and a phase to tune, we get near that profile without matching it. Part G uses the same
# path to set our coverage beside theirs.

# %%
paper_es = {-4: -1.50, -3: -2.35, -2: -0.91, 0: 0.07, 1: 0.08, 2: 0.70}
kappa = (att.direct / [np.exp(-0.25**2 / 2) * (payoff(t, 0.0) - payoff(g - 1, 0.0)) for g, t in CELLS]).median()


def es_profile(L):
    """Event-study bias when the hidden payoff follows L over the five quarters (common to all cafes)."""
    b = np.array([kappa * (L[t] - L[g - 1]) for g, t in CELLS])
    return {k: (att.share.values * m) @ b / (att.share.values * m).sum() for k, m in MASK.items()}


grid_path = [(sum((es_profile(np.exp(-0.25**2 / 2) * payoff(tq, 0.0, (om, ph)))[e] - paper_es[e]) ** 2
                  for e in HORIZONS),
              om, ph) for om in np.linspace(0.1, 3.1, 61) for ph in np.linspace(-np.pi, np.pi, 61)]
PAPER_PATH = min(grid_path)[1:]
print(f"hidden trait's push per unit of payoff (kappa): {kappa:.2f};"
      f" path closest to the paper's biases: frequency {PAPER_PATH[0]:.2f}, phase {PAPER_PATH[1]:.2f}")
ORC_PAPER = oracle(PAPER_PATH)
rows = []
for name, orc_ in (("our path", att), ("paper-like path", ORC_PAPER)):
    for k in (-4, 0, 2, "overall"):
        w = orc_.share.values * MASK[k]
        w = w / w.sum()
        st_ = stack(orc_, MASK[k])
        S_k = np.sqrt(orc_.sigma2 * orc_.nu2_s).values
        rows.append(dict(world=name, horizon=k, weighted_bias=w @ orc_.direct.values, stacked_formula=st_["bias"],
                         rho_stacked=st_["rho"], R2Y_stacked=st_["R2_Y"], cellwise_S=w @ S_k, stacked_S=st_["S"],
                         ratio=st_["S"] / (w @ S_k)))
print(pd.DataFrame(rows).set_index(["world", "horizon"]).round(4).to_string())
w = agg3["ATT"]["w"]
print("estimated on the panel: cellwise sum w S =", (w @ np.sqrt(fit["ATT"]["s2"] * fit["ATT"]["v2"])).round(4),
      " stacked S =", agg3["ATT"]["S"].round(4))

# %% [markdown]
# Stacking reproduces the weighted bias in every row, to all printed digits. The price in width is
# negligible: nothing visible on our path and 0.5% under the paper-like path, because the cells
# have nearly the same variance and nearly the same propensities.
#
# The rows for the paper-like path hold a second lesson. There the overall bias is 0.20 while the
# stacked $R^2_Y$ is 0.29, far more than on our path. What keeps the bias small is a stacked $\rho$
# of $-0.04$: the hidden payoff rises for some waves and falls for others, and the errors cancel in
# the average. A worst case with $|\rho| = 1$ assumes that nothing cancels.
#
# ## F · How much would it take?
#
# ### Something to compare the dial with
#
# A dial setting of 8% means nothing until we know what 8% buys. The recorded traits can tell us.
# Hide each in turn, as if the chain had never collected it, and ask three things: what share of
# the adoption index it accounted for beyond the others, what share of leftover sales variance it
# explained, and how far the estimate actually moved. The last column compares that movement with
# the worst case at the trait's own strengths, which gives a feel for realistic values of $|\rho|$.
#
# The **robustness value** is the setting at which the conclusion flips when both dials move
# together, $\mu^2 = R^2_Y$, with $|\rho| = 1$ (after Cinelli & Hazlett 2020). We compute it for
# two conclusions: "the app does something" (the lower bound reaches zero) and "the app covers its
# cost" (it reaches 1.2). Each comes with and without sampling error, using a one-sided 90%
# confidence bound for the endpoint.

# %%
def fit_without(j, target="ATT"):
    return fit_cells(np.delete(X, j, axis=1), G, Y, np.random.default_rng(RANDOM_SEED), targets=(target,))


full = aggregate(fit_cells(X, G, Y, np.random.default_rng(RANDOM_SEED))["ATT"], G, MASK["overall"])
bench = {}
for j, name in enumerate(TRAITS):
    fj = fit_without(j)
    aj = aggregate(fj["ATT"], G, MASK["overall"])
    share = []
    for g in WAVES:
        keep = (G == g) | (G == 0)
        z = ndtri(fit["pscore"][g][0])
        Xo = np.c_[np.ones(keep.sum()), np.delete(X[keep], j, axis=1)]
        v = (z - Xo @ np.linalg.lstsq(Xo, z, rcond=None)[0]).var()
        share.append(v / (1 + v))
    mu2_j, r2y_j = np.mean(share), max(1 - full["s2"] / aj["s2"], 0.0)
    worst = np.sqrt(r2y_j) * dial_table(fj, "ATT", G, MASK["overall"], mu2_j) * aj["S"]
    bench[name] = {"mu2": mu2_j, "R2_Y": r2y_j, "worst-case shift": worst, "actual shift": aj["th"] - full["th"],
                   "implied |rho|": abs(aj["th"] - full["th"]) / worst}
o_ = stack(att, MASK["overall"])
bench["(hidden trait)"] = {"mu2": MU2, "R2_Y": o_["R2_Y"],
                           "worst-case shift": np.sqrt(o_["R2_Y"]) * damage("ATT", MU2) * full["S"],
                           "actual shift": o_["bias"], "implied |rho|": abs(o_["rho"])}
bench = pd.DataFrame(bench).T
print(bench.round(3))
Z90 = 1.2816


def lower(a, tg, mu2, r2y, rho=1.0, ci=False):
    """Lower endpoint of the sensitivity interval, or its one-sided 90% confidence bound."""
    k = rho * np.sqrt(r2y) * damage(tg, mu2)
    return a["th"] - k * a["S"] - (Z90 * se_bound(a, k) if ci else 0.0)


def robustness(a, tg, level, ci):
    """Common setting mu2 = R2_Y at which the lower endpoint (or its confidence bound) reaches level."""
    f = lambda m: lower(a, tg, m, m, ci=ci) - level
    return brentq(f, 1e-6, 0.4) if f(1e-6) > 0 else 0.0


rv = pd.DataFrame({tg: {"estimate": agg3[tg]["th"], "se": agg3[tg]["se"],
                        "zero, point": robustness(agg3[tg], tg, 0, False),
                        "zero, 90% bound": robustness(agg3[tg], tg, 0, True),
                        "running cost, point": robustness(agg3[tg], tg, COST, False),
                        "running cost, 90% bound": robustness(agg3[tg], tg, COST, True)} for tg in agg3})
print("robustness values (mu2 = R2_Y, |rho| = 1)")
print(rv.round(3))
a_ = agg3["ATT"]
print(f"at the true dials, |rho| = 1: lower endpoint {lower(a_, 'ATT', MU2, o_['R2_Y']):.2f}, 90% bound"
      f" {lower(a_, 'ATT', MU2, o_['R2_Y'], ci=True):.2f};"
      f" with the true |rho|: {lower(a_, 'ATT', MU2, o_['R2_Y'], abs(o_['rho'])):.2f}"
      f"  (truth {o_['theta']:.2f})")
print(f"same dials for the cafes not yet reached: lower endpoint {lower(agg3['ATU'], 'ATU', MU2, o_['R2_Y']):.2f}")

# %% [markdown]
# Here is the officer's number. To wipe out the effect on adopters, a hidden trait would have to
# account for **8.1%** of the adoption decision *and* 8.1% of the leftover variance in sales
# changes, working entirely in one direction, or 7.0% once sampling error is allowed for. The
# strongest recorded trait, young customers, manages 7.5% and 3.6%. Hiding it would have moved the
# estimate by 0.67 at most a worst case of 0.88. So "it is all neighbourhoods" needs an unrecorded
# trait clearly stronger than anything the chain thought worth recording.
#
# The same table takes away most of the comfort. For the conclusion that matters to the budget,
# that the app earns its \$1,200, a trait at **1.9%** on both sides is enough, and 0.7% after
# sampling error. Footfall and rival cafes are both stronger than that. For the cafes not yet
# reached the effect itself dissolves at 3.1%, and covering the cost cannot be established even
# with no hidden trait at all once sampling error is counted (the 90% bound is already below 1.2).
#
# Now we may look at the answer sheet. The real hidden trait has a dial of 15%, larger than any
# recorded trait, and an $R^2_Y$ of 2.2%. At those settings the worst-case lower endpoint for
# adopters is 0.34, above zero, with a 90% bound of 0.12. With the true $|\rho|$ of 0.56 it is
# 0.86, close to the truth of 0.92, and the remaining 0.06 is this panel's sampling error. For the
# cafes not yet reached the worst case is $-2.09$.
#
# The $|\rho|$ column is worth a second look. The recorded traits imply 0.47 to 0.76, and the
# hidden one 0.56. None is near 1. For the ATT there is a structural reason: every adopter gets the
# same weight $1/p$ in the long and the short version, so the two sets of weights disagree only
# about comparison cafes, while the regressions disagree about everyone. The worst case is a bound
# worth having, and a poor guess at what is likely.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True, layout="constrained")
gx, gy = np.linspace(0.0005, 0.25, 120), np.linspace(0.0, 0.12, 100)
for ax, tg in zip(axes, ("ATT", "ATU")):
    surf = agg3[tg]["th"] - np.sqrt(gy)[:, None] * damage(tg, gx)[None] * agg3[tg]["S"]
    ax.contourf(100 * gx, 100 * gy, surf, levels=[-99, 0, COST, 99], colors=["#f3c9cf", "#fbe6d3", "#d5efe4"])
    cs = ax.contour(100 * gx, 100 * gy, surf, levels=[-2, -1], colors=[MUTED], linewidths=0.8, linestyles="-")
    ax.clabel(cs, fmt="%.1f", fontsize=8)
    ax.contour(100 * gx, 100 * gy, surf, levels=[0], colors=[RED], linewidths=2.2)
    ax.contour(100 * gx, 100 * gy, surf, levels=[COST], colors=[ORANGE], linewidths=2.2, linestyles="--")
    for name, b in bench.iterrows():
        hid = name.startswith("(")
        ax.plot(100 * b.mu2, 100 * b.R2_Y, "*" if hid else "o", color=PURPLE if hid else INK, ms=14 if hid else 6)
        ax.annotate("the real hidden trait" if hid else name, (100 * b.mu2, 100 * b.R2_Y),
                    xytext=(-34, -17) if hid else (6, 5),
                    textcoords="offset points", fontsize=9, color=PURPLE if hid else INK)
    ax.set_xlabel(r"dial $\mu^2$: % of the adoption index due to a hidden trait")
    ax.set_title(f"{lab[tg]}: estimate {agg3[tg]['th']:.2f}")
    ax.set_xlim(0, 25)
axes[0].set_ylabel(r"$R^2_Y$: % of leftover sales-change variance")
axes[0].text(24.5, 11.4, "beyond the red line: could be zero\nbetween: positive, may not cover its cost\n"
             "before the dashed line: covers its cost",
             ha="right", va="top", fontsize=8.5, bbox=dict(fc="white", ec=LIGHT, alpha=0.9));

# %% [markdown]
# The chart puts everything on one page. To the left of the dashed line the app covers its cost
# even in the worst case. Between the lines it does something but may not pay. Beyond the red line
# the effect could be zero. For adopters, three of the four recorded traits and the star sit
# between the lines; only manager tenure is too weak to threaten the running cost. For the cafes
# not yet reached the red line moves towards the origin, young customers and the star fall beyond
# it, and a trait like footfall sits almost on it.
#
# ## G · Do the bounds hold up?
#
# ### Four thousand chains
#
# One panel cannot tell a good interval from a lucky one. The paper simulates 2,000 panels, feeds
# the bounds the true $R^2_Y$, $R^2_\alpha$ and $|\rho|$, and counts how often one-sided bounds
# cover. With the true inputs one end of the sensitivity interval, $\hat\theta_s \pm |\rho|
# \sqrt{R^2_Y (1 - R^2_\alpha)/R^2_\alpha}\,\hat S$, is centred exactly on the truth. Its
# confidence bound should then cover 90% of the time, on the side the bias attacks, and nearly
# always on the other. The endpoint has its own sampling error, from $\hat\theta_s$ and from $\hat
# S$, and the influence functions carry both.
#
# We do the same with 2,000 panels on our path, for the ATT and the ATU, and 2,000 on the
# paper-like path for the ATT. In the tables, `std` is the usual bound that ignores hidden traits,
# `sens` uses the true inputs, and `worst` replaces $|\rho|$ by 1; `lo` and `hi` are the lower and
# upper bounds.

# %%
PHI = lambda z: np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)


def push(fit):
    """Mean gap in the hidden trait between adopters and look-alike non-adopters, per unit of mu."""
    return np.array([(PHI(ndtri(e)) / (e * (1 - e)))[d == 1].mean() for e, d in (fit["pscore"][g] for g in WAVES)])


def study(orcs, path, reps, seed, mu2=MU2, keys=tuple(MASK)):
    """Coverage of one-sided 90% bounds, standard and sensitivity-adjusted, plus the cell data for part I."""
    inputs = {(tg, k): stack(orcs[orcs.target == tg], MASK[k]) for tg in orcs.target.unique() for k in keys}
    r_ = np.random.default_rng(seed)
    rows, cells = [], []
    for _ in range(reps):
        s = simulate(r_, path=path, mu2=mu2)
        f = fit_cells(s["X"], s["G"], s["Y"], r_, targets=tuple(orcs.target.unique()))
        cells.append((f["ATT"]["th"], f["ATT"]["Sig"][:12, :12], push(f), cell_weights(s["G"], MASK["overall"])))
        V3 = {}
        for (tg, k), o in inputs.items():
            a = aggregate(f[tg], s["G"], MASK[k])
            if tg == "ATT" and k in (-4, -3, -2):
                V3[k] = a
            row = dict(target=tg, horizon=k, est=a["th"], se=a["se"], truth=o["theta"], S=a["S"])
            c = np.sqrt(o["R2_Y"] * (1 - o["R2_a"]) / o["R2_a"])
            for tag, rho in (("std", 0.0), ("sens", abs(o["rho"])), ("worst", 1.0)):
                for side, sg in (("lo", -1), ("hi", 1)):
                    b = a["th"] + sg * rho * c * a["S"]
                    row[f"{tag}_{side}"] = sg * (b + sg * Z90 * se_bound(a, -sg * rho * c) - o["theta"]) > 0
            rows.append(row)
        if len(V3) == 3:
            wald = pretrend_wald([V3[k] for k in (-4, -3, -2)])
            for row in rows[-len(inputs):]:
                row["wald"] = wald
    return pd.DataFrame(rows), cells


def coverage_table(d):
    g_ = d.groupby(["target", "horizon"], sort=False)
    out = pd.DataFrame({"truth": g_.truth.mean(), "bias": g_.est.mean() - g_.truth.mean(),
                        "sd": g_.est.std(), "se": g_.se.mean()})
    for c in ("std_lo", "std_hi", "sens_lo", "sens_hi", "worst_lo", "worst_hi"):
        out[c] = g_[c].mean()
    return out


REPS = 2000
t_ = time.time()
mc_ours, cells_ours = study(ORC[ORC.target != "ATE"], OUR_PATH, REPS, RANDOM_SEED + 10)
mc_paper, cells_paper = study(ORC_PAPER, PAPER_PATH, REPS, RANDOM_SEED + 11)
print(f"{REPS} panels of 5,000 cafes per world, {time.time() - t_:.0f} s; undefined S estimates:"
      f" {int(mc_ours.S.isna().sum() + mc_paper.S.isna().sum())}")
cov_ours, cov_paper = coverage_table(mc_ours), coverage_table(mc_paper)
print("our path")
print(cov_ours.round(3).to_string())
print("paper-like path")
print(cov_paper.round(3).to_string())
print(f"Monte Carlo se of a coverage of 0.90: {np.sqrt(0.09 / REPS):.4f}, of 0.50: {np.sqrt(0.25 / REPS):.4f}")

# %% [markdown]
# Read the column on the side the bias attacks: the upper bound before launch, where the bias is
# negative, and the lower bound after it. On our path the **standard** bounds cover 18 to 49% of
# the time before launch and 1 to 13% after it, and **0.5%** for the overall effect. The
# **sensitivity** bounds cover 88.5 to 91.2% in all fourteen ATT and ATU rows. The Monte Carlo
# standard error at 0.90 is 0.7 points, so this is about as good as a 90% bound can look.
#
# Beside the paper's Table 5: it reports standard coverage of 0 to 2% before launch and 18 to 84%
# after, and sensitivity coverage between 88.7 and 93.9% on the side that binds. On our paper-like
# path the standard bounds cover 0 to 32% before launch and 47 to 84% after, the sensitivity bounds
# 88.5 to 90.4%. The second half of the claim replicates. The first half has the same shape and
# different numbers, for a reason we can name: our two-parameter sine gives a bias of $-0.35$ two
# quarters before launch where the paper has $-0.91$, and 0.20 two quarters after it where the
# paper has 0.70. Coverage of a biased bound depends on little else.
#
# The `worst` columns, with $|\rho| = 1$, cover at least 99.8% of the time. That is what an analyst
# without an answer sheet would report, and it is conservative by construction.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for ax, tab, title in zip(axes, (cov_ours.loc["ATT"], cov_paper.loc["ATT"]), ("Our path", "Paper-like path")):
    bad = np.where(tab.bias > 0, "lo", "hi")
    xs = np.arange(len(tab))
    for tag, c, mk, lb in (("std", BLUE, "o", "standard"), ("sens", ORANGE, "s", "sensitivity, true inputs"),
                           ("worst", MUTED, "^", r"sensitivity, $|\rho|$ = 1")):
        ax.plot(xs, [tab[f"{tag}_{b}"].iloc[i] for i, b in enumerate(bad)], mk, color=c, ms=8, label=lb)
    ax.axhline(0.9, color=RED, lw=1, ls="--")
    ax.set_xticks(xs, [str(k) for k in tab.index])
    ax.set_xlabel("quarters since launch")
    ax.set_title(title)
axes[0].set_ylabel("coverage on the side\nthe bias attacks")
axes[0].text(2.6, 0.84, "nominal 0.90", color=RED, fontsize=9)
axes[0].legend(fontsize=9, loc="center right", bbox_to_anchor=(1.0, 0.55));

# %% [markdown]
# The orange squares sit on the nominal line whatever the bias does. They were given the true
# strengths, though, and nobody has those. In practice someone has to choose the dial. The one
# place in the data that has seen the hidden trait at work, with the app not yet there to confuse
# matters, is the pre-launch quarters.
#
# ## H · What the pre-launch quarters say
#
# ### Reading the dial backwards
#
# Before launch the true effect is zero, so any pre-launch estimate is bias plus noise. Turning the
# bias formula around, a violation $v$ needs $\sqrt{R^2_Y}\sqrt{(1 - R^2_\alpha)/R^2_\alpha} \ge v
# / S$. That is a curve of dial settings and not a point: a strong pull on adoption with a weak
# pull on sales looks the same as the reverse. To say anything about the post-launch quarters we
# must further assume that whatever was hidden before launch keeps working at the same strength
# afterwards. In spirit this is the relative-magnitude restriction of Rambachan & Roth (2023), who
# bound post-launch violations of parallel trends by a multiple of the largest pre-launch one.
#
# We compute the implied strengths, carry them forward, and then ask when the logic fails. The bias
# is proportional to the *change* in the hidden payoff since the base quarter, so everything
# depends on the payoff's path. We try three: ours, a **late surge** that stays quiet until quarter
# 4, and an **early storm** that is over by quarter 2.

# %%
o_all = mc_ours[(mc_ours.target == "ATT") & (mc_ours.horizon == "overall")]
passed = o_all.wald < 6.25
print(f"pre-trend test at 10%: passes in {passed.mean():.1%} of panels in our world,"
      f" {(mc_paper[mc_paper.horizon == 'overall'].wald < 6.25).mean():.1%} under the paper-like path")
print(f"mean overall estimate when it passes {o_all.est[passed].mean():.2f},"
      f" when it fails {o_all.est[~passed].mean():.2f}"
      f" (truth {o_all.truth.iloc[0]:.2f})")
pre_worst = max((-4, -3, -2), key=lambda k: abs(es[k]["th"]))
v_pre = abs(es[pre_worst]["th"])
prod = v_pre / es[pre_worst]["S"]
print(f"largest pre-launch violation: {v_pre:.2f} at {pre_worst} quarters;"
      f" product sqrt(R2_Y) x multiplier it needs: {prod:.4f}")
for m in (0.05, 0.10, 0.15, 0.20):
    print(f"   dial {m:.2f}: R2_Y at least {(prod / damage('ATT', m)) ** 2:.4f}")
print(f"carried forward unchanged: overall effect at least"
      f" {es['overall']['th'] - v_pre * es['overall']['S'] / es[pre_worst]['S']:.2f};"
      f" multiple of it that reaches the running cost {(es['overall']['th'] - COST) / v_pre:.2f},"
      f" zero {es['overall']['th'] / v_pre:.2f}")
scen = {"our path": np.exp(-0.25**2 / 2) * payoff(tq, 0.0),
        "late surge": np.array([0.0, 0.1, 0.0, 0.1, 2.0]), "early storm": np.array([2.0, 0.6, 0.0, 0.0, 0.0])}
prof = {k: es_profile(L) for k, L in scen.items()}
pt_tab = pd.DataFrame(prof).T
pt_tab["max pre"] = pt_tab[[-4, -3, -2]].abs().max(axis=1)
pt_tab["overall / max pre"] = pt_tab["overall"] / pt_tab["max pre"]
print(pt_tab.round(2).to_string())

# %% [markdown]
# The pre-test is no help. In our world it passes 36% of the time, and the panels that pass are no
# better than the ones that fail: their mean estimate is 1.62 against 1.59, for a truth of 0.92.
# Roth (2022) warns about exactly this. A pre-test with modest power filters on noise and leaves
# the bias where it was.
#
# The size of the violation says more than the verdict of the test. The largest one here, 0.66,
# requires an $R^2_Y$ of at least 2.5% if the dial is at 0.05 and 0.7% if it is at 0.15, the same
# order as the recorded traits and the true value. Carried forward unchanged, it leaves an overall
# effect of at least **0.88**, by luck very near the truth. Break-even fails if the post-launch
# bias is just half as large as the largest pre-launch violation, whereas it would take 2.3 times
# that violation to erase the effect.
#
# Is "unchanged" a fair assumption? The table says it depends on a path we cannot see. On our path
# the overall bias is 1.1 times the largest pre-launch violation, so carrying forward is about
# right. After an early storm it is far too pessimistic, with the sign wrong as well. The late
# surge is the dangerous one. Its pre-trends are flat to within 0.07, a pre-test has almost nothing
# to find, and the overall bias is the same **0.70** as ours, almost ten times the violation.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
for (k, L), c, mk in zip(scen.items(), (ORANGE, RED, BLUE), "osD"):
    axes[0].plot(tq, L - L[1], mk + "-", color=c, lw=2, label=k)
    axes[1].plot(HORIZONS, [prof[k][e] for e in HORIZONS], mk + "-", color=c, lw=2, label=k)
axes[0].set_xticks(tq)
axes[0].set_xlabel("calendar quarter")
axes[0].set_ylabel("hidden payoff relative to quarter 1")
axes[0].legend(fontsize=9)
axes[0].set_title("Three hidden payoffs")
axes[1].axhline(0, color=INK, lw=0.8)
axes[1].axvspan(-1.5, -0.5, color=LIGHT, alpha=0.5, lw=0)
axes[1].set_xlabel("quarters since launch")
axes[1].set_ylabel("event-study bias ($ thousand)")
axes[1].set_title("What each does to the event study");

# %% [markdown]
# On the right, the red and orange lines nearly coincide after launch and have nothing in common
# before it. A clean pre-trend shows that the hidden payoff was not moving *then*.
#
# ## I · Can a model do better than the worst case?
#
# ### What a Bayesian version can add
#
# A bound treats every setting inside the dial as equally possible. The officer would rather hear a
# probability, and to give one we need a model of the bias. We use the twelve cell estimates as
# data. They are averages over hundreds of cafes, so a normal likelihood with the cafe-clustered
# covariance $V$ from part B is accurate,
#
# $$\hat\theta \sim \text{MvNormal}(\theta + b,\; V), \qquad \theta_{gt} = 0 \text{ before launch},$$
#
# and after launch $\theta_{gt} = \lambda + \gamma\,e + \text{cell deviation}$, with $\lambda \sim
# N(0, 2)$, $\gamma \sim N(0, 1)$ and deviations of scale HalfNormal(0.3): effects of a few
# thousand dollars in either direction, roughly linear in time since launch, not identical across
# waves. The models differ only in the bias $b$.
#
# 1. **No hidden trait.** $b = 0$, the event study taken at face value.
# 2. **Independent cells.** The dials with priors: $\mu^2 = 0.5 \cdot \text{Beta}(2, 6)$, mean 12.5% and always below
#    the wall at one half; $R^2_Y \sim \text{Beta}(1.5, 48)$, mean 3%, in line with the recorded traits in part F; and
#    a $\rho_k \sim U(-1, 1)$ for each cell, since nobody told us the direction. Pre-launch cells inform the shared strengths.
# 3. **One dial.** The same priors with a single $\rho$ for all post-launch cells, and no use of the pre-launch
#    cells.
# 4. **Shared path.** A mechanism instead of strengths. The hidden trait has one payoff path $P_t = \mu L_t$, common to all
#    cafes, and the quasi-Gaussian device gives the bias in closed form,
#    $$b_{gt} = c_g\,(P_t - P_{g-1}), \qquad c_g = E\left[\frac{\phi(\Phi^{-1}(e(X)))}{e(X)\{1 - e(X)\}}\,\Big|\,D = 1\right],$$
#    where $\mu c_g$ is the mean gap in $A$ between adopters and look-alike cafes. $P_t$ is a random walk with steps of
#    scale HalfNormal(0.5). A variant gives each quarter an independent payoff, with **no drift**.
#
# Model 4 has a feature that comes from the staggering. Wave 4 is still waiting in quarters 0 to 3.
# Its pre-launch cells compare quarters 0, 1 and 2 with quarter 3, and those are the quarters in
# which waves 2 and 3 have already launched. If the path is shared, the late wave's pre-trend shows
# how large the hidden payoff's change was during the early waves' treatment. Only quarter 4 has no
# such witness.
#
# Before fitting, we look at what each prior says about the overall effect and the overall bias.

# %%
o_ = fit["ATT"]
y_obs, V_obs = o_["th"], o_["Sig"][:12, :12]
W_ALL = agg3["ATT"]["w"]
NU, SIGMA, PUSH = np.sqrt(o_["v2"]), np.sqrt(o_["s2"]), push(fit)
CELL_NAMES = [f"w{g} q{t}" for g, t in CELLS]
N_M = 200
M_GRID = np.linspace(0, 0.5, N_M + 1)[:-1]                 # dial grid for interpolation inside the model
MULT = np.array([[np.sqrt(nu2_dial(ndtri(e), m, "ATT", p=e.mean()) / nu2_dial(ndtri(e), 0.0, "ATT", p=e.mean()) - 1)
                  if m > 0 else 0.0 for m in M_GRID] for e, d in (fit["pscore"][g] for g in WAVES)])
SLOPE = np.where(M_GRID > 0, MULT / np.sqrt(np.maximum(M_GRID, 1e-12)), np.nan)
SLOPE[:, 0] = SLOPE[:, 1]                                  # multiplier / mu is smooth and finite at zero


def multiplier(mu2):
    """sqrt((1 - R2_a) / R2_a) per wave as a function of the dial, by linear interpolation of multiplier / mu."""
    pos = mu2 / 0.5 * N_M
    i = pt.clip(pt.floor(pos), 0, N_M - 2).astype("int64")
    s = pt.as_tensor(SLOPE)
    return pt.sqrt(mu2) * (s[:, i] + (pos - i) * (s[:, i + 1] - s[:, i]))


def did_model(kind, dial=(2.0, 6.0), walk=True):
    """Twelve event-study cells: observed = effect + bias + sampling noise with the known covariance."""
    with pm.Model(coords={"cell": CELL_NAMES, "quarter": np.arange(T), "post": np.array(CELL_NAMES)[POST]}) as m:
        level, growth = pm.Normal("level", 0.0, 2.0), pm.Normal("growth", 0.0, 1.0)
        sd_dev = pm.HalfNormal("sd_dev", 0.3)
        dev = pm.Normal("dev", 0.0, 1.0, dims="post")
        eff = level + growth * EV[POST] + sd_dev * dev
        full_ = pt.set_subtensor(pt.zeros(len(CELLS))[np.flatnonzero(POST)], eff)
        theta = pm.Deterministic("theta", full_, dims="cell")
        if kind == "none":
            bias = pt.zeros(len(CELLS))
        elif kind == "path":
            step = pm.HalfNormal("step", 0.5)
            z = pm.Normal("z", 0.0, 1.0, dims="quarter")
            P = step * (pt.cumsum(z) if walk else np.sqrt(2) * z)
            P = pm.Deterministic("path", P - P[1], dims="quarter")
            bias = PUSH[GI] * (P[[t for _, t in CELLS]] - P[GI + 1])
        else:
            mu2 = pm.Deterministic("mu2", 0.5 * pm.Beta("mu2_raw", *dial))
            r2y = pm.Beta("r2y", 1.5, 48.0)
            rho = pm.Uniform("rho", -1.0, 1.0, dims="cell") if kind == "independent" else pm.Uniform("rho", -1.0, 1.0)
            bias = rho * pt.sqrt(r2y) * multiplier(mu2)[GI] * SIGMA * NU
            if kind == "one dial":
                bias = bias * POST                          # silent about the pre-launch cells
        bias = pm.Deterministic("bias", bias, dims="cell")
        pm.Deterministic("overall", pt.dot(W_ALL, theta))
        pm.Deterministic("overall_bias", pt.dot(W_ALL, bias))
        keep = np.flatnonzero(POST) if kind == "one dial" else np.arange(len(CELLS))
        pm.MvNormal("y", mu=(theta + bias)[keep], chol=np.linalg.cholesky(V_obs[np.ix_(keep, keep)]),
                    observed=y_obs[keep])
    return m


models = {"no hidden trait": did_model("none"), "independent cells": did_model("independent"),
          "one dial": did_model("one dial"), "shared path": did_model("path"),
          "shared path, no drift": did_model("path", walk=False)}
q3 = lambda v: np.quantile(v, [0.05, 0.5, 0.95]).round(2)
for name in list(models)[1:]:
    with models[name]:
        pr = pm.sample_prior_predictive(2000, random_seed=RANDOM_SEED)
    print(f"{name:22s} prior 5/50/95%: overall effect {q3(pr.prior['overall'].values)},"
          f" overall bias {q3(pr.prior['overall_bias'].values)}")

# %% [markdown]
# All priors leave the effect free over a range of about $\pm 3.5$. The bias priors are where they
# part. One dial and the shared path allow an overall bias of about $\pm 1.1$ to $\pm 1.5$ (5% to
# 95%). Independent cells, built from exactly the same priors on the dials, allow only $\pm 0.5$:
# six independent signs mostly cancel in the average. Nobody chose that. It slipped in with an
# innocent-looking `dims="cell"`.

# %%
idatas, rows = {}, {}
for name, m in models.items():
    with m:
        idata = pm.sample(draws=4000, tune=800, random_seed=RANDOM_SEED, progressbar=False, target_accept=0.97)
        pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=RANDOM_SEED, progressbar=False)
    summ = az.summary(idata, var_names=[v.name for v in m.free_RVs], round_to=4)
    print(f"{name:22s} tuning {idata.posterior.attrs.get('tuning_steps')}, divergences"
          f" {int(idata.sample_stats['diverging'].sum())}, max r_hat {summ['r_hat'].max():.3f},"
          f" min bulk ESS {summ['ess_bulk'].min():.0f}")
    ov, ob = idata.posterior["overall"].values.ravel(), idata.posterior["overall_bias"].values.ravel()
    keep = np.flatnonzero(POST) if name == "one dial" else np.arange(len(CELLS))
    Vi = np.linalg.inv(V_obs[np.ix_(keep, keep)])
    mu_ = (idata.posterior["theta"] + idata.posterior["bias"]).values.reshape(-1, len(CELLS))[:, keep]
    yr = idata.posterior_predictive["y"].values.reshape(-1, len(keep))
    chi = lambda r: np.einsum("si,ij,sj->s", r, Vi, r)
    rows[name] = {"mean": ov.mean(), "5%": np.quantile(ov, 0.05), "95%": np.quantile(ov, 0.95),
                  "P(>0)": (ov > 0).mean(), "P(>cost)": (ov > COST).mean(), "bias mean": ob.mean(), "bias sd": ob.std(),
                  "ppc p": (chi(yr - mu_) > chi(y_obs[keep] - mu_)).mean()}
    idatas[name] = idata
print(pd.DataFrame(rows).T.round(3).to_string())
print(f"truth: overall effect {stack(att, MASK['overall'])['theta']:.2f},"
      f" overall bias {stack(att, MASK['overall'])['bias']:.2f}")
for v in ("mu2", "r2y", "rho"):
    with models["one dial"]:
        pr = pm.sample_prior_predictive(4000, random_seed=1)
    print(f"one dial, {v}: prior mean {pr.prior[v].values.mean():.3f},"
          f" posterior mean {idatas['one dial'].posterior[v].values.mean():.3f}")

# %% [markdown]
# Sampling is clean for all five: no divergences, $\hat R$ below 1.01, bulk ESS above 1,000.
#
# **No hidden trait** is certain that the app covers its cost (0.99) and wrong, and its posterior
# predictive check catches a hint of it: only 4% of replicated data sets fit as badly as the real
# one, because the model insists on flat pre-trends.
#
# **Independent cells** is the first false start. It has all the right ingredients, a dial, an
# outcome strength and an agnostic direction, and it returns 1.56 with a 90% interval from 1.19 to
# 1.93. The truth of 0.92 is outside, and the model puts 0.95 on covering the cost. Its posterior
# predictive check looks perfect. The symmetric prior on direction means that the interval can
# widen and never shift, and independence across cells keeps it from widening much.
#
# **One dial** repairs the width and shows the second problem. The interval now runs from about 0.3
# to 2.6, covers the truth, and is centred on the biased estimate. The last three lines say why:
# the posterior means of $\mu^2$, $R^2_Y$ and $\rho$ barely differ from their prior means. Without
# the pre-launch cells the data are silent about the dial, and "P = 0.70 that it covers its cost"
# is a statement about our prior.
#
# **Shared path** is the first model to move. The overall effect drops to **1.15** (about 0.7 to
# 1.6), the probability of covering the cost falls to about **0.44**, and the learned overall bias
# is about 0.4 against a true 0.68. Without drift the numbers are 1.25 and 0.58.
#
# If the prior decides, the officer should see how. For the one-dial model that takes no refitting:
# we subtract prior draws of the bias from the estimate's sampling distribution, for a range of
# prior means and three attitudes to direction.

# %%
r_ = np.random.default_rng(RANDOM_SEED + 5)
nd = 40_000
base = a_["th"] + a_["se"] * r_.normal(size=nd)
r2y_d = r_.beta(1.5, 48.0, nd)
means = np.array([0.005, 0.02, 0.04, 0.06, 0.08, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25])
curve = {}
for direction, rho_d in (("either way", r_.uniform(-1, 1, nd)), ("upward only", r_.uniform(0, 1, nd)),
                         ("upward, worst case", np.ones(nd))):
    P_ = []
    for mean in means:
        m_d = 0.5 * r_.beta(8 * mean / 0.5, 8 * (1 - mean / 0.5), nd)
        b_ = rho_d * np.sqrt(r2y_d) * damage("ATT", np.minimum(m_d, 0.4)) * a_["S"]
        P_.append([((base - b_) > 0).mean(), ((base - b_) > COST).mean(), (base - b_).mean()])
    curve[direction] = np.array(P_)
print(pd.concat({k: pd.DataFrame(v, index=pd.Index(means, name="prior mean of dial"),
                                 columns=["P(>0)", "P(>cost)", "mean"])
                 for k, v in curve.items()}, axis=1).round(2).to_string())
fig, ax = plt.subplots(figsize=(8.5, 3.9))
for (k, v), c, ls in zip(curve.items(), (BLUE, ORANGE, RED), ("-", "--", "-.")):
    ax.plot(100 * means, v[:, 1], color=c, ls=ls, lw=2.2, label=f"covers its cost, {k}")
    ax.plot(100 * means, v[:, 0], color=c, ls=ls, lw=1.0, alpha=0.7)
ax.text(24.8, 1.01, "thin lines: P(effect > 0)", ha="right", fontsize=9, color=INK)
ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
ax.set_ylim(0, 1.07)
ax.set_xlabel(r"prior mean of the dial $\mu^2$ (%)")
ax.set_ylabel("posterior probability")
ax.legend(fontsize=9, loc="lower left")
ax.set_title("The data do not move the dial, so the prior decides");

# %% [markdown]
# At a prior mean of 12.5% for the dial, "covers its cost" has probability 0.70 if the bias could
# go either way, 0.39 if we take the hint from the pre-trends that it goes upward, and 0.09 if it
# goes upward at full worst-case strength. One data set, one likelihood, and the answer runs from
# "probably" to "almost surely not". By contrast the thin lines, the probability of any effect at
# all, stay above 0.9 at that setting for the first two attitudes, and only the worst case brings
# them down, to 0.76. The claim that the app works survives reasonable disagreement about hidden
# selection. The claim that it pays does not.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), width_ratios=[1.35, 1], layout="constrained")
ax = axes[0]
true_e = [stack(att, MASK[e])["theta"] for e in (0, 1, 2)]
wE = np.array([cell_weights(G, MASK[e]) for e in (0, 1, 2)])
eff_rows = {}
for (name, c, off, mk) in (("no hidden trait", BLUE, -0.21, "o"), ("one dial", MUTED, -0.07, "^"),
                           ("independent cells", PURPLE, 0.07, "v"), ("shared path", ORANGE, 0.21, "s")):
    d = idatas[name].posterior["theta"].values.reshape(-1, len(CELLS)) @ wE.T
    lo_, hi_ = np.quantile(d, [0.05, 0.95], axis=0)
    ax.vlines(np.arange(3) + off, lo_, hi_, color=c, lw=3)
    ax.plot(np.arange(3) + off, d.mean(0), mk, color=c, ms=7, label=name)
    eff_rows[name] = {f"e = {e}": f"{d[:, e].mean():.2f} ({lo_[e]:.2f}, {hi_[e]:.2f})" for e in range(3)}
print(pd.DataFrame(eff_rows).T.to_string())
print("truth:", np.round(true_e, 2))
ax.hlines(true_e, np.arange(3) - 0.32, np.arange(3) + 0.32, color=RED, lw=2, label="truth")
ax.axhline(COST, color=MUTED, lw=1.2, ls="--")
ax.set_xticks(range(3))
ax.set_xlabel("quarters since launch")
ax.set_ylabel("effect ($ thousand)")
ax.legend(fontsize=8.5, loc="upper left")
ax.set_title("Bias-adjusted event study, 90% intervals")
ax = axes[1]
true_path = np.exp(-0.25**2 / 2) * (payoff(tq, 0.0) - payoff(1, 0.0)) * kappa / PUSH.mean()
path_rows = {"true": true_path}
for name, c, ls in (("shared path", ORANGE, "-"), ("shared path, no drift", AQUA, "--")):
    P = idatas[name].posterior["path"].values.reshape(-1, T)
    lo_, hi_ = np.quantile(P, [0.05, 0.95], axis=0)
    ax.fill_between(tq, lo_, hi_, color=c, alpha=0.2, lw=0)
    ax.plot(tq, P.mean(0), color=c, ls=ls, lw=2, label=name)
    path_rows[name] = P.mean(0)
    path_rows[name + ", sd"] = P.std(0)
ax.plot(tq, true_path, "D", color=RED, mfc="none", mew=1.8, label="true path")
ax.set_xticks(tq)
ax.set_xlabel("calendar quarter")
ax.set_ylabel(r"hidden push $\mu L_t$ relative to quarter 1")
ax.legend(fontsize=9, loc="upper left")
ax.set_title("The path later waves reveal")
print(pd.DataFrame(path_rows, index=[f"q{t}" for t in tq]).T.round(2));

# %% [markdown]
# The shared-path model takes a quarter to a third off each horizon and covers the truth at all
# three: 0.67 against 0.58 at launch, 1.38 against 1.09 a quarter later, about 2.2 against 1.6
# after two. The right panel shows how. The learned path rises from quarter 1 to quarter 3 as the
# true one does, though only about half as far, since three noisy pre-trends pull against a prior
# centred on no movement. By quarter 4, with no wave left waiting to act as witness, the standard
# deviation has grown to 0.24, and it is the random walk that carries the level forward. Without
# drift the path rises less, and the probability of covering the cost goes from about 0.44 to 0.58.
#
# ### Is it calibrated, and when does it fail?
#
# One success is an anecdote, and we know this panel was a tame one. Given the two scale parameters
# the shared-path model is linear and Gaussian, so its posterior can be computed exactly on a grid
# of 24 by 8 scale values, in a few milliseconds. That gives a check on NUTS and lets us run the
# model on all the panels from part G. We add a third world designed to break it: the chain assigns
# **wave 4 by lottery**, so the hidden trait still drives waves 2 and 3 but has no pull on wave 4
# at all.

# %%
def path_exact(y, V, psh, walk=True, scale=0.5):
    """The shared-path model without MCMC: Gaussian given (step, sd_dev), so integrate those two on a grid."""
    K, post_i = len(CELLS), np.flatnonzero(POST)
    A = np.zeros((K, 2 + len(post_i) + T))                   # level, growth, cell deviations, z
    A[post_i, 0], A[post_i, 1] = 1.0, EV[post_i]
    A[post_i, 2 + np.arange(len(post_i))] = 1.0
    M = np.tril(np.ones((T, T))) if walk else np.sqrt(2) * np.eye(T)
    for k, (g, t) in enumerate(CELLS):
        A[k, -T:] = psh[g - 2] * (M[t] - M[g - 1])
    st, sd = np.meshgrid(scale * np.linspace(0.02, 3.5, 24), np.linspace(0.01, 1.0, 8))
    st, sd = st.ravel(), sd.ravel()
    prior = np.concatenate([np.tile([4.0, 1.0], (len(st), 1)), np.repeat(sd[:, None] ** 2, len(post_i), 1),
                            np.repeat(st[:, None] ** 2, T, 1)], 1)
    AS = A[None] * prior[:, None, :]
    C = AS @ A.T + V
    Ci = np.linalg.inv(C)
    logw = -0.5 * (np.einsum("i,sij,j->s", y, Ci, y) + np.linalg.slogdet(C)[1])
    logw = logw - st**2 / (2 * scale**2) - sd**2 / (2 * 0.3**2)   # half-normal priors on the two scales
    w = np.exp(logw - logw.max())
    return w / w.sum(), AS, Ci, prior, post_i


def path_summary(y, V, psh, W4, truth4, **kw):
    """Posterior means and CDF at the truth for four linear summaries (e = 0, 1, 2, overall)."""
    w, AS, Ci, prior, post_i = path_exact(y, V, psh, **kw)
    F = np.zeros((4, prior.shape[1]))
    F[:, 0], F[:, 1], F[:, 2:2 + len(post_i)] = 1.0, W4 @ EV, W4[:, post_i]
    B = np.einsum("fp,skp->sfk", F, AS)                      # cov(F beta, y)
    m = np.einsum("sfk,skj,j->sf", B, Ci, y)
    v = np.einsum("fp,sp,fp->sf", F, prior, F) - np.einsum("sfk,skj,sfj->sf", B, Ci, B)
    cdf = lambda x: w @ ndtr((x - m) / np.sqrt(v))
    return w @ m, cdf(truth4), cdf(np.full(4, COST)), np.sqrt(w @ (v + m**2) - (w @ m) ** 2)


W4 = np.vstack([wE, W_ALL])
m_, F_, Fc_, s_ = path_summary(y_obs, V_obs, PUSH, W4, np.array(true_e + [stack(att, MASK["overall"])["theta"]]))
ov = idatas["shared path"].posterior["overall"].values.ravel()
print(f"overall effect, shared path: grid mean {m_[3]:.3f}, sd {s_[3]:.3f}, P(>cost) {1 - Fc_[3]:.3f};"
      f"  NUTS mean {ov.mean():.3f}, sd {ov.std():.3f}, P(>cost) {(ov > COST).mean():.3f}")
LOTTERY = (0.15, 0.15, 0.0)                                 # wave 4 drawn by lot: no hidden push into it
orc_lot = oracle(OUR_PATH, mu2=LOTTERY)
print("lottery world, bias in the wave 4 cells:", orc_lot.direct[orc_lot.wave == 4].abs().max().round(6))
t_ = time.time()
mc_lot, cells_lot = study(orc_lot, OUR_PATH, 1000, RANDOM_SEED + 12, mu2=LOTTERY, keys=(0, 1, 2, "overall"))
rows = {}
for world, orc_, cells, mc in (("our path", att, cells_ours, mc_ours),
                               ("paper-like path", ORC_PAPER, cells_paper, mc_paper),
                               ("wave 4 by lottery", orc_lot, cells_lot, mc_lot)):
    truth4 = np.array([stack(orc_, MASK[k])["theta"] for k in (0, 1, 2, "overall")])
    rows4 = lambda w_: np.vstack([np.where(EV == e, w_, 0) / w_[EV == e].sum() for e in (0, 1, 2)] + [w_])
    res = np.array([path_summary(y_, V_, p_, rows4(w_), truth4)[:2] for y_, V_, p_, w_ in cells])
    cover = ((res[:, 1] > 0.05) & (res[:, 1] < 0.95)).mean(0)
    for j, k in enumerate((0, 1, 2, "overall")):
        q = mc[(mc.target == "ATT") & (mc.horizon == k)]
        rows[(world, k)] = {"truth": truth4[j], "standard: mean error": (q.est - truth4[j]).mean(),
                            "standard: 90% coverage": (abs(q.est - truth4[j]) < 1.645 * q.se).mean(),
                            "path: mean error": (res[:, 0, j] - truth4[j]).mean(),
                            "path: rmse": np.sqrt(((res[:, 0, j] - truth4[j]) ** 2).mean()),
                            "standard: rmse": np.sqrt(((q.est - truth4[j]) ** 2).mean()), "path: 90% coverage": cover[j]}
print(pd.DataFrame(rows).T.round(3).to_string())
print(f"{time.time() - t_:.0f} s; panels per world:", len(cells_ours), len(cells_paper), len(cells_lot))

# %% [markdown]
# The grid agrees with NUTS to within simulation error: mean 1.15, sd 0.28, and a probability of
# 0.43 of covering the cost.
#
# On our path the model cuts the average error of the overall effect from 0.68 to **0.14** and its
# RMSE from 0.70 to 0.30. Its 90% intervals cover 86% of the time, where the standard interval
# covers 1%. The shortfall is the shrinkage just seen. Under the paper-like path, whose swings are
# large, the correction is sharper: bias $-0.05$ and coverage of 90 to 92%. For the single
# launch-quarter estimate, where the bias was 0.06 to begin with, correcting it adds noise and a
# slightly higher RMSE (0.24 against 0.22).
#
# The lottery world is a different story. The model fixes nothing. Its mean error is 0.58, the same
# as the uncorrected estimate, and its intervals cover **10%** of the time. Wave 4 was drawn by
# lot, so its pre-trend is flat apart from noise (its true bias is exactly zero), and the model
# reads this as proof that the hidden payoff never moved. The witness was honest about itself and
# knew nothing about the others. With standard errors of about 0.3 per cell, the twelve estimates
# do not give the problem away. The assumption that every wave was picked for the same hidden
# reason has to come from knowing how the waves were picked.
#
# There is a silver lining for the chain. The lottery that ruins the model as a correction for the
# early waves yields a clean estimate for its own cafes.
#
# ## What goes to the chief financial officer
#
# **The app does something for the cafes that have it.** To explain it away, a hidden trait would
# have to account for about 8% of who adopted and 8% of the unexplained movement in sales, all in
# the same direction. The strongest trait on record reaches 7.5% and 3.6%. (In the simulation the
# hidden trait is real, with 15% and 2.2%, and the true effect is \$920 per cafe and quarter.)
#
# **Whether it pays is open.** The headline of \$1,540 does not survive a trait of 1.9% on each
# side, weaker than footfall or nearby rivals. Letting the later waves' pre-trends correct the
# earlier waves gives about \$1,150 with a 90% interval of \$700 to \$1,600, and a little over a
# 40% chance of covering \$1,200. That average is over a cafe's first one to three quarters. Two
# quarters after launch the corrected estimate is \$2,200 (\$1,400 to \$3,000), above the cost, so
# what decides the matter is whether the growth holds, and five quarters cannot say.
#
# **The case for the remaining 2,956 cafes is the weakest.** The hidden trait's worst case is
# nearly three times as large there, \$3,500 against \$1,200. A trait at 3% on each side is enough
# to erase the effect altogether.
#
# The recommendation is to draw the next wave by lot. A random wave among the 2,956 answers the
# question the budget turns on, for the cafes it concerns, and no dial is needed to read the
# result. It should not be small. A wave of about 700 cafes gave a standard error of about \$300
# for a single quarter here, so a verdict against a \$1,200 cost needs a wave of at least that size
# and more than one quarter of patience.
#
# ## Summary
#
# - **A passing event study was wrong by two thirds.** The estimate was 1.54 (90% interval 1.25 to
#   1.82) for a true 0.92, and the joint pre-trend test passed. Over 2,000 panels the usual
#   one-sided 90% bound covered the overall effect 0.5% of the time. *Limit:* the hidden payoff's
#   shape is our choice.
# - **One dial, three readings.** At $\mu^2 = 0.15$ the treatment-side multiplier was 0.41 for the
#   ATT, 0.92 for the ATE and 1.05 for the ATU. The calibration was within 0.002 of the true
#   $R^2_\alpha$ for the ATT and about 0.04 too low, so cautious, for the other two. *Limit:* it
#   ends at $\mu^2 = 1/2$, and reading an ATU here needs an extra assumption about response.
# - **Stacking is exact and nearly free.** It reproduced every aggregated bias, and the stacked
#   scale exceeded the cellwise one by at most 0.5%. *Limit:* our cells were similar; very unequal
#   cells would widen it more.
# - **The robustness value separates two claims.** 8.1% to erase the effect on adopters, 1.9% to
#   sink it below its cost, 3.1% to erase the effect on the unreached. *Limit:* these assume
#   $|\rho| = 1$, while recorded traits implied 0.47 to 0.76.
# - **With true inputs the bounds cover.** 88.5 to 91.2% on the binding side in our world and 88.5
#   to 90.4% under a paper-like path, against a nominal 90% and the paper's 88.7 to 93.9%. *Limit:*
#   nobody has the true inputs.
# - **Pre-trends inform the dial only if the hidden payoff keeps its habits.** A late surge gave
#   flat pre-trends and the same overall bias of 0.70. Passing the pre-test did not reduce the
#   bias.
# - **In PyMC the structure of the bias matters more than the priors on its size.** Independent
#   signs per cell excluded the truth, one shared dial returned its prior, and a shared payoff path
#   cut the mean error from 0.68 to 0.14 with 86% coverage. *Limit:* when one wave was drawn by
#   lottery the same model corrected nothing and covered 10%.
#
# ## Try it yourself
#
# 1. **Use the waiting cafes as controls.** Replace the never-reached comparison group in
#    `fit_cells` with the waves that have not launched yet. In our world all waves share the same
#    hidden push. What happens to the bias in quarters 2 and 3, how much precision do you lose, and
#    which cell can no longer be estimated? Then repeat it in the lottery world.
# 2. **Let the push differ by wave.** Give the shared-path model a multiplier per wave, $b_{gt} =
#    m_g c_g (P_t - P_{g-1})$ with $\log m_g \sim N(0, s)$. How large must $s$ be before the
#    lottery world's coverage recovers, and what does that cost on our path?
# 3. **A dial for costs.** Turn the contour plot into a decision: put the one-dial prior on
#    $(\mu^2, R^2_Y)$ with the bias pointing upward, add a value for each cafe-quarter above
#    \$1,200, and compute the expected gain from launching everywhere, launching nowhere, and
#    running a lottery among 500 cafes first. At which prior mean of the dial does the lottery stop
#    being worth its delay?

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
