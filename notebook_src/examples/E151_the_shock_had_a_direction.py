# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E151 · The shock had a direction: synthetic control when the donors sit to one side of the test market
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: a regional map of **225 trade areas** on a 15 by 15 grid, 5 km apart, weekly sales for **10 weeks** before and **5 weeks** after a local radio and outdoor campaign starts in **one** of them, a regional shock that tilts across the map after launch, and a campaign that leaks into its neighbours. Then **2,800** simulated regions in 14 scenarios, 13 of them after the simulation design of Grossi (2026, arXiv 2612.32471); the first 100 of each, and 500 regions from five further worlds, also test the PyMC model. Only a simulation shows what the test market would have sold without the campaign |
# | **You will learn** | Why a **near-perfect pre-launch fit** says little about a shock that starts after launch · the **error decomposition** of a synthetic control into spatial, residual and spillover parts · the **barycentre** of the donor weights and the bounds of Grossi (2026) built on it · an **identification region** and a **breakdown frontier** · **2S-Synth**: first put the barycentre on the test market, then fit, both as quadratic programs solved with non-negative least squares · a **spillover range** estimated from rings of donors · **placebo launches** that measure the shock's slope and choose between estimators · a replication of the paper's Table 6 with standard errors, misses included · a **PyMC spatial regression** (plane, HSGP bumps, spillover rings, pre-launch path) that learns the shock from the markets it hit, and how it does on the same simulated regions |

# %%
import os

for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v_] = "1"  # nutpie runs chains as threads: a BLAS pool per chain would fight over the cores

import logging
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
from matplotlib.patches import Circle
from scipy.optimize import nnls
from scipy.stats import gaussian_kde, norm

RANDOM_SEED = 151
az.style.use("arviz-variat")
logging.getLogger("pymc").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="arviz")
warnings.filterwarnings("ignore", category=UserWarning, message="PyTensor could not link to a BLAS")
sys.modules.pop("jax", None)  # arviz leaves a lazy jax stub that makes matplotlib import all of JAX
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 20)
T_START = time.time()

BLUE, ORANGE, AQUA, PURPLE, RED = "#2a78d6", "#eb6834", "#1baf7a", "#8c5ac8", "#c8384e"
INK, MUTED, LIGHT = "#222222", "#8a8984", "#d9d8d3"
print(f"PyMC {pm.__version__}, ArviZ {az.__version__}")

# %% [markdown]
# ## The setting
#
# A chain of drive-through coffee kiosks covers a region of 225 trade areas, each about five
# kilometres across. For its spring push the marketing lead bought local radio and outdoor posters
# in one trade area, on the north-eastern side of the map, and left everything else alone. The
# campaign costs as much as \$3,000 of extra sales a week would bring in. If the lift clears that
# line, she will buy the same package for 40 more trade areas. If the true lift is \$2,000 and she
# is told \$3,300, the roll-out loses the equivalent of \$1,000 of sales a week in each of 40
# places, about \$2 million over a year, and nobody will notice, because every one of those places
# will show a lift.
#
# Two weeks into planning the analysis, somebody mentions the weather. The week the campaign
# started, a cold front parked over the eastern half of the region and stayed. Cold mornings sell
# hot coffee, and drive-through sales in the east went up while sales in the west went down. It
# could as easily have been a rival opening kiosks from one side of the map, or fuel prices moving
# with distance from a refinery. What these have in common is that they are **regional** and have a
# **direction**: the effect on a market depends on where the market is.
#
# The analyst reaches for **synthetic control** (Abadie, Diamond & Hainmueller 2010): find weights
# on the untouched trade areas so that their weighted average follows the test market before
# launch, and read the average after launch as the sales the test market would have had. E34 did
# this in PyMC for a switched-off ad channel, E143 for whole distributions of order values. The
# method earns trust through its pre-launch fit, and that is where the trouble starts. The weights
# are chosen from ten weeks in which the front had not arrived. Nothing in those weeks penalises a
# synthetic market whose donors all sit to one side of the test market. When the front comes, those
# donors get a different dose of it.
#
# There is a second worry, and its usual cure is no cure for the first. Radio does not stop at the
# border of a trade area. Neighbours within about 20 km hear the spots, so the most similar donors
# are also the contaminated ones (E141 treats such spillovers on a network of customers). The
# common practice is to drop the neighbours. That removes the contamination and says nothing about
# whether the donors that remain surround the test market or not.
#
# **Grossi (2026), "The Geography of Synthetic Control under Spatial Confounding and Interference"
# (arXiv 2612.32471)** puts both worries into one error formula, bounds it with quantities that can
# be read off a map of the weights, and proposes a two-stage estimator, 2S-Synth, that chooses the
# location of the synthetic market before it chooses its fit. We rebuild that argument on the
# coffee region, replicate the paper's simulation table, and then ask what a Bayesian model adds
# when it is allowed to look at the one place the shock is visible: the 224 other markets, after
# launch.
#
# | part | question | tool |
# |---|---|---|
# | A | What happened in the region, and what is the true lift? | the simulated map |
# | B | What does the standard analysis say? | canonical synthetic control, and dropping the neighbours |
# | C | Where does the error come from? | spatial, residual and spillover parts; the barycentre; Propositions 1 to 3 |
# | D | Can we put the synthetic market in the right place? | ring-based spillover range, 2S-Synth |
# | E | What can be checked without knowing the truth? | placebo launches, the identification region, breakdown values |
# | F | Was this region typical? | 14 scenarios, 200 regions each, beside the paper's Table 6 |
# | G | Can we learn the shock instead of balancing it away? | a spatial regression in PyMC |
# | H | Does that hold up elsewhere? | 19 worlds, 100 regions each |
#
# ## A · The region
#
# ### A panel with a map in it
#
# Market $i$ sits at coordinates $s_i$. Its weekly sales, in thousands of dollars against plan (so
# they can be negative), would without any campaign be
#
# $$Y^N_{it} = \lambda^{sp}_t\, \mu(s_i) + \lambda^{(1)}_t \mu^r_i + \lambda^{(2)}_t C_i + \varepsilon_{it}, \qquad \varepsilon_{it} \sim N(0, \sigma^2).$$
#
# The last three terms are the usual world of synthetic control. Two region-wide influences move
# every week as AR(1) processes with coefficient 0.7 and unit variance, and each market responds to
# them in its own way, with $\mu^r_i \sim N(0, 0.5^2)$ and $C_i \sim N(0, 1)$ drawn without regard
# to location. The first term is the map. $\mu(s)$ is a smooth surface, and $\lambda^{sp}_t$ says
# how strongly the surface is felt in week $t$. In the scenario we use for the story, the surface
# is a plane tilted in a random direction and
#
# $$\lambda^{sp}_t = 0.2\, a_t + \xi\, \mathbf{1}\{t > T_0\},$$
#
# with $a_t$ another AR(1): before launch the map hardly matters, after launch it does. This is the
# paper's design, down to the grid, the scales and the rule that the surface changes by at most
# $K = 0.1$ per kilometre between any two markets. We centre the plane on the map, so that the
# front raises sales on one side and lowers them on the other.
#
# The campaign adds $\tau = 2$ in the test market in each of the five weeks after launch.
# Neighbours at distance $d$ get $\Gamma\,(1 - d/r)_+$ with $\Gamma = 1$ and $r = 20$ km: three
# quarters of a thousand dollars a week next door, nothing beyond 20 km.
#
# Two choices of ours are not random. In the paper $\xi \sim N(0, 1)$; we set $\xi = 1.5$ for this
# one region, a strong front. And we picked the region after looking at about forty of them at that
# strength, because here the front pushes the standard estimate **up**, across the break-even line.
# In others it pushed the estimate down by as much. Part F says how often each happens when nobody
# picks.

# %%
SIDE, STEP = 15, 5.0
axis = np.arange(SIDE) * STEP
XY = np.array([(a, b) for a in axis for b in axis])         # km east, km north
N = len(XY)
DIST = np.linalg.norm(XY[:, None] - XY[None], axis=2)
EDGE = np.minimum(XY.min(1), axis[-1] - XY.max(1))           # distance to the map's border, km
AT_CORNER = ((XY == 0) | (XY == axis[-1])).all(1)
LIFT, T_POST = 2.0, 5


def ar1(rng, T, burn=50):
    """A unit-variance AR(1) path with coefficient 0.7."""
    e = rng.normal(size=T + burn)
    x = np.empty(T + burn)
    x[0] = e[0]
    for t in range(1, T + burn):
        x[t] = 0.7 * x[t - 1] + np.sqrt(1 - 0.49) * e[t]
    return x[burn:]


def draw_surface(rng, kind, i, K):
    """Spatial loading mu(s) on the grid, its gradient at market i and a bound on its curvature.

    'gradient' is a plane, 'peak' a Gaussian bump centred on market i, 'curved' a plane plus eight
    40 km waves, 'cliff' a step. All are scaled so that the steepest slope between two markets is K per km."""
    if kind == "none":
        return np.zeros(N), np.zeros(2), 0.0
    if kind == "cliff":                                          # a front that stops at a line near market i
        th, shift = rng.uniform(0, 2 * np.pi), rng.uniform(-10, 10)
        side = (XY - XY[i]) @ [np.cos(th), np.sin(th)] > shift
        return K * STEP * side, np.zeros(2), np.inf
    if kind == "peak":
        mu, grad, H = np.exp(-DIST[i] ** 2 / (2 * 15.0**2)), np.zeros(2), 1 / 15.0**2
    else:
        th = rng.uniform(0, 2 * np.pi)
        u = np.array([np.cos(th), np.sin(th)])
        mu, grad, H = (XY - XY.mean(0)) @ u, u, 0.0
    if kind == "curved":
        k = 2 * np.pi / 40.0
        ang, amp, ph = rng.uniform(0, 2 * np.pi, 8), rng.normal(size=8), rng.uniform(0, 2 * np.pi, 8)
        U = np.c_[np.cos(ang), np.sin(ang)]
        phase = k * XY @ U.T + ph
        wave = np.cos(phase) @ amp
        s0, s1 = mu.std(), wave.std()
        grad = grad / s0 - k * (np.sin(phase[i]) * amp) @ U / s1
        hess = -(k**2) * np.einsum("nk,ka,kb->nab", np.cos(phase) * amp, U, U) / s1
        H = np.abs(np.linalg.eigvalsh(hess)).max()
        mu = mu / s0 + wave / s1
    scale = K / (np.abs(mu[:, None] - mu[None]) / (DIST + np.eye(N))).max()
    return mu * scale, grad * scale, H * scale


def simulate_region(rng, kind="gradient", when="shock", T0=10, sigma=0.5, K=0.1, spill=(0.0, 1.0),
                    place="interior", xi=None):
    """One region: 225 markets, T0 weeks before launch, T_POST after, one treated market."""
    T = T0 + T_POST
    ok = {"interior": EDGE >= 15, "boundary": (EDGE == 5) | (EDGE == 10), "edge": (EDGE == 0) & ~AT_CORNER,
          "corner": AT_CORNER}[place]
    i = rng.choice(np.where(ok)[0])
    mu, grad, H = draw_surface(rng, kind, i, K)
    after = np.arange(T) >= T0
    if when == "always":
        lam = ar1(rng, T)
    elif when == "walk":
        lam = np.cumsum(rng.normal(size=T))
    else:
        base, jump = ar1(rng, T), rng.normal()
        lam = 0.2 * base + (jump if xi is None else xi) * after
    Y0 = (np.outer(mu, lam) + np.outer(0.5 * rng.normal(size=N), ar1(rng, T))
          + np.outer(rng.normal(size=N), ar1(rng, T)) + sigma * rng.normal(size=(N, T)))
    g = spill[0] * np.clip(1 - DIST[i] / spill[1], 0, None)
    g[i] = 0.0
    Y = Y0 + np.outer(g, after)
    Y[i, T0:] += LIFT
    dlam = lam[T0:].mean() - lam[:T0].mean()
    return dict(Y=Y, Y0=Y0, i=i, T0=T0, f=mu * dlam, grad=grad * dlam, H=H * abs(dlam), spill=g, lam=lam)


def change(Y, T0):
    """Each market's mean after launch minus its mean before."""
    return Y[:, T0:].mean(1) - Y[:, :T0].mean(1)


region = simulate_region(np.random.default_rng(156), xi=1.5, spill=(1.0, 20.0))
Y, i1, T0 = region["Y"], region["i"], region["T0"]
pool = np.delete(np.arange(N), i1)
gap = change(Y, T0)
print(f"test market at {XY[i1]} km (east, north); {T0} weeks before launch, {T_POST} after")
print(f"true lift {LIFT}; true shock slope {np.hypot(*region['grad']):.3f} per km,"
      f" pointing {np.degrees(np.arctan2(*region['grad'][::-1])):.0f} deg from east")
print(f"shock contribution to the change after launch, corner to corner: {region['f'].min():.1f} to {region['f'].max():.1f}")
print("true spillover at 5, 10 and 15 km:", [round(float(1 - d_ / 20), 2) for d_ in (5, 10, 15)])
print(f"change after launch: test market {gap[i1]:.2f}, mean of the other {N - 1} markets {gap[pool].mean():.2f}")
print(f"difference in differences against all other markets: {gap[i1] - gap[pool].mean():.2f}")

# %%
def star(ax, i, label=True):
    ax.plot(*XY[i], marker="*", ms=17, color=INK, mec="white", mew=1.2, ls="none", zorder=5,
            label="test market" if label else None)


def grid_map(ax, values, title, cmap="RdBu_r", vmax=None, unit="thousand \\$ per week", center=0.0, cbar=True):
    v = np.asarray(values, float).reshape(SIDE, SIDE).T
    vmax = np.nanmax(np.abs(v - center)) if vmax is None else vmax
    im = ax.imshow(v, origin="lower", extent=(-2.5, axis[-1] + 2.5, -2.5, axis[-1] + 2.5), cmap=cmap,
                   vmin=center - vmax, vmax=center + vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("km east")
    ax.grid(False)
    if cbar:
        plt.colorbar(im, ax=ax, shrink=0.8, label=unit)


weeks = np.arange(1, T0 + T_POST + 1)
fig, axes = plt.subplots(1, 3, figsize=(13, 4), gridspec_kw={"width_ratios": [1.15, 1, 1.05]})
ax = axes[0]
ax.plot(weeks, Y[pool].T, color=LIGHT, lw=0.5, alpha=0.6)
ax.plot(weeks, Y[pool].mean(0), color=BLUE, lw=2, label="mean of the other 224 markets")
ax.plot(weeks, Y[i1], color=ORANGE, lw=2.2, label="test market")
ax.plot(weeks[T0:], region["Y0"][i1, T0:], color=ORANGE, lw=1.5, ls="--", label="test market without the campaign")
ax.axvline(T0 + 0.5, color=MUTED, ls=":", lw=1)
ax.set_xlabel("week")
ax.set_ylabel("sales against plan, thousand \\$ per week")
ax.set_ylim(-9, 13)
ax.legend(fontsize=8, loc="upper left")
ax.set_title("What the dashboard shows", fontsize=10)
shown = gap.copy()
shown[i1] = np.nan
grid_map(axes[1], shown, "Change after launch, market by market", vmax=8, cbar=False)
star(axes[1], i1)
axes[1].set_ylabel("km north")
grid_map(axes[2], region["f"], "The part the shock caused (never observed)", vmax=8)
star(axes[2], i1, False);

# %% [markdown]
# The test market gained 4.60 after launch while the other 224 markets gained 0.02 on average, so
# difference in differences says the campaign brought in **4.57** thousand a week, more than twice
# the truth. The left panel shows why nobody would believe that number: after week 10 the grey
# lines fan out, some markets up by five and some down by five, and a flat average hides it. The
# middle panel shows the same changes on the map, and the fan has a structure. The west is blue and
# the east is red. The right panel is the part of it that the front caused, a slope of 0.155
# thousand dollars per kilometre pointing almost exactly east, from $-5.6$ at one side of the map
# to $+5.6$ at the other. The analyst sees the left and middle panels only.
#
# ## B · A fit worth framing
#
# ### The canonical weights
#
# Synthetic control with donors $j$ solves
#
# $$\min_{w \geq 0,\ \sum_j w_j = 1}\ \sum_{t \leq T_0} \Big(Y_{1t} - \sum_j w_j Y_{jt}\Big)^2 + \rho \sum_j w_j^2,$$
#
# where the tiny ridge $\rho = 10^{-3}$ only decides between weights that fit equally well. The
# estimate, centred on the pre-period as in the paper, is the test market's change after launch
# minus the weighted change of the donors, $c(W) = \Delta Y_1 - \sum_j w_j \Delta Y_j$, with
# $\Delta Y$ the mean after launch minus the mean before.
#
# We need this quadratic program tens of thousands of times later on, so speed matters. A quadratic
# program with non-negative weights is a non-negative least-squares problem once the equality
# constraints are added as rows with a very large weight, and SciPy's active-set `nnls` solves ours
# in a fraction of a millisecond. The same function takes the two extra constraints that part D
# will need.

# %%
RIDGE, BIG = 1e-3, 1e3


def simplex_fit(A, b, bary=None, cap=None, ridge=True):
    """min |b - A w|^2 + RIDGE |w|^2 with w >= 0 and sum w = 1, by non-negative least squares.

    Equality constraints enter as rows with weight BIG. bary = (P, p) asks for P w = p;
    cap = (q, Q) asks for q'w <= Q through a slack column."""
    n = A.shape[1]
    rows, rhs = [A, np.full((1, n), BIG)], [b, [BIG]]
    if bary is not None:
        rows.append(BIG * bary[0])
        rhs.append(BIG * bary[1])
    if cap is not None:
        rows.append(BIG * cap[0][None])
        rhs.append([BIG * cap[1]])
    M, r = np.vstack(rows), np.concatenate(rhs)
    if cap is not None:
        slack = np.zeros((len(M), 1))
        slack[-1] = BIG
        M = np.hstack([M, slack])
    w, res = nnls(M, r, maxiter=20_000)
    if ridge and res < 1e-2 * np.sqrt(len(b)):   # (near-)perfect fit: many solutions, so let the ridge choose
        w = nnls(np.vstack([M, np.sqrt(RIDGE) * np.eye(M.shape[1])[:n]]), np.r_[r, np.zeros(n)], maxiter=20_000)[0]
    w = np.clip(w[:n], 0, None)
    return w / w.sum()


def rmse_pre(w, Y, i, pool, T0):
    return np.sqrt(np.mean((Y[i, :T0] - w @ Y[pool, :T0]) ** 2))


def geometry(w, i, pool):
    """Barycentre offset (km) and weighted mean squared distance (km^2) of a set of weights."""
    return np.linalg.norm(w @ XY[pool] - XY[i]), w @ DIST[i, pool] ** 2


w_scm = simplex_fit(Y[pool, :T0].T, Y[i1, :T0])
est_scm = gap[i1] - w_scm @ gap[pool]
print(f"canonical synthetic control: lift {est_scm:.2f}, pre-launch RMSE {rmse_pre(w_scm, Y, i1, pool, T0):.2f},"
      f" {(w_scm > 0.01).sum()} donors with weight above 1%")

# %% [markdown]
# The pre-launch root mean squared error is **0.07**, on a series whose noise alone has a standard
# deviation of 0.5. Eight trade areas carry the weight. The estimated lift is **3.33** thousand
# dollars a week, above the 3.0 the campaign needs, and the slide with the two lines on top of each
# other for ten weeks is the best argument for a roll-out the marketing lead has ever been handed.
#
# The careful colleague objects that some donors hear the radio spots. So the analyst does what
# most practitioners do and refits without any donor inside 20 km. That uses the true spillover
# range, which we have not yet shown how to estimate, so it is the best case for this practice.

# %%
w_res = np.zeros(N - 1)


def exposure(i, pool, r):
    """1 for donors within r km of the treated market."""
    return (DIST[i, pool] <= r + 1e-6).astype(float)


keep = exposure(i1, pool, 20.0) == 0
w_res[keep] = simplex_fit(Y[pool[keep], :T0].T, Y[i1, :T0])
est_res = gap[i1] - w_res @ gap[pool]
off, d2 = geometry(w_scm, i1, pool)
print(f"restricted synthetic control, no donors within 20 km: lift {est_res:.2f},"
      f" pre-launch RMSE {rmse_pre(w_res, Y, i1, pool, T0):.2f}")
top = np.argsort(-w_scm)[:8]
print(pd.DataFrame({"weight": w_scm[top], "km east": XY[pool[top], 0], "km north": XY[pool[top], 1],
                    "km from test": DIST[i1, pool[top]], "change after launch": gap[pool[top]]}).round(2).to_string(index=False))
print(f"barycentre of the canonical weights: {np.round(w_scm @ XY[pool], 1)} km, test market {XY[i1]} km, offset {off:.1f} km")
print(f"mean distance to the donors, weighted: {w_scm @ DIST[i1, pool]:.1f} km")
off_r = geometry(w_res, i1, pool)[0]
print(f"offset of the restricted weights: {off_r:.1f} km")

# %%
def weight_map(ax, w, title, color, r=None):
    ax.scatter(*XY.T, s=7, color=LIGHT, zorder=1)
    big = w > 0.002
    ax.scatter(*XY[pool[big]].T, s=1100 * w[big], color=color, alpha=0.65, edgecolor="white", lw=0.8, zorder=2,
               label="donor weight (area)")
    bary = w @ XY[pool]
    ax.annotate("", xy=bary, xytext=XY[i1], arrowprops=dict(arrowstyle="->", color=RED, lw=1.8), zorder=6)
    ax.plot(*bary, "X", color=RED, ms=9, mec="white", zorder=6, label="barycentre of the weights")
    if r is not None:
        ax.add_patch(Circle(XY[i1], r, fill=False, ls="--", color=MUTED, lw=1.2))
    star(ax, i1)
    ax.set_aspect("equal")
    ax.set_xlim(-4, 74)
    ax.set_ylim(-4, 74)
    ax.set_xlabel("km east")
    ax.set_title(title, fontsize=10)
    ax.grid(False)


fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
ax.plot(weeks, Y[i1], color=ORANGE, lw=2.2, label="test market")
ax.plot(weeks, w_scm @ Y[pool], color=BLUE, lw=2, ls="-", marker="o", ms=4, label="synthetic market")
ax.plot(weeks[T0:], region["Y0"][i1, T0:], color=ORANGE, lw=1.5, ls="--", label="test market without the campaign")
ax.axvline(T0 + 0.5, color=MUTED, ls=":", lw=1)
ax.set_xlabel("week")
ax.set_ylabel("sales against plan, thousand \\$ per week")
ax.legend(fontsize=8)
ax.set_title("A near-perfect fit for ten weeks", fontsize=10)
weight_map(axes[1], w_scm, "Where the synthetic market lives", BLUE, r=20)
axes[1].set_ylabel("km north")
axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3);

# %% [markdown]
# Dropping the neighbours gives **2.80**, with a fit that is still excellent (0.12). It is now
# below break-even, and still 40% too high. Between 3.33 and 2.80 the analyst has two numbers on
# opposite sides of the decision and no principle for choosing.
#
# The table and the map on the right show what neither number mentions. The largest donor, with 35%
# of the weight, sits 16 km to the south. Others are 36, 46 and 54 km away. The weighted average of
# the donors' positions, their **barycentre**, is the red cross at (45.5, 30.6), which is 21.6 km
# from the star. The donor in the far west lost 4.5 after launch while the one 5 km to the east
# gained 3.1. The synthetic market reproduces the test market's history and lives somewhere else.
#
# ## C · Where the error lives
#
# ### Three parts
#
# Let $f(s)$ be the change that the front causes at location $s$: the mean of $\lambda^{sp}_t$
# after launch minus its mean before, times $\mu(s)$. Let $g_j$ be the spillover that donor $j$
# receives. Substituting the model into $c(W)$ gives an identity,
#
# $$c(W) - \tau = \underbrace{f(s_1) - \sum_j w_j f(s_j)}_{S,\ \text{spatial}} + \underbrace{U(W)}_{\text{residual}} - \underbrace{\sum_j w_j g_j}_{G,\ \text{spillover}}.$$
#
# $U$ collects the two non-spatial influences and the noise. A good pre-launch fit is evidence
# about $U$: weights that reproduce ten weeks of history probably match the test market's
# sensitivities $\mu^r_1$ and $C_1$. It is no evidence about $S$ if the front was not there to be
# fitted. And dropping neighbours works on $G$ alone.
#
# ### What the map can bound
#
# The paper's bounds need nothing but smoothness. If $f$ changes by at most $\tilde K$ per
# kilometre, then (Proposition 1)
#
# $$|S| \leq \tilde K \sum_j w_j\, d_{1j},$$
#
# with $d_{1j}$ the distance from donor $j$ to the test market. That bound would send us to the
# nearest donors, which is exactly where the spillovers are. Proposition 2 is the interesting one.
# If the slope of $f$ itself changes slowly, with curvature at most $H$, then with $\bar s_W =
# \sum_j w_j s_j$ the barycentre,
#
# $$|S| \leq \|\nabla f(s_1)\|\,\|s_1 - \bar s_W\| + \frac{H}{2} \sum_j w_j\, d_{1j}^2.$$
#
# Distance as such no longer matters at first order. Two donors 30 km east and 30 km west of the
# test market cancel a linear front exactly, where one donor 5 km to the east does not. The sum of
# squared distances has its own decomposition, $\sum_j w_j d_{1j}^2 = \|s_1 - \bar s_W\|^2 + \sum_j
# w_j \|s_j - \bar s_W\|^2$: offset squared plus spread. Offset costs at first order, spread only
# through curvature.

# %%
def decompose(w, reg, pool):
    """Split estimate - LIFT into spatial, residual and spillover parts (needs the truth)."""
    i, f = reg["i"], reg["f"]
    g0 = change(reg["Y0"], reg["T0"])
    spatial = f[i] - w @ f[pool]
    residual = (g0[i] - f[i]) - w @ (g0[pool] - f[pool])
    spill = -(w @ reg["spill"][pool])
    return np.array([spatial, residual, spill])


parts = pd.DataFrame({"canonical": decompose(w_scm, region, pool), "restricted": decompose(w_res, region, pool)},
                     index=["spatial S", "residual U", "spillover -G"])
parts.loc["total error"] = parts.sum()
print(parts.round(2))
slope = np.hypot(*region["grad"])
print(f"\ncheck: estimate minus truth is {est_scm - LIFT:.2f} (canonical), {est_res - LIFT:.2f} (restricted)")
print(f"shock slope {slope:.3f} per km; Proposition 1 bound {slope * (w_scm @ DIST[i1, pool]):.2f};"
      f" Proposition 2 bound {slope * off:.2f}; actual |S| {abs(parts.loc['spatial S', 'canonical']):.2f}")
print(f"for a plane, S is exactly slope x offset in the slope's direction: {region['grad'] @ (XY[i1] - w_scm @ XY[pool]):.2f}")
print(f"dispersion identity: {off ** 2:.0f} (offset squared) + {d2 - off ** 2:.0f} (spread about the barycentre) = {d2:.0f} km^2")

# %% [markdown]
# The canonical estimate misses by $+1.33$, and the spatial part alone is $+1.56$. The residual
# part is $-0.13$, which is what a pre-launch RMSE of 0.07 promised, and the contaminated donors
# contribute $-0.10$. The worry that drew the attention was the smallest of the three. Dropping the
# neighbours removes it, happens to move the barycentre from 21.6 to 6.8 km, and leaves 0.87 of
# spatial error, because with a front this steep even a short offset is expensive.
#
# Proposition 1 allows a spatial error of 4.39 and Proposition 2 allows 3.36, against an actual
# 1.56. The bound of Proposition 2 has slack here because the front runs east while most of the
# offset points south. For a plane the exact formula is the slope times the offset measured in the
# slope's own direction, which gives the 1.56 to the last digit. The analyst, who does not know the
# direction, has to use the length of the arrow.
#
# ## D · Put the synthetic market in the right place
#
# ### How far do the spots reach?
#
# The two-stage estimator wants to limit how much weight falls on exposed donors, and for that it
# needs a spillover range. The paper estimates it by comparing nearby donors with distant ones:
#
# 1. Take the donors more than 30 km from the test market, surely out of reach of the radio, and
#    extract one to four principal components of their weekly sales, before and after launch. The
#    number is chosen by the largest ratio of consecutive eigenvalues.
# 2. For every donor within 30 km, regress its pre-launch weeks on these components, predict its
#    post-launch weeks, and keep the excess: the mean residual after launch minus the mean before.
# 3. Average the excess in rings 5 km wide, merging rings until each holds at least five donors.
#    The standard error combines the spread within the ring with a jackknife over the distant
#    donors.
# 4. With a Bonferroni correction at the 10% level, $\hat r$ is the outer radius of the farthest
#    significant ring, and the first ring's radius if none is significant.
#
# The jackknife is where we had to choose: we leave out a tenth of the distant donors at a time.
# The same rings give $\Gamma^+$, the largest spillover the data do not rule out, as the maximum
# over rings of the absolute mean excess plus 1.645 standard errors.
#
# ### Location first, fit second
#
# **2S-Synth** solves two quadratic programs. With $q_j = 1$ for donors within $\hat r$ and $Q(W) =
# \sum_j w_j q_j$ the weight they carry:
#
# - **Stage 1** finds the barycentre $p^\ast$ closest to $s_1$ that any weights can reach without
#   putting more weight on exposed donors than the canonical solution does, $Q(W) \leq Q(W_{SCM})$.
# - **Stage 2** minimises the same pre-launch error as before, subject to $\sum_j w_j s_j = p^\ast$
#   and the same cap on $Q$.
#
# When the test market is well inside the map, stage 1 returns $p^\ast = s_1$ and the first-order
# term of Proposition 2 is gone, whatever the slope and direction of the front. The price is paid
# in stage 2, where the fit cannot be better than the canonical one and may be worse.

# %%
def two_stage(X0, x1, disp, q, w0):
    """2S-Synth. disp: 2 x donors displacements (10 km units); q: exposure; w0: canonical weights."""
    cap = (q, q @ w0)
    p = disp @ simplex_fit(10 * disp, np.zeros(2), cap=cap, ridge=False)        # stage 1: closest reachable barycentre
    if np.linalg.norm(p) < 1e-2:
        p = np.zeros(2)
    return simplex_fit(X0, x1, bary=(disp, p), cap=cap)            # stage 2: best fit at that barycentre


def ring_range(Y, i, T0, r_max=30.0, width=5.0, level=0.10, folds=10):
    """Spillover range from rings of nearby donors, with factors learned from donors beyond r_max."""
    d, Yc = DIST[i], Y - Y[:, :T0].mean(1, keepdims=True)
    far, near = np.where(d > r_max)[0], np.where((d <= r_max) & (d > 0))[0]

    def excess(ref):
        ev, V = np.linalg.eigh(Yc[ref].T @ Yc[ref])
        ev, V = ev[::-1], V[:, ::-1]
        p = 1 + np.argmax(ev[:4] / ev[1:5])                         # eigenvalue ratio, 1 to 4 factors
        F = np.c_[np.ones(len(ev)), V[:, :p]]
        E = Yc[near] - (F @ np.linalg.lstsq(F[:T0], Yc[near][:, :T0].T, rcond=None)[0]).T
        return change(E, T0)

    e = excess(far)
    jack = np.array([excess(np.delete(far, np.s_[j::folds])) for j in range(folds)])
    rings, lo = [], 0.0
    for hi in np.arange(width, r_max + 1e-9, width):
        m = (d[near] > lo + 1e-6) & (d[near] <= hi + 1e-6)
        if m.sum() >= 5:
            jm = jack[:, m].mean(1)
            se = np.sqrt(e[m].var(ddof=1) / m.sum() + (folds - 1) / folds * ((jm - jm.mean()) ** 2).sum())
            rings.append((lo, hi, m.sum(), e[m].mean(), se))
            lo = hi
    rings = pd.DataFrame(rings, columns=["from", "to", "donors", "excess", "se"])
    sig = rings.excess.abs() > norm.ppf(1 - level / (2 * len(rings))) * rings.se
    r = rings.to[sig].max() if sig.any() else rings.to[0]
    return r, (rings.excess.abs() + 1.645 * rings.se).max(), rings

# %%
r_hat, gamma_plus, rings = ring_range(Y, i1, T0)
rings["true mean"] = [region["spill"][(DIST[i1] > a_ + 1e-6) & (DIST[i1] <= b_ + 1e-6)].mean()
                      for a_, b_ in zip(rings["from"], rings.to)]
print(rings.round(2).to_string(index=False))
print(f"estimated spillover range r_hat = {r_hat:.0f} km (true range 20 km);"
      f" largest spillover not ruled out Gamma+ = {gamma_plus:.2f}")

q1 = exposure(i1, pool, r_hat)
disp1 = (XY[pool] - XY[i1]).T / 10
w_2s = two_stage(Y[pool, :T0].T, Y[i1, :T0], disp1, q1, w_scm)
est_2s = gap[i1] - w_2s @ gap[pool]
comp = pd.DataFrame({nm: dict(lift=gap[i1] - w @ gap[pool], **{"pre-launch RMSE": rmse_pre(w, Y, i1, pool, T0),
                     "offset, km": geometry(w, i1, pool)[0], "weighted sq. distance, km2": geometry(w, i1, pool)[1],
                     "exposure Q": q1 @ w}, **dict(zip(["spatial S", "residual U", "spillover -G"], decompose(w, region, pool))))
                     for nm, w in (("canonical", w_scm), ("restricted", w_res), ("2S-Synth", w_2s))})
print()
print(comp.round(2))

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.25]})
weight_map(axes[0], w_scm, f"Canonical: lift {est_scm:.2f}", BLUE, r_hat)
weight_map(axes[1], w_2s, f"2S-Synth: lift {est_2s:.2f}", AQUA, r_hat)
axes[0].set_ylabel("km north")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower left", ncol=3, fontsize=8)
ax = axes[2]
x_ = np.arange(3)
for k, (nm, c, hatch) in enumerate((("canonical", BLUE, ""), ("restricted", PURPLE, "//"), ("2S-Synth", AQUA, ".."))):
    ax.bar(x_ + 0.26 * (k - 1), comp.loc[["spatial S", "residual U", "spillover -G"], nm], 0.24, color=c, hatch=hatch,
           edgecolor="white", label=nm)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(x_, ["spatial", "residual", "spillover"])
ax.set_ylabel("error, thousand \\$ per week")
ax.legend(fontsize=8)
ax.set_title("Where each estimate goes wrong", fontsize=10);

# %% [markdown]
# The rings are a sobering read. The first one, out to 10 km, has a mean excess of 0.95 with a
# standard error of 0.39, against a true average of 0.63. No ring is significant after the
# correction, so the rule falls back to $\hat r = 10$ km, half the true range. The outermost ring,
# where nothing leaks, shows 0.53. A spillover of this size cannot be pinned down by twelve markets
# over five weeks, and $\Gamma^+ = 1.60$ says so.
#
# 2S-Synth does not depend much on that. It finds **2.15**. Its barycentre is on the test market,
# its spatial error is zero to two decimals, and what remains is a residual part of $+0.21$ and a
# spillover of $-0.06$. Its pre-launch fit is 0.13, nearly twice as bad as the canonical 0.07 and
# still far below the noise. An analyst who ranked the two by fit, which is what we are all taught
# to do, would rank them the wrong way round. The left and middle maps show the difference: the
# canonical donors lie to the south and west, the 2S-Synth donors surround the star, some of them
# more than 50 km away. They are farther out than many unused neighbours, and they balance. (The
# dashed circle is the estimated 10 km here; in the earlier figure it was the true 20 km.)
#
# ## E · What the analyst can check without the truth
#
# ### Launches that never happened
#
# So far we have scored the estimators with the simulator's answer key. The analyst has none, but
# has 224 markets where nothing was launched. Take 30 of the distant ones, pretend each launched in
# week 11, and run both estimators on it with the other unexposed markets as donors. The true lift
# is zero every time, so each estimate is an error. The paper uses these errors three ways:
#
# - Regress the canonical placebo errors on the offset $s_j - \bar s_j$ between each placebo market
#   and its own barycentre. By Proposition 2, the coefficient estimates the slope of the front. Its
#   length is a **reference slope**.
# - The 90th percentile of what that regression leaves over is a **reference residual** $\gamma$, a
#   scale for $U$.
# - A **placebo rule** chooses between the estimators: take 2S-Synth if the canonical placebo
#   errors vary systematically over the map ($R^2$ above 0.15 in a regression on coordinates) or if
#   its placebo mean squared error is below 90% of the canonical one, and stay with the canonical
#   weights otherwise.
#
# ### A region instead of a point
#
# Proposition 3 adds the pieces up. For any weights,
#
# $$|c(W) - \tau| \leq B(W) = \|\nabla f(s_1)\|\,\|s_1 - \bar s_W\| + \frac{H}{2}\sum_j w_j d_{1j}^2 + \gamma + \Gamma\, Q(W),$$
#
# so $[c - B, c + B]$ contains the lift whenever the four constants are large enough. It is an
# identification region: it says how wrong the design could be, and it does not shrink with more
# weeks of data. We plug in the reference slope, $\gamma$ and $\Gamma^+$, and start with no
# curvature, $H = 0$.

# %%
def placebo_run(Y, i, T0, r, rng, n_placebo=30):
    """Canonical and 2S-Synth on distant untreated markets: launches that never happened."""
    gap = change(Y, T0)
    far = np.where(DIST[i] > 30)[0]
    js = rng.choice(far, min(n_placebo, len(far)), replace=False)
    clean = DIST[i] > r + 1e-6                                    # donors outside the estimated spillover zone
    rows = []
    for j in js:
        pj = np.where(clean & (np.arange(N) != j))[0]
        X0, x1 = Y[pj, :T0].T, Y[j, :T0]
        w = simplex_fit(X0, x1)
        v = two_stage(X0, x1, (XY[pj] - XY[j]).T / 10, exposure(j, pj, r), w)
        rows.append((j, gap[j] - w @ gap[pj], gap[j] - v @ gap[pj], *(XY[j] - w @ XY[pj])))
    P = pd.DataFrame(rows, columns=["market", "canonical", "2S", "dx", "dy"])
    A = np.c_[np.ones(len(P)), P.dx, P.dy]
    coef = np.linalg.lstsq(A, P.canonical, rcond=None)[0]
    gamma = np.quantile(np.abs(P.canonical - A @ coef), 0.90)      # what displacement does not explain
    C = np.c_[np.ones(len(P)), XY[P.market]]
    res = P.canonical - C @ np.linalg.lstsq(C, P.canonical, rcond=None)[0]
    r2, ratio = 1 - res.var() / P.canonical.var(), (P["2S"] ** 2).mean() / (P.canonical ** 2).mean()
    return dict(P=P, slope=coef[1:], G_ref=np.hypot(*coef[1:]), gamma=gamma, r2=r2, ratio=ratio,
                use_2s=bool(r2 > 0.15 or ratio < 0.9))


cal = placebo_run(Y, i1, T0, r_hat, np.random.default_rng(RANDOM_SEED))
print(f"30 placebo launches: RMSE canonical {np.sqrt((cal['P'].canonical ** 2).mean()):.2f},"
      f" 2S-Synth {np.sqrt((cal['P']['2S'] ** 2).mean()):.2f}")
print(f"placebo errors on coordinates: R^2 {cal['r2']:.2f}; mean squared error ratio {cal['ratio']:.2f};"
      f" rule picks {'2S-Synth' if cal['use_2s'] else 'canonical'}")
print(f"reference slope {cal['G_ref']:.3f} per km (truth {slope:.3f}); reference residual gamma {cal['gamma']:.2f}")


def half_width(w, i, pool, G, H, gamma, Gamma, r):
    """B(W) of Proposition 3."""
    off, d2 = geometry(w, i, pool)
    return G * off + H / 2 * d2 + gamma + Gamma * (exposure(i, pool, r) @ w)


BREAK_EVEN = 3.0
for nm, w, e_ in (("canonical", w_scm, est_scm), ("2S-Synth", w_2s, est_2s)):
    B = half_width(w, i1, pool, cal["G_ref"], 0.0, cal["gamma"], gamma_plus, r_hat)
    print(f"{nm:10s} estimate {e_:.2f}, B(W) {B:.2f}, region [{e_ - B:.2f}, {e_ + B:.2f}]")
b_flat = half_width(w_scm, i1, pool, 0.0, 0.0, cal["gamma"], gamma_plus, r_hat)
print(f"canonical margin over break-even {est_scm - BREAK_EVEN:.2f}, against {b_flat:.2f} of B(W) that needs no slope at all")
print(f"slope at which the canonical claim 'lift above 0' breaks: {(est_scm - b_flat) / off:.3f} per km")

# %% [markdown]
# The placebos see the front. The canonical estimator misses by 1.03 on launches that never
# happened, 2S-Synth by 0.57, a third of the mean squared error, and location explains 35% of the
# canonical errors. Both criteria of the rule are met and it picks 2S-Synth. The reference slope is
# 0.128 per kilometre against a true 0.155.
#
# Then the regions. With that slope the canonical design supports **0.10 to 6.57**: a pre-launch
# fit of 0.07 and a lift that could be almost anything. The 2S-Synth region is **1.68 to 2.62**. It
# contains the truth, excludes zero and excludes the break-even.

# %%
d2s = geometry(w_2s, i1, pool)[1]
Q2 = q1 @ w_2s
Hs = np.linspace(0, 0.02, 200)
base = {"lift above 0": est_2s - cal["gamma"], f"lift below {BREAK_EVEN:.0f}": BREAK_EVEN - est_2s - cal["gamma"]}
for k, m in base.items():
    print(f"2S-Synth, '{k}': H_break at Gamma = Gamma+ is {2 * max(m - gamma_plus * Q2, 0) / d2s:.4f} per km^2; Gamma_break at H = 0 is"
          f" {max(m, 0) / Q2 if Q2 > 1e-9 else np.inf:.1f}; exposure Q {Q2:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
P = cal["P"]
u = cal["slope"] / cal["G_ref"]
along = P[["dx", "dy"]].values @ u
ax.scatter(along, P.canonical, color=BLUE, s=28, label="canonical, 30 placebo launches")
ax.scatter(np.zeros(len(P)), P["2S"], color=AQUA, s=22, marker="D", alpha=0.7, label="2S-Synth, same launches")
xx = np.linspace(along.min() - 2, along.max() + 2, 2)
b0 = (P.canonical - along * cal["G_ref"]).mean()
ax.plot(xx, b0 + cal["G_ref"] * xx, color=RED, lw=1.8, label=f"slope {cal['G_ref']:.2f} per km")
ax.axhline(0, color=INK, lw=0.7)
ax.set_xlabel("offset from the barycentre, along the slope, km")
ax.set_ylabel("placebo lift, thousand \\$ per week")
ax.legend(fontsize=8)
ax.set_title("Placebo launches reveal the shock's slope", fontsize=10)
ax = axes[1]
G_ = np.linspace(0, 0.25, 200)
flat2 = half_width(w_2s, i1, pool, 0, 0, cal["gamma"], gamma_plus, r_hat)
off2 = geometry(w_2s, i1, pool)[0]
ax.fill_between(G_, est_scm - b_flat - G_ * off, est_scm + b_flat + G_ * off, color=BLUE, alpha=0.22, lw=0, label="canonical region")
ax.plot(G_, np.full_like(G_, est_scm), color=BLUE, lw=1.5)
ax.fill_between(G_, est_2s - flat2 - G_ * off2, est_2s + flat2 + G_ * off2, color=AQUA, alpha=0.35, lw=0, label="2S-Synth region")
ax.plot(G_, np.full_like(G_, est_2s), color=AQUA, lw=1.5, ls="-.")
ax.axhline(LIFT, color=INK, ls="--", lw=1.2, label="true lift")
ax.axhline(BREAK_EVEN, color=ORANGE, ls=":", lw=1.8, label="break-even")
ax.axvline(cal["G_ref"], color=RED, lw=1.2, label="slope from the placebos")
ax.set_xlabel("assumed slope of the shock, thousand \\$ per week per km")
ax.set_ylabel("lift, thousand \\$ per week")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("What each design can rule out", fontsize=10);

# %% [markdown]
# The breakdown values turn the question round: how bad would things have to be before a conclusion
# fails? The canonical claim that the lift clears 3 is over before geography enters, because its
# margin of 0.33 is smaller than the 0.47 that the residual and spillover allowances need. The
# weaker claim that the lift is positive survives slopes up to 0.132 per kilometre, barely more
# than the 0.128 the placebos measured.
#
# For 2S-Synth the slope has dropped out and curvature takes its place. The conclusion "above zero"
# holds up to a curvature of 0.0038 per square kilometre, and "below 3" up to 0.0009. Some
# intuition for the second number: with that curvature the front's slope would change by 0.0009 for
# each kilometre travelled, so by about 0.03 over the 30 km to a typical donor, a sixth of the
# slope itself. A front that is fairly straight at the scale of the donors supports the conclusion;
# one that bends more than that does not. Spillovers hardly matter to it: a donor inside the zone
# would have to gain almost 16 thousand dollars a week before the second conclusion failed, since
# only 3% of the weight is exposed.
#
# The left panel is the plot we would put in front of a sceptical colleague. The placebo errors
# line up along the offset from the barycentre with the slope of the front, and moving each
# placebo's barycentre home (green) removes the trend and leaves noise. The right panel shows the
# same thing as regions: the blue one opens with the assumed slope, the green one does not react to
# it.
#
# ## F · Was this region typical?
#
# ### The paper's simulation, rebuilt
#
# One region that we picked proves nothing about an estimator. We rebuild the paper's simulation
# study: 13 scenarios that differ in when the spatial influence is visible, how long and noisy the
# pre-period is, what shape the surface has, and where the test market sits. All use $\tau = 2$ and
# five weeks after launch, and none has spillovers, which is how we read the paper's Table 6 from
# the size of its errors.
#
# - **clean pre-period**: the front moves as an AR(1) throughout, 30 weeks before launch, low noise
#   ($\sigma = 0.5$). Standard synthetic control should do well.
# - **visible**: twice the slope ($K = 0.2$), with 10 or 30 weeks and low or high noise ($\sigma =
#   2$).
# - **short noisy**: 10 noisy weeks and a front that follows a random walk with $K = 0.3$, shaped
#   as a plane or as a **peak** of width 15 km centred on the test market.
# - **shock**: the story of this notebook with $\xi \sim N(0, 1)$, shaped as a plane or as a
#   **curved** surface (a plane plus eight waves of 40 km wavelength).
# - **boundary** and **outside the hull**: the shock again, with the test market near the border,
#   or where the donors cannot surround it.
# - **no spatial loading**: no front at all, where geography is a distraction and 2S-Synth should
#   lose.
#
# Two scenarios needed an interpretation. For the boundary we draw the test market from the trade
# areas 5 or 10 km from the border, and for "outside the hull" we use the four corners, the only
# places on a full grid that no average of the others can reach. The paper's construction may
# differ. Our first reading of "boundary" put the test market on the outermost line of the map,
# where 2S-Synth did much worse than the paper reports. We moved it inwards after seeing that, and
# kept the first version in the table as a row of our own.
#
# The paper uses 100 regions per scenario. We use 200, and we print a standard error next to every
# number: Monte Carlo for the canonical mean squared error, bootstrap over regions for the ratios.
# Every estimator sees the same regions.

# %%
SCENARIOS = {  # name: (simulator settings, the paper's Table 6: canonical MSE, then relative MSE of restricted, 2S, rule)
    "clean pre-period": (dict(when="always", T0=30, K=0.1), (0.066, 1.05, 1.07, 0.98)),
    "visible, 10 weeks, low noise": (dict(when="always", T0=10, K=0.2), (0.159, 0.98, 0.86, 0.94)),
    "visible, 30 weeks, low noise": (dict(when="always", T0=30, K=0.2), (0.065, 1.01, 1.08, 0.95)),
    "visible, 10 weeks, high noise": (dict(when="always", T0=10, K=0.2, sigma=2.0), (1.678, 1.08, 0.90, 0.96)),
    "visible, 30 weeks, high noise": (dict(when="always", T0=30, K=0.2, sigma=2.0), (0.902, 1.01, 1.08, 0.95)),
    "short noisy, gradient": (dict(when="walk", T0=10, K=0.3, sigma=2.0), (3.41, 1.02, 0.45, 0.58)),
    "short noisy, peak": (dict(kind="peak", when="walk", T0=10, K=0.3, sigma=2.0), (5.64, 18.0, 1.04, 1.02)),
    "shock, gradient": (dict(), (1.069, 1.01, 0.13, 0.14)),
    "shock, curved": (dict(kind="curved"), (0.283, 1.06, 1.03, 1.03)),
    "boundary": (dict(place="boundary"), (1.788, 1.17, 0.14, 0.12)),
    "outside the hull": (dict(place="corner"), (2.056, 1.07, 0.19, 0.17)),
    "on the map's edge (ours)": (dict(place="edge"), None),
    "no spatial loading, low noise": (dict(kind="none", when="always"), (0.13, 1.0, 1.11, 1.0)),
    "no spatial loading, high noise": (dict(kind="none", when="always", sigma=2.0), (1.589, 1.01, 0.98, 1.01)),
}


def study_one(seed, kw, placebo=True):
    rng = np.random.default_rng(seed)
    s = simulate_region(rng, **kw)
    Y, i, T0 = s["Y"], s["i"], s["T0"]
    pool, gap = np.delete(np.arange(N), i), change(Y, T0)
    X0, x1 = Y[pool, :T0].T, Y[i, :T0]
    r, Gam, _ = ring_range(Y, i, T0)
    q = exposure(i, pool, r)
    w = simplex_fit(X0, x1)
    wr = np.zeros(N - 1)
    wr[q == 0] = simplex_fit(X0[:, q == 0], x1)
    w2 = two_stage(X0, x1, (XY[pool] - XY[i]).T / 10, q, w)
    e = {k: gap[i] - v @ gap[pool] - LIFT for k, v in (("canonical", w), ("restricted", wr), ("2S-Synth", w2))}
    out = dict(e, r_hat=r, fit_scm=rmse_pre(w, Y, i, pool, T0), fit_2s=rmse_pre(w2, Y, i, pool, T0),
               off_scm=geometry(w, i, pool)[0], off_2s=geometry(w2, i, pool)[0])
    if placebo:
        c = placebo_run(Y, i, T0, r, rng)
        pick = w2 if c["use_2s"] else w
        out["placebo rule"] = e["2S-Synth"] if c["use_2s"] else e["canonical"]
        out["use_2s"] = c["use_2s"]
        flat = half_width(w, i, pool, 0, 0, c["gamma"], Gam, r)
        B1 = half_width(w, i, pool, c["G_ref"], 0, c["gamma"], Gam, r)
        B2 = half_width(w2, i, pool, c["G_ref"], s["H"], c["gamma"], Gam, r)
        out.update(cover_flat=abs(e["canonical"]) <= flat, cover_scm=abs(e["canonical"]) <= B1, cover_2s=abs(e["2S-Synth"]) <= B2,
                   width_flat=flat, width_scm=B1, width_2s=B2)
    return out, s


def rel_mse(R, col, base="canonical", n_boot=1000, seed=0):
    """Ratio of mean squared errors with a bootstrap standard error over replicates."""
    a, b = R[col].astype(float).values ** 2, R[base].astype(float).values ** 2
    I = np.random.default_rng(seed).integers(0, len(a), (n_boot, len(a)))
    return a.mean() / b.mean(), (a[I].mean(1) / b[I].mean(1)).std()


REPS = 200
t_st = time.time()
studies = {}
with ThreadPoolExecutor(4) as ex:
    for a, (name, (kw, _)) in enumerate(SCENARIOS.items()):
        studies[name] = pd.DataFrame([o for o, _ in ex.map(lambda k: study_one([RANDOM_SEED, a, k], kw), range(REPS))])
print(f"{len(SCENARIOS)} scenarios x {REPS} regions in {time.time() - t_st:.0f} s")
rows = []
for name, (_, paper) in SCENARIOS.items():
    R = studies[name]
    m2 = R.canonical ** 2
    row = {"scenario": name, "MSE": f"{m2.mean():.3f} ({m2.std() / np.sqrt(REPS):.3f})", "paper": f"{paper[0]:.3f}" if paper else "-"}
    for k, col in enumerate(("restricted", "2S-Synth", "placebo rule")):
        v, se = rel_mse(R, col)
        row[col] = f"{v:.2f} ({se:.2f})"
        row["paper" + " " * (k + 1)] = f"{paper[k + 1]:.2f}" if paper else "-"
    rows.append(row)
print("canonical MSE, then MSE relative to canonical, (standard errors) and the paper's Table 6")
print(pd.DataFrame(rows).to_string(index=False))
far_off = []  # the paper used 100 regions, so its error is about sqrt(2) times ours
for name, (_, paper) in SCENARIOS.items():
    if paper:
        m2 = studies[name].canonical ** 2
        cells = {"MSE": (m2.mean(), m2.std() / np.sqrt(REPS))} | {
            c: rel_mse(studies[name], c) for c in ("restricted", "2S-Synth", "placebo rule")}
        far_off += [(name, c, v, p, (v - p) / (se * np.sqrt(3))) for (c, (v, se)), p in zip(cells.items(), paper)]
far_off = pd.DataFrame(far_off, columns=["scenario", "quantity", "ours", "paper", "z"])
print(f"\n{(far_off.z.abs() <= 2).sum()} of {len(far_off)} numbers within two standard errors of the difference; the others:")
print(far_off[far_off.z.abs() > 2].round(2).to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(11, 5.6))
names = list(SCENARIOS)
yy = np.arange(len(names))[::-1]
for col, c, mk, dy in (("restricted", PURPLE, "s", 0.24), ("2S-Synth", AQUA, "D", 0.0), ("placebo rule", ORANGE, "o", -0.24)):
    v = np.array([rel_mse(studies[n], col) for n in names])
    ax.errorbar(v[:, 0], yy + dy, xerr=np.c_[np.minimum(1.96 * v[:, 1], v[:, 0] * 0.95), 1.96 * v[:, 1]].T, fmt=mk, color=c, ms=6,
                lw=1.4, label=f"{col}, ours")
    k = ("restricted", "2S-Synth", "placebo rule").index(col) + 1
    pp = [(SCENARIOS[n][1][k], y) for n, y in zip(names, yy) if SCENARIOS[n][1]]
    ax.plot([p[0] for p in pp], [p[1] + dy for p in pp], "|", color=INK, ms=13, mew=2, label="the paper's Table 6" if k == 1 else None)
ax.axvline(1, color=MUTED, lw=1, ls=":")
ax.set_xscale("log")
ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 20], ["0.05", "0.1", "0.2", "0.5", "1", "2", "5", "20"])
ax.set_yticks(yy, names)
ax.set_xlabel("mean squared error relative to canonical synthetic control (log scale; left of 1 is better)")
ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.02))
ax.set_title(f"Fourteen worlds, {REPS} regions each");

# %% [markdown]
# The broad picture replicates. Where the front arrives after launch with a straight slope,
# 2S-Synth cuts the mean squared error to **0.11** of the canonical one (0.03), against 0.13 in the
# paper. In the short noisy gradient it is 0.51 against 0.45, at the boundary 0.17 against 0.14.
# And it loses where the paper says it loses: with no front and low noise it is 1.11 times the
# canonical error, the same as in the paper, and around the peak 1.06 against 1.04, because a
# barycentre in the right place does nothing for a summit that only the test market stands on.
# Dropping the neighbours never helps by more than noise, and around the peak it is a disaster, 15
# times the canonical error (18 in the paper), since it throws away the only donors who share the
# summit. The placebo rule tracks the better of the two estimators within sampling error in most
# rows, which makes it the most useful single procedure in the table.
#
# Of the 52 numbers we can compare, 47 lie within two standard errors of the difference, if the
# paper's errors over 100 regions are $\sqrt 2$ times ours. The five that do not:
#
# - **Visible front, 10 weeks, high noise.** 2S-Synth gets 0.63 here and 0.90 in the paper, the
#   rule 0.63 against 0.96, and with 30 noisy weeks 2S-Synth gets 0.89 against 1.08. Location helps
#   more in our noisy regions than in the paper's. We do not know why.
# - **Outside the hull.** 0.59 for 2S-Synth and 0.48 for the rule, against 0.19 and 0.17. We think
#   our corners are a harsher placement than the paper's; the next table shows what they do to the
#   fit.
#
# Two smaller patterns stay inside the noise. Our canonical errors are larger than the paper's in
# all three scenarios with 30 weeks (0.113 against 0.066 in the clean one). And 2S-Synth gains a
# little in our clean pre-period (0.92) where it loses a little in the paper (1.07).
#
# One caution about the front itself. The mean squared errors in the shock scenarios average over
# many weak fronts and a few strong ones, since $\xi$ is normal. That is why their standard errors
# are large, and why a table of averages undersells the danger: the marketing lead gets one front,
# not two hundred.

# %%
diag = pd.DataFrame({name: dict(R[["fit_scm", "fit_2s", "off_scm", "off_2s"]].mean(), **{"r_hat = 10 km": (R.r_hat == 10).mean(),
                     "r_hat > 20 km": (R.r_hat > 20).mean(), "rule picks 2S": R.use_2s.mean()}) for name, R in studies.items()}).T
print(diag.astype(float).round(2).to_string())

# %% [markdown]
# The diagnostics explain the pattern. In the shock scenario the canonical barycentre sits 16 km
# from the test market on average, and stage 2 pays for moving it home with a pre-launch RMSE of
# 0.23 instead of 0.17. (The paper reports 0.24 against 0.17.) Where the pre-period already
# contains a straight front, the offset is a little smaller, 11 to 14 km, and does less harm
# because the fit has matched part of the front directly. The placebo rule picks 2S-Synth in 88% of
# the shock regions and 7% of those with no front and low noise.
#
# The rows for the edge and the corner also show what stage 1 costs. It puts location before
# everything else. On the outermost line, only donors on the same line can balance the test market;
# at a corner, a handful at most. The pre-launch error rises from about 0.25 to 0.9, and at the
# corner the barycentre still ends up 11 km away, because the cap on exposed donors rules out the
# nearest ones. The spatial error falls, the residual error rises, and the gain is a factor of two
# where it is a factor of nine in the interior.
#
# ### Does the region cover?

# %%
cov = pd.DataFrame({name: {"canonical, no slope": R.cover_flat.mean(), "canonical + slope": R.cover_scm.mean(), "2S-Synth": R.cover_2s.mean(),
                    "half-width: no slope": R.width_flat.mean(), "+ slope": R.width_scm.mean(), "2S": R.width_2s.mean()}
                    for name, R in studies.items()}).T
print("share of regions whose identification region contains the true lift, and mean half-widths")
print(cov.round(2).to_string())
R = studies["shock, gradient"]
print("\nshock gradient: share of regions where the estimate says 'above 3' although the lift is 2:",
      {c: round(float((R[c] + LIFT > BREAK_EVEN).mean()), 2) for c in ("canonical", "restricted", "2S-Synth", "placebo rule")})
strong = pd.DataFrame([study_one([RANDOM_SEED, 99, k], dict(xi=1.5, spill=(1.0, 20.0)), placebo=False)[0] for k in range(200)])
print("200 regions with the story's front (xi = 1.5) and spillovers:",
      {c: f"above 3 in {(strong[c] + LIFT > BREAK_EVEN).mean():.0%}, below 1 in {(strong[c] + LIFT < 1).mean():.0%}"
       for c in ("canonical", "restricted", "2S-Synth")})

# %% [markdown]
# The bare allowance $\gamma + \Gamma^+ Q$ around the canonical estimate covers the true lift in
# 58% of the shock regions, and in 52 to 58% near or beyond the border. That is the honest success
# rate of an interval that trusts the pre-launch fit. Adding the reference slope brings coverage to
# 90 to 100% everywhere, at the price of half-widths between one and four thousand dollars in the
# shock scenarios, on a lift of two. The 2S-Synth region, given the true curvature, covers 82 to
# 100% in the paper's scenarios, close to the 84 to 100% the paper reports for its regions, with a
# half-width of 0.66 for the straight shock. In the curved world the same formula needs a
# half-width of 5, because eight waves of 40 km bend a lot, and covers everything by saying little.
# At the outermost line it drops to 70%. A $\gamma$ taken from canonical placebos in the interior
# understates the residual error of a 2S-Synth market with hardly any donors to choose from.
#
# And the decision? With fronts of random size and direction, the canonical estimate clears the 3.0
# break-even in 9% of the shock regions although the lift is 2. For 2S-Synth it is 1%. The last
# line sets the front to the strength of our story, with the leaking campaign: now the canonical
# estimate says "above 3" in 22% of regions and "below 1" in 26%, where 2S-Synth says each in about
# 1%. Close to half of all analyses would be badly wrong, in either direction, with an excellent
# fit.
#
# ## G · Learn the shock instead of balancing it away
#
# ### The place where the front is visible
#
# 2S-Synth protects against a front it never looks at. That is its strength, since it needs no
# model of the front, and also a waste. After launch, 224 markets were hit by the same front and
# only a few of them heard the radio. Their changes draw a map of it (part A, middle panel). A
# model can read that map, predict what the front did at the test market, and return a posterior
# for the lift in place of a region whose constants we have to defend.
#
# For the 224 other markets, let $z_j = \Delta Y_j$ be the change after launch. We model
#
# $$z_j \sim N(m_j, \sigma), \qquad m_j = a + b' s_j + h(s_j) + g_{\text{ring}(j)} + \sum_{t \leq T_0} c_t\, \tilde Y_{jt},$$
#
# where $\tilde Y_{jt}$ is the market's own sales in pre-launch week $t$, centred across markets.
# Each term answers one of the three parts of the error.
#
# - $b' s_j$ is a **plane** and $h$ a Gaussian process of **bumps** around it, for the spatial
#   part.
# - $g$ is an effect for markets 0 to 10 km and 10 to 20 km from the campaign, for the
#   **spillover**. The rings come from the radio station's stated reach of 20 km, not from the
#   data.
# - $c$ lets a market's ten-week history predict its change, for the **residual** part. It does the
#   job that matching the pre-launch path does in a synthetic control. In the simulator the change
#   is a noisy linear function of the market's sensitivities, and the pre-launch path carries
#   information about those.
#
# The test market contributes no likelihood term. Its untreated change is predicted at its own
# location, with its own history and no spillover, and the lift is its observed change minus a draw
# from that prediction, residual noise included. With $b$, $h$, $g$ and $c$ all zero, the model is
# difference in differences.
#
# ### Priors in the data's own units
#
# A sensible prior scale for the front is the spread of the changes across markets, $u =
# \text{sd}(z)$, 3.5 here. The intercept is Normal$(0, u)$, each component of the slope Normal$(0,
# 0.5u)$ per 10 km, the height of the bumps $\eta$ HalfNormal$(0.5u)$, and $\sigma$
# HalfNormal$(u)$. The length-scale of the bumps is LogNormal$(\log 20, 0.3)$, mostly between 11
# and 36 km: shorter than the map, or they would be a plane, and longer than the 5 km between
# neighbours, or they would be noise. The spillover effects are Normal$(0, 1)$ in thousands of
# dollars, since a leak larger than the lift itself would be strange, and the coefficients on past
# weeks are Normal$(0, 0.5)$.
#
# The bumps are an HSGP approximation with 12 basis functions per axis. Two details of the
# parameterisation matter to the sampler. We remove from every basis function the plane that fits
# it best over the donor markets, so that $b$ and $h$ do not compete for the same tilt, and we
# rescale the basis so that $\eta$ is the typical height of the bumps whatever their length. Our
# first version did neither, and produced hundreds of divergences along the ridge where long, tall
# bumps imitate a plane.
#
# The same model has another use in part H. Given $(\ell, \eta, \sigma)$ everything else is
# Gaussian, so the coefficients integrate out exactly and a grid over the three remaining
# parameters gives the posterior of the lift in a few hundredths of a second. The function
# `surface_regression` does this with the exact kernel, which also makes it an independent check on
# the HSGP and on NUTS.

# %%
PRIOR = dict(a=1.0, b=0.5, c=0.5, g=1.0, eta=0.5, sigma=1.0, ell=(np.log(20.0), 0.3))
ELLS, ETAS, SIGS = np.geomspace(10, 40, 5), np.geomspace(0.01, 1.5, 7), np.geomspace(0.02, 1.5, 70)
PLANE = np.c_[np.ones(N), (XY - XY.mean(0)) / 10]


def off_plane(B, pool):
    """Remove from each column of B the plane that fits it best over the donor markets."""
    return B - PLANE @ np.linalg.lstsq(PLANE[pool], B[pool], rcond=None)[0]


KERNEL_ROOTS = []                                                # K = R R' for each length-scale, tiny eigenvalues dropped
for l in ELLS:
    ev_, U_ = np.linalg.eigh(np.exp(-DIST**2 / (2 * l**2)))
    KERNEL_ROOTS.append(U_[:, ev_ > 1e-3] * np.sqrt(ev_[ev_ > 1e-3]))


def surface_design(Y, i, T0):
    """Predictors for a market's change after launch: map position, spillover rings, centred pre-launch weeks."""
    pool = np.delete(np.arange(N), i)
    ring = np.c_[(DIST[i] > 0) & (DIST[i] <= 10 + 1e-6), (DIST[i] > 10 + 1e-6) & (DIST[i] <= 20 + 1e-6)].astype(float)
    pre = Y[:, :T0] - Y[pool, :T0].mean(0)
    z = change(Y, T0)
    return pool, z, z[pool].std(), ring, pre


def surface_regression(Y, i, T0, u=None):
    """Posterior mean and sd of the lift: coefficients integrated out exactly, (ell, eta, sigma) on a grid."""
    pool, z, u_, ring, pre = surface_design(Y, i, T0)
    u = u_ if u is None else u                                   # unit of the priors: sd of the donors' changes
    X = np.c_[PLANE, ring, pre] * np.r_[PRIOR["a"] * u, [PRIOR["b"] * u] * 2, [PRIOR["g"]] * 2, [PRIOR["c"]] * T0]
    al, be = PRIOR["ell"]
    v = (u * SIGS) ** 2
    lw, m, s2 = [], [], []
    for l, R in zip(ELLS, KERNEL_ROOTS):
        bumps = off_plane(R, pool)
        B = np.c_[X, bumps / np.sqrt((bumps**2).sum(1).mean())]
        G, bz = B[pool].T @ B[pool], B[pool].T @ z[pool]
        for e in ETAS:
            d = np.r_[np.ones(X.shape[1]), np.full(R.shape[1], e * u)]
            ev, V = np.linalg.eigh(G * d[:, None] * d)
            ev = np.clip(ev, 0, None)
            h, hi = V.T @ (d * bz), V.T @ (d * B[i])
            den = v[:, None] + ev
            quad = (z[pool] @ z[pool] - (h**2 / den).sum(1)) / v
            logdet = (len(pool) - len(ev)) * np.log(v) + np.log(den).sum(1)
            log_prior = (-0.5 * ((np.log(l) - al) / be) ** 2 - e**2 / (2 * PRIOR["eta"] ** 2) + np.log(e)
                         - SIGS**2 / (2 * PRIOR["sigma"] ** 2) + np.log(SIGS))
            lw.append(-0.5 * (quad + logdet) + log_prior)
            m.append((h * hi / den).sum(1))
            s2.append(v + (hi**2 * v[:, None] / den).sum(1))
    lw, m, s2 = map(np.concatenate, (lw, m, s2))
    p = np.exp(lw - lw.max())
    p /= p.sum()
    mean = p @ m
    return z[i] - mean, np.sqrt(p @ (s2 + m**2) - mean**2)


pool_, z1, u1, ring1, pre1 = surface_design(Y, i1, T0)


def surface_model(plane=True, bumps=True):
    """Change after launch in the 224 other markets: map surface + spillover rings + own pre-launch path."""
    coords = {"market": pool_, "axis": ["east", "north"], "ring": ["0-10 km", "10-20 km"], "week": np.arange(1, T0 + 1)}
    with pm.Model(coords=coords) as m:
        a = pm.Normal("a", 0.0, PRIOR["a"] * u1)
        g = pm.Normal("g", 0.0, PRIOR["g"], dims="ring")
        c = pm.Normal("c", 0.0, PRIOR["c"], dims="week")
        sigma = pm.HalfNormal("sigma", PRIOR["sigma"] * u1)
        surface = np.zeros(N)
        if plane:
            b = pm.Normal("b", 0.0, PRIOR["b"] * u1, dims="axis")
            surface = surface + PLANE[:, 1:] @ b
        if bumps:
            ell = pm.LogNormal("ell", *PRIOR["ell"])
            eta = pm.HalfNormal("eta", PRIOR["eta"] * u1)
            gp = pm.gp.HSGP(m=[12, 12], c=1.5, cov_func=pm.gp.cov.ExpQuad(2, ls=ell))
            phi, root_psd = gp.prior_linearized(XY - XY.mean(0))
            z = pm.Normal("z", 0.0, 1.0, shape=144)
            basis = off_plane(phi.eval(), pool_)
            height = pm.math.sqrt(((basis**2).mean(0) * root_psd**2).sum())   # so that eta is the bumps' typical size
            surface = surface + eta * (basis @ (root_psd * z)) / height
        if plane or bumps:
            surface = pm.Deterministic("surface", surface)
        mu = a + ring1 @ g + pre1 @ c + surface
        pm.Deterministic("untreated_mean", mu[i1])
        pm.Normal("y", mu[pool_], sigma, observed=gap[pool_], dims="market")
    return m


models = {"no map": surface_model(False, False), "plane": surface_model(True, False), "plane + bumps": surface_model()}
with models["plane + bumps"]:
    prior = pm.sample_prior_predictive(1000, random_seed=RANDOM_SEED)
py = prior.prior_predictive["y"].values.reshape(-1, N - 1)
print(f"spread of the changes across markets u = {u1:.2f}")
print("prior predictive change after launch, 5/50/95%:", np.quantile(py, [0.05, 0.5, 0.95]).round(1),
      "| observed:", np.quantile(gap[pool_], [0.05, 0.5, 0.95]).round(1))
ps = prior.prior["surface"].values.reshape(-1, N)
print("prior for the surface, spread across the map (max - min), 5/50/95%:", np.quantile(np.ptp(ps, axis=1), [0.05, 0.5, 0.95]).round(1),
      f"| true surface {np.ptp(region['f']):.1f}")

# %% [markdown]
# The prior predictive puts a market's change between $-13$ and $+13$ (90% of draws) against an
# observed $-5.8$ to 5.6, and lets the front differ by 8 to 42 between its lowest and highest
# points on the map, against a true 11.2. Wide, and on the right scale.
#
# We fit three versions: **no map**, which knows each market's history and the rings but not its
# location, **plane**, and **plane + bumps**. For the posterior predictive check we need a
# statistic that would expose a missing map, so we ask how much of the residual variance a
# quadratic surface over the coordinates explains, and compare it with what the model expects of
# its own replicated data.

# %%
QUAD = np.c_[PLANE, PLANE[:, 1] ** 2, PLANE[:, 2] ** 2, PLANE[:, 1] * PLANE[:, 2]][pool_]


def map_r2(e):
    """Share of the residual variance that a quadratic surface over the map explains; e is draws x 224."""
    e = e - e.mean(1, keepdims=True)
    fit_ = (QUAD @ np.linalg.lstsq(QUAD, e.T, rcond=None)[0]).T
    return (fit_**2).sum(1) / (e**2).sum(1)


fits, lifts, loos = {}, {}, {}
rs = np.random.default_rng(RANDOM_SEED)
for name, m in models.items():
    with m:
        idata = pm.sample(random_seed=RANDOM_SEED, progressbar=False, chains=4, target_accept=0.99)
        pm.compute_log_likelihood(idata, progressbar=False)
        pp = pm.sample_posterior_predictive(idata, random_seed=RANDOM_SEED, progressbar=False)
    free = [v.name for v in m.free_RVs]
    summ = az.summary(idata, var_names=free, round_to=4)
    print(f"{name:14s} divergences {int(idata.sample_stats['diverging'].sum())}, max r_hat {summ['r_hat'].max():.3f},"
          f" min bulk ESS {summ['ess_bulk'].min():.0f}")
    loos[name] = az.loo(idata)
    post = idata.posterior
    s_ = post["sigma"].values.ravel()
    lifts[name] = gap[i1] - (post["untreated_mean"].values.ravel() + s_ * rs.normal(size=s_.size))
    yrep = pp.posterior_predictive["y"].values.reshape(-1, N - 1)
    mean_fit = yrep.mean(0)
    obs_c, rep_c = map_r2((gap[pool_] - mean_fit)[None])[0], map_r2(yrep[::4] - mean_fit)
    lo_, hi_ = np.quantile(yrep, [0.05, 0.95], axis=0)
    print(f"{'':14s} 90% predictive intervals cover {np.mean((gap[pool_] >= lo_) & (gap[pool_] <= hi_)):.0%} of markets;"
          f" residual variance explained by the map"
          f" {obs_c:.1%}, replicated 95% range [{np.quantile(rep_c, 0.025):.1%}, {np.quantile(rep_c, 0.975):.1%}]")
    fits[name] = idata
print(az.compare(loos, round_to=1))

# %% [markdown]
# All three fits mix well ($\hat R$ at most 1.01, bulk ESS around 1,000 or more). The two smaller
# models have no divergences. The full one keeps a handful out of 4,000 draws at a target
# acceptance of 0.99, which we accept because the grid version below, with no sampler in it, gives
# the same answer.
#
# The check does its job. Without the map, location explains 11% of the residual variance where the
# model expects 0.5 to 7%, and leave-one-out cross-validation puts the model 251 points of expected
# log predictive density behind, with a standard error of 13. Note what did not flag it: its 90%
# predictive intervals cover 93% of the markets. A model can be calibrated on average over the map
# and wrong in every particular place. With a plane the leftover pattern is gone (1.1%), and the
# bumps add nothing, as they should in a region where the front is a plane; LOO cannot tell the
# last two apart.

# %%
full = fits["plane + bumps"]
summ = az.summary(full, var_names=["a", "b", "g", "sigma", "ell", "eta"], round_to=2)
print(summ[["mean", "sd", "eti89_lb", "eti89_ub", "ess_bulk", "r_hat"]])
ring_true = [region["spill"][pool_][ring1[pool_, k] == 1].mean() for k in (0, 1)]
print("true mean spillover in the two rings:", np.round(ring_true, 2))
lean = np.linalg.lstsq(PLANE[pool_], pre1[pool_], rcond=None)[0]             # each pre-launch week's own plane
c_ = full.posterior["c"].values.reshape(-1, T0)
b_ = full.posterior["b"].values.reshape(-1, 2)
print(f"slope of the surface alone {np.hypot(*b_.T).mean() / 10:.3f} per km; with the part that runs through the pre-launch weeks"
      f" {np.hypot(*(b_ + c_ @ lean[1:].T).T).mean() / 10:.3f}; truth {slope:.3f}")
tab = pd.DataFrame({k: dict(mean=v.mean(), sd=v.std(), low=np.quantile(v, 0.025), high=np.quantile(v, 0.975),
                            **{"P(lift > 0)": (v > 0).mean(), f"P(lift > {BREAK_EVEN:.0f})": (v > BREAK_EVEN).mean()})
                    for k, v in lifts.items()}).T
print(tab.round(3).to_string())
m_, s_ = surface_regression(Y, i1, T0)
print(f"same model, coefficients integrated out on a grid: mean {m_:.2f}, sd {s_:.2f}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.35]})
sf = full.posterior["surface"].values.reshape(-1, N) + c_ @ (PLANE @ lean).T
sf = sf - sf[:, [i1]]
tr_ = region["f"] - region["f"][i1]
vm = np.abs(tr_).max()
grid_map(axes[0], sf.mean(0), "The shock's map, posterior mean", vmax=vm, cbar=False)
grid_map(axes[1], tr_, "The shock's map, truth", vmax=vm)
for ax in axes[:2]:
    star(ax, i1)
axes[0].set_ylabel("km north")
ax = axes[2]
xs = np.linspace(-1, 7, 300)
for (k, v), c, ls in zip(lifts.items(), (MUTED, PURPLE, ORANGE), (":", "--", "-")):
    ax.plot(xs, gaussian_kde(v)(xs), color=c, ls=ls, lw=2.2, label=f"PyMC, {k}")
ax.axvline(LIFT, color=INK, lw=1.4, label="true lift")
ax.axvline(BREAK_EVEN, color=RED, ls=":", lw=1.8, label="break-even")
ax.plot([est_scm], [0.06], "v", color=BLUE, ms=9, label="canonical")
ax.plot([est_2s], [0.06], "D", color=AQUA, ms=8, label="2S-Synth")
ax.set_xlabel("lift, thousand \\$ per week")
ax.set_ylabel("posterior density")
ax.set_yticks([])
ax.legend(fontsize=8)
ax.set_title("The lift, with and without the map", fontsize=10);

# %% [markdown]
# The plane model says **2.14** (sd 0.31) and the full model **2.13** (sd 0.33, 95% interval 1.5 to
# 2.8), against a truth of 2 and the 2S-Synth estimate of 2.15. The probability that the lift
# clears the break-even of 3 is below 1%. Without the map the posterior is 3.0 with a standard
# deviation of 1.0, a coin flip on the only question that matters. It is at least an honest coin
# flip: the front enters that model as unexplained noise of the right size, where the canonical
# weights report 3.33 with a beautiful fit and no hint of trouble.
#
# The model also returns things the weights cannot. The spillovers are 0.72 (sd 0.11) in the first
# ring and 0.23 (sd 0.08) in the second, against true averages of 0.63 and 0.23. The ring estimate
# of part D had a standard error of 0.39 for the same first ring; knowing the shape of the front
# makes the leak visible. The surface's own slope is 0.135 per kilometre, short of the true 0.155.
# Most of the gap has a reason: the front was faintly present before launch, so part of its
# footprint runs through the pre-launch weeks and their coefficients, and adding that part back
# gives 0.147. The left map in the figure includes it. We did not trace the last 0.008. The grid
# gives 2.12 (sd 0.33) without a sampler, in agreement with NUTS.
#
# There is a subtlety in reading the interval. It carries the residual noise of one market over
# five weeks and the uncertainty about the front, under the assumption that the front is a plane
# plus bumps of the prior's size and scale. The identification region of part E makes a different
# promise, one that holds for any front whose constants are bounded. They answer different
# questions, and neither replaces the other.
#
# ## H · Nineteen worlds
#
# ### Same regions, same seeds
#
# We take the first 100 regions of each scenario of part F, the very same draws, and run the grid
# version of the full model beside the weighting estimators. We add five worlds: the paper's two
# spillover settings ($\Gamma = 1$ reaching 20 km, $\Gamma = 3$ reaching 10 km), each with a
# straight front and with none, for which we do not compare against the paper's numbers, and a
# **cliff** of our own, a front that stops dead at a line passing within 10 km of the test market,
# where neither a slope nor a smooth bump is the right idea.

# %%
def model_study(a, kw, reps=100, u=None):
    """The surface model on the same simulated regions as part E (same seeds), beside the weighting estimators."""
    def one(k):
        o, s = study_one([RANDOM_SEED, a, k], kw, placebo=False)
        m, sd = surface_regression(s["Y"], s["i"], s["T0"], u)
        return dict(o, surface=m - LIFT, sd=sd, covered=abs(m - LIFT) < 1.96 * sd)
    with ThreadPoolExecutor(4) as ex:
        return pd.DataFrame(list(ex.map(one, range(reps))))


t_m = time.time()
extra = {  # worlds of our own, or whose numbers in the paper we do not compare with
    "shock gradient, spill 1 to 20 km": dict(spill=(1.0, 20.0)),
    "shock gradient, spill 3 to 10 km": dict(spill=(3.0, 10.0)),
    "no spatial, spill 1 to 20 km": dict(kind="none", when="always", spill=(1.0, 20.0)),
    "no spatial, spill 3 to 10 km": dict(kind="none", when="always", spill=(3.0, 10.0)),
    "cliff near the test market": dict(kind="cliff", K=0.4),
}
worlds = {name: (a, kw) for a, (name, (kw, _)) in enumerate(SCENARIOS.items())}
worlds.update({name: (50 + a, kw) for a, (name, kw) in enumerate(extra.items())})
model_runs = {name: model_study(a, kw) for name, (a, kw) in worlds.items()}
rows = []
for name, R in model_runs.items():
    row = {"world": name, "canonical MSE": f"{(R.canonical ** 2).mean():.3f}"}
    for col in ("restricted", "2S-Synth", "surface"):
        v, se = rel_mse(R, col)
        row[col] = f"{v:.2f} ({se:.2f})"
    row.update({"surface / 2S": "{:.2f} ({:.2f})".format(*rel_mse(R, "surface", "2S-Synth")), "95% coverage": f"{R.covered.mean():.0%}",
                "posterior sd": f"{R.sd.mean():.2f}", "RMSE": f"{np.sqrt((R.surface ** 2).mean()):.2f}"})
    rows.append(row)
print(f"{len(worlds)} worlds x 100 regions in {time.time() - t_m:.0f} s")
print(pd.DataFrame(rows).to_string(index=False))
R = model_study(*worlds["short noisy, peak"], u=1.0)
print("\npeak world again, with the priors fixed in thousands of dollars: relative MSE {:.2f} ({:.2f}),".format(*rel_mse(R, "surface")),
      f"95% intervals cover {R.covered.mean():.0%}")

# %%
fig, ax = plt.subplots(figsize=(11, 6.2))
nm_ = list(worlds)
yy = np.arange(len(nm_))[::-1]
for col, c, mk, dy in (("2S-Synth", AQUA, "D", 0.14), ("surface", ORANGE, "o", -0.14)):
    v = np.array([rel_mse(model_runs[n], col) for n in nm_])
    ax.errorbar(v[:, 0], yy + dy, xerr=np.c_[np.minimum(1.96 * v[:, 1], v[:, 0] * 0.95), 1.96 * v[:, 1]].T, fmt=mk, color=c, ms=6,
                lw=1.4, label={"surface": "surface model"}.get(col, col))
for n, y_ in zip(nm_, yy):
    ax.text(5.2, y_, f"{model_runs[n].covered.mean():.0%}", va="center", fontsize=9, color=INK)
ax.text(3.4, len(nm_) - 0.35, "95% interval covers", fontsize=8, color=INK, va="bottom")
ax.set_ylim(-0.7, len(nm_) + 0.5)
ax.axvline(1, color=MUTED, lw=1, ls=":")
ax.set_xscale("log")
ax.set_xlim(0.025, 7.5)
ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2], ["0.05", "0.1", "0.2", "0.5", "1", "2"])
ax.set_yticks(yy, nm_)
ax.set_xlabel("mean squared error relative to canonical synthetic control (log scale; left of 1 is better)")
ax.legend(fontsize=8, loc="lower left")
ax.set_title("Moving the donors against modelling the shock, 100 regions per world", fontsize=11);

# %% [markdown]
# The surface model has the smaller mean squared error than 2S-Synth in 17 of 19 worlds. The gap is
# modest for the straight shock (a ratio of 0.86, one and a half standard errors from one), about a
# factor of two for the curved shock and the peak, and more than ten at the corner and on the edge,
# where a plane fitted to 224 markets extrapolates 5 km without effort and a convex combination
# cannot. With no front at all it does not pay the price that 2S-Synth pays (0.72 of the canonical
# error at low noise, against 1.23). The two worlds where it is not ahead are the ones with
# $\sigma = 2$ where history and location say least, and there all methods are close.
#
# Its 95% intervals cover between 90 and 100% in 17 worlds (each figure has a Monte Carlo error of
# two to three points). The exceptions are informative. Around the peak, coverage is 86%: the
# summit of the front coincides with the test market, the nearest donors stand on its shoulder, and
# no data can say how pointed the summit is. At the cliff it is 85%, since the test market's side
# of the line is a guess when the line passes between it and its neighbours. In both, the errors
# remain smaller than those of any weighting scheme we tried.
#
# The peak also taught us about the prior. Our first version set the scales in fixed thousands of
# dollars, which suited the story region. The last line of the output repeats the peak world with
# those fixed scales: the error is 1.28 times the canonical one instead of 0.50, and the 95%
# intervals cover 63%. A summit that is often more than ten thousand dollars high, met by a prior
# that expects bumps of less than one, gets shrunk where it matters most. We changed the prior to
# the data's own units after seeing that, for all worlds at once.
#
# Dropping the neighbours finds its one home here too. With no front and a strong leak over 10 km
# it has the smallest error of the three weighting estimators (0.86 of the canonical one), the case
# it was invented for.
#
# Before anyone retires synthetic control: this comparison is played on the model's home ground.
# The simulator is linear and Gaussian, the changes really are a smooth surface plus a linear
# function of history plus noise, and there are 224 donors to learn from. With 20 donor markets, or
# a front that respects a mountain range, the surface would lean on its prior, and the weighting
# estimator's indifference to the shape of the front would be worth more. What the study supports
# is that the post-launch map of the untouched markets holds information about the shock that a
# weighting estimator leaves unused.
#
# ## What goes to the marketing lead
#
# One page. The campaign lifted sales in the test market by about **\$2,100 a week**, with a 95%
# interval from about \$1,500 to \$2,800. That is real and it is below the \$3,000 the package
# costs, with less than a one in a hundred chance that the truth is above it. Do not buy the
# 40-market roll-out at this price; at 70% of the price it would about break even, and that is the
# negotiation to have with the radio station.
#
# The earlier figure of \$3,300 came from comparing the test market with trade areas to its south
# and west, which matched its sales history and missed the cold front. Two independent repairs, one
# that rebalances the comparison around the test market and one that maps the front from the other
# 224 markets, agree to within a hundred dollars. The plot of placebo launches goes on the back of
# the page, because it is what convinced us.
#
# About \$700 a week also shows up in each trade area within 10 km. We would mention it without
# banking it: it is a third of the lift again, multiplied by a dozen neighbours, and a campaign
# judged on its whole footprint could look very different from one judged on its own trade area.
# That question deserves its own test, with a design that expects the spillover.
#
# ## Summary
#
# - **Fit does not see geography.** The canonical synthetic control matched ten pre-launch weeks
#   with an RMSE of 0.07 and reported a lift of 3.33 against a truth of 2. Its barycentre sat 21.6
#   km from the test market, and the front did the rest: a spatial error of $+1.56$, against
#   $-0.13$ for the residual and $-0.10$ for spillovers.
# - **Dropping the neighbours solves the smaller problem.** It gave 2.80 here, never improved the
#   mean squared error by more than noise in worlds without spillovers, and multiplied it by 15
#   around a peak.
# - **2S-Synth puts the barycentre home first.** It gave 2.15 with a worse fit (0.13). Over 200
#   regions with a straight shock its mean squared error was 0.11 (se 0.03) of the canonical one
#   (paper: 0.13). It loses a little with no front (1.11) and near a peak (1.06), and most of its
#   advantage goes at the map's edge.
# - **Placebo launches make it checkable.** Regressed on the barycentre offset they recovered a
#   slope of 0.128 per km (truth 0.155), and the paper's rule based on them picked 2S-Synth in 88%
#   of shock regions and 7% of the clean ones without a front.
# - **The identification region is wide or it is wrong.** Trusting the fit covered the truth in 58%
#   of shock regions; adding the reference slope gave 98% with a half-width of 2.0. The 2S-Synth
#   region covered 91% with a half-width of 0.66, given the true curvature.
# - **The front is on the map for a model to learn.** The PyMC surface model gave 2.13 (95%
#   interval 1.5 to 2.8), estimated both spillover rings, and beat 2S-Synth in 17 of 19 simulated
#   worlds, with intervals that covered 90% or more except at a peak (86%) and a cliff (85%). It
#   was tested on simulators that share its linear structure.
# - **The replication mostly holds.** 47 of 52 comparable numbers in the paper's Table 6 are within
#   two standard errors. We find 2S-Synth better than reported with a noisy pre-period (0.63
#   against 0.90) and worse outside the hull (0.59 against 0.19), where our test market sits on a
#   corner of the map.
#
# ## Try it yourself
#
# 1. **Fewer donors.** Keep a random 30 of the 224 donors and rerun parts D and G. Watch stage 1:
#    how far is $p^\ast$ from the test market now, and does the surface model's interval widen
#    enough to keep covering?
# 2. **A front that was there before.** Set `when="always"` and `K=0.2` for the story region with
#    `T0=40`. At what length of pre-period does the canonical fit start to see the front, and does
#    the placebo rule notice?
# 3. **Weekly lifts.** Replace the change $z_j$ by the five post-launch weeks and give the surface
#    a random-walk multiplier over weeks. Does the posterior for a lift that decays week by week
#    stay narrow enough to be useful?

# %%
print(f"notebook run time {(time.time() - T_START) / 60:.1f} minutes")
