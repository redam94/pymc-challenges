# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E143 · When the whole distribution moves: geodesic synthetic control for order values
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: weekly **order-value distributions** (about 400 orders per market-week) for one test DMA and 24 donor DMAs, 16 weeks before and 6 weeks during a **free-shipping-over-\$50** campaign, each distribution stored as 49 quantiles. The same orders are drawn with and without the campaign, so the counterfactual distribution is known exactly. Then 600 further simulated studies in six scenarios. No public data set records market-level order distributions next to the distribution that would have happened without a campaign |
# | **You will learn** | Why an outcome that is a **whole distribution** needs a geometry before it needs a model · **Wasserstein-2** for one-dimensional distributions: quantile functions, geodesics as straight lines between quantile functions, Fréchet means as averaged quantiles, and **geodesic transport** $Q_\beta \circ F_\alpha \circ Q_\omega$ · **geodesic synthetic control** with Dirichlet simplex weights in PyMC: prior predictive, NUTS, diagnostics, an optimizer check and a posterior predictive check · the **augmented** (AGSC) and **synthetic difference-in-differences** (GSDID) versions of Kurisu, Zhou, Otsu & Müller (2026, arXiv 2612.10472), with Fréchet regression and week-specific **time weights** · how often an **additive** correction produces a "quantile function" that runs downhill, and what rearranging it costs · effects a marketer reads: the **share of orders above \$50**, average order value, **quantile treatment effects** · uncertainty from the weights and from **donor placebos moved along geodesics** · bias, accuracy and interval coverage over 600 simulated studies |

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
from scipy.optimize import nnls
from scipy.special import expit

RANDOM_SEED = 143
rng = np.random.default_rng(RANDOM_SEED)
az.style.use("arviz-variat")
logging.getLogger("pymc").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="arviz")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="All-NaN slice")
sys.modules.pop("jax", None)  # arviz leaves a lazy jax stub that makes matplotlib import all of JAX
pd.set_option("display.width", 160)
T_START = time.time()

BLUE, ORANGE, AQUA, PURPLE, RED = "#2a78d6", "#eb6834", "#1baf7a", "#8c5ac8", "#c8384e"
INK, MUTED, LIGHT = "#222222", "#8a8984", "#d9d8d3"
print(f"PyMC {pm.__version__}, ArviZ {az.__version__}")

# %% [markdown]
# ## The setting
#
# A home-goods retailer ships everywhere in the country, and every February its baskets shrink. The
# holiday rush is over, gift orders have gone, and the orders that remain are refills, small
# replacements and the \$24.99 starter bundle that new customers buy to try the brand. Shipping a \$30
# order costs the retailer almost as much as shipping an \$80 one, so the growth team wants larger
# baskets more than it wants more orders. Its idea for this year is a **free-shipping threshold**:
# orders of \$50 or more ship free. The team switched it on in one large, affluent metro, the test
# DMA, for six weeks from the start of February, and left the other 24 markets alone.
#
# The finance lead has one question for the post-mortem, and it is sharper than "did the average
# order go up". Free shipping above \$50 can work in two ways. Customers who would have checked out
# at \$38 or \$44 can add a candle and clear the threshold, which is the behaviour the team paid for.
# Or customers who were going to spend \$70 anyway simply stop paying for shipping, which is a pure
# subsidy. The two stories predict different **shapes**: the first pulls orders out of a band just
# below \$50 and piles them just above it, the second leaves the shape alone. The average order value
# barely separates them, because moving a few orders from \$44 to \$54 is a small change in a mean
# that the whole distribution carries. What finance wants is the share of orders at \$50 or more,
# against the share there would have been, and a picture of which orders moved.
#
# With one treated market and a pool of untreated ones, the natural tool is **synthetic control**
# (Abadie, Diamond & Hainmueller 2010): weight the donor markets so that their combination tracks
# the test DMA before the campaign, and read the combination's campaign weeks as the counterfactual.
# E34 did this in PyMC for a weekly count of new customers, with Dirichlet weights on the simplex.
# Here the outcome in each market-week is a distribution of about 400 order values, and the obvious
# shortcuts all lose something. Running E34 on the weekly mean throws away the shape. Running it
# separately on each quantile gives 49 sets of weights that need not describe one synthetic market.
# Running it on the share above \$50 answers one question and cannot draw the picture.
#
# Distributions do not live in a vector space, but one-dimensional distributions have a geometry
# that is almost as convenient. Under the **Wasserstein-2** distance a distribution is represented
# by its quantile function, the shortest path between two distributions moves each quantile in a
# straight line, and a weighted average of distributions averages their quantile functions.
# Gunsilius (2023) built a distributional synthetic control on exactly this. **Kurisu, Zhou, Otsu &
# Müller (2026), "Geodesic Synthetic Control: Augmentation and Difference-in-Differences" (arXiv
# 2612.10472)** take the next step. The two most useful refinements of synthetic control in the last
# few years both correct the synthetic unit by adding something: the augmented synthetic control of
# Ben-Michael, Feller & Rothstein (2021) adds an outcome model's estimate of the remaining bias, and
# the synthetic difference-in-differences of Arkhangelsky et al. (2021) adds the donors' change over
# time to the treated unit's own past. Adding is not available in a space of distributions, and
# Kurisu et al. replace each addition with a **geodesic transport**: the displacement that carries
# one distribution to another is applied to a third. Their augmented estimator (AGSC) uses unit
# weights plus an outcome regression, their difference-in-differences estimator (GSDID) uses unit
# weights and time weights, and they show that the GSDID counterfactual is identified under either a
# synthetic-control-type matching condition or a **geodesic parallel trends** condition. Their error
# bounds separate population bias, noise and estimation error, and their simulations, on covariance
# matrices, show gains under level imbalance and heterogeneous trends.
#
# The paper's application is mortality, Russia's age-at-death distribution after the Soviet
# collapse. Ours is a retailer's order book, which brings two features their setting lacks. Order
# values have **price points**, so the distributions have near-atoms where many customers pay the
# same amount, and the test DMA is a market **larger and more seasonal** than any donor. Both turn
# out to matter, and the first one is where an additive correction visibly breaks.
#
# | part | question | tool |
# |---|---|---|
# | A | What do the data look like, and what did the campaign really do? | a simulation that draws every order twice, with and without the campaign |
# | B | How do we average, compare and move distributions? | quantile functions, Wasserstein geodesics, the transport map |
# | C | How well can a weighted pool of donors mimic the test DMA? | geodesic synthetic control in PyMC: prior predictive, NUTS, optimizer check, posterior predictive check |
# | D | What do the augmented and differenced versions add, and what does an additive shortcut break? | Fréchet regression, time weights, AGSC, GSDID, effects with uncertainty |
# | E | Which method should we trust, and when? | 600 simulated studies in six scenarios: accuracy, validity, coverage |

# %% [markdown]
# ## A · Orders in twenty-five markets
#
# ### The simulation
#
# Each market $j$ has a **basket index** $a_j$, a standardised measure of local income that the
# retailer knows from its CRM. The 24 donor markets spread evenly from $a = -1$ to $a = 1$, and the
# test DMA sits at $a = 1.4$, beyond the richest donor. An order in market $j$ and week $t$ has log
# value
#
# $$\log V = \mu_j + 0.2\, b_j f_t + g_t + e_{jt} + z, \qquad
#   z \sim \begin{cases} N(0.75, 0.3^2) & \text{large basket, probability } p_j \\ N(0, 0.4^2) & \text{otherwise,} \end{cases}$$
#
# with the market level $\mu_j = \log 40 + 0.22\, a_j + 0.08\,\epsilon_j$ (8% of it unexplained by
# the basket index), the share of large baskets $p_j = \operatorname{logit}^{-1}(-1 + 0.7\, a_j)$, a
# national **season factor** $f_t$ that climbs from mid-October to a holiday peak in week 10 and
# falls into a January slump by week 16, a small national wobble $g_t$, and a 3% market-week shock
# $e_{jt}$. The seasonal **loading** $b_j = 1 + 0.8\, a_j$ makes richer markets swing harder with
# the season, and the test DMA, with $b = 2.12$, swings harder than every donor. On top of this, a
# share $s_j$ of each market's orders is the \$24.99 starter bundle, uniform between 0 and 20% for
# donors and 15% for the test DMA, so every distribution has a near-atom at one price.
#
# In the six campaign weeks the season factor sits around $-0.3$, between the holiday peak and the
# January trough. In the test DMA each order is drawn first without the campaign, and then an order
# between \$35 and \$50 is topped up to $50 + \text{Exponential}(\text{mean } 4)$ with probability
# $0.6\,((v - 35)/15)^{0.7}$: a customer \$2 short almost always adds something, a customer \$14 short
# rarely does. Because both versions of every order exist, the untreated distribution in each
# campaign week is known exactly. It is a **realised** counterfactual, with the same weekly noise as
# the observed data, which is the honest target for a synthetic control: no estimator can predict
# that week's noise, and part E keeps that floor in view.
#
# Every distribution is stored as its quantile function at 49 levels, $u = 0.02, 0.04, \dots, 0.98$.
# That is how a retailer would keep it in a warehouse table, and as part B shows, it is also the
# coordinate system the geometry wants.

# %%
U = np.arange(1, 50) / 50          # 49 quantile levels, 0.02 to 0.98
THRESH, BOX = 50.0, 24.99           # free-shipping threshold; price of the starter bundle
J, T0, K = 24, 16, 6                # donor markets, weeks before, weeks of campaign
LOAD = 0.20                         # seasonal swing in log order value per unit of the season factor
F_PRE = np.interp(np.arange(T0), [0, 9, 15], [0.0, 1.0, -0.8])  # mid-Oct -> holiday peak -> January slump


def simulate_markets(rng, scen="hetero", atoms=True, f_post=-0.3, n_mean=400, keep_orders=False):
    """Weekly order-value distributions (as quantile functions on U) for one test DMA (row 0) and J donors.

    scen: "balanced" (test DMA inside the donors' range), "level" (outside, same seasonality),
    "hetero" (outside, and more seasonal than any donor), "omitted" (inside, seasonality not
    predictable from the basket index).
    """
    T = T0 + K
    a = np.concatenate([[1.4 if scen in ("level", "hetero") else 0.5], np.linspace(-1, 1, J)])
    if scen == "level":
        b = np.ones(J + 1)
    elif scen in ("hetero", "balanced"):
        b = 1 + 0.8 * a
    else:  # omitted: donors come in pairs at each basket index, one very seasonal and one flat
        a = np.concatenate([[0.5], np.repeat(np.linspace(-1, 1, J // 2), 2)])
        b = np.concatenate([[1.6], np.tile([1.8, 0.2], J // 2)])
    mu = np.log(40) + 0.22 * a + 0.08 * rng.standard_normal(J + 1)  # 8% of level not explained by a
    p_big = expit(-1.0 + 0.7 * a)                                   # share of large baskets
    s_box = np.concatenate([[0.15], rng.uniform(0.0, 0.2, J)]) if atoms else np.zeros(J + 1)
    f = np.concatenate([F_PRE, f_post + 0.1 * rng.standard_normal(K)])
    g = 0.03 * np.sin(np.arange(T) / 2.5)                           # a small national wobble
    e = 0.03 * rng.standard_normal((J + 1, T))                      # market-week shocks
    n = rng.poisson(n_mean, (J + 1, T))
    Q = np.empty((J + 1, T, U.size))
    Q0 = np.empty((K, U.size))                                      # test DMA, campaign weeks, no campaign
    orders = {}
    for j in range(J + 1):
        for t in range(T):
            m = n[j, t]
            big = rng.random(m) < p_big[j]
            z = np.where(big, rng.normal(0.75, 0.3, m), rng.normal(0.0, 0.4, m))
            v = np.exp(mu[j] + LOAD * b[j] * f[t] + g[t] + e[j, t] + z)
            v = np.where(rng.random(m) < s_box[j], BOX + rng.normal(0, 0.05, m), v)
            if j == 0 and t >= T0:  # the campaign: orders just short of $50 get topped up over it
                Q0[t - T0] = np.quantile(v, U)
                if keep_orders and t == T0:
                    orders["untreated"] = v.copy()
                gap = np.clip(v - 35, 0, None) / 15
                move = (v >= 35) & (v < THRESH) & (rng.random(m) < 0.6 * gap ** 0.7)
                v = np.where(move, THRESH + rng.exponential(4.0, m), v)
                if keep_orders and t == T0:
                    orders["treated"] = v.copy()
            Q[j, t] = np.quantile(v, U)
    return dict(Q=Q, Q0=Q0, a=a, b=b, f=f, n=n, s_box=s_box, orders=orders)


def share_above(q, x=THRESH):
    """Share of orders at or above x for each quantile function (rows) on the grid U."""
    q = np.atleast_2d(q)
    return np.array([1 - np.interp(x, qq, U) for qq in q])


d = simulate_markets(rng, "hetero", keep_orders=True)
Q, Q0, A_IDX = d["Q"], d["Q0"], d["a"]
obs_post = Q[0, T0:]
true_share = share_above(obs_post) - share_above(Q0)
print(f"orders per market-week: median {np.median(d['n']):.0f} (range {d['n'].min()}-{d['n'].max()})")
print(f"test DMA basket index {A_IDX[0]:.1f}; donors span {A_IDX[1:].min():.0f} to {A_IDX[1:].max():.0f}")
print("true weekly effect on the share of orders >= $50 (percentage points):", np.round(100 * true_share, 1))
print(f"true average effect: {100 * true_share.mean():.1f} pp on the quantile grid; "
      f"week 17 alone: {100 * true_share[0]:.1f} pp on the grid, "
      f"{100 * ((d['orders']['treated'] >= THRESH).mean() - (d['orders']['untreated'] >= THRESH).mean()):.1f} pp counting raw orders")
TRUE_EFF = true_share.mean()
TRUE_AOV = (obs_post - Q0).mean()
print(f"true effect on the average order value (mean of the 49 quantiles): ${TRUE_AOV:.2f}")

# %%
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axs[0]
for j in range(1, J + 1):
    ax.plot(U, Q[j, 2], color=LIGHT, lw=0.9)
ax.plot(U, Q[0, 2], color=ORANGE, lw=2.2, label="test DMA")
ax.plot([], [], color=LIGHT, label="24 donor DMAs")
ax.axhline(THRESH, color=MUTED, ls=":", lw=1)
ax.set_xlabel("quantile level u")
ax.set_ylabel("order value ($)")
ax.set_title("Quantile functions, week 3", loc="left", fontsize=10)
ax.legend(fontsize=8)
ax = axs[1]
med = Q[:, :, U.size // 2]
for j in range(1, J + 1):
    ax.plot(np.arange(1, T0 + K + 1), med[j], color=LIGHT, lw=0.9)
ax.plot(np.arange(1, T0 + K + 1), med[0], color=ORANGE, lw=2.2, marker="o", ms=3, label="test DMA, observed")
ax.plot(np.arange(T0 + 1, T0 + K + 1), Q0[:, U.size // 2], color=INK, ls="--",
        lw=1.3, label="test DMA, no campaign (truth)")
ax.axvspan(T0 + 0.5, T0 + K + 0.5, color=ORANGE, alpha=0.08, lw=0)
ax.set_xlabel("week (campaign from week 17)")
ax.set_ylabel("median order value ($)")
ax.set_title("Median order value by week", loc="left", fontsize=10)
ax.legend(fontsize=8)
ax = axs[2]
bins = np.arange(0, 160, 2.5)
ax.hist(d["orders"]["untreated"], bins=bins, color=MUTED, alpha=0.5, label="no campaign (truth)")
ax.hist(d["orders"]["treated"], bins=bins, histtype="step", color=ORANGE, lw=1.6, label="campaign (observed)")
ax.axvline(THRESH, color=INK, ls=":", lw=1)
ax.set_xlabel("order value ($)")
ax.set_ylabel("orders")
ax.set_title("Test DMA, week 17: the same orders twice", loc="left", fontsize=10)
ax.legend(fontsize=8);

# %% [markdown]
# The left panel shows the problem in one picture. Between about the 30th and the 85th percentile
# the test DMA's quantile function lies above every donor's: in that range no donor sells baskets
# that large, so no convex combination of donors can either. Below that, every curve runs flat at
# \$24.99 for a while, because the starter bundle takes a block of quantile levels in each market.
# The middle panel adds the season. The test DMA's median order climbs from about \$63 in October to
# just over \$100 at the holiday peak and drops to \$45 by the end of January; the donors move in the
# same direction but less. During the campaign the observed median (orange) and the median without
# the campaign (dashed) are almost the same line, which is the first hint that a summary statistic
# will miss what happened.
#
# The right panel is week 17, the first campaign week, with the same orders drawn twice. Without the
# campaign (grey) the orders between \$35 and \$50 form a shoulder; with it (orange) that shoulder is
# mostly gone and a pile appears just above \$50. The spike at \$25 is the starter bundle, which the
# campaign does not touch. On the quantile grid the true effect on the share of orders at \$50 or
# more is 4 to 6 percentage points in each week, **4.7 points** on average, while the average order
# value moves by only **\$0.53**. Counting raw orders in week 17 gives 7.2 points against 6.0 on the
# grid: 49 quantiles interpolated linearly cannot see the sharp hole the campaign digs below \$50.
# Every estimate below is compared with the grid's own truth, so this resolution loss affects all
# methods equally, and a finer grid is one of the exercises.

# %% [markdown]
# ## B · A geometry for distributions
#
# ### Wasserstein-2 on the line
#
# For two distributions $\mu$ and $\nu$ on the real line with quantile functions $Q_\mu$ and
# $Q_\nu$,
#
# $$d_W(\mu, \nu)^2 = \int_0^1 \big(Q_\mu(u) - Q_\nu(u)\big)^2\,du .$$
#
# The distance compares the cheapest order in one market with the cheapest in the other, the median
# with the median, and so on: it is the cost of the optimal transport plan, which in one dimension
# never crosses. Three facts follow, and the whole notebook rests on them.
#
# 1. **Geodesics are straight lines between quantile functions.** The path
#    $Q_s = (1 - s)\,Q_\mu + s\,Q_\nu$, $s \in [0, 1]$, stays inside the space (an average of two
#    increasing functions is increasing) and has $d_W(Q_r, Q_s) = |r - s|\, d_W(\mu, \nu)$.
# 2. **The weighted Fréchet mean averages quantile functions.** The distribution that minimises
#    $\sum_j w_j\, d_W^2(\cdot, \mu_j)$ has quantile function $\sum_j w_j Q_{\mu_j}$. A synthetic
#    market with weights $w$ is therefore $\sum_j w_j Q_j$, and synthetic control's fitting
#    criterion becomes a least squares problem in quantile coordinates.
# 3. **Displacements can be moved.** The optimal map that carries $\alpha$ onto $\beta$ is
#    $T_{\alpha,\beta} = Q_\beta \circ F_\alpha$: take an order value, find its rank in $\alpha$,
#    return the value with the same rank in $\beta$. Kurisu et al. define the **geodesic transport**
#    of a third distribution $\omega$ along that displacement as the push-forward of $\omega$
#    through the same map,
#
# $$Q_{\Gamma_{\alpha,\beta}(\omega)} = Q_\beta \circ F_\alpha \circ Q_\omega .$$
#
# It satisfies $\Gamma_{\alpha,\beta}(\alpha) = \beta$, and it is the distributional version of the
# Euclidean $\omega + (\beta - \alpha)$. Since $Q_\beta$, $F_\alpha$ and $Q_\omega$ are all
# increasing, so is the composition: **the result is always a valid quantile function**.
#
# The additive shortcut, $Q_\omega + (Q_\beta - Q_\alpha)$, is what one writes by treating quantile
# functions as vectors. It agrees with the transport when the three distributions differ by shifts,
# and it is monotone only as long as $Q_\omega$ rises faster than $Q_\alpha - Q_\beta$ wherever the
# latter rises. A price point makes $Q_\omega$ almost flat over a block of quantile levels, so any
# shrinking displacement that lands on that block pushes the sum downhill. That is the failure to
# look for in part D.
#
# The paper states the transport for distributions with continuous, strictly increasing distribution
# functions on a common compact interval. Ours have near-atoms, and the test DMA reaches beyond the
# donors' range, so $F_\alpha$ is sometimes asked about an order value larger than anything in
# $\alpha$. We use the piecewise-linear quantile function through the 49 grid values (the 5-cent
# jitter around the \$24.99 bundle keeps it strictly increasing), and beyond either end of $Q_\alpha$
# we extend the map $T_{\alpha,\beta}$ with its end ratio,
# $T(x) = x\,Q_\beta(u_{\text{end}})/Q_\alpha(u_{\text{end}})$. That extension is our own choice,
# natural for prices that scale with the season; the paper does not settle it, and a market far
# outside the donors' range would make the choice matter more than it does here.

# %%
def transport(qa, qb, qw):
    """Quantile function of Gamma_{a,b}(w) = Q_b o F_a o Q_w in 1-D Wasserstein-2.
    Outside [Q_a(u_1), Q_a(u_G)] the map keeps its end ratio Q_b/Q_a (our extension, for positive values)."""
    out = np.interp(np.interp(qw, qa, U), U, qb)
    out = np.where(qw < qa[0], qw * qb[0] / qa[0], out)
    return np.where(qw > qa[-1], qw * qb[-1] / qa[-1], out)


def w2(q1, q2):
    """Wasserstein-2 distance between quantile functions on U (last axis)."""
    return np.sqrt(np.mean((q1 - q2) ** 2, axis=-1))


def draws_from_q(q, n, r):
    return np.interp(r.random(n), U, q)


r_ = np.random.default_rng(1)
qa, qb = Q[1, 9], Q[J, 9]  # the smallest-basket and the largest-basket donor, holiday week 10
fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
ax = axs[0]
for s, col in [(0, BLUE), (0.5, PURPLE), (1, ORANGE)]:
    ax.plot(U, (1 - s) * qa + s * qb, color=col, lw=1.8, label=f"s = {s}")
ax.set_xlabel("quantile level u")
ax.set_ylabel("order value ($), week 10")
ax.set_title("A geodesic: interpolate the quantile functions", loc="left", fontsize=10)
ax.legend(fontsize=8)
ax = axs[1]
bins = np.arange(0, 250, 6)
mid = 0.5 * (bins[1:] + bins[:-1])
dens = lambda v: np.histogram(v, bins=bins, density=True)[0]
ax.plot(mid, dens(draws_from_q(qa, 40000, r_)), color=BLUE, lw=1.3, label="DMA 01")
ax.plot(mid, dens(draws_from_q(qb, 40000, r_)), color=ORANGE, lw=1.3, label="DMA 24")
ax.fill_between(mid, dens(draws_from_q(0.5 * qa + 0.5 * qb, 40000, r_)), color=PURPLE, alpha=0.35, lw=0,
                label="Wasserstein midpoint")
mix = np.concatenate([draws_from_q(qa, 20000, r_), draws_from_q(qb, 20000, r_)])
ax.plot(mid, dens(mix), color=INK, ls="--", lw=1.2, label="50/50 mixture")
ax.set_xlabel("order value ($)")
ax.set_title("Averaging quantiles versus mixing customers", loc="left", fontsize=10)
ax.legend(fontsize=8)
ax = axs[2]
x = np.linspace(10, 160, 400)
Tmap = transport(qa, qb, x)
ax.plot(x, Tmap, color=PURPLE, lw=1.8, label="optimal map from DMA 01 to DMA 24")
ax.plot(x, x, color=MUTED, ls=":", lw=1)
ax.set_xlabel("order value in DMA 01 ($)")
ax.set_ylabel("matched order value in DMA 24 ($)")
ax.set_title("The map that moves one onto the other", loc="left", fontsize=10)
ax.legend(fontsize=8);

# %% [markdown]
# The left panel is a geodesic between the smallest-basket donor and the largest-basket donor in the
# holiday week: the midpoint ($s = 0.5$) is a market whose every quantile is halfway between theirs.
# The middle panel shows why that differs from pooling their customers. The 50/50 mixture keeps both
# markets' shapes, one on top of the other; the Wasserstein midpoint is one market of intermediate
# size, with its mass between the two. A synthetic control built on Fréchet means therefore asks
# "which weighted market of intermediate size looks like the test DMA", which is the question we
# want, rather than "which blend of customers". The right panel is the optimal map from one to the
# other. It follows the diagonal up to the \$24.99 bundle, which both markets share, and then climbs
# well above it: a \$50 order in DMA 01 has the rank of an order of about \$135 in DMA 24 that week.
# That function is what "DMA 24 has larger baskets" means once the comparison is made rank by rank.

# %% [markdown]
# ## C · Geodesic synthetic control in PyMC
#
# ### The model
#
# Geodesic synthetic control (GSC) picks simplex weights that minimise the mean squared Wasserstein
# distance between the test DMA and the weighted donors over the 16 weeks before the campaign:
#
# $$\hat w = \arg\min_{w \in \Delta^{J-1}} \frac{1}{T_0} \sum_{t=1}^{T_0} d_W^2\Big(Y_{1t},\ \textstyle\sum_j w_j Y_{jt}\Big)
#   = \arg\min_{w} \frac{1}{T_0} \sum_{t} \int_0^1 \Big(Q_{1t}(u) - \sum_j w_j Q_{jt}(u)\Big)^2 du .$$
#
# The Bayesian version follows E34: Dirichlet weights, and the criterion turned into a likelihood,
#
# $$Q_{1t}(u_g) \sim N\Big(\sum_j w_j Q_{jt}(u_g),\ \sigma\Big), \qquad w \sim \text{Dirichlet}(1, \dots, 1), \qquad
#   \sigma \sim \text{HalfNormal}(10).$$
#
# Its log-likelihood is $-\tfrac{T_0 G}{2\sigma^2}$ times the grid version of the paper's criterion,
# so the posterior mode in $w$ is the paper's $\hat w$, and an optimizer gives a direct check.
# Treating the 49 quantiles of a week as independent is the weak point: neighbouring quantiles of
# one sample share most of their noise, and the posterior predictive check measures how much that
# matters. We do not add an intercept, as E34 did on the log scale. In this geometry an intercept is
# a shift of every quantile by the same number of dollars, which is exactly the kind of additive
# correction the rest of the notebook replaces.
#
# ### Prior predictive check
#
# What do the weights allow before seeing any data? Dirichlet(1) on 24 donors is flat on the
# simplex, which concentrates synthetic markets near the donors' average, and the most extreme
# synthetic market is the single largest donor.

# %%
X_PRE = Q[1:, :T0].transpose(1, 2, 0)  # (week, u, donor)
coords = {"donor": [f"DMA {j:02d}" for j in range(1, J + 1)], "week": np.arange(1, T0 + 1), "u": U}
with pm.Model(coords=coords) as gsc_model:
    w = pm.Dirichlet("w", a=np.ones(J), dims="donor")
    sigma = pm.HalfNormal("sigma", 10.0)
    mu = pt.tensordot(pt.as_tensor(X_PRE), w, axes=[[2], [0]])
    pm.Normal("y", mu=mu, sigma=sigma, observed=Q[0, :T0], dims=("week", "u"))
    prior = pm.sample_prior_predictive(1000, random_seed=RANDOM_SEED)

w_prior = prior.prior["w"].to_numpy().reshape(-1, J)
synth_prior = w_prior @ Q[1:, 2]  # synthetic week-3 quantile functions under the prior
above = np.mean(np.all(Q[0, 2][None, U > 0.5] > synth_prior[:, U > 0.5], axis=1))
print(f"prior draws whose synthetic market lies below the test DMA at every quantile above the median: {above:.0%}")
print(f"largest donor's week-3 quantiles above the median are below the test DMA's at "
      f"{np.mean(Q[J, 2, U > 0.5] < Q[0, 2, U > 0.5]):.0%} of levels")

fig, ax = plt.subplots(figsize=(7.5, 4))
lo, hi = np.quantile(synth_prior, [0.05, 0.95], axis=0)
ax.fill_between(U, lo, hi, color=BLUE, alpha=0.2, lw=0, label="prior synthetic DMA, 90%")
for s in range(15):
    ax.plot(U, synth_prior[s], color=BLUE, lw=0.6, alpha=0.6)
ax.plot(U, Q[1:, 2].max(0), color=MUTED, ls="--", lw=1.2, label="highest donor at each u")
ax.plot(U, Q[0, 2], color=ORANGE, lw=2.2, label="test DMA")
ax.set_xlabel("quantile level u")
ax.set_ylabel("order value ($), week 3")
ax.set_title("Prior predictive: Dirichlet(1) weights over 24 donors", loc="left", fontsize=10)
ax.legend(fontsize=8);

# %% [markdown]
# Every one of the 1,000 prior draws lies below the test DMA at every quantile above the median, and
# the richest donor alone, DMA 24, is below it at every one of those levels too. The dashed line,
# the highest donor at each quantile level separately, reaches the test DMA only above the 75th
# percentile, and different donors supply it at different levels, so no single weight vector can
# follow it. The test DMA is outside the convex hull of the donors over much of its distribution,
# and no posterior can fix that: the best a convex combination can do is put its weight on the
# largest markets. This is the "level imbalance" setting of the paper, and the reason AGSC and GSDID
# exist.
#
# ### Fit and diagnostics

# %%
t_ = time.time()
with gsc_model:
    idata = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
print(f"sampling took {time.time() - t_:.0f} s; tuning steps {idata.posterior.attrs.get('tuning_steps')}")
rh, ess = az.rhat(idata), az.ess(idata)
print(f"divergences {int(idata.sample_stats['diverging'].sum())}; max r_hat "
      f"{max(float(rh[v].max()) for v in rh.data_vars):.3f}; min bulk ESS {min(float(ess[v].min()) for v in ess.data_vars):.0f}")
print(az.summary(idata, var_names=["sigma"], round_to=2))


def simplex_ls(A, y):
    """min ||y - A w||^2 with w >= 0, sum(w) = 1: NNLS with a row of ones weighted 100x the largest column."""
    M = 100 * np.linalg.norm(A, axis=0).max()
    w_, _ = nnls(np.vstack([A, M * np.ones(A.shape[1])]), np.append(y, M), maxiter=10 * A.shape[1] + 100)
    return w_ / w_.sum()


def gsc_weights(Q, T0):
    """The paper's criterion: mean squared W2 distance over the pre-period, minimised on the simplex."""
    return simplex_ls(Q[1:, :T0].reshape(Q.shape[0] - 1, -1).T, Q[0, :T0].ravel())


W_DRAWS = idata.posterior["w"].to_numpy().reshape(-1, J)
w_opt = gsc_weights(Q, T0)
tab = pd.DataFrame({"posterior mean": W_DRAWS.mean(0), "90% lower": np.quantile(W_DRAWS, 0.05, 0),
                    "90% upper": np.quantile(W_DRAWS, 0.95, 0), "optimizer": w_opt,
                    "basket index": A_IDX[1:]}, index=coords["donor"])
print(tab[tab["posterior mean"] > 0.01].round(3).to_string())
print(f"posterior mean weight on the other {int((tab['posterior mean'] <= 0.01).sum())} donors: "
      f"{tab.loc[tab['posterior mean'] <= 0.01, 'posterior mean'].sum():.3f}")

# %% [markdown]
# Sampling took a few seconds with no divergences, $\hat R \le 1.004$ and a smallest bulk ESS above
# 1,200; nutpie used its default 400 tuning steps. The posterior puts 0.46 on DMA 22, 0.32 on DMA 24
# and 0.20 on DMA 23, three of the four richest donors, and 0.016 in total on the other 20. The
# optimizer, solving the paper's criterion directly (non-negative least squares with a heavily
# weighted row of ones to enforce the sum), lands on 0.45, 0.20 and 0.35, inside the posterior's 90%
# intervals. The posterior is narrow: each large weight is pinned down to within about $\pm 0.05$ to
# $\pm 0.07$. It is narrow because the likelihood counts $16 \times 49 = 784$ independent
# observations, and we check that next.
#
# A word on the optimizer, since it cost us an hour. A first version weighted the row of ones by a
# fixed 1,000; with quantile values in the hundreds of dollars that row was weaker than the data,
# the solution did not sum to one before renormalising, and the "optimum" sat far from the
# posterior. Scaling the row to 100 times the largest donor column fixed it, and the posterior was
# the check that caught it.
#
# ### Posterior predictive check
#
# Two summaries of the pre-period residual $Q_{1t}(u) - \sum_j w_j Q_{jt}(u)$, for each posterior
# draw: its average over weeks at each quantile level, and its average over quantile levels in each
# week. The replicated residuals come from the model's own noise.

# %%
sig = idata.posterior["sigma"].to_numpy().ravel()
r_pp = np.random.default_rng(RANDOM_SEED + 1)
sel = r_pp.choice(W_DRAWS.shape[0], 1000, replace=False)
mu_draws = np.einsum("sj,jtg->stg", W_DRAWS[sel], Q[1:, :T0])                  # (draw, week, u)
y_rep = mu_draws + sig[sel, None, None] * r_pp.standard_normal(mu_draws.shape)
resid_obs = Q[0, :T0][None] - mu_draws                                          # realised residuals per draw
resid_rep = y_rep - mu_draws
lo, hi = np.quantile(y_rep, [0.05, 0.95], axis=0)
inside = np.mean((Q[0, :T0] >= lo) & (Q[0, :T0] <= hi))
print(f"observed pre-period quantiles inside their 90% posterior predictive interval: {inside:.0%}")
by_u = resid_obs.mean(axis=1)                                                   # (draw, u)
by_week = resid_obs.mean(axis=2)                                                # (draw, week)
print("mean residual by quantile level (u = 0.1, 0.3, 0.5, 0.7, 0.9):",
      np.round(by_u.mean(0)[[4, 14, 24, 34, 44]], 1))
print("mean residual by week:", np.round(by_week.mean(0), 1))
print(f"lag-1 correlation of residuals across adjacent quantile levels: "
      f"{np.corrcoef(resid_obs.mean(0)[:, :-1].ravel(), resid_obs.mean(0)[:, 1:].ravel())[0, 1]:.2f}")

fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
ax = axs[0]
ax.fill_between(U, *np.quantile(resid_rep.mean(axis=1), [0.05, 0.95], axis=0), color=MUTED, alpha=0.3, lw=0,
                label="replicated, 90%")
ax.plot(U, np.median(by_u, 0), color=ORANGE, lw=2, label="observed")
ax.axhline(0, color=INK, lw=0.8)
ax.set_xlabel("quantile level u")
ax.set_ylabel("test DMA minus synthetic ($)")
ax.set_title("Residual by quantile level, averaged over 16 weeks", loc="left", fontsize=10)
ax.legend(fontsize=8)
ax = axs[1]
wk = np.arange(1, T0 + 1)
ax.fill_between(wk, *np.quantile(resid_rep.mean(axis=2), [0.05, 0.95], axis=0), color=MUTED, alpha=0.3, lw=0,
                label="replicated, 90%")
ax.plot(wk, np.median(by_week, 0), color=ORANGE, lw=2, marker="o", ms=3, label="observed")
ax2 = ax.twinx()
ax2.plot(wk, F_PRE, color=PURPLE, lw=1, ls="--")
ax2.set_ylabel("season factor", color=PURPLE)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xlabel("week")
ax.set_ylabel("test DMA minus synthetic ($)")
ax.set_title("Residual by week, averaged over quantile levels", loc="left", fontsize=10)
ax.legend(fontsize=8, loc="upper left");

# %% [markdown]
# Pointwise the model looks fine: 90% of the 784 observed pre-period quantiles fall inside their 90%
# posterior predictive intervals. The two summaries tell a different story. By quantile level, the
# test DMA sits about \$5 above the synthetic market from the median to the 70th percentile and about
# \$2 below it near the 10th, far outside what independent noise could produce: the synthetic market
# has the right average size but the wrong shape. By week, the residual follows the season factor
# (dashed): the test DMA is \$10 to \$15 above the synthetic market in the holiday weeks 8 to 10 and
# about \$5 below it in the January weeks 13, 14 and 16. The test DMA swings harder with the season
# than any weighted donor can, and the synthetic control splits the difference, too low at the peak
# and too high in the trough. Residuals at neighbouring quantile levels correlate at 0.97, so each
# week carries far fewer than 49 independent numbers, and the weights' posterior is too narrow by a
# wide margin.
#
# None of this shows in r_hat or ESS, which describe the sampler. It shows in the posterior
# predictive check, and it is the bias that the next part tries to remove. The campaign weeks sit at
# a season factor of about $-0.3$, between the two regimes, so it is not obvious in advance which
# way plain GSC will miss.

# %% [markdown]
# ## D · Augmenting and differencing along geodesics
#
# ### Two ways to correct a synthetic market along geodesics
#
# **AGSC** adds an outcome model. For each campaign week $t$ we fit a regression $\hat m_t$ of the
# donors' week-$t$ distributions on pre-period features $Z_j$, predict the test DMA,
# $\hat m_t(Z_1)$, and predict the synthetic market,
# $\hat m_t^{(w)} = \sum_j \hat w_j\, \hat m_t(Z_j)$ (a Fréchet mean). The gap between the two
# predictions is the regression's estimate of what the weights failed to match, and AGSC moves the
# GSC counterfactual along it:
#
# $$\hat Y^{\text{AGSC}}_{1t} = \Gamma_{\hat m_t^{(\hat w)},\ \hat m_t(Z_1)}\big(\hat Y^{\text{GSC}}_{1t}\big), \qquad
#   Q = Q_{\hat m_t(Z_1)} \circ F_{\hat m_t^{(\hat w)}} \circ Q_{\hat Y^{\text{GSC}}_{1t}} .$$
#
# In Euclidean space this is Ben-Michael et al.'s
# $\hat m_t(Z_1) + \sum_j \hat w_j\{Y_{jt} - \hat m_t(Z_j)\}$. The regression is a **global Fréchet
# regression** (Petersen & Müller 2019), which in Wasserstein-2 on the line is ordinary least
# squares at each quantile level followed by a projection back onto increasing functions. We use the
# rearrangement of Chernozhukov, Fernández-Val & Galichon (2010), sorting the fitted values, instead
# of the exact $L^2$ projection, which is a small simplification of our own. The paper's simulations
# regress on one observed covariate. Its definition allows any pre-period features, and ours are the
# basket index $a_j$ and the market's own pre-period average quantile at the same level, a lagged
# outcome in the spirit of Ben-Michael et al. With $a_j$ alone, the 8% of each market's level that
# the basket index does not explain stays in the correction, and in a first version AGSC was worse
# than plain GSC for that reason.
#
# **GSDID** adds time weights. For campaign week $t$, weights $\hat\lambda^{[t]}$ on the 16 pre
# weeks are chosen so that, for the donors, the $\lambda$-weighted average of their pre-period
# distributions reproduces their week-$t$ distribution as closely as possible. Then the donors'
# displacement from that weighted past to week $t$ is applied to the test DMA's own weighted past:
#
# $$\hat Y^{\text{GSDID}}_{1t} = \Gamma_{\,Y^{(\hat w, \hat\lambda)}_{\text{donors, pre}},\ Y^{(\hat w)}_{\text{donors},t}}\big(Y^{(\hat\lambda)}_{1,\text{pre}}\big), \qquad
#   Q = Q_{\sum_j \hat w_j Y_{jt}} \circ F_{\sum_j \hat w_j \sum_s \hat\lambda_s Y_{js}} \circ Q_{\sum_s \hat\lambda_s Y_{1s}} .$$
#
# The paper's main GSDID target is the Fréchet mean over all post weeks with one set of time
# weights; its Remark 4 gives the week-specific weights $\hat\lambda^{[t]}$ used here, and the next
# cell shows why we need them. In Euclidean space the formula is Arkhangelsky et al.'s synthetic
# DiD. Identification needs either the synthetic-control condition (the same weights reproduce the
# test DMA in every relevant aggregate) or **geodesic parallel trends**: the donors' displacement,
# transported, lands on the test DMA's untreated distribution. Exact balance in levels is not
# required, and that is the point for a market outside the donors' range. The unit weights are the
# GSC weights.
#
# Next to the two, we compute their **additive** versions,
# $\hat Y^{\text{GSC}} + \hat m_t(Z_1) - \hat m_t^{(\hat w)}$ and
# $Y^{(\hat\lambda)}_1 + Y^{(\hat w)}_t - Y^{(\hat w, \hat\lambda)}_{\text{pre}}$ in quantile
# coordinates (each rearranged afterwards so that its effects can be computed), plain GSC, the
# regression alone, and a geodesic DiD (GDID) with equal unit and time weights. In this part all
# methods use the optimizer's weights; the posterior returns for the uncertainty.

# %%
def time_weights(Q, T0, t):
    """lambda^[t]: simplex weights on pre weeks that reproduce every donor's week-t quantile function."""
    D = Q[1:]
    return simplex_ls(D[:, :T0].transpose(1, 0, 2).reshape(T0, -1).T, D[:, t].ravel())


def frechet_reg(Q, a, t, T0):
    """Per quantile level u: OLS of the donors' Q_jt(u) on (1, a_j, pre-period mean Q_j(u)).
    Returns fitted quantile functions for every unit, rearranged (sorted) so that each is valid."""
    pre = Q[:, :T0].mean(1)
    X = np.stack([np.ones_like(pre), np.broadcast_to(a[:, None], pre.shape), pre], -1)  # (unit, u, 3)
    Xd = X[1:].transpose(1, 0, 2)
    beta = np.linalg.solve(Xd.transpose(0, 2, 1) @ Xd, Xd.transpose(0, 2, 1) @ Q[1:, t].T[..., None])[..., 0]
    return np.sort(np.einsum("jgk,gk->jg", X, beta), axis=1)


NAMES = ["GSC", "Regression", "AGSC", "AGSC additive", "GSDID", "GSDID additive", "GDID"]


def methods(Q, a, T0, w=None, lams=None):
    """Counterfactual quantile functions (K, G) of row 0 for every post week and every method.
    Also returns the additive corrections before rearrangement, to check them."""
    J1, T, G = Q.shape
    w = gsc_weights(Q, T0) if w is None else w
    lams = np.array([time_weights(Q, T0, t) for t in range(T0, T)]) if lams is None else lams
    wu, lu = np.full(J1 - 1, 1 / (J1 - 1)), np.full(T0, 1 / T0)
    out = {k: [] for k in NAMES}
    raw = {"AGSC additive": [], "GSDID additive": []}
    for i, t in enumerate(range(T0, T)):
        gsc = w @ Q[1:, t]
        m = frechet_reg(Q, a, t, T0)
        m1, mw = m[0], w @ m[1:]
        pre_c = np.einsum("j,t,jtg->g", w, lams[i], Q[1:, :T0])
        pre_1 = lams[i] @ Q[0, :T0]
        raw["AGSC additive"].append(gsc + m1 - mw)
        raw["GSDID additive"].append(pre_1 + gsc - pre_c)
        out["GSC"].append(gsc)
        out["Regression"].append(m1)
        out["AGSC"].append(transport(mw, m1, gsc))
        out["AGSC additive"].append(np.sort(raw["AGSC additive"][-1]))
        out["GSDID"].append(transport(pre_c, gsc, pre_1))
        out["GSDID additive"].append(np.sort(raw["GSDID additive"][-1]))
        out["GDID"].append(transport(np.einsum("j,t,jtg->g", wu, lu, Q[1:, :T0]), wu @ Q[1:, t], lu @ Q[0, :T0]))
    return {k: np.array(v) for k, v in out.items()}, {k: np.array(v) for k, v in raw.items()}, w, lams


est, raw, _, LAMS = methods(Q, A_IDX, T0, w=w_opt)
fig, ax = plt.subplots(figsize=(9, 2.8))
im = ax.imshow(LAMS, aspect="auto", cmap="Blues", vmin=0)
ax.set_xticks(range(T0), labels=range(1, T0 + 1))
ax.set_yticks(range(K), labels=range(T0 + 1, T0 + K + 1))
ax.set_xlabel("pre-period week")
ax.set_ylabel("campaign week")
ax.set_title("Time weights: which pre weeks look like each campaign week (donors only)", loc="left", fontsize=10)
fig.colorbar(im, ax=ax, shrink=0.8);
print("season factor of the weeks with weight > 0.1:", sorted({round(float(F_PRE[s]), 2) for s in np.nonzero(LAMS > 0.1)[1]}))
print("season factor in the campaign weeks:", np.round(d["f"][T0:], 2))

# %% [markdown]
# The time weights do what they were built for. The campaign weeks sit at a season factor between
# $-0.22$ and $-0.44$, a part of the year no single pre week resembles, and the weights build each
# one mostly from the January weeks 14 to 16 (season factor $-0.2$ to $-0.8$), with smaller weights
# spread over the autumn weeks 1 to 7. Week 20 also borrows from the holiday weeks 9 and 10; a
# quantile average of a peak week and a trough week is another way to make a middling week. None of
# this uses the test DMA, whose own pre weeks are only the thing being transported.
#
# ### A first attempt: the post-period Fréchet mean
#
# Our first GSDID followed the paper's main definition and targeted the Fréchet mean of the six
# campaign weeks, with one set of time weights for the block.

# %%
# A first attempt: the paper's main GSDID target, the Frechet mean of the six campaign weeks
lam_bar = simplex_ls(Q[1:, :T0].transpose(1, 0, 2).reshape(T0, -1).T, Q[1:, T0:].mean(1).ravel())
pre_c = np.einsum("j,t,jtg->g", w_opt, lam_bar, Q[1:, :T0])
cf_mean = transport(pre_c, w_opt @ Q[1:, T0:].mean(1), lam_bar @ Q[0, :T0])
print(f"GSDID on the post-period Frechet mean: share-above-$50 effect {100 * (share_above(obs_post.mean(0)) - share_above(cf_mean))[0]:.1f} pp")
print(f"truth for that target (Frechet means of observed and untreated weeks): "
      f"{100 * (share_above(obs_post.mean(0)) - share_above(Q0.mean(0)))[0]:.1f} pp")
print(f"truth as the marketer means it (average of the weekly shares): {100 * TRUE_EFF:.1f} pp")

# %% [markdown]
# It put the effect at 2.3 points, against a truth of 4.7, and part of the gap has nothing to do
# with the estimator. The truth for that target, computed from the Fréchet means of the observed and
# the untreated campaign weeks, is 4.1 points, six tenths below the 4.7 that finance asked about.
# The campaign acts at a fixed dollar amount, \$50, but the quantile level at which \$50 falls moves
# from week to week with the season and the noise. Averaging quantile functions across weeks
# averages the pile above \$50 at slightly different levels and smears it. The Fréchet mean answers
# "what does a typical campaign week look like", a reasonable question with a different answer from
# "what share of orders cleared \$50", which finance asked. The fix is to estimate each campaign
# week's counterfactual, compute its share, and average the shares, which is what Remark 4's
# week-specific time weights allow. Everything below does that.
#
# ### Seven counterfactuals for the six campaign weeks

# %%
rows = []
for k in NAMES:
    rows.append({"method": k, "W2 to truth ($)": w2(est[k], Q0).mean(),
                 "share effect (pp)": 100 * (share_above(obs_post) - share_above(est[k])).mean(),
                 "AOV effect ($)": (obs_post - est[k]).mean()})
res = pd.DataFrame(rows).set_index("method")
print(res.round(2).to_string())
print(f"truth: share effect {100 * TRUE_EFF:.1f} pp, AOV effect ${TRUE_AOV:.2f}")
for k, v in raw.items():
    dd = np.diff(v, axis=1)
    bad = dd < -1e-9
    print(f"{k}: {np.mean(bad.any(axis=1)):.0%} of campaign weeks not monotone; largest drop ${-dd.min():.2f}; "
          f"{bad.sum()} decreasing steps out of {bad.size}, at order values ${v[:, 1:][bad].min():.0f}-${v[:, 1:][bad].max():.0f}")

# %%
i_wk = int(np.argmin(np.diff(raw["GSDID additive"], axis=1).min(axis=1)))
q_add, q_tr = raw["GSDID additive"][i_wk], est["GSDID"][i_wk]
fig, axs = plt.subplots(1, 2, figsize=(13, 3.9))
for ax, zoom in zip(axs, [False, True]):
    ax.plot(U, Q0[i_wk], color=INK, lw=1.2, label="truth (no campaign)")
    ax.plot(U, q_add, color=RED, lw=1.6, marker="o" if zoom else None, ms=3, label="additive correction")
    ax.plot(U, q_tr, color=BLUE, lw=1.6, marker="s" if zoom else None, ms=3, label="geodesic transport")
    ax.set_xlabel("quantile level u")
    ax.set_ylabel("order value ($)")
    if zoom:
        k0 = int(np.argmin(np.diff(q_add)))
        ax.set_xlim(U[max(k0 - 4, 0)], U[min(k0 + 6, U.size - 1)])
        ax.set_ylim(q_add[max(k0 - 4, 0)] - 2, q_add[min(k0 + 6, U.size - 1)] + 2)
        ax.set_title(f"Zoom: the additive version goes downhill", loc="left", fontsize=10)
    else:
        ax.set_title(f"GSDID counterfactual, campaign week {T0 + 1 + i_wk}", loc="left", fontsize=10)
        ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# On this one market the ranking is humbling. Plain GSC, the method part C showed to be biased, is
# closest to the untreated truth in Wasserstein distance (\$3.49), with AGSC (\$3.92), the regression
# alone (\$4.10) and GSDID (\$4.07) a little behind, and GDID, which ignores that the test DMA is
# unlike the average donor, far behind at \$9.72. Every method underestimates the share effect: GSC
# and GSDID say about 2.8 points, AGSC and the regression about 1.7 to 1.8, against a truth of 4.7.
# One simulated market is one draw, and part E asks how typical this is. The average order value
# effect shows how little a mean can say here: the truth is \$0.53, and the estimates run from -\$2.29
# to -\$0.14 for every method except GDID, all of them well inside the \$3 either way that the placebo
# intervals below allow.
#
# The additive versions are numerically close to their geodesic twins, within \$0.15 in distance and
# 0.1 point in the share, but they are not distributions. Before rearrangement, the additive AGSC
# and the additive GSDID both run downhill somewhere in every one of the six campaign weeks, and
# every decreasing step sits between \$24 and \$26, on the starter bundle. The figure shows the worst
# week for GSDID. The transported counterfactual (blue) keeps the bundle as a flat block at \$24.97,
# as the truth does; the additive one (red) falls from \$24.9 to \$24.05 across four quantile levels
# before climbing again. In words, the additive counterfactual says that the customer at the 10th
# percentile spends less than the customer at the 4th, which no distribution can say. The reason is
# the one part B gave: the test DMA's own past is flat over the bundle's block of quantile levels,
# and the donors' displacement there is a small decline, so the sum goes downhill. The transport
# never adds anything to the flat block: it asks where \$24.99 ranks in the donors' past and returns
# the value of the same rank now, which is \$24.97.
#
# A decline of a dollar may look harmless, and once the curve is sorted it nearly is. Two things
# argue for the transport all the same. A downhill quantile function has no distribution function,
# so any effect that needs $F$, such as the share above \$50, is undefined until someone repairs it,
# and the repair is a choice the analyst makes after seeing the problem. And the size of the decline
# grows with the size of the correction, which part E measures.

# %% [markdown]
# ### Uncertainty: the weights, and everything the weights do not know
#
# A synthetic control answers with one counterfactual, and finance needs to know how far to trust
# it. Two sources of uncertainty are worth separating. The first is the **weights**: the posterior
# from part C says which combinations of donors are consistent with the pre-period, and each
# posterior draw of $w$ gives its own GSC, AGSC and GSDID counterfactual. The second is everything
# the weights do not know: the test DMA's own weekly noise in the campaign weeks, and the error any
# of these methods makes even with good weights. The paper offers a placebo comparison for this (its
# Remark 3), in which every donor plays the treated unit in turn; it reports the result as a
# description rather than a test, since the donors are not exchangeable with the treated market.
#
# We use the placebos to build a predictive distribution. For donor $j$ playing the test DMA, with
# the other 23 donors as its pool, each method produces a week-$t$ prediction $P_{jt}$ for a market
# where nothing happened, and $Y_{jt}$ is what happened. The displacement from $P_{jt}$ to $Y_{jt}$
# is that method's error for a market like $j$. For each posterior draw of the weights we pick a
# donor at random and move the test DMA's counterfactual along that donor's error displacement,
# $\Gamma_{P_{jt},\, Y_{jt}}(\hat Y_{1t})$, so that even the noise is applied along a geodesic and
# every draw is a valid distribution. This is a pragmatic construction of our own, which the paper
# does not propose. Its weak point is easy to name: the donors sit inside the range of the pool when
# they play the treated unit, the test DMA does not, so the placebo errors may understate the test
# DMA's. Part E measures the coverage it actually delivers.

# %%
def placebo(Q, a, T0, names=("GSC", "AGSC", "GSDID")):
    """Each donor in turn plays the test DMA, with the other donors as its pool: predictions (J, K, G)."""
    Jn = Q.shape[0] - 1
    preds = {k: [] for k in names}
    for j in range(1, Jn + 1):
        idx = [j] + [i for i in range(1, Jn + 1) if i != j]
        o, _, _, _ = methods(Q[idx], a[idx], T0)
        for k in names:
            preds[k].append(o[k])
    return {k: np.array(v) for k, v in preds.items()}


PLAC = placebo(Q, A_IDX, T0)
r_u = np.random.default_rng(RANDOM_SEED + 2)
S = 1000
sel = r_u.choice(W_DRAWS.shape[0], S, replace=False)
pick = r_u.integers(0, J, S)  # which donor's placebo error each draw borrows
cf_w = {k: np.empty((S, K, U.size)) for k in PLAC}
cf_full = {k: np.empty((S, K, U.size)) for k in PLAC}
for s in range(S):
    o, _, _, _ = methods(Q, A_IDX, T0, w=W_DRAWS[sel[s]], lams=LAMS)
    j = pick[s]
    for k in PLAC:
        cf_w[k][s] = o[k]
        cf_full[k][s] = [transport(PLAC[k][j, i], Q[j + 1, T0 + i], o[k][i]) for i in range(K)]


def summarise(cf):
    eff = (share_above(obs_post)[None] - np.array([share_above(c) for c in cf])).mean(1)
    aov = (obs_post[None] - cf).mean(axis=(1, 2))
    return eff, aov


rows = []
draws_eff = {}
for k in PLAC:
    for lab, cf in [("weights only", cf_w[k]), ("weights + placebo", cf_full[k])]:
        eff, aov = summarise(cf)
        draws_eff[(k, lab)] = eff
        rows.append({"method": k, "uncertainty": lab, "share median": 100 * np.median(eff),
                     "share 5%": 100 * np.quantile(eff, 0.05), "share 95%": 100 * np.quantile(eff, 0.95),
                     "P(share effect > 0)": np.mean(eff > 0), "AOV median": np.median(aov),
                     "AOV 5%": np.quantile(aov, 0.05), "AOV 95%": np.quantile(aov, 0.95)})
print(pd.DataFrame(rows).set_index(["method", "uncertainty"]).round(2).to_string())
print(f"truth: share effect {100 * TRUE_EFF:.1f} pp, AOV effect ${TRUE_AOV:.2f}")

# %%
fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axs[0]
for i, k in enumerate(PLAC):
    for jj, (lab, col) in enumerate([("weights only", MUTED), ("weights + placebo", BLUE)]):
        e = 100 * draws_eff[(k, lab)]
        y_ = i + (jj - 0.5) * 0.25
        ax.plot(np.quantile(e, [0.05, 0.95]), [y_, y_], color=col, lw=3 if jj else 5, alpha=0.9,
                label=lab if i == 0 else None)
        ax.plot(np.median(e), y_, "o", color="white", mec=col, ms=5)
ax.axvline(100 * TRUE_EFF, color=ORANGE, lw=1.6, label="truth")
ax.axvline(0, color=INK, lw=0.6)
ax.set_yticks(range(len(PLAC)), labels=list(PLAC))
ax.invert_yaxis()
ax.set_xlabel("effect on share of orders >= $50 (pp), 90% intervals")
ax.set_title("What the campaign did to the share above $50", loc="left", fontsize=10)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
ax = axs[1]
qte = obs_post[None] - cf_full["GSDID"]                     # (draw, week, u)
qte_bar = qte.mean(1)
ax.fill_between(U, *np.quantile(qte_bar, [0.05, 0.95], axis=0), color=BLUE, alpha=0.25, lw=0,
                label="GSDID, 90% (weights + placebo)")
ax.plot(U, np.median(qte_bar, 0), color=BLUE, lw=1.6, label="GSDID, median")
ax.plot(U, (obs_post - Q0).mean(0), color=ORANGE, lw=1.8, label="truth")
ax.axhline(0, color=INK, lw=0.6)
ax.set_xlabel("quantile level u")
ax.set_ylabel("observed minus counterfactual ($)")
ax.set_title("Quantile treatment effects, averaged over the six campaign weeks", loc="left", fontsize=10)
ax.legend(fontsize=8);
band = np.quantile(qte_bar, [0.05, 0.95], axis=0)
excl = (band[0] > 0) | (band[1] < 0)
print("quantile levels where the GSDID 90% band excludes zero:", np.round(U[excl], 2))
print(f"true QTE above $1 at u = {U[(obs_post - Q0).mean(0) > 1].min():.2f} to {U[(obs_post - Q0).mean(0) > 1].max():.2f}; "
      f"peak ${(obs_post - Q0).mean(0).max():.2f}; GSDID median peak ${np.median(qte_bar, 0)[(U > 0.3) & (U < 0.5)].max():.2f}")

# %% [markdown]
# The weights alone give intervals that are much too sure of themselves. GSDID's 90% interval for
# the share effect is 2.7 to 3.0 points and AGSC's 1.7 to 2.1; neither comes near the truth of 4.7,
# and the posterior predictive check had already said why: the likelihood treats 784 strongly
# correlated numbers as independent, so the weights look better determined than they are, and in any
# case the weights are not where most of the error comes from. With the placebo displacement added,
# the intervals widen to 0.4 to 5.6 points for GSDID and 0.8 to 5.3 for GSC, both covering the
# truth, while AGSC's (-0.3 to 4.4) stops just short of it. The probability that the campaign raised
# the share above \$50 is 0.95 under GSDID, 0.96 under GSC and 0.90 under AGSC.
#
# What goes to finance from this market is therefore modest and honest: the campaign moved a few
# points of orders across the \$50 line, the best single estimate is around 3 points, and the data
# cannot rule out anything from almost nothing to almost 6. The average order value tells them
# nothing either way: GSDID's interval for it runs from -\$3.25 to +\$2.00 around a truth of \$0.53.
#
# The right panel is the picture they asked for. The true quantile treatment effect is a bump of
# about \$4 between the 32nd and 46th percentiles, the orders that sat between \$35 and \$50 and were
# topped up, and zero elsewhere. GSDID finds the bump in the right place at about half its height,
# and its median curve dips by \$2 to \$4 around the 20th percentile and between the 50th and 75th;
# the 90% band covers zero across most of the distribution except near the 20th percentile and in
# the bump itself. Read as a whole, the curve says "something happened just below the threshold and
# not much elsewhere", which is the "topping up" story rather than the "subsidy" story. The band is
# wide in the top tail, where a few hundred orders a week leave the 98th percentile poorly measured.

# %% [markdown]
# ## E · Six hundred repetitions
#
# One market cannot say whether GSDID's 2-point miss was bad luck or a habit, or whether the
# additive shortcut ever costs accuracy. So we repeat the whole study, using the optimizer's weights
# (600 PyMC fits would take an hour, and in part D the weights' posterior barely moved the answers),
# in six scenarios of 100 simulated studies each. The first four follow the paper's simulation
# design, translated to order-value distributions:
#
# 1. **balanced**: the test DMA's basket index is 0.5, inside the donors' range, with the same rule
#    for its seasonality as everyone else. Synthetic control's home ground.
# 2. **level gap**: the test DMA at $a = 1.4$, outside the range, but every market has the same
#    seasonal loading. The paper's "persistent level imbalance".
# 3. **level gap + steeper season**: the setting of parts A to D, the paper's "heterogeneous
#    trends".
# 4. **omitted seasonality**: the test DMA inside the range, but donors come in pairs at each basket
#    index, one very seasonal ($b = 1.8$) and one flat ($b = 0.2$), with the test DMA at $b = 1.6$.
#    The basket index says nothing about seasonality, so a regression on it misses the trend; the
#    paper's "omitted trend loading".
#
# Two more test what is specific to our setting:
#
# 5. **steeper season, smooth markets**: scenario 3 without the \$24.99 bundle, to see how much of
#    the additive versions' trouble comes from price points.
# 6. **steeper season, campaign in a deeper slump**: scenario 3 with the campaign weeks at a season
#    factor of $-1.4$, deeper than any pre week. Time weights can only mix weeks that exist, so the
#    correction has to extrapolate.
#
# For every study we record each method's Wasserstein distance to the realised untreated
# distribution (averaged over the six weeks), the error of its share-above-\$50 counterfactual,
# whether the additive versions run downhill before rearrangement and by how much, and whether the
# 90% placebo interval for the share effect covers the truth.

# %%
SCENARIOS = {
    "balanced": dict(scen="balanced"),
    "level gap": dict(scen="level"),
    "level gap + steeper season": dict(scen="hetero"),
    "omitted seasonality": dict(scen="omitted"),
    "steeper season, smooth markets": dict(scen="hetero", atoms=False),
    "steeper season, campaign in a deeper slump": dict(scen="hetero", f_post=-1.4),
}
N_REP = 100
t_ = time.time()
rec = []
for sname, kw in SCENARIOS.items():
    r_s = np.random.default_rng([RANDOM_SEED, len(rec)])
    for rep in range(N_REP):
        ds = simulate_markets(r_s, **kw)
        Qs, Q0s = ds["Q"], ds["Q0"]
        out, rw, _, _ = methods(Qs, ds["a"], T0)
        s_true = share_above(Q0s).mean()
        pl = placebo(Qs, ds["a"], T0, names=("AGSC", "GSDID"))
        row = {"scenario": sname, "rep": rep}
        for k in NAMES:
            row[f"w2 {k}"] = w2(out[k], Q0s).mean()
            row[f"share {k}"] = share_above(out[k]).mean() - s_true
        for k, v in rw.items():
            dd = np.diff(v, axis=1)
            row[f"invalid {k}"] = np.mean((dd < -1e-9).any(axis=1))
            row[f"drop {k}"] = max(0.0, -dd.min())
        for k, P in pl.items():
            err = np.array([share_above(Qs[j + 1, T0:]).mean() - share_above(P[j]).mean() for j in range(J)])
            lo_, hi_ = np.quantile(err, [0.05, 0.95])
            row[f"cover {k}"] = lo_ <= s_true - share_above(out[k]).mean() <= hi_
        rec.append(row)
sim = pd.DataFrame(rec)
print(f"{len(sim)} simulated studies in {time.time() - t_:.0f} s")
g = sim.groupby("scenario", sort=False)
w2_tab = g[[f"w2 {k}" for k in NAMES]].apply(lambda x: np.sqrt((x ** 2).mean()))
w2_tab.columns = NAMES
print("root mean squared W2 error to the untreated truth ($):")
print(w2_tab.round(2).to_string())
sh_tab = g[[f"share {k}" for k in NAMES]].apply(lambda x: 100 * np.sqrt((x ** 2).mean()))
sh_tab.columns = NAMES
print("\nroot mean squared error of the share-above-$50 counterfactual (pp):")
print(sh_tab.round(1).to_string())

# %%
val = pd.DataFrame({
    "AGSC additive: weeks invalid": g["invalid AGSC additive"].mean(),
    "AGSC additive: median worst drop ($)": g["drop AGSC additive"].median(),
    "GSDID additive: weeks invalid": g["invalid GSDID additive"].mean(),
    "GSDID additive: median worst drop ($)": g["drop GSDID additive"].median(),
    "AGSC: placebo 90% coverage": g["cover AGSC"].mean(),
    "GSDID: placebo 90% coverage": g["cover GSDID"].mean(),
    "GSDID: bias (pp)": 100 * g["share GSDID"].mean(),
})
print(val.round(2).to_string())

fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axs[0]
cols = {"GSC": MUTED, "Regression": PURPLE, "AGSC": AQUA, "AGSC additive": AQUA, "GSDID": BLUE,
        "GSDID additive": BLUE, "GDID": INK}
for i, k in enumerate(NAMES):
    ax.scatter(sh_tab[k], np.arange(len(SCENARIOS)) + (i - 3) * 0.1, color=cols[k], s=28,
               marker="o" if "additive" not in k else "x", label=k)
ax.set_yticks(range(len(SCENARIOS)), labels=list(SCENARIOS))
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xticks([1, 2, 5, 10, 20], labels=["1", "2", "5", "10", "20"])
ax.minorticks_off()
ax.set_xlabel("share-above-$50 RMSE (pp, log scale)")
ax.set_title("Accuracy over 100 simulated studies per scenario", loc="left", fontsize=10)
ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.16))
ax = axs[1]
yy = np.arange(len(SCENARIOS))
ax.barh(yy - 0.2, val["AGSC additive: weeks invalid"], height=0.38, color=AQUA, label="AGSC additive")
ax.barh(yy + 0.2, val["GSDID additive: weeks invalid"], height=0.38, color=BLUE, label="GSDID additive")
ax.set_yticks(yy, labels=[""] * len(yy))
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("share of weeks not monotone")
ax.set_title("Additive corrections that leave the space", loc="left", fontsize=10)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2);

# %% [markdown]
# **Accuracy.** Three results from the paper carry over. Under a level gap, with or without a
# steeper season (scenarios 2, 3 and 5), plain GSC misses the share counterfactual by 4.3 to 6.8
# points (root mean square), and AGSC and GSDID cut that to 1.6 to 2.2, a factor of two to three,
# much as the paper's Table 1 found for covariance matrices. When every market shares the same
# seasonality (scenario 2), the plain geodesic DiD with equal weights ties the regression for best
# (1.2 points), because differencing removes a common level gap and needs nothing else; when
# seasonality differs (scenarios 3 and 5), GDID falls to 6.0 to 7.1 points. And when the
# regression's covariate says nothing about the trend (scenario 4), the regression alone misses by
# 6.0 points while AGSC holds at 3.0, a factor of two better.
#
# Three results go against the simple story. First, **AGSC does not match GSC** when the covariate
# is uninformative: 3.0 points against 1.9, while the paper had AGSC on par with GSC there (GSDID,
# at 1.8, does match GSC). Our regression includes the lagged quantile and is fitted on 24 donors at
# 49 levels, and its errors leak into the correction. Second, our **regression alone is strong**
# whenever the basket index and the past carry the trend (1.2 to 2.5 points in scenarios 2, 3 and
# 5), sometimes better than either geodesic method; that is a property of our simulation, where the
# outcome is close to linear in those features, and the omitted-seasonality scenario shows what
# happens when it is not. Third, in **balanced** markets GSDID trails GSC slightly (2.2 points
# against 2.1), as the paper also found (GSDID about 6% worse than GSC under exact balance): time
# weights add noise when there is little to fix. AGSC (1.8) and the regression (1.6) are slightly
# ahead there.
#
# The deeper slump (scenario 6) breaks everything somewhat. GSDID's error rises to 5.1 points with a
# bias of 3.0 points, AGSC is best at 4.2 and GSC is at 5.3: once the campaign weeks look like no
# pre week, the time weights put everything on the deepest January week and geodesic parallel trends
# has to carry a seasonal gap that the test DMA's steeper loading makes larger than the donors'.
#
# **Transport against addition.** In accuracy the two are a tie after rearrangement: in the first
# five scenarios the geodesic and additive versions of AGSC and GSDID differ by at most 0.2 points
# of share RMSE and by at most \$0.21 in Wasserstein distance, and where they differ the additive
# version is as often a hair ahead as behind (it is \$0.1 to \$0.2 closer in distance in scenarios 2,
# 3 and 5). The exception is the deeper slump, where the GSDID correction is large: there the
# transport is 0.7 points better (5.1 against 5.8) and \$0.45 closer in distance. In **validity**
# they are not a tie. With price points in the markets, the additive GSDID runs downhill in 83% to
# 100% of campaign weeks and the additive AGSC in 65% to 92%, with typical worst drops of \$0.25 to
# \$1.76. In smooth markets the additive versions are nearly always monotone (2% and 7% of weeks,
# with negligible drops). The transport is valid every time, by construction.
#
# **Coverage.** The placebo intervals run short. For GSDID they cover the truth in 74% to 89% of
# studies in the first five scenarios against a nominal 90%, and for AGSC in 71% to 94%. In the
# deeper slump they collapse (66% for GSDID, 23% for AGSC), because the donors playing the treated
# market never face the extrapolation the test DMA faces, so their errors say nothing about it. The
# weights' posterior would widen these intervals a little; part D showed by how little.

# %% [markdown]
# ## Summary
#
# - **A distribution per market-week fits synthetic control once the geometry is Wasserstein-2.**
#   Quantile functions turn Fréchet means into weighted averages, so geodesic synthetic control is
#   Dirichlet weights and a least-squares likelihood in PyMC: no divergences, $\hat R \le 1.004$,
#   weights on the three richest donors that agree with the paper's optimizer to within 0.04.
#   *Limit:* the likelihood treats 49 strongly correlated quantiles (lag-1 correlation 0.97) as
#   independent, so the weights' posterior is far too narrow.
# - **The posterior predictive check found the bias that the diagnostics could not.** 90% of
#   pre-period quantiles fell inside their 90% intervals, yet the residuals tracked the season (\$10
#   to \$15 at the holiday peak, about -\$5 in January) and the shape (the synthetic market \$5 too low
#   between the median and the 70th percentile): the test DMA is larger and more seasonal than any
#   convex combination of donors.
# - **Geodesic augmentation and differencing fix level gaps, as Kurisu et al. (2026) report.** Over
#   100 simulated studies per scenario, AGSC and GSDID cut plain GSC's error in the share-above-\$50
#   counterfactual from 4.3-6.8 points to 1.6-2.2 under a level gap. *Limits:* a regression on the
#   basket index and the lagged quantiles was just as good in our simulation, AGSC trailed GSC when
#   the covariate missed the seasonality (3.0 against 1.9 points), and everything degraded when the
#   campaign weeks lay outside the seasons seen before (GSDID 5.1 points, bias 3.0).
# - **Additive corrections leave the space of distributions; the transport never does.** With a
#   \$24.99 price point in the markets, the additive GSDID ran downhill in 83-100% of campaign weeks
#   and the additive AGSC in 65-92%, by up to \$1.76 in a typical study; in smooth markets almost
#   never. After rearrangement the additive versions were as accurate as the transported ones except
#   under a large seasonal correction (5.8 against 5.1 points). *Limit:* the transport's advantage
#   here is validity by construction; in accuracy the two tied.
# - **For a fixed-dollar threshold, estimate week by week.** The paper's post-period Fréchet mean
#   smeared the pile above \$50 (its own truth 4.1 points against 4.7 for the average weekly share),
#   and the week-specific time weights of the paper's Remark 4 answered finance's question directly.
# - **On the test DMA the campaign raised the share of orders at \$50 or more by about 3 points (90%:
#   0.4 to 5.6) under GSDID, against a true 4.7, and left the average order value unmoved** (true
#   \$0.53; GSDID -\$3.25 to +\$2.00). The quantile treatment effect put a bump just below the
#   threshold, the "topping up" pattern. *Limit:* intervals from the weights alone missed the truth,
#   and the placebo-based intervals covered 74-89% of the time against a nominal 90%, and 66% or
#   less when the campaign weeks needed extrapolation.
#
# ## Try it yourself
#
# 1. **A finer grid.** Rebuild everything on 99 quantile levels (`U = np.arange(1, 100) / 100`). How
#    much of the gap between the grid's 6.0 points and the raw orders' 7.2 in week 17 closes, how
#    much slower is the PyMC fit, and does the ranking of the methods in part D change? Then try 199
#    levels and watch the neighbouring-quantile correlation of the residuals.
# 2. **A likelihood that knows quantiles are correlated.** Replace the independent Normal in
#    `gsc_model` with a latent weekly shock shared by all quantile levels plus independent noise, or
#    with the asymptotic covariance of sample quantiles,
#    $\operatorname{cov}(\hat Q(u), \hat Q(v)) = \frac{\min(u,v) - uv}{n\, f(Q(u))\, f(Q(v))}$,
#    using the donors' average density for $f$ and a free scale factor. How much wider is the
#    weights' posterior, and does the "weights only" interval for the share effect now come closer
#    to 4.7?
# 3. **A Bayesian GSDID.** Put Dirichlet priors on the time weights $\lambda^{[t]}$ as well, with a
#    likelihood that asks the $\lambda$-weighted donor past to reproduce each donor's week-$t$
#    quantile function, and push joint draws of $(w, \lambda)$ through the transport. Then run
#    scenario 6 (the deeper slump) with it: does uncertainty in the time weights reveal the
#    extrapolation that the placebo intervals missed?

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
