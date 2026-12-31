# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E152 · The year nobody stood still: changes-in-changes when every market's spend moved
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: a restaurant chain's **2,000 local markets** in two years of always-on media, monthly spend $D$ and monthly sales $Y$ per market. Every budget changed between the years, budgets follow each market's standing traits, and the year itself stretches sales. The base design is the simulation in Chen (2026, arXiv 2612.32154), relabelled; four further worlds of ours each break one assumption. **1,500** replicate chains for the paper's Table 1, **120** for coverage, **100** in each world. No real data set records what a market would have sold at every budget |
# | **You will learn** | Why **two-way fixed effects** with a continuous dose converges to the average of two years' returns when the year rescales outcomes · **changes-in-changes** (Athey & Imbens 2006) carried over to a continuous treatment with **no untouched group** · **quasi-stayers** and the time change $g_1$ · a **stable Gaussian copula** as the second identifying assumption, and the 2x2 system it gives at each dose · the correction from the copula slope to the counterfactual distribution, derived and checked numerically · **probit distribution regression** with natural splines, solved for 25 thresholds at once · why solving threshold by threshold is noisy and what pooling buys · a market bootstrap and its coverage · doses where the ranks do not move · a **correlated random-coefficients** model in PyMC with every market's traits integrated out, a posterior check of copula stability, a posterior predictive check that catches a wrong shape, and market-level responses for deciding who gets the money |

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
import pytensor.tensor as pt
from pymc.blocking import DictToArrayBijection, RaveledVars
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

RANDOM_SEED = 152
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
# A restaurant chain advertises all the time, everywhere. Each of its 2,000 local markets has a
# monthly budget for online video and search, about \$5,000 on average last year and \$6,000 this
# year. The head of local media wants to know what those budgets do, because next year's plan is on
# the table. A thrifty version puts every market at \$4,800 a month, an ambitious one at \$6,200.
# The gap is \$1,400 a month in 2,000 places, \$2.8M a month in total. The chain keeps 45 cents of
# each extra dollar of sales, so the extra spend pays only if a dollar of it brings in more than
# \$2.22 of sales. If the true return is \$2.50 the plan is easy money. If it is \$2.00, the chain
# burns a tenth of every dollar it adds, for as long as nobody notices.
#
# The analytics team would usually compare markets that got more money with markets that did not.
# There are none. Every budget changed. A few rose or fell by less than \$100, most moved by a
# thousand dollars or more, and no market was held fixed on purpose. The budgets are not random
# either. Over the years regional planners have settled into giving more to markets that struggle,
# and those happen to be the markets where media does least. And the two years were different years.
# Last year was a boom: sales against plan were a little higher everywhere, and the distance between
# good and bad markets was half as wide again.
#
# There is a second question under the first one. The regional managers of weak markets have been
# told that media will lift them. The head of media suspects that it mostly makes strong markets
# stronger. So one number is not enough. The plan needs the whole distribution of sales at each
# budget, including budgets between the ones a given market has seen.
#
# **Chen (2026), "Changes-in-Changes with a Continuous Treatment" (arXiv 2612.32154)** gives a way
# in. Changes-in-changes, introduced by Athey & Imbens (2006) for a treated and an untreated group,
# replaces the parallel trends of difference-in-differences with a weaker idea: the year acts on
# sales through some increasing function, whatever its shape. With a continuous treatment and no
# untreated group, the paper asks two things of the data. Some units must have changed their dose by
# almost nothing, the **quasi-stayers**, and the dependence between a unit's potential outcome and
# its place in the dose distribution must be the same in both years. The paper applies the idea to
# corn yields and extreme heat in 1,453 US counties, where no county escapes the weather. We apply
# it to a media plan.
#
# We build the chain with a known truth and follow the question through. First the quick answers,
# and why each is wrong. Then the identification argument, one step at a time and with exact
# numbers, so that nothing hides in an estimator. Then the estimator itself, including a version
# that looks right and is far too noisy, the paper's simulation table, and four worlds built to
# break an assumption. The last third is a Bayesian model of the same two years. It turns out to
# fail in different places, which is the most useful thing we learn.
#
# | part | question | tool |
# |---|---|---|
# | A | What does the chain look like, and what is the truth? | two simulated years; closed-form quantile curves |
# | B | What do the quick answers say? | cross-sections, two-way fixed effects, the 1.25 limit |
# | C | What do two years identify when nobody stands still? | quasi-stayers, a stable copula, a 2x2 system |
# | D | How do we estimate it? | probit distribution regression, pooling over thresholds, bootstrap |
# | E | Does it hold up over many chains? | the paper's Table 1, quantile curves, coverage |
# | F | When does it break? | moving copula, bent dependence, ranks that barely move |
# | G | Can a full model do better, and can it warn us? | correlated random coefficients in PyMC |
# | H | Which one do we trust, and when? | three estimators in five worlds |
# | I | Who should get the money? | market-level responses |
#
# E135 and E149 estimated spend-response curves from one period with measured confounders, and E148
# used a price shock as an instrument. Here there are neither measured confounders nor an
# instrument, only two years and the fact that budgets moved.
#
# ## A · The chain
#
# Measure spend $D$ in thousands of dollars a month around \$5,000, so $D = 1$ is a \$6,000 budget.
# Measure sales $Y$ against plan in units of \$2,000 a month. A slope of 1 is then \$2.00 of sales
# per dollar of spend. Each market has three traits: a baseline $\alpha_i$, a response $\beta_i$,
# and the planner's standing preference $\gamma_i$. They are jointly normal with means 0, 1 and 0,
# unit variances, and correlations
#
# $$\text{Cor}(\alpha, \beta) = 0.5, \qquad \text{Cor}(\alpha, \gamma) = -0.5, \qquad \text{Cor}(\beta, \gamma) = -0.8.$$
#
# Strong markets respond more, and planners favour weak markets that respond little. In year $t$ (1
# is last year, 2 is this year), a market that spends $d$ sells
#
# $$Y_{it}(d) = \delta_t + s_t\,(\alpha_i + \beta_i d + \varepsilon_{it}), \qquad D_{it} = \eta_t + \gamma_i + \nu_{it},$$
#
# with standard normal $\varepsilon$ and $\nu$. This year is the reference, $\delta_2 = 0$ and
# $s_2 = 1$. Last year's boom is $\delta_1 = 0.5$ and $s_1 = 1.5$. Average spend rises from
# $\eta_1 = 0$ to $\eta_2 = 1$. All of these numbers are the paper's; the restaurants are ours.
#
# The truth is available in closed form. If every market spent $d$ this year, sales would be normal
# with mean $d$ and variance $2 + d + d^2$, so the $\tau$ quantile is
# $d + \Phi^{-1}(\tau)\sqrt{2 + d + d^2}$. We follow the paper and look at doses from $-0.2$ to
# $1.2$, budgets of \$4,800 to \$6,200.

# %%
TRAIT_CORR = np.array([[1.0, 0.5, -0.5],      # alpha: the market's baseline
                       [0.5, 1.0, -0.8],      # beta: what a unit of spend does there
                       [-0.5, -0.8, 1.0]])    # gamma: the planner's standing preference
TRAIT_CHOL = np.linalg.cholesky(TRAIT_CORR)
DELTA_1, S_1 = 0.5, 1.5                       # last year's shift and stretch
DOSES = np.linspace(-0.2, 1.2, 21)            # $4.8k to $6.2k a month
SPAN = DOSES[-1] - DOSES[0]
DOLLARS = 2.0                                 # dollars of sales per dollar of spend: units are $2k and $1k
BREAK_EVEN = 1 / 0.45


def simulate(rng, n=2000, s1=S_1, eta2=1.0, spread=1.0, chase=0.0, shape="gaussian", h=None):
    """Two years of spend D and sales Y for n markets. The defaults are the paper's design.

    chase > 0: this year's budget moves toward markets where media works; spread < 1: budgets are
    pulled together this year; shape="bent": response depends on the size of the planner's
    preference, not its sign; h: an increasing curve applied to sales before the yearly scale."""
    z = rng.normal(size=(n, 3))
    alpha, beta, gamma = (z @ TRAIT_CHOL.T).T
    if shape == "bent":
        beta = -0.8 * (np.abs(gamma) - np.sqrt(2 / np.pi)) / np.sqrt(1 - 2 / np.pi) + 0.6 * z[:, 1]
    beta = beta + 1.0
    nu, eps = rng.normal(size=(n, 2)), rng.normal(size=(n, 2))
    D = np.c_[gamma + nu[:, 0], eta2 + spread * (gamma + nu[:, 1] + chase * (beta - 1))]
    Ytilde = alpha[:, None] + beta[:, None] * D + eps
    if h is not None:
        Ytilde = h(Ytilde)
    return dict(Y=np.c_[DELTA_1 + s1 * Ytilde[:, 0], Ytilde[:, 1]], D=D, alpha=alpha, beta=beta)


def sd_true(d):
    return np.sqrt(2 + d + d ** 2)


def rho_true(d):
    return (-0.5 - 0.8 * d) / (np.sqrt(2) * sd_true(d))


TAUS = np.array([0.1, 0.5, 0.9])
Q_TRUE = DOSES[:, None] + ndtri(TAUS) * sd_true(DOSES)[:, None]
QS_TRUE = (Q_TRUE[-1] - Q_TRUE[0]) / SPAN

data = simulate(np.random.default_rng(RANDOM_SEED))
Y, D = data["Y"], data["D"]
dY, dD = Y[:, 1] - Y[:, 0], D[:, 1] - D[:, 0]
print("spend, $k a month    last year   this year")
print(f"  mean               {5 + D[:, 0].mean():8.2f}   {5 + D[:, 1].mean():8.2f}")
print(f"  sd                 {D[:, 0].std():8.2f}   {D[:, 1].std():8.2f}")
print(f"markets whose budget moved by less than $100: {np.mean(np.abs(dD) < 0.1):.1%};"
      f" by less than $2k: {np.mean(np.abs(dD) < 2):.1%}; raised: {np.mean(dD > 0):.1%}")
print(f"correlation of spend with a market's response beta: last year {np.corrcoef(D[:, 0], data['beta'])[0, 1]:.2f},"
      f" this year {np.corrcoef(D[:, 1], data['beta'])[0, 1]:.2f};"
      f" of the change in spend: {np.corrcoef(dD, data['beta'])[0, 1]:.2f}")
print("true sales per extra $1 between $4.8k and $6.2k: mean "
      f"${DOLLARS:.2f}; 10/50/90th percentile market", (DOLLARS * QS_TRUE).round(2))

# %% [markdown]
# Almost every market moved. Fewer than 5% of budgets changed by less than \$100, and three in four
# went up. Spend is strongly related to a market's response ($-0.55$ in both years), because
# planners favour the markets where media does least. The change in spend is not: its correlation
# with the response is $-0.01$. That detail belongs to the paper's design and it matters in the next
# part, because it removes one familiar suspect.
#
# The true mean return is exactly \$2.00, below the \$2.22 the plan needs. Across the distribution
# the returns could hardly differ more. Going from \$4,800 to \$6,200 moves the 10th percentile of
# markets by \$0.54 per dollar and the 90th percentile by \$3.46. The head of media's suspicion is
# right in this world.
#
# ## B · Three quick answers
#
# The team tries what anyone would. Regress this year's sales on this year's spend. Do the same for
# last year. Then do the respectable thing, **difference-in-differences** with a continuous dose,
# which with two years is a regression of the change in sales on the change in spend and an
# intercept for the year. This is the two-way fixed effects (TWFE) estimator.
#
# What does each converge to? For TWFE the algebra is short. The change in spend is
# $\Delta D = 1 + \nu_2 - \nu_1$, with variance 2, and it is independent of the traits. The change
# in sales contains $\beta(\eta_2 + \gamma + \nu_2)$ from this year and $-s_1 \beta(\gamma + \nu_1)$
# from last year. Only the terms with $\nu$ covary with $\Delta D$, which gives $E[\beta](1 + s_1)$,
# and
#
# $$\text{TWFE} \to \frac{E[\beta]\,(1 + s_1)}{2} = \frac{1 + 1.5}{2} = 1.25,$$
#
# or \$2.50 per dollar. We check that on two million markets, together with one more run in which
# last year was not stretched.

# %%
def slope_of(y, x):
    return np.cov(y, x)[0, 1] / np.var(x, ddof=1)


def twfe(Y, D):
    """First differences with a year effect: two-way fixed effects with two years."""
    return slope_of(Y[:, 1] - Y[:, 0], D[:, 1] - D[:, 0])


big = simulate(np.random.default_rng(1), n=2_000_000)
big_flat = simulate(np.random.default_rng(1), n=2_000_000, s1=1.0)
rows = {"this year's cross-section": (slope_of(Y[:, 1], D[:, 1]), slope_of(big["Y"][:, 1], big["D"][:, 1])),
        "last year's cross-section": (slope_of(Y[:, 0], D[:, 0]), slope_of(big["Y"][:, 0], big["D"][:, 0])),
        "difference-in-differences (TWFE)": (twfe(Y, D), twfe(big["Y"], big["D"])),
        "TWFE if last year had not been stretched": (np.nan, twfe(big_flat["Y"], big_flat["D"]))}
naive = pd.DataFrame(rows, index=["2,000 markets", "2 million markets"]).T * DOLLARS
naive["limit"] = DOLLARS * np.array([0.35, 1.125, 1.25, 1.0])
print("sales per extra $1 of monthly spend (truth: $2.00, break-even: $%.2f)" % BREAK_EVEN)
print(naive.round(2).to_string())
del big_flat

# %% [markdown]
# The three quick answers bracket nothing useful. This year's cross-section says \$0.77 per dollar,
# because the budgets sit in weak markets that respond little. Last year's says \$2.04 on our 2,000
# markets, close to the truth by accident: its limit is \$2.25. TWFE says **\$2.33** here and heads
# for \$2.50.
#
# The last row says why. Remove last year's stretch and TWFE converges to \$2.00, the right answer,
# even though budgets still follow traits. Differencing has already dealt with that, since the
# changes are unrelated to them. What it cannot deal with is a year that multiplies. Last year a
# dollar of media was worth \$3.00 of sales against plan and this year it is worth \$2.00, and TWFE
# reports the average of a year that is over and the year the plan will be paid in. On this estimate
# the plan clears its \$2.22 hurdle.

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
ax = axes[0]
bins = np.linspace(0, 11, 45)
ax.hist(5 + D[:, 0], bins=bins, color=MUTED, alpha=0.55, label="last year")
ax.hist(5 + D[:, 1], bins=bins, histtype="step", color=INK, lw=1.8, label="this year")
ax.axvspan(4.8, 6.2, color=LIGHT, alpha=0.6, lw=0, zorder=0)
ax.set_xlabel("monthly spend per market (\\$k)")
ax.set_ylabel("markets")
ax.set_title("Two years of budgets")
ax.legend(fontsize=8)
ax = axes[1]
ax.plot(dD, 2 * dY, ".", color=MUTED, ms=2, alpha=0.6)
xx = np.array([-4.0, 6.0])
ic = 2 * dY.mean() - DOLLARS * twfe(Y, D) * dD.mean()
ax.plot(xx, ic + DOLLARS * twfe(Y, D) * xx, color=RED, lw=2, label=f"TWFE: \\${DOLLARS * twfe(Y, D):.2f} per \\$1")
ax.axvspan(-0.1, 0.1, color=ORANGE, alpha=0.4, lw=0, label="budget barely moved")
ax.set_xlabel("change in monthly spend (\\$k)")
ax.set_ylabel("change in monthly sales (\\$k)")
ax.set_ylim(-30, 30)
ax.set_title("Nobody is untouched")
ax.legend(fontsize=8, loc="upper left")
ax = axes[2]
for k, (c_, lab) in enumerate(((AQUA, "10th percentile"), (INK, "median and mean"), (BLUE, "90th percentile"))):
    ax.plot(5 + DOSES, 2 * Q_TRUE[:, k], color=c_, lw=2, label=lab)
ax.set_xlabel("monthly spend, the same everywhere (\\$k)")
ax.set_ylabel("monthly sales against plan (\\$k)")
ax.set_ylim(-5, 11.5)
ax.set_title("The truth nobody records")
ax.legend(fontsize=8, loc="upper left");

# %% [markdown]
# The middle panel shows the problem that shapes the rest of the notebook. A
# difference-in-differences needs a group on the vertical line at zero, and there is a thin strip of
# markets there and nothing else. The right panel is the object we want. The three curves fan out:
# the 90th percentile climbs from \$3,100 to \$7,900 above plan, the 10th creeps from \$3,900 to
# \$3,100 below it.
#
# ## C · What two years identify
#
# ### Step 1: quasi-stayers reveal the year
#
# Write this year's sales as the common scale, and let $\tilde Y_t(d)$ be the sales a market would
# have in year $t$ at spend $d$, expressed on that scale. The assumption is that the year acts
# through an increasing function, $Y_{t}(d) = g_t(\tilde Y_{t}(d))$ with $g_2$ the identity, and
# that a market's $\tilde Y_1(d)$ and $\tilde Y_2(d)$ have the same distribution given its two years
# of spend. The function $g_1$ may bend in any way. Here it is a line, $g_1(y) = 0.5 + 1.5 y$, but
# nothing below uses that.
#
# Look only at markets whose spend did not change. Their sales distribution moved for one reason,
# the year. So the $p$ quantile of their sales this year and the $p$ quantile last year are the same
# point seen in two years:
#
# $$g_1(y) = F^{-1}_{Y_1 \mid \Delta D = 0}\big(F_{Y_2 \mid \Delta D = 0}(y)\big).$$
#
# This is the changes-in-changes move of Athey & Imbens, with quasi-stayers in the role of the
# control group. No market needs to have zero change exactly. The change in spend needs positive
# density around zero so that we can smooth toward it. With $g_1$ in hand, last year's sales can be
# put on this year's scale.
#
# ### Step 2: the same dose at two different ranks
#
# Undoing the year does not undo the planner. Among markets that spend \$5,500 we see the sales of
# markets that planners chose to give \$5,500, and those are not typical. We need the distribution
# across **all** markets, $F_{\tilde Y(d)}(y)$, and we observe it only given $D_t = d$.
#
# Two years help because the same budget means something different in each. Last year \$5,500 was a
# generous budget, at the 64th percentile. This year it is a modest one, at the 36th. The two groups
# of markets who spend it are selected to different degrees, and if we knew how selection works
# along the rank, we could extrapolate from two degrees of selection to none.
#
# That is what the copula assumption supplies. Let the dependence between $\tilde Y_t(d)$ and $D_t$
# be a Gaussian copula with a correlation $\rho_d$ that is the **same in both years**. It may differ
# by dose, and the two marginal distributions are left alone. In rank scores the pair is then
# bivariate normal, and a normal conditional distribution gives
#
# $$\Phi^{-1}\!\big(F_{\tilde Y_t(d) \mid D_t}(y \mid d)\big) = a_{d}(y) + b_d\,z_t(d), \qquad
# z_t(d) = \Phi^{-1}(F_{D_t}(d)),$$
#
# $$a_d(y) = \frac{\Phi^{-1}(F_{\tilde Y(d)}(y))}{\sqrt{1 - \rho_d^2}}, \qquad b_d = \frac{-\rho_d}{\sqrt{1 - \rho_d^2}}.$$
#
# The left side is observable in both years, and so are the rank scores. For each dose and threshold
# there are two equations, one per year, in two unknowns. They have a solution whenever
# $z_1(d) \neq z_2(d)$:
#
# $$b_d = \frac{\text{index}_2 - \text{index}_1}{z_2(d) - z_1(d)}.$$
#
# If a dose sits at the same rank in both years the two equations are the same equation, and the
# data say nothing about selection at that dose. That boundary is real, and part F visits it.
#
# ### Step 3: from the line back to the distribution
#
# We want $F_{\tilde Y(d)}(y)$ from $a$ and $b$. From the definition of $b$,
#
# $$1 + b_d^2 = 1 + \frac{\rho_d^2}{1 - \rho_d^2} = \frac{1}{1 - \rho_d^2},$$
#
# so $\sqrt{1 + b_d^2}$ is exactly the factor by which $a$ was inflated, and dividing by it recovers
# the distribution:
#
# $$F_{\tilde Y(d)}(y) = \Phi\!\left(\frac{a_d(y)}{\sqrt{1 + b_d^2}}\right).$$
#
# It is easy to get this correction the wrong way round, so check its direction when you implement
# it. The mistake is quiet: multiplying leaves the median where it is, since $a = 0$ there, and
# damages only the spread. The next cell takes the exact distributions of the chain, with no
# estimation anywhere, solves the 2x2 system at three doses and tries both.

# %%
def index_given_spend(y, z, d):
    """Exact probit index of Pr(Ytilde(d) <= y | D_t = d), for a dose whose rank score is z."""
    r = rho_true(d)
    return ((y - d) / sd_true(d) - r * z) / np.sqrt(1 - r ** 2)


y_grid = np.linspace(-4, 6, 6)
for d in (0.0, 0.5, 1.0):
    z1, z2 = d / np.sqrt(2), (d - 1) / np.sqrt(2)           # rank scores of dose d last year, this year
    i1, i2 = index_given_spend(y_grid, z1, d), index_given_spend(y_grid, z2, d)
    b = (i2 - i1) / (z2 - z1)
    a = i1 - b * z1
    F_true = ndtr((y_grid - d) / sd_true(d))
    err_q = np.abs(ndtr(a / np.sqrt(1 + b ** 2)) - F_true).max()
    err_p = np.abs(ndtr(a * np.sqrt(1 + b ** 2)) - F_true).max()
    print(f"${5 + d:.1f}k: ranks {ndtr(z1):.2f} and {ndtr(z2):.2f}; b = {b[0]:.3f} at every y (spread {np.ptp(b):.0e});"
          f" implied rho {-b[0] / np.sqrt(1 + b[0] ** 2):.3f}, true {rho_true(d):.3f};"
          f" largest error in F: quotient {err_q:.0e}, product {err_p:.3f}")

# %% [markdown]
# The system returns the truth. At \$5,500 the ranks are 0.64 and 0.36, the two equations give
# $b = 0.416$ at every threshold, and that implies a correlation of $-0.384$, the exact value.
# Dividing by $\sqrt{1 + b^2}$ reproduces the distribution function to rounding error. Multiplying
# misses by up to 0.045 at \$6,000. Notice too that $b$ is one number for all thresholds. The copula
# has one parameter per dose, and that will matter a great deal once there is noise.

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
ax = axes[0]
bd = big["D"][:, 1] - big["D"][:, 0]
stay = np.abs(bd) < 0.05
pq = np.linspace(0.01, 0.99, 40)
q1s, q2s = np.quantile(big["Y"][stay, 0], pq), np.quantile(big["Y"][stay, 1], pq)
ax.plot(2 * q2s, 2 * q1s, "o", color=ORANGE, ms=4, label="quantiles of quasi-stayers")
ax.plot(2 * q2s, 2 * (DELTA_1 + S_1 * q2s), color=INK, lw=1.2, label="$g_1$: \\$1k + 1.5 x sales")
ax.plot(2 * q2s, 2 * q2s, color=MUTED, lw=1, ls=":", label="no change")
ax.set_xlabel("this year's sales (\\$k)")
ax.set_ylabel("last year's sales (\\$k)")
ax.set_title("Step 1: what a year does")
ax.legend(fontsize=8, loc="upper left")
ax = axes[1]
d, zz = 0.5, np.linspace(-1.2, 1.2, 10)
z1, z2 = d / np.sqrt(2), (d - 1) / np.sqrt(2)
for y_, c_ in ((-1.0, AQUA), (0.5, INK), (2.0, BLUE)):
    ax.plot(zz, index_given_spend(y_, zz, d), color=c_, lw=1.5)
    ax.plot([z1, z2], index_given_spend(y_, np.array([z1, z2]), d), "o", color=c_, ms=7)
    lab = f"y = {'-' if y_ < 0 else ''}\\${abs(2 * y_):.0f}k"
    ax.text(1.25, index_given_spend(y_, 1.2, d), lab, fontsize=8, va="center", color=c_)
ax.axvline(z1, color=MUTED, lw=0.8, ls=":")
ax.axvline(z2, color=MUTED, lw=0.8, ls=":")
ax.text(z1, -1.75, "last year", ha="center", fontsize=8, color=MUTED)
ax.text(z2, -1.75, "this year", ha="center", fontsize=8, color=MUTED)
ax.set_xlim(-1.3, 1.9)
ax.set_ylim(-1.9, 2.2)
ax.set_xlabel("rank score of a \\$5.5k budget, $\\Phi^{-1}(F_{D_t}(d))$")
ax.set_ylabel("$\\Phi^{-1}$ of Pr(sales $\\leq y$ | spend \\$5.5k)")
ax.set_title("Step 2: two ranks fix each line")
ax = axes[2]
for k, c_ in zip(range(3), (AQUA, INK, BLUE)):
    b_d = -rho_true(DOSES) / np.sqrt(1 - rho_true(DOSES) ** 2)
    ax.plot(5 + DOSES, 2 * Q_TRUE[:, k], color=c_, lw=5, alpha=0.3)
    ax.plot(5 + DOSES, 2 * Q_TRUE[:, k], color=c_, lw=1.5)
    wrong = DOSES + ndtri(TAUS[k]) * sd_true(DOSES) / (1 + b_d ** 2)
    ax.plot(5 + DOSES, 2 * wrong, color=RED, lw=1.5, ls="--")
ax.plot([], [], color=MUTED, lw=5, alpha=0.4, label="truth")
ax.plot([], [], color=INK, lw=1.5, label="divide by $\\sqrt{1+b^2}$")
ax.plot([], [], color=RED, lw=1.5, ls="--", label="multiply by $\\sqrt{1+b^2}$")
ax.set_xlabel("monthly spend (\\$k)")
ax.set_ylabel("monthly sales (\\$k)")
ax.set_ylim(-5, 13)
ax.set_title("Step 3: which way to correct")
ax.legend(fontsize=8, loc="upper left")
del big

# %% [markdown]
# The left panel uses the strip of quasi-stayers in a chain of two million markets: their quantiles
# in the two years fall on $g_1$. The middle panel is the 2x2 system at \$5,500. Two points fix each
# line, and the lines are parallel because they share $b$. The right panel shows the cost of the
# wrong direction. The red curves squeeze the distribution: they would tell the head of media that
# weak markets gain more than twice what they really do and strong markets less, while the median,
# the number most people would check, looks perfect.
#
# ## D · Estimation
#
# ### Hundreds of small probits
#
# The paper's estimator is a plug-in. Every conditional distribution above becomes a **distribution
# regression** (Chernozhukov, Fernández-Val & Melly 2013): pick a threshold $y$, code each market as
# below or above it, and fit a probit. Repeat over a grid of thresholds and the fitted probabilities
# trace out the conditional distribution. As in the paper, step 1 regresses on a cubic in the change
# in spend and reads the fit at zero change, and step 2 regresses on a natural cubic spline of spend
# with five knots. We use 25 thresholds between the 1st and the 99th percentile, so one fit is 100
# probits. Bootstraps and replicates will need more than half a million, so `probit_dr` runs
# Newton's method for all thresholds at once. It also carries a very small ridge penalty: at extreme
# thresholds a handful of markets are on one side, the spline can separate them perfectly, and an
# unpenalised coefficient runs off to infinity. Our first draft had no penalty, and its tails made
# the results visibly worse.
#
# Rank scores come from each year's empirical distribution of spend. Estimated distribution
# functions need not be monotone in $y$, so we sort them (Chernozhukov, Fernández-Val & Galichon
# 2010). Means come from integrating $1 - F$, quantiles from inverting it.
#
# ### The obvious version, and pooling
#
# The formulas suggest solving the 2x2 system separately at each threshold, and that is what we
# wrote first. It inherits every wobble of two spline fits and divides it by the rank gap, 0.71
# here. But under the Gaussian copula all thresholds share one $b_d$. So the second version averages
# the solved slopes over the thresholds between the 10th and 90th percentiles, a range we settled on
# in pilot runs, and then takes $a_d(y)$ as the average of what the two years imply given that
# common slope. The function returns both versions, along with the wrong-way correction, so that the
# replicate study can compare them on the same data.

# %%
TH_PROBS = np.linspace(0.01, 0.99, 25)        # sales thresholds, as quantiles of each year's sales
MIDDLE = (TH_PROBS > 0.1) & (TH_PROBS < 0.9)  # thresholds that enter the average slope


def probit_dr(X, y, thresholds, maxit=15, tol=0.05, ridge=0.1):
    """Probit distribution regression: one probit of 1(y <= th) on X per threshold, all at once.

    Newton's method on orthonormalised columns, with a whisper of a ridge that keeps extreme
    thresholds finite. Returns coefficients on the original X (columns of X x thresholds)."""
    n, p = X.shape
    Q, R = np.linalg.qr(X)
    Q = Q * np.sqrt(n)
    H = (y[:, None] <= thresholds).astype(float)
    iu, ju = np.triu_indices(p)
    QQ = Q[:, iu] * Q[:, ju]
    pen = np.r_[1e-8, np.full(p - 1, ridge)]
    share = np.clip(H.mean(0), 1 / n, 1 - 1 / n)
    c = ndtri(share)
    B = Q.T @ ((H - share) * np.sqrt(2 * np.pi) * np.exp(0.5 * c * c) + c) / n       # linearised start
    info = np.empty((len(thresholds), p, p))
    for _ in range(maxit):
        eta = np.clip(Q @ B, -6, 6)
        r = np.exp(-0.5 * eta * eta) / np.sqrt(2 * np.pi) / (ndtr(eta) - 1 + H)       # score per market
        w = (QQ.T @ (r * (r + eta))).T
        info[:, iu, ju] = w
        info[:, ju, iu] = w
        grad = Q.T @ r - pen[:, None] * B
        step = np.linalg.solve(info + np.diag(pen), grad.T[..., None])[..., 0].T
        size = np.abs(Q[::7] @ step).max(0)
        B += step * np.minimum(1.0, 2.0 / np.maximum(size, 1e-12))
        if size.max() < tol:
            break
    return np.linalg.solve(R, B) * np.sqrt(n)


def spline_basis(x, knots):
    """Natural cubic spline basis (intercept, linear, three curved terms for five knots)."""
    last, scale = len(knots) - 1, (knots[-1] - knots[0]) ** 2

    def bend(j):
        return (np.clip(x - knots[j], 0, None) ** 3 - np.clip(x - knots[last], 0, None) ** 3) / (knots[last] - knots[j])

    return np.column_stack([np.ones_like(x), x] + [(bend(j) - bend(last - 1)) / scale for j in range(last - 1)])


def time_change(Y, D, th1, th2):
    """Step 1: g_1 at the thresholds th2, by matching the two years' distributions at dD = 0."""
    X = np.vander((D[:, 1] - D[:, 0]) / 2, 4, increasing=True)   # a cubic in the change in spend
    i1 = np.sort(probit_dr(X, Y[:, 0], th1)[0])             # intercepts: Phi^-1 F(Y1 <= th1 | dD = 0)
    i2 = np.sort(probit_dr(X, Y[:, 1], th2)[0])
    g = np.interp(i2, i1, th1)
    half = len(th1) // 2                                    # beyond the grid, extend with a straight line
    for part, out in ((slice(0, half), i2 < i1[0]), (slice(-half, None), i2 > i1[-1])):
        if out.any():
            g[out] = np.polyval(np.polyfit(i1[part], th1[part], 1), i2[out])
    return np.maximum.accumulate(g)


def cic(Y, D, doses=DOSES):
    """Changes-in-changes with a continuous treatment and a Gaussian copula."""
    th1, th2 = np.quantile(Y[:, 0], TH_PROBS), np.quantile(Y[:, 1], TH_PROBS)
    g1 = time_change(Y, D, th1, th2)
    index, z = [], []
    for t, th in ((0, g1), (1, th2)):                       # step 2: distribution regressions on spend
        knots = np.quantile(D[:, t], [0.05, 0.275, 0.5, 0.725, 0.95])
        B = probit_dr(spline_basis(D[:, t], knots), Y[:, t], th)
        index.append(spline_basis(doses, knots) @ B)
        rank = np.searchsorted(np.sort(D[:, t]), doses, side="right") / len(D)
        z.append(ndtri(np.clip(rank, 1e-4, 1 - 1e-4))[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):    # equal ranks: nothing to solve
        b_y = (index[1] - index[0]) / (z[1] - z[0])         # step 3: the 2x2 system, per threshold
        b = b_y[:, MIDDLE].mean(1, keepdims=True)           # one copula slope per dose
        a = 0.5 * (index[0] - b * z[0] + index[1] - b * z[1])
        F = np.sort(ndtr(a / np.sqrt(1 + b ** 2)), axis=1)
        F_raw = np.sort(ndtr((index[0] - b_y * z[0]) / np.sqrt(1 + b_y ** 2)), axis=1)
        F_prod = np.sort(ndtr(a * np.sqrt(1 + b ** 2)), axis=1)
    return dict(F=F, F_raw=F_raw, F_prod=F_prod, th=th2, g1=g1, b=b[:, 0], b_y=b_y, z=np.array(z)[..., 0])


def mean_curve(F, th):
    """Average of a distribution given on the grid th, by integrating 1 - F."""
    return th[0] + ((1 - 0.5 * (F[:, 1:] + F[:, :-1])) * np.diff(th)).sum(1)


def quantile_curves(F, th, taus=TAUS):
    return np.array([np.interp(taus, f, th) for f in F])


def end_slope(curve):
    """Average slope of a curve over the dose range."""
    return (curve[-1] - curve[0]) / SPAN


t0 = time.time()
fit = cic(Y, D)
print(f"one fit: {time.time() - t0:.2f} s, {4 * len(TH_PROBS)} probits")
grid_F = ndtr((fit["th"][None] - DOSES[:, None]) / sd_true(DOSES)[:, None])
print(f"return from the exact F on the same threshold grid: ${DOLLARS * end_slope(mean_curve(grid_F, fit['th'])):.2f}")
print("estimated g_1 at five of this year's sales levels ($k), estimate and truth:")
pick = [2, 7, 12, 17, 22]
print(pd.DataFrame({"this year": 2 * fit["th"][pick], "last-year equivalent": 2 * fit["g1"][pick],
                    "truth": 2 * (DELTA_1 + S_1 * fit["th"][pick])}).round(1).to_string(index=False))
b_true = -rho_true(DOSES) / np.sqrt(1 - rho_true(DOSES) ** 2)
print("copula slope b at $4.8k, $5.5k, $6.2k: averaged", fit["b"][[0, 10, 20]].round(2), " truth", b_true[[0, 10, 20]].round(2))
print("  threshold by threshold at $5.5k:", fit["b_y"][10, ::3].round(2))

# %% [markdown]
# Step 1 works well through the middle: \$500 above plan this year corresponds to \$1,900 last year
# (truth \$1,800). At the edges it drifts, by \$500 at \$6,500 above plan. The threshold grid itself
# costs almost nothing: the exact distribution read on the same 25 points gives \$2.01.
#
# The averaged copula slopes are 0.16, 0.45 and 0.57 at the three doses, against 0.18, 0.42 and
# 0.55. The threshold-by-threshold values at \$5,500 sit between 0.37 and 0.50 through the middle
# and are $-1.34$ and $-3.59$ at the two ends.

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
ax = axes[0]
ax.plot(2 * fit["th"], 2 * fit["g1"], "o", color=ORANGE, ms=4, label="estimate")
ax.plot(2 * fit["th"], 2 * (DELTA_1 + S_1 * fit["th"]), color=INK, lw=1.2, label="truth")
ax.set_xlabel("this year's sales (\\$k)")
ax.set_ylabel("last year's equivalent (\\$k)")
ax.set_title("Step 1: the year's change")
ax.legend(fontsize=8)
ax = axes[1]
for i, c_ in ((0, AQUA), (10, INK), (20, BLUE)):
    ax.plot(TH_PROBS, fit["b_y"][i], "o-", color=c_, ms=3, lw=1, label=f"\\${5 + DOSES[i]:.1f}k")
    ax.axhline(b_true[i], color=c_, lw=1, ls="--")
ax.axvspan(0.1, 0.9, color=LIGHT, alpha=0.5, lw=0)
ax.set_ylim(-1.2, 2)
ax.set_xlabel("sales threshold (quantile of this year's sales)")
ax.set_ylabel("copula slope b")
ax.set_title("Step 3: b, solved 25 times")
ax.legend(fontsize=8)
ax = axes[2]
raw_q, avg_q = quantile_curves(fit["F_raw"], fit["th"]), quantile_curves(fit["F"], fit["th"])
for k, c_ in zip(range(3), (AQUA, INK, BLUE)):
    ax.plot(5 + DOSES, 2 * Q_TRUE[:, k], color=c_, lw=5, alpha=0.25)
    ax.plot(5 + DOSES, 2 * raw_q[:, k], color=c_, lw=1, ls=":")
    ax.plot(5 + DOSES, 2 * avg_q[:, k], color=c_, lw=1.8)
ax.plot([], [], color=MUTED, lw=5, alpha=0.4, label="truth")
ax.plot([], [], color=INK, lw=1, ls=":", label="threshold by threshold")
ax.plot([], [], color=INK, lw=1.8, label="averaged slope")
ax.set_xlabel("monthly spend (\\$k)")
ax.set_ylabel("monthly sales (\\$k)")
ax.set_ylim(-5, 13)
ax.set_title("10th, 50th, 90th percentiles")
ax.legend(fontsize=8, loc="upper left");

# %% [markdown]
# The middle panel is the argument for pooling. The dashed lines are the one true value at each
# dose. The dots are 25 noisy readings of it, sensible inside the shaded band and useless outside.
# In the right panel the 90th percentile curve built from the raw readings (dotted) has a hump near
# \$5,500 that is pure noise. The pooled version follows the truth, a little high at the top.
#
# ### An interval
#
# The paper resamples units, and so do we: 300 bootstrap samples of 2,000 markets, each market
# keeping its two years together, with every step refitted.

# %%
N_BOOT = 300
POOL = ThreadPoolExecutor(4)


def summarise(f):
    m = mean_curve(f["F"], f["th"])
    return np.r_[m, quantile_curves(f["F"], f["th"]).T.ravel()].reshape(4, -1)      # mean, q10, q50, q90 by dose


def boot_once(seed):
    i = np.random.default_rng(seed).integers(0, len(D), len(D))
    return np.r_[[twfe(Y[i], D[i])], summarise(cic(Y[i], D[i])).ravel()]


t0 = time.time()
boot = np.array(list(POOL.map(boot_once, range(10_000, 10_000 + N_BOOT))))
boot_twfe, boot = boot[:, 0], boot[:, 1:].reshape(N_BOOT, 4, len(DOSES))
est = summarise(fit)
rows = {"difference-in-differences": (twfe(Y, D), boot_twfe, 1.0)}
for k, nm in enumerate(("mean market", "10th percentile", "median", "90th percentile")):
    rows[f"changes-in-changes, {nm}"] = (end_slope(est[k]), (boot[:, k, -1] - boot[:, k, 0]) / SPAN,
                                         1.0 if k == 0 else QS_TRUE[k - 1])
tab = pd.DataFrame({k: dict(estimate=v[0], se=v[1].std(), low=np.quantile(v[1], 0.025), high=np.quantile(v[1], 0.975),
                            truth=v[2]) for k, v in rows.items()}).T * DOLLARS
print(f"{N_BOOT} bootstrap resamples of markets in {time.time() - t0:.0f} s")
print(f"sales per extra $1 between $4.8k and $6.2k (break-even ${BREAK_EVEN:.2f})")
print(tab.round(2).to_string())

# %% [markdown]
# On this chain changes-in-changes says **\$1.91** per dollar for the mean market, with a 95%
# interval of \$1.52 to \$2.21. The truth is inside and the break-even is just outside. TWFE's
# interval, \$2.07 to \$2.57, misses the truth and contains the break-even. The two methods would
# send the head of media into the budget meeting with opposite recommendations.
#
# The quantile effects come out in the right order: \$0.51 at the 10th percentile, \$1.97 at the
# median, \$3.65 at the 90th. They are also much less certain. The interval at the 90th percentile
# is \$1.60 wide.
#
# ## E · Many chains
#
# ### The paper's Table 1
#
# The paper reports bias and root mean squared error of the average partial effect, whose true value
# is 1, over 500 simulated data sets at 500, 1,000 and 2,000 units. We do the same with our
# implementation. The average partial effect is the average slope of the mean curve over the dose
# range, and results are in slope units here to match the table; double them for dollars.

# %%
N_REP = 500
SIZES = (500, 1000, 2000)


def replicate(job):
    seed, n = job
    s_ = simulate(np.random.default_rng(seed), n=n)
    f = cic(s_["Y"], s_["D"])
    head = [end_slope(mean_curve(f["F"], f["th"])), end_slope(mean_curve(f["F_raw"], f["th"])),
            twfe(s_["Y"], s_["D"])]
    return np.r_[head, quantile_curves(f["F"], f["th"]).T.ravel(), quantile_curves(f["F_raw"], f["th"]).T.ravel(),
                 quantile_curves(f["F_prod"], f["th"]).T.ravel()]


t0 = time.time()
reps = {n: np.array(list(POOL.map(replicate, [(20_000 + s, n) for s in range(N_REP)]))) for n in SIZES}
print(f"{N_REP} data sets at each of {SIZES} markets in {time.time() - t0:.0f} s")
NAMES = ["CiC, averaged slope", "CiC, threshold by threshold", "TWFE"]
PAPER = {500: ((-0.078, 0.266), (0.247, 0.273)), 1000: ((-0.045, 0.185), (0.243, 0.259)),
         2000: ((-0.029, 0.126), (0.249, 0.257))}
rows = []
for n in SIZES:
    e = reps[n][:, :3] - 1
    for j, nm in enumerate(NAMES):
        rows.append((n, nm, e[:, j].mean(), e[:, j].std() / np.sqrt(N_REP), np.sqrt((e[:, j] ** 2).mean()),
                     (e[:, j] ** 2).std() / np.sqrt(N_REP) / 2 / np.sqrt((e[:, j] ** 2).mean())))
    rows += [(n, "paper, proposed", PAPER[n][0][0], np.nan, PAPER[n][0][1], np.nan),
             (n, "paper, TWFE", PAPER[n][1][0], np.nan, PAPER[n][1][1], np.nan)]
table1 = pd.DataFrame(rows, columns=["markets", "estimator", "bias", "mc se of bias", "RMSE", "mc se of RMSE"])
print(table1.set_index(["markets", "estimator"]).round(3).to_string(na_rep=""))

# %% [markdown]
# TWFE agrees with the paper to within 0.01: a bias of about 0.25 that more data does nothing for.
# Changes-in-changes does what the paper says it does. It is close to unbiased and its error falls
# with the sample, from 0.20 at 500 markets to 0.08 at 2,000.
#
# Our numbers are better than the paper's, and that needs an explanation rather than a victory lap.
# The paper's RMSEs are 0.266, 0.185 and 0.126. Ours are 0.195, 0.123 and 0.082 with the pooled
# slope. But the threshold-by-threshold version gives 0.276, 0.181 and 0.131, nearly the paper's
# row. We think the difference is the pooling, and that the paper solves for the copula slope
# separately at each threshold, though we could not confirm that detail. The biases do not line up
# as neatly. The paper reports $-0.078$, $-0.045$ and $-0.029$. Our pooled version is within 0.01 of
# zero throughout, and our unpooled version is **positively** biased at the two smaller sizes, 0.085
# and 0.044. Both implementations' biases shrink as the sample grows. Their signs depend on choices
# such as the threshold grid and what is done in the tails, which we had to make ourselves.
#
# The paper's table has a third row, the average-effect estimator of Graham & Powell (2012) for
# correlated random coefficients, which we did not implement. It reports RMSEs of 0.474, 0.417 and
# 0.304 for it. We return to the correlated random-coefficients idea in part G in a different form.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
for nm, c_, mk, ls in (("TWFE", RED, "o", "-"), ("CiC, threshold by threshold", PURPLE, "o", ":"),
                       ("CiC, averaged slope", ORANGE, "o", "-"),
                       ("paper, proposed", INK, "D", "--")):
    ax.plot(SIZES, table1[table1.estimator == nm].RMSE, mk, ls=ls, color=c_, label=nm)
ax.set_xscale("log")
ax.set_xticks(SIZES, [f"{n:,}" for n in SIZES])
ax.minorticks_off()
ax.set_ylim(0, None)
ax.set_xlabel("markets")
ax.set_ylabel("RMSE of the average partial effect")
ax.set_title(f"{N_REP} simulated chains per size")
ax.legend(fontsize=8)
ax = axes[1]
G = len(DOSES)
R_ = reps[2000][:, 3:].reshape(N_REP, 3, 3, G)              # rep, (averaged, raw, product), tau, dose
x_ = 5 + DOSES
for k, c_ in zip(range(3), (AQUA, INK, BLUE)):
    lo, hi = np.quantile(R_[:, 0, k], [0.05, 0.95], axis=0)
    ax.fill_between(x_, 2 * lo, 2 * hi, color=c_, alpha=0.18, lw=0)
    ax.plot(x_, 2 * R_[:, 0, k].mean(0), color=c_, lw=2)
    ax.plot(x_, 2 * Q_TRUE[:, k], color=c_, lw=1.2, ls="--")
    ax.plot(x_, 2 * R_[:, 2, k].mean(0), color=RED, lw=1.2, ls=":")
ax.plot([], [], color=INK, lw=2, label="mean estimate (band: 90% of chains)")
ax.plot([], [], color=INK, lw=1.2, ls="--", label="truth")
ax.plot([], [], color=RED, lw=1.2, ls=":", label="with the product instead of the quotient")
ax.set_xlabel("monthly spend, the same everywhere (\\$k)")
ax.set_ylabel("monthly sales (\\$k)")
ax.set_ylim(-6, 12.5)
ax.set_title("Quantile curves, 2,000 markets")
ax.legend(fontsize=8, loc="upper left")
plt.show()
err = R_ - Q_TRUE.T[None, None]
print("average absolute bias and RMSE over doses, $k of monthly sales, 2,000 markets")
print(pd.DataFrame({(v, f"q{int(100 * TAUS[k])}"): dict(bias=2 * np.abs(err[:, j, k].mean(0)).mean(),
                    RMSE=2 * np.sqrt((err[:, j, k] ** 2).mean(0)).mean()) for j, v in enumerate(("averaged", "raw", "product"))
                    for k in range(3)}).T.round(2).to_string())

# %% [markdown]
# The left panel shows the pattern: the unpooled line lies on the paper's line, and pooling cuts the
# error by about a third.
#
# The right panel is the test the mean cannot provide. Averaged over 500 chains, the three quantile
# curves lie on the truth: the average absolute bias over doses is \$10 to \$40 a month. The red
# dotted lines are the same fits with the correction applied the wrong way, and they miss by about
# \$650 at the 10th percentile and \$620 at the 90th, with no harm to the median. Pooling matters
# most in the upper tail. There the unpooled curve has a bias of about \$490 and three times the
# RMSE.
#
# ### Is the bootstrap honest?
#
# We check the interval on 120 chains of 1,000 markets, with 30 resamples each. Thirty is too few
# for a percentile interval, so we use the bootstrap standard error and a normal interval.

# %%
N_COV, B_COV, N_MK = 120, 30, 1000


def coverage_once(seed):
    r_ = np.random.default_rng(seed)
    s_ = simulate(r_, n=N_MK)
    y, d = s_["Y"], s_["D"]
    f = summarise(cic(y, d))
    b_ = np.empty((B_COV, 4))
    for j in range(B_COV):
        i = r_.integers(0, N_MK, N_MK)
        c = summarise(cic(y[i], d[i]))
        b_[j] = (c[:, -1] - c[:, 0]) / SPAN
    return np.r_[(f[:, -1] - f[:, 0]) / SPAN, b_.std(0, ddof=1)]


t0 = time.time()
cov = np.array(list(POOL.map(coverage_once, range(40_000, 40_000 + N_COV))))
true4 = np.r_[1.0, QS_TRUE]
hit = np.abs(cov[:, :4] - true4) < 1.96 * cov[:, 4:]
print(f"{N_COV} chains of {N_MK:,} markets, {B_COV} resamples each, {time.time() - t0:.0f} s")
print(pd.DataFrame({"coverage": hit.mean(0), "sd of estimates": cov[:, :4].std(0), "median bootstrap se": np.median(cov[:, 4:], 0)},
                   index=["mean", "q10", "median", "q90"]).round(2).to_string())

# %% [markdown]
# Coverage is 92 to 96% for the four targets. With 120 chains the Monte Carlo error is about two
# points, so we cannot tell any of them from 95%. The bootstrap standard errors match the actual
# spread of the estimates.
#
# ## F · Where it breaks
#
# Changes-in-changes made two assumptions about the planners. The dependence between sales and spend
# is Gaussian in rank scores, and it is the same in both years. It also needs the ranks to move. We
# build a world against each.
#
# - **Money follows response.** This year the planners start using last year's dashboards, and move
#   money toward markets where media works: $D_{i2}$ gains $0.6(\beta_i - 1)$. It is what a good
#   media team would do. It also means that spend is less negatively related to response this year
#   than last, so the copula is not stable.
# - **Bent dependence.** Response depends on the **size** of the planner's preference and not on its
#   sign. Media works best in the middling markets, and poorly both where planners are most generous
#   and where they are most sparing. The copula is stable but far from Gaussian.
# - **Budgets pulled together.** Average spend rises by only \$250 and the spread of budgets halves.
#   Every assumption holds. But \$5,500 now sits at the same rank in both years.
# - **Sales in percent.** The year and the traits act on a curved scale,
#   $h(x) = (e^{0.3x} - 1)/0.3$, so sales grow by percentages. This breaks nothing here, because
#   changes-in-changes is indifferent to increasing transformations of the outcome. We include it
#   for part G.

# %%
def percent_curve(x, k=0.3):
    """An increasing, bending curve: sales grow by percentages, not by dollars."""
    return (np.exp(k * x) - 1) / k


WORLDS = {"paper's design": {}, "money follows response": dict(chase=0.6), "bent dependence": dict(shape="bent"),
          "budgets pulled together": dict(eta2=0.25, spread=0.5), "sales in percent": dict(h=percent_curve)}


def true_summary(world, n=1_000_000):
    """Mean and quantile curves of sales if every market had each dose, by simulation."""
    kw = WORLDS[world]
    r_ = np.random.default_rng(RANDOM_SEED + 5)
    s_ = simulate(r_, n=n, shape=kw.get("shape", "gaussian"))
    base = s_["Y"][:, 1] - s_["beta"] * s_["D"][:, 1]                 # alpha + eps
    out = []
    for d in DOSES[[0, 5, 10, 15, 20]]:
        y = base + s_["beta"] * d
        y = kw["h"](y) if "h" in kw else y
        out.append(np.r_[y.mean(), np.quantile(y, TAUS)])
    return np.array(out).T                                            # (mean, q10, q50, q90) x five doses


N_FAIL = 100
AT = [0, 5, 10, 15, 20]


def world_once(job):
    seed, world = job
    s_ = simulate(np.random.default_rng(seed), **WORLDS[world])
    return np.r_[twfe(s_["Y"], s_["D"]), summarise(cic(s_["Y"], s_["D"]))[:, AT].ravel()]


t0 = time.time()
TRUTH = {w: true_summary(w) for w in WORLDS}
sims = {w: np.array(list(POOL.map(world_once, [(50_000 + s, w) for s in range(N_FAIL)]))) for w in WORLDS}
print(f"{N_FAIL} chains of 2,000 markets in each world, {time.time() - t0:.0f} s")
rows = {}
for w in WORLDS:
    c_ = sims[w][:, 1:].reshape(N_FAIL, 4, 5)
    sl = (c_[:, :, -1] - c_[:, :, 0]) / SPAN * DOLLARS
    tr = (TRUTH[w][:, -1] - TRUTH[w][:, 0]) / SPAN * DOLLARS
    rows[(w, "truth")] = [*tr, np.nan]
    rows[(w, "CiC, mean of 100")] = [*sl.mean(0), np.nan]
    rows[(w, "CiC, sd")] = [*sl.std(0), np.nan]
    tw = DOLLARS * sims[w][:, 0]
    rows[(w, "TWFE, mean and sd")] = [tw.mean(), np.nan, np.nan, np.nan, tw.std()]
worlds_tab = pd.DataFrame(rows, index=["mean", "q10", "median", "q90", "sd"]).T
print("sales per extra $1 between $4.8k and $6.2k")
print(worlds_tab.round(2).to_string(na_rep=""))

# %% [markdown]
# In the paper's design the average over 100 chains is on the truth, as before. When **money follows
# response** the estimate drifts to \$2.20, almost at break-even, and exaggerates the difference
# between weak and strong markets. A 10% bias is modest for a planner this active, and well below
# TWFE's, which goes to \$2.99. **Bent dependence** does far more damage. Changes-in-changes says
# \$2.84 with a standard deviation of \$0.17, a confident recommendation to spend, and here TWFE is
# less wrong at \$2.48. The assumption that fails is a statement about the **shape** of selection,
# and nothing in the estimator complains.
#
# In the percent world the mean return is higher (\$3.54), changes-in-changes is close on the mean
# and median, and its 90th percentile effect is about \$1.10 too high with a wide spread, since that
# quantile sits near the edge of the threshold grid in a long right tail.

# %%
def rank_gap(world, d, n=1_000_000):
    s_ = simulate(np.random.default_rng(3), n=n, **WORLDS[world])
    return np.array([ndtri(np.mean(s_["D"][:, 0] <= x)) - ndtri(np.mean(s_["D"][:, 1] <= x)) for x in d])


w = "budgets pulled together"
c_ = 2 * sims[w][:, 1:].reshape(N_FAIL, 4, 5)[:, 0]
c0 = 2 * sims["paper's design"][:, 1:].reshape(N_FAIL, 4, 5)[:, 0]
gap = pd.DataFrame({"rank gap, paper's design": rank_gap("paper's design", DOSES[AT]), "sd of mean curve ($k)": c0.std(0),
                    "rank gap, pulled together": rank_gap(w, DOSES[AT]),
                    "chains with a number": np.isfinite(c_).mean(0),
                    "IQR / 1.35 of mean curve ($k)": np.subtract(*np.nanquantile(c_, [0.75, 0.25], axis=0)) / 1.35,
                    "largest miss ($k)": np.nanmax(np.abs(c_ - 2 * TRUTH[w][0]), axis=0)},
                   index=[f"${5 + d:.2f}k" for d in DOSES[AT]])
print(gap.round(2).T.to_string())
huge = simulate(np.random.default_rng(4), n=40_000, **WORLDS["budgets pulled together"])
print("one chain of 40,000 markets, budgets pulled together: b", cic(huge["Y"], huge["D"])["b"][AT].round(2),
      " truth", b_true[AT].round(2))
del huge

fig, axes = plt.subplots(1, 3, figsize=(13, 4.1))
for ax, w in zip(axes, ("money follows response", "bent dependence", "budgets pulled together")):
    c_ = 2 * sims[w][:, 1:].reshape(N_FAIL, 4, 5)
    x_ = 5 + DOSES[AT]
    for k, col in zip((1, 2, 3), (AQUA, INK, BLUE)):
        lo, mid_, hi = np.nanquantile(c_[:, k], [0.05, 0.5, 0.95], axis=0)
        ax.errorbar(x_ + 0.025 * (k - 2), mid_, yerr=[mid_ - lo, hi - mid_], fmt="o", color=col, ms=4, lw=1.4, capsize=3)
        ax.plot(x_, 2 * TRUTH[w][k], color=col, lw=5, alpha=0.25)
    ax.set_title(w[0].upper() + w[1:], fontsize=11)
    ax.set_xlabel("monthly spend (\\$k)")
    ax.set_ylim(-7.5, 12.5)
axes[0].set_ylabel("monthly sales (\\$k)")
axes[0].plot([], [], color=MUTED, lw=5, alpha=0.4, label="truth: 10th, 50th, 90th percentile")
axes[0].errorbar([], [], yerr=[], fmt="o", color=INK, ms=4, capsize=3, label="CiC: median and 90% of chains")
axes[0].legend(fontsize=8, loc="upper left");

# %% [markdown]
# The rank gap is a number anyone can compute before estimating anything. In the paper's design it
# is 0.71 at every dose. With budgets pulled together it runs from 0.50 at \$4,800 through zero at
# \$5,500 to $-0.50$ at \$6,200, and the estimate goes wild where theory says it should: the spread
# of the mean curve at \$5,500 is \$1,700 a month, fifteen times its value in the paper's design,
# and one chain misses by \$3,800. The doses on either side are affected too. At \$5,500 the 10th
# percentile runs off the bottom of the panel. The estimator still returns a number in every chain,
# which is the dangerous part. More data does not repair the neighbourhood of the crossing: on a
# single chain of 40,000 markets the copula slope at \$5,150 is 0.20 against 0.31. We think small
# smoothing errors from step 1 are being divided by a small gap.
#
# A rule for practice: plot $z_1(d) - z_2(d)$ first, and report no curve where it is near zero. Two
# years in which everyone's budget rose by a similar amount are good for this method. Two years in
# which budgets were harmonised are bad for it, at the doses in the middle.
#
# ## G · A model of the whole chain
#
# ### Writing it down
#
# The estimator treats the sales distribution as unknown and the selection as Gaussian. A Bayesian
# analyst might go the other way and write a complete model of how a market comes to have its two
# budgets and its two sales figures. The chain suggests one, the correlated random-coefficients
# model (Chamberlain 1992):
#
# $$(\alpha_i, \beta_i, D_{i1}, D_{i2}) \sim \text{MvNormal}(\mu, \Sigma), \qquad
# Y_{i2} = \alpha_i + \beta_i D_{i2} + \varepsilon_{i2}, \qquad Y_{i1} = \delta + s\,(\alpha_i + \beta_i D_{i1} + \varepsilon_{i1}).$$
#
# It is stronger than changes-in-changes in two ways: response is linear in spend within a market,
# and everything is normal. It is **weaker** in one way that turns out to matter. The four-by-four
# covariance is free, so spend this year may relate to the traits differently than spend last year.
# We do not assume a stable copula.
#
# Can two years identify that much? Given a market's spend, its expected traits are linear in $D_1$
# and $D_2$: $E[\alpha \mid D] = a_0 + a_1 D_1 + a_2 D_2$ and
# $E[\beta \mid D] = b_0 + b_1 D_1 + b_2 D_2$. Then
#
# $$E[Y_2 \mid D] = a_0 + a_1 D_1 + (a_2 + b_0) D_2 + b_1 D_1 D_2 + b_2 D_2^2,$$
# $$E[Y_1 \mid D] = \delta + s\{a_0 + (a_1 + b_0) D_1 + a_2 D_2 + b_1 D_1^2 + b_2 D_1 D_2\}.$$
#
# Two regressions give ten coefficients for eight unknowns. The ratio of the quadratic terms gives
# $s$, the coefficients on $D_1$ and $D_2$ then give $a_1$, $a_2$ and $b_0$, and the variances add
# more. So the mean response $E[\beta] = b_0 + b_1 E[D_1] + b_2 E[D_2]$ is identified without
# stability, and stability becomes something we can **check**.
#
# ### Making it fast
#
# With 2,000 markets there are 4,000 latent traits, and sampling them would be slow and pointless.
# Given the two spends, $(\alpha_i, \beta_i)$ is bivariate normal with mean $m_i$ and covariance
# $W$, and sales are linear in it, so the traits integrate out by hand. Sales this year are normal
# with mean $m_{\alpha i} + m_{\beta i} D_{i2}$ and variance $W_{\alpha\alpha} + 2 W_{\alpha\beta}
# D_{i2} + W_{\beta\beta} D_{i2}^2 + \sigma^2$; last year's sales are normal given this year's by
# the usual regression formula. That leaves 17 parameters.
#
# Priors are on the scale of the data. Sales are in units of \$2,000 and spend in \$1,000. A return
# slope of Normal(0, 1.5) means anything from -\$5 to +\$5 per dollar is plausible, with no lean
# toward the plan paying. Trait and spend scales get HalfNormal(1.5), the residual HalfNormal(1),
# correlations LKJ(2), the year's stretch a LogNormal(0, 0.5) that puts 95% of its mass between
# about 0.4 and 2.7.

# %%
Z_TAUS = ndtri(TAUS)


def media_model(Y, D):
    """A correlated random-coefficients model of two years, with every market's traits integrated out."""
    coords = {"trait": ["alpha", "beta"], "year": ["last", "this"], "tau": ["q10", "q50", "q90"],
              "v": ["alpha", "beta", "D1", "D2"], "v_": ["alpha", "beta", "D1", "D2"]}
    with pm.Model(coords=coords) as m:
        d = pm.Data("d", D)
        y1_obs, y2_obs = pm.Data("y1_obs", Y[:, 0]), pm.Data("y2_obs", Y[:, 1])
        delta = pm.Normal("delta", 0.0, 1.0)                               # last year's shift
        s = pm.LogNormal("s", 0.0, 0.5)                                    # and stretch
        mu = pm.Normal("mu", 0.0, 1.5, dims="trait")
        eta = pm.Normal("eta", 0.0, 1.5, dims="year")
        sigma = pm.HalfNormal("sigma", 1.0)
        L, _, _ = pm.LKJCholeskyCov("chol", n=4, eta=2.0, sd_dist=pm.HalfNormal.dist(1.5), compute_corr=True)
        Sigma = pm.Deterministic("Sigma", L @ L.T, dims=("v", "v_"))
        V, C, G = Sigma[:2, :2], Sigma[:2, 2:], Sigma[2:, 2:]
        pm.MvNormal("spend", mu=eta, chol=pt.linalg.cholesky(G), observed=d)
        # traits given both years' spend: mean ma, mb and covariance W
        det = G[0, 0] * G[1, 1] - G[0, 1] ** 2
        G_inv = pt.stacklists([[G[1, 1], -G[0, 1]], [-G[0, 1], G[0, 0]]]) / det
        A = C @ G_inv
        W = V - A @ C.T
        r = d - eta
        ma, mb = mu[0] + r @ A[0], mu[1] + r @ A[1]
        d1, d2 = d[:, 0], d[:, 1]

        def cv(x, y):
            return W[0, 0] + W[0, 1] * (x + y) + W[1, 1] * x * y

        v1, v2, c12 = cv(d1, d1) + sigma ** 2, cv(d2, d2) + sigma ** 2, cv(d1, d2)
        y2 = pm.Normal("sales_this", ma + mb * d2, pt.sqrt(v2), observed=y2_obs)
        e2 = (y2 - ma - mb * d2) / v2
        pm.Normal("sales_last", delta + s * (ma + mb * d1 + c12 * e2), s * pt.sqrt(v1 - c12 ** 2 / v2), observed=y1_obs)

        def sd_at(x):
            return pt.sqrt(V[0, 0] + 2 * V[0, 1] * x + V[1, 1] * x ** 2 + sigma ** 2)

        pm.Deterministic("return_q", DOLLARS * (mu[1] + Z_TAUS * (sd_at(DOSES[-1]) - sd_at(DOSES[0])) / SPAN), dims="tau")
    return m


model = media_model(Y, D)
with model:
    prior = pm.sample_prior_predictive(1000, random_seed=RANDOM_SEED)
pp = 2 * prior.prior_predictive["sales_this"].values.reshape(-1)
print("prior predictive, this year's sales ($k): 5/50/95%", np.quantile(pp, [0.05, 0.5, 0.95]).round(1),
      "| observed", np.quantile(2 * Y[:, 1], [0.05, 0.5, 0.95]).round(1))
pr_ret = DOLLARS * prior.prior["mu"].sel(trait="beta").values.ravel()
print("prior on the mean return per $1: 5/50/95%", np.quantile(pr_ret, [0.05, 0.5, 0.95]).round(1),
      f"; prior Pr(return > break-even) = {np.mean(pr_ret > BREAK_EVEN):.2f}")

# %% [markdown]
# The prior puts a market's sales between about -\$35,000 and \$32,000 against plan (90% of draws),
# while the data run from -\$7,800 to \$8,200. It is four times too wide and centred in the right
# place. It gives a 22% chance that the return beats break-even, so if the posterior is sure either
# way, the data did it.

# %%
def fit_nuts(Y, D, label):
    t0 = time.time()
    m = media_model(Y, D)
    with m:
        idata = pm.sample(random_seed=RANDOM_SEED, progressbar=False,
                          var_names=["delta", "s", "mu", "eta", "sigma", "chol", "Sigma", "return_q"])
    summ = az.summary(idata, var_names=["delta", "s", "mu", "eta", "sigma", "return_q", "Sigma"], round_to=4)
    print(f"{label:24s} tuning {idata.posterior.attrs.get('tuning_steps')}, divergences "
          f"{int(idata.sample_stats['diverging'].sum())}, max r_hat {summ['r_hat'].max():.3f}, "
          f"min bulk ESS {summ['ess_bulk'].min():.0f}, {time.time() - t0:.0f} s")
    return m, idata


def draws_of(idata, name):
    v = idata.posterior[name].values
    return v.reshape(-1, *v.shape[2:])


def model_curves(idata, doses=DOSES):
    """Posterior draws of the mean and sd of sales at each dose, and of its correlation with each year's spend."""
    mu, S, sg = draws_of(idata, "mu"), draws_of(idata, "Sigma"), draws_of(idata, "sigma")
    mean = mu[:, [0]] + mu[:, [1]] * doses
    sd = np.sqrt(S[:, 0, 0, None] + 2 * S[:, 0, 1, None] * doses + S[:, 1, 1, None] * doses ** 2 + sg[:, None] ** 2)
    rho = np.stack([(S[:, 0, 2 + t, None] + S[:, 1, 2 + t, None] * doses) / sd / np.sqrt(S[:, 2 + t, 2 + t, None])
                    for t in (0, 1)], axis=-1)
    return mean, sd, rho


m_base, id_base = fit_nuts(Y, D, "the chain")
print(az.summary(id_base, var_names=["delta", "s", "mu", "sigma", "return_q"], ci_prob=0.95, round_to=3)
      .iloc[:, :6].to_string())
ret = DOLLARS * draws_of(id_base, "mu")[:, 1]
print(f"mean return per $1: {ret.mean():.2f} (sd {ret.std():.2f}), "
      f"Pr(return > break-even ${BREAK_EVEN:.2f}) = {np.mean(ret > BREAK_EVEN):.4f}")
print(f"bootstrap share of changes-in-changes returns above break-even: "
      f"{np.mean(DOLLARS * (boot[:, 0, -1] - boot[:, 0, 0]) / SPAN > BREAK_EVEN):.3f};"
      f" of TWFE returns: {np.mean(DOLLARS * boot_twfe > BREAK_EVEN):.3f}")

# %% [markdown]
# Sampling is clean: nutpie with 400 tuning steps, no divergences, $\hat R$ below 1.01 and a
# smallest bulk ESS of several hundred. The year's stretch is recovered as 1.47 (true 1.5) and its
# shift as 0.52 (true 0.5).
#
# The mean return is **\$1.97**, with a 95% interval of \$1.82 to \$2.11. The probability that it
# beats \$2.22 is below 1%. Changes-in-changes put 2% of its bootstrap returns above the hurdle and
# TWFE put 80% there. The model's standard deviation is \$0.07 against \$0.18 for
# changes-in-changes, two and a half times tighter on the same 2,000 markets. That is what normality
# and linearity buy when they are true. The quantile effects are \$0.40, \$1.97 and \$3.54 against
# true values of \$0.54, \$2.00 and \$3.46. All three intervals contain the truth.

# %%
mean_d, sd_d, rho_d = model_curves(id_base)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
x_ = 5 + DOSES
for k, (c_, lab) in enumerate(((AQUA, "10th percentile"), (INK, "median"), (BLUE, "90th percentile"))):
    qd = 2 * (mean_d + Z_TAUS[k] * sd_d)
    lo, hi = np.quantile(qd, [0.025, 0.975], axis=0)
    axes[1].fill_between(x_, lo, hi, color=c_, alpha=0.25, lw=0)
    axes[1].plot(x_, qd.mean(0), color=c_, lw=1.8)
    lo, hi = np.quantile(2 * boot[:, k + 1], [0.025, 0.975], axis=0)
    axes[0].fill_between(x_, lo, hi, color=c_, alpha=0.2, lw=0)
    axes[0].plot(x_, 2 * est[k + 1], color=c_, lw=1.8)
    for ax in axes:
        ax.plot(x_, 2 * Q_TRUE[:, k], color=c_, lw=1.3, ls="--")
    axes[1].text(6.23, 2 * Q_TRUE[-1, k], lab, color=c_, fontsize=9, va="center")
axes[0].set_title("Changes-in-changes, bootstrap 95%", fontsize=11)
axes[1].set_title("Random-coefficients model, posterior 95%", fontsize=11)
axes[0].set_ylabel("monthly sales against plan (\\$k)")
for ax in axes:
    ax.set_xlabel("monthly spend, the same everywhere (\\$k)")
axes[0].plot([], [], color=INK, lw=1.3, ls="--", label="truth")
axes[0].plot([], [], color=INK, lw=1.8, label="estimate")
axes[0].legend(fontsize=8, loc="upper left")
axes[1].set_xlim(4.73, 6.65)
for ax in axes:
    ax.set_xticks(np.arange(4.8, 6.3, 0.2));

# %% [markdown]
# Side by side, the two methods tell one story. Weak markets hardly move. Strong ones pull away.
# Changes-in-changes tells it with wide bands and a wobble in the upper curve, the model with narrow
# ones.
#
# ### Does the model look like the data?
#
# A narrow band is worth something only if the model could have produced the data. We replicate both
# years' sales from the posterior, 400 times, and compare the spread, the skewness and two tail
# percentiles.

# %%
def skewness(y):
    e = y - y.mean(-1, keepdims=True)
    return (e ** 3).mean(-1) / (e ** 2).mean(-1) ** 1.5


def ppc_table(m, idata, Y, label):
    thin = idata.isel(draw=slice(None, None, 10))
    with m:
        pp = pm.sample_posterior_predictive(thin, var_names=["sales_this", "sales_last"],
                                           random_seed=RANDOM_SEED, progressbar=False)
    rows = {}
    for t, nm in ((1, "sales_this"), (0, "sales_last")):
        yr = pp.posterior_predictive[nm].values.reshape(-1, len(Y))
        yo = Y[:, t]
        for stat, f in (("sd ($k)", lambda v: 2 * v.std(-1)), ("skewness", skewness),
                        ("5th percentile ($k)", lambda v: 2 * np.quantile(v, 0.05, axis=-1)),
                        ("99th percentile ($k)", lambda v: 2 * np.quantile(v, 0.99, axis=-1))):
            rv, ov = f(yr), f(yo)
            rows[("this year" if t else "last year", stat)] = dict(
                observed=ov, low=np.quantile(rv, 0.025), high=np.quantile(rv, 0.975), share_above=np.mean(rv > ov))
    print(f"posterior predictive check, {label} (95% range of replicates)")
    print(pd.DataFrame(rows).T.round(2).to_string())
    return pp.posterior_predictive["sales_this"].values.reshape(-1, len(Y))


yrep_base = ppc_table(m_base, id_base, Y, "the chain")

# %% [markdown]
# The spread and both tail percentiles sit comfortably inside their 95% ranges. Skewness is close to
# the upper edge this year and right at it last year ($-0.74$); here we know the model is the true
# one, so that is chance. The chain is left-skewed even though every trait is normal, because sales
# contain the product $\beta_i D_{it}$, and the model reproduces that. The check can do this much.
# It can also fail, as we are about to see.
#
# ### Two harder worlds
#
# Now the same model on a chain where money follows response, and on one where sales move in
# percentages. For each we also compute the correlation between $\tilde Y(d)$ and each year's spend
# at \$5,500. A stable copula means that the two are equal.

# %%
chase = simulate(np.random.default_rng(RANDOM_SEED), **WORLDS["money follows response"])
pct = simulate(np.random.default_rng(RANDOM_SEED), **WORLDS["sales in percent"])
m_ch, id_ch = fit_nuts(chase["Y"], chase["D"], "money follows response")
m_pc, id_pc = fit_nuts(pct["Y"], pct["D"], "sales in percent")
rows = {}
for nm, dat, id_ in (("paper's design", data, id_base), ("money follows response", chase, id_ch),
                     ("sales in percent", pct, id_pc)):
    rr = DOLLARS * draws_of(id_, "mu")[:, 1]
    mm, ss, rh = model_curves(id_)
    gap_ = rh[:, 10, 1] - rh[:, 10, 0]
    rows[nm] = {"truth": DOLLARS * (TRUTH[nm][0, -1] - TRUTH[nm][0, 0]) / SPAN, "TWFE": DOLLARS * twfe(dat["Y"], dat["D"]),
                "CiC": DOLLARS * end_slope(summarise(cic(dat["Y"], dat["D"]))[0]), "model": rr.mean(),
                "low": np.quantile(rr, 0.025), "high": np.quantile(rr, 0.975),
                "rho this - rho last": gap_.mean(), "its low": np.quantile(gap_, 0.025), "its high": np.quantile(gap_, 0.975)}
print("mean sales per extra $1, one chain per world; correlation of sales at $5.5k with each year's spend")
print(pd.DataFrame(rows).T.round(2).to_string())
yrep_pc = ppc_table(m_pc, id_pc, pct["Y"], "sales in percent")

# %% [markdown]
# Where **money follows response**, the model says \$1.96, as good as before, while TWFE says \$2.66
# on this chain and changes-in-changes \$2.18. The model also reports the violation. The correlation
# between potential sales and spend rose by 0.25 between the years, with a 95% interval of 0.21 to
# 0.30, where in the paper's design the difference is zero to two decimals. Changes-in-changes with
# a Gaussian copula cannot see this, since stability is how it gets its second equation.
#
# Where **sales move in percentages**, the model is badly wrong and sure of itself: \$2.76, interval
# \$2.57 to \$2.97, against a truth of \$3.54. Changes-in-changes gives \$3.75 on the same chain,
# high by \$0.21 and well within its usual error. This time the predictive check shouts. Observed
# skewness is 3.5, and 95% of the replicates lie between 0.1 and 0.6. The observed 5th percentile,
# \$4,600 below plan, is above every replicate. The spread, the statistic people tend to check
# first, looks fine in the current year. So does the stability check, almost: it reports a small
# shift of 0.05, interval 0.01 to 0.10, that is not there.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4))
ax = axes[0]
for id_, c_, lab in ((id_base, BLUE, "paper's design"), (id_ch, RED, "money follows response")):
    rh = model_curves(id_)[2]
    lo, mid_, hi = np.quantile(rh[..., 1] - rh[..., 0], [0.025, 0.5, 0.975], axis=0)
    ax.fill_between(5 + DOSES, lo, hi, color=c_, alpha=0.25, lw=0)
    ax.plot(5 + DOSES, mid_, color=c_, lw=1.8, label=lab)
ax.axhline(0, color=INK, lw=1, ls="--")
ax.set_xlabel("monthly spend (\\$k)")
ax.set_ylabel("correlation with spend,\nthis year minus last year")
ax.set_ylim(-0.15, 0.55)
ax.set_title("Is the copula stable? (posterior 95%)", fontsize=11)
ax.legend(fontsize=8, loc="upper left")
ax = axes[1]
bins = np.linspace(-15, 45, 61)
ax.hist(2 * pct["Y"][:, 1], bins=bins, density=True, color=LIGHT, label="observed")
hs = np.array([np.histogram(2 * yr, bins=bins, density=True)[0] for yr in yrep_pc[::4]])
lo, hi = np.quantile(hs, [0.025, 0.975], axis=0)
ax.fill_between(0.5 * (bins[1:] + bins[:-1]), lo, hi, color=BLUE, alpha=0.5, lw=0, label="replicated by the model, 95%")
ax.set_xlabel("this year's monthly sales against plan (\\$k)")
ax.set_yticks([])
ax.set_title("Sales in percent: the model cannot draw this shape", fontsize=11)
ax.legend(fontsize=8);

# %% [markdown]
# The left panel is the model's check on changes-in-changes: the red band sits well above zero at
# every dose, and the blue band includes it. The right panel is the check on the model. The observed
# distribution stops near \$6,000 below plan and has a long right tail; the model spreads itself
# evenly and puts markets where there are none.
#
# ## H · Three estimators, five worlds
#
# One chain per world is an anecdote. The model has 17 parameters and a smooth density, so instead
# of running NUTS hundreds of times we compile it once, find the posterior mode by L-BFGS for each
# data set and take a standard deviation from the curvature there. The first line of output checks
# that shortcut against NUTS on the main chain. The chains are the ones changes-in-changes saw in
# part F.

# %%
def mode_fits(model, data_sets):
    """Posterior mode and curvature for many data sets: the same model, one compiled density."""
    f_ = model.logp_dlogp_function(ravel_inputs=True)
    f_.set_extra_values({})
    start = DictToArrayBijection.map(model.initial_point())
    q_fn = model.compile_fn(model.replace_rvs_by_values([model["return_q"], model["mu"]]), inputs=model.value_vars,
                            on_unused_input="ignore")

    def neg(x):
        v, g = f_(x)
        return -float(v), -np.asarray(g)

    j = 3                                    # position of mu[beta] in (delta, log s, mu[alpha], mu[beta], ...)
    assert [p[0] for p in start.point_map_info][:3] == ["delta", "s_log__", "mu"]
    out = {}
    for w, seeds, kw in data_sets:
        x0, res = start.data, []
        for s in seeds:
            d_ = simulate(np.random.default_rng(s), **kw)
            pm.set_data({"d": d_["D"], "y1_obs": d_["Y"][:, 0], "y2_obs": d_["Y"][:, 1]}, model=model)
            o = minimize(neg, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=1000, ftol=1e-12))
            x0 = o.x
            E = np.eye(len(o.x))
            Hs = np.array([(neg(o.x + 1e-4 * e)[1] - neg(o.x - 1e-4 * e)[1]) / 2e-4 for e in E])
            se = np.sqrt(np.linalg.inv((Hs + Hs.T) / 2)[j, j])
            q_, mu_ = q_fn(DictToArrayBijection.rmap(RaveledVars(o.x, start.point_map_info)))
            res.append(np.r_[DOLLARS * mu_[1], q_, DOLLARS * se, np.abs(neg(o.x)[1]).max()])
        out[w] = np.array(res)
    return out


t0 = time.time()
modes = mode_fits(model, [("main chain", [RANDOM_SEED], {})]
                  + [(w, range(50_000, 50_000 + N_FAIL), kw) for w, kw in WORLDS.items()])
one = modes.pop("main chain")[0]
print(f"main chain: mode {one[0]:.3f} and curvature sd {one[4]:.3f}, NUTS mean {ret.mean():.3f} and sd {ret.std():.3f}")
print(f"{N_FAIL * len(WORLDS)} posterior modes in {time.time() - t0:.0f} s; "
      f"largest gradient left {max(v[:, 5].max() for v in modes.values()):.2g}")
rows = {}
for w in WORLDS:
    tr = (TRUTH[w][:, -1] - TRUTH[w][:, 0]) / SPAN * DOLLARS
    c_ = sims[w][:, 1:].reshape(N_FAIL, 4, 5)
    sl = (c_[:, :, -1] - c_[:, :, 0]) / SPAN * DOLLARS
    e_m = modes[w][:, :4] - tr
    e_c = sl - tr
    e_t = DOLLARS * sims[w][:, 0] - tr[0]
    r = lambda e: np.sqrt((e ** 2).mean(0))
    rows[(w, "mean")] = {"truth": tr[0], "bias TWFE": e_t.mean(), "bias CiC": e_c[:, 0].mean(), "bias model": e_m[:, 0].mean(),
                         "RMSE TWFE": r(e_t), "RMSE CiC": r(e_c)[0], "RMSE model": r(e_m)[0],
                         "model 95% coverage": np.mean(np.abs(e_m[:, 0]) < 1.96 * modes[w][:, 4])}
    for k, nm in ((1, "q10"), (2, "median"), (3, "q90")):
        rows[(w, nm)] = {"truth": tr[k], "bias CiC": e_c[:, k].mean(), "bias model": e_m[:, k].mean(),
                         "RMSE CiC": r(e_c)[k], "RMSE model": r(e_m)[k]}
board = pd.DataFrame(rows).T
print("sales per extra $1 between $4.8k and $6.2k, 100 chains per world")
print(board.round(2).to_string(na_rep=""))

# %% [markdown]
# In every world but the last the model's RMSE is \$0.08 to \$0.10 per dollar for the mean, less
# than half that of changes-in-changes, and its 95% intervals cover 91 to 92% of the time, slightly
# short of nominal though within two Monte Carlo standard errors. That includes the world where
# money follows response and the one where the ranks cross. At \$5,500 the model has the same
# missing information as everyone else, and fills it with a straight line. In this world the line is
# true.
#
# The bent world is less comfortable than its first row suggests. The model gets the mean nearly
# right ($-0.07$) although response is no longer normal or linear in the planner's preference, and
# gets the quantile effects wrong, too low at the median by \$0.37 and too high at the 90th
# percentile by \$0.47. The percent world is a failure with no coverage at all: the model is \$0.83
# low on average and its interval misses the truth in all 100 chains, while changes-in-changes is
# off by \$0.11 on average.
#
# TWFE is off in every world, by \$0.41 to \$0.98 on average.

# %%
fig, ax = plt.subplots(figsize=(11, 4.6))
styles = {"TWFE": (RED, "s", -0.22), "CiC": (ORANGE, "o", 0.0), "model": (BLUE, "D", 0.22)}
for i, w in enumerate(WORLDS):
    tr = board.loc[(w, "mean"), "truth"]
    ax.plot([i - 0.38, i + 0.38], [tr, tr], color=INK, lw=2)
    c_ = sims[w][:, 1:].reshape(N_FAIL, 4, 5)[:, 0]
    vals = {"TWFE": DOLLARS * sims[w][:, 0], "CiC": DOLLARS * (c_[:, -1] - c_[:, 0]) / SPAN, "model": modes[w][:, 0]}
    for nm, (col, mk, off) in styles.items():
        lo, hi = np.quantile(vals[nm], [0.05, 0.95])
        ax.plot([i + off, i + off], [lo, hi], color=col, lw=5, alpha=0.35, solid_capstyle="butt")
        ax.plot(i + off, vals[nm].mean(), mk, color=col, ms=7)
        if i == 0:
            ax.plot([], [], mk, color=col, ms=7, label={"TWFE": "difference-in-differences", "CiC": "changes-in-changes",
                                                       "model": "random-coefficients model"}[nm])
ax.plot([], [], color=INK, lw=2, label="truth")
ax.axhline(BREAK_EVEN, color=MUTED, lw=1, ls=":")
ax.text(4.45, BREAK_EVEN - 0.04, "break-even", fontsize=8, color=MUTED, ha="right", va="top")
ax.set_xticks(range(len(WORLDS)), ["paper's\ndesign", "money follows\nresponse", "bent\ndependence",
                                    "budgets pulled\ntogether", "sales\nin percent"])
ax.set_ylabel("sales per extra \\$1 (\\$)")
ax.set_title("Three estimators in five worlds (bars: 90% of 100 chains)", fontsize=12)
ax.legend(fontsize=8, loc="upper left", ncols=4)
ax.set_ylim(1.3, 4.6);

# %% [markdown]
# Broadly, each method fails where the other one holds. Changes-in-changes does not care what shape
# sales have and cares a great deal about how planners choose. The random-coefficients model is the
# reverse. That makes them useful as a pair. When they agree, as in our chain (\$1.91 and \$1.97),
# two different sets of assumptions support the answer. When they disagree, the diagnostics say
# which to doubt: a shift in the correlation $\rho_2 - \rho_1$ points at changes-in-changes, a
# failed predictive check points at the model. The bent world is the warning. There the two disagree
# by almost a dollar, the correlation check has nothing to find, since the copula is stable by
# construction, and an analyst would have to look harder.
#
# ## I · Who should get the money
#
# The answer to the ambitious plan is no: with \$6,200 everywhere the chain loses about ten cents on
# each extra dollar. But the same model says that the returns differ enormously across markets, and
# it can say something about each one. Given a market's two years of spend and sales, its response
# $\beta_i$ has a normal posterior in closed form. We average it over 200 posterior draws and add
# the extra \$1,400 only where the expected return clears \$2.22. The comparison rules pick the same
# number of markets by a simpler criterion, and because this is a simulation we can score every rule
# with the true $\beta_i$.
#
# This step leans on the model harder than anything before it. Changes-in-changes describes the
# distribution of sales at each budget. It does not say which market sits where, and a quantile
# curve is not the path of any particular market. The market-level response exists only because we
# assumed a linear response and normal traits.

# %%
def market_response(idata, Y, D, n_draws=200):
    """Posterior mean of each market's own beta, given its two years of spend and sales."""
    pick = np.linspace(0, draws_of(idata, "s").size - 1, n_draws).astype(int)
    P = {k: draws_of(idata, k)[pick] for k in ("delta", "s", "mu", "eta", "sigma", "Sigma")}
    total = np.zeros(len(D))
    for i in range(n_draws):
        S = P["Sigma"][i]
        A = S[:2, 2:] @ np.linalg.inv(S[2:, 2:])
        W = S[:2, :2] - A @ S[2:, :2]
        m = P["mu"][i] + (D - P["eta"][i]) @ A.T                                 # markets x 2
        y = np.c_[(Y[:, 0] - P["delta"][i]) / P["s"][i], Y[:, 1]]
        X = np.stack([np.ones_like(D), D], axis=-1)                              # markets x years x 2
        K = X @ W @ np.swapaxes(X, 1, 2) + P["sigma"][i] ** 2 * np.eye(2)
        res = y - np.einsum("nty,ny->nt", X, m)
        total += (m + np.einsum("ntk,nt->nk", X @ W, np.linalg.solve(K, res[..., None])[..., 0]))[:, 1]
    return total / n_draws


beta_hat = market_response(id_base, Y, D)
beta = data["beta"]
gain = 1.4 * (0.45 * DOLLARS * beta - 1)      # true monthly contribution of an extra $1.4k in each market, $k
chosen = DOLLARS * beta_hat > BREAK_EVEN
k = chosen.sum()
rng_ = np.random.default_rng(0)
rules = {"raise every market": np.ones(len(D), bool), "raise where the model says it pays": chosen,
         "same number, highest sales this year": Y[:, 1] >= np.sort(Y[:, 1])[-k],
         "same number, largest budgets now": D[:, 1] >= np.sort(D[:, 1])[-k],
         "raise where it truly pays": DOLLARS * beta > BREAK_EVEN}
print(f"correlation of estimated and true response across markets: {np.corrcoef(beta_hat, beta)[0, 1]:.2f};"
      f" sd {beta_hat.std():.2f} against {beta.std():.2f}")
print(pd.DataFrame({r: {"markets raised": s_.sum(), "gain per raised market ($k a month)": gain[s_].mean(),
                        "gain for the chain ($k a month)": gain[s_].sum()} for r, s_ in rules.items()}).T.round(2).to_string())
print(f"notebook run time: {(time.time() - T_START) / 60:.1f} minutes")

# %% [markdown]
# The market-level estimates correlate 0.86 with the true responses, and their spread is smaller
# than the truth's (0.87 against 1.00), as posterior means should be. Raising all 2,000 budgets
# loses about \$180 per market per month. Raising the 955 markets the model selects gains \$700 in
# each of them. Choosing the same number by this year's sales gains \$160 each, since high sales are
# partly a high baseline and partly luck. Topping up the largest budgets loses \$790 each, because
# in this chain the largest budgets sit where media works least. Perfect knowledge would raise 898
# markets and gain \$920 in each.
#
# ## What goes to the head of media
#
# The ambitious plan, \$2.8M a month more than the thrifty one, should not go ahead as drawn. A
# dollar of extra local media this year brings in about \$1.97 of sales, 95% interval \$1.82 to
# \$2.11, against the \$2.22 it needs. The distribution-free estimate agrees, \$1.91, with a wider
# interval of \$1.52 to \$2.21. The \$2.33 in the current deck averages this year's return with a
# boom year's, and should be withdrawn.
#
# Raising every market would lose about \$356,000 a month after margin. Raising the 955 markets
# where the model expects media to pay would earn about \$667,000, four fifths of what perfect
# knowledge would. Picking the same number of markets by this year's sales earns less than a quarter
# of that, and topping up the markets that already have the largest budgets, which is close to what
# planners do now, loses \$752,000. The managers of weak markets should hear the uncomfortable part
# directly: between \$4,800 and \$6,200, extra media lifts the 10th percentile of the sales
# distribution by about 50 cents per dollar.
#
# Two conditions come with the recommendation. The sales figures must keep passing the predictive
# check, because the model is confidently wrong when they do not. And if planners start to act on
# these estimates, next year's budgets will follow response, which breaks the copula assumption and
# leaves only the model standing. Holding a few dozen budgets still on purpose would cost little and
# would give next year's analysis real stayers.
#
# ## Summary
#
# - **A year that stretches outcomes breaks difference-in-differences.** With a continuous dose TWFE
#   converges to the average of the two years' returns: slope 1.25, \$2.50 per dollar against a
#   truth of \$2.00, whatever the sample size. In this design selection on traits is harmless to
#   TWFE; the rescaled year does all the damage.
# - **Quasi-stayers plus a stable copula replace the control group.** Quasi-stayers give the time
#   change, and the shift in a dose's rank between the years gives a 2x2 system for selection. The
#   counterfactual distribution is $\Phi(a / \sqrt{1 + b^2})$. Multiplying instead leaves the median
#   intact and misses the outer quantiles by about \$600 a month.
# - **The paper's Table 1 replicates, with two differences.** TWFE's bias is 0.25
#   in both. Our unpooled estimator has RMSEs of 0.28, 0.18 and 0.13 at 500, 1,000 and 2,000
#   markets, close to the paper's 0.27, 0.19 and 0.13. Averaging the copula slope over thresholds
#   brings them to 0.20, 0.12 and 0.08, and we think that explains the first difference. The second
#   we cannot explain fully: the small biases differ in sign from the paper's.
# - **Media lifts strong markets, not weak ones.** True returns are \$0.54, \$2.00 and \$3.46 per
#   dollar at the 10th, 50th and 90th percentiles, and changes-in-changes recovers the curves with
#   bootstrap coverage of 92 to 96%.
# - **Changes-in-changes depends on how budgets are chosen.** Its return drifts to \$2.20 when money
#   follows response, to \$2.84 when the dependence is bent, and it says nothing where a dose keeps
#   its rank. Plot the rank gap before estimating.
# - **A random-coefficients model in PyMC is the complement.** It is two and a half times more
#   precise here, needs no copula stability and tests it (a shift of 0.25 in the correlation where
#   planners chase response). It is \$0.83 too low, with zero coverage, when sales move in
#   percentages, and a posterior predictive check on skewness catches it.
# - **The limit.** Both methods need a market's response to be the same in both years once the year
#   itself is undone, and a simulation can only show what happens when we choose the world. Real
#   budgets also react to last month's sales, which neither method allows for.
#
# ## Try it yourself
#
# 1. **Repair the model in the percent world.** Replace $Y_{it}$ by
#    $\log(1 + 0.3\,\tilde Y_{it})/0.3$ with the Jacobian term, first with the true 0.3 and then
#    with that constant as a parameter. Does the predictive check pass, and does the return come
#    back to \$3.54?
# 2. **Change the copula.** The 2x2 system uses the Gaussian copula only through $\Phi^{-1}$. Swap
#    in another one-parameter family, such as Frank or Clayton, solve for its parameter by root
#    finding at each dose, and see how much the return moves in the bent world. If the answer
#    depends on the family, report the range.
# 3. **Buy some stayers.** Hold 100 randomly chosen budgets fixed between the years. How much
#    narrower does the bootstrap interval become, and is the \$5,500 budget in the "pulled together"
#    world any better identified? Work out why before you run it.
