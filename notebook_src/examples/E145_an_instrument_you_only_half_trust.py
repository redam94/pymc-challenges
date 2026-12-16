# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E145 · An instrument you only half trust: ATE bounds when the instrument also moves the outcome
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: **60,000 lapsed customers** of a direct-to-consumer brand, a paid-social re-engagement campaign (exposed or not) and a purchase in the campaign window (yes or no). For a random **40%** of users a competitor sat out the auction during its own holdout test, which made our exposure cheaper and likelier **and** removed the competitor's ads from their feeds. A second simulated campaign in which the same holdout coincides with a category slump, 1,000 random response surfaces for a coverage check, and a continuous version of the shock. No real campaign records both potential purchases of every user, so only a simulation can say whether a bound contains the truth |
# | **You will learn** | Why an instrument that also shifts the outcome breaks the **Wald / IV** estimate, and how large the bias is (direct effect divided by the first stage) · the **generalised Roy model** $D = 1\{V \le P(Z)\}$ with **index sufficiency** $E[Y_d \mid V, Z] = m_d(V, P(Z))$, which lets $Z$ act on outcomes through $P(Z)$ · **Manski's** no-assumption bounds · the **directional** bounds of **Acerenza, Bartalotti, Wich & Kreider (2026, arXiv 2612.17164)**: a known sign for how outcomes move with the exposure rate ($s_p$) and with resistance to exposure ($s_v$) tightens **one** endpoint, and only that one · deriving the binary-instrument endpoints from two finite differences $R_1$, $R_0$ · the paper's **level-enhanced refinement** (Proposition 5) as a 12-variable linear program, and how it can **refute** a wrong sign · a **Dirichlet-multinomial** posterior in PyMC over the observed cells, with every bound as a deterministic, and the difference between uncertainty **about** a bound and the width of the bound (Imbens & Manski 2004) · how the bounds move with instrument strength and with the size of the direct effect · coverage over 1,000 random response surfaces, and what a wrong sign does · the continuous-instrument bound (Proposition 3) |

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
from scipy import stats
from scipy.optimize import linprog
from scipy.special import expit

RANDOM_SEED = 145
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
# A direct-to-consumer skincare brand runs a re-engagement campaign on a large social platform every
# quarter. The audience is its own list of lapsed customers, people who bought once or twice and then
# went quiet, uploaded as a custom audience. The campaign is expensive, and its renewal comes down to one
# number from the platform's measurement report: users who were served the ad bought in the campaign
# window at a rate about **19 percentage points** higher than users who were not. The brand's media lead
# does not believe it, and for a good reason. The platform's delivery system shows the ad first to the
# users who are cheapest and quickest to reach, heavy app users and people who recently visited the
# brand's site, and those are exactly the people who were going to buy anyway. Exposure is selected on
# purchase propensity, so the exposed-minus-unexposed gap mixes the ad's effect with who got the ad.
#
# This quarter something unusual happened. Halfway through planning, the brand's biddable-media team
# noticed that for a fixed set of user-ID hash buckets, about 40% of the audience, the clearing price in
# the auction had dropped by half. A large competitor was running a holdout test of its own: it had
# switched its bidding off for a random slice of users. In those buckets our ads won more auctions, and
# the exposure rate rose from about 30% to about 50%. The assignment was random, decided by a hash the
# competitor chose, so it is independent of everything about our customers. That looks like the
# instrument every measurement team wishes for, and the textbook move is the **Wald** estimator: the
# difference in purchase rates between the two groups of buckets, divided by the difference in exposure
# rates (Imbens & Angrist 1994).
#
# The media lead raises the objection that turns this into a notebook. In the holdout buckets the
# competitor's ads disappeared from users' feeds. A lapsed skincare customer who stops seeing a rival's
# offer for three weeks is a little more likely to come back to us whether or not our ad reaches them. The
# holdout moves purchase directly, not only through exposure, which breaks the **exclusion restriction**.
# Nobody knows how big that direct effect is. It could be tiny, but the Wald estimator divides it by the
# first stage of 0.2, so a one-point direct lift becomes a five-point bias in the answer. What the media
# lead is willing to say is the **direction**: removing a competitor's ads can only help our purchase
# rate, never hurt it. And the delivery system's behaviour gives a second direction: users who are easy
# to reach are, on average, more likely to buy.
#
# **Acerenza, Bartalotti, Wich & Kreider (2026), "Analytical Average Treatment Effect Bounds with
# Outcome-Dependent Instruments" (arXiv 2612.17164)** turn exactly those two signed beliefs into bounds on
# the average treatment effect. They work in the generalised Roy model of Heckman & Vytlacil (2005),
# where exposure happens when a latent resistance $V$ falls below the exposure rate $P(Z)$, and they
# replace the exclusion restriction with **index sufficiency**: the instrument may move potential
# outcomes, but only through the exposure rate it induces. Two monotonicity assumptions in the spirit of
# Manski & Pepper's (2000) monotone instrumental variables then tighten one side of Manski's (1990)
# no-assumption bounds, in closed form. The paper works out the case of a binary instrument in an
# appendix, gives a version for a continuous instrument through the local instrumental variable of
# Heckman & Vytlacil, and states a sharper refinement that uses the observed outcome levels as well. It
# contains no data.
#
# We simulate the campaign with a known truth and ask four things of the method. Does the bound contain
# the true effect, and does the Wald estimate miss it? Is the bound tighter than Manski's, on the side
# the assumptions are meant to tighten? Can it tell the media lead something the platform's report
# cannot? And what happens when the sign the analyst writes down is wrong? Along the way we carry
# sampling uncertainty through every bound with a small PyMC model of the observed cells.
#
# | part | question | tool |
# |---|---|---|
# | A | What does the holdout give, and what does the Wald estimate say? | the simulated campaign, true response functions, naive and Wald estimates and their bias |
# | B | What do the paper's closed-form bounds say? | Manski's bounds; the four binary-instrument endpoints derived and computed |
# | C | Can the observed purchase levels do more? | Proposition 5 as a 12-variable linear program; a sign that the data refute |
# | D | How sure are we about the bounds themselves? | a Dirichlet-multinomial posterior in PyMC with every bound as a deterministic; the claim checked |
# | E | How do the bounds move with the design? | instrument strength $p_H - p_L$; the size of the direct effect |
# | F | Do the bounds hold, and what does a wrong sign do? | 1,000 random response surfaces; a holdout that coincides with a category slump |
# | G | What if the shock is continuous? | Proposition 3 on a continuous exposure rate |

# %% [markdown]
# ## A · A competitor's holdout as an instrument
#
# ### The model of exposure and purchase
#
# Each user $i$ has a latent **resistance to exposure** $V_i \sim U[0, 1]$: a user with a small $V$ is
# easy to reach (opens the app many times a day, sits in a cheap retargeting pool), a user with $V$ near
# one is hard to reach. The competitor's holdout $Z_i \in \{0, 1\}$ is assigned by hash, independent of
# $V$, and sets the share of the audience our bids can reach, $P(Z)$. A user is exposed when their
# resistance is below that share,
#
# $$D_i = 1\{V_i \le P(Z_i)\}, \qquad P(0) = p_L = 0.30, \quad P(1) = p_H = 0.50, \quad \Pr(Z = 1) = 0.40.$$
#
# This is the threshold-crossing form of Vytlacil (2002), equivalent to the monotonicity behind LATE: the
# holdout can only add users to the exposed group, never remove one. Users with $V \le p_L$ are exposed
# either way ("always-takers" in LATE language), users with $p_L < V \le p_H$ are exposed only in the
# holdout ("compliers"), and users with $V > p_H$ are never exposed ("never-takers").
#
# Purchase $Y \in \{0, 1\}$ has potential versions $Y_1$ (exposed) and $Y_0$ (not). The paper's key
# assumption is **index sufficiency**: the mean of each potential purchase depends on the instrument only
# through the exposure rate it produces,
#
# $$E[Y_d \mid V = v, Z = z] = m_d\big(v, P(z)\big), \qquad d \in \{0, 1\}.$$
#
# The usual IV setting is the special case in which $m_d$ does not depend on its second argument. Here it
# does, and we write it down plainly:
#
# $$m_0(v, p) = 0.10 + 0.20\,(1 - v) + 0.05\,p, \qquad m_1(v, p) = m_0(v, p) + 0.08 - 0.04\,v + 0.03\,p.$$
#
# A never-exposed user's purchase probability runs from 30% for the easiest-to-reach to 10% for the
# hardest, the selection that inflates the platform's comparison. The term $0.05\,p$ is the competitor's
# absence: moving from $p_L$ to $p_H$ adds one percentage point to every user's purchase probability,
# exposed or not, a direct effect of the holdout that never passes through our ad. The ad itself adds 8
# points for the easiest-to-reach user and 4 for the hardest, and slightly more when the competitor is
# out of the auction ($0.03\,p$). The estimand is the population average effect of exposure,
#
# $$\text{ATE} = \int_0^1\!\!\int \{m_1(v, p) - m_0(v, p)\}\, dF_P(p)\, dv = 0.06 + 0.03\,E[P] = 0.0714,$$
#
# about seven percentage points: what the purchase rate of the whole lapsed list would gain if everyone
# were exposed instead of no one, with each user keeping the auction conditions they actually faced.

# %%
YL, YH = 0.0, 1.0          # purchase is binary, so the outcome support is [0, 1]
P_LO, P_HI = 0.30, 0.50    # exposure rate with the competitor bidding / in its holdout
PI_H = 0.40                # share of users in the competitor's holdout buckets
N_USERS = 60_000


def m0_main(v, p):
    """Purchase probability without exposure, given resistance v and exposure rate p."""
    return 0.10 + 0.20 * (1 - v) + 0.05 * p


def m1_main(v, p):
    """Purchase probability with exposure."""
    return m0_main(v, p) + 0.08 - 0.04 * v + 0.03 * p


def simulate(m1, m0, pL, pH, piH, n, rng):
    """Users with hash-assigned holdout z, resistance v, exposure d = 1{v <= P(z)} and purchase y."""
    z = rng.random(n) < piH
    v = rng.random(n)
    p = np.where(z, pH, pL)
    d = v <= p
    y1 = rng.random(n) < m1(v, p)
    y0 = rng.random(n) < m0(v, p)
    y = np.where(d, y1, y0)
    return pd.DataFrame({"z": z.astype(int), "d": d.astype(int), "y": y.astype(int),
                         "y1": y1.astype(int), "y0": y0.astype(int), "v": v})


# A fine midpoint grid on resistance. Every exposure rate used below is a multiple of 0.005, so cell
# edges fall on the thresholds and the population integrals are exact for the discretised surfaces.
G = 2000
VG = (np.arange(G) + 0.5) / G


def population(m1, m0, pL, pH, piH):
    """Population cell quantities H_d(p) and the true ATE for a binary instrument."""
    q = dict(piH=piH, pL=pL, pH=pH)
    for lab, p in (("L", pL), ("H", pH)):
        q["H1" + lab] = np.mean(m1(VG, p) * (VG <= p))     # E[Y D | P = p]
        q["H0" + lab] = np.mean(m0(VG, p) * (VG > p))      # E[Y (1 - D) | P = p]
    q["ate"] = (1 - piH) * np.mean(m1(VG, pL) - m0(VG, pL)) + piH * np.mean(m1(VG, pH) - m0(VG, pH))
    return q


df = simulate(m1_main, m0_main, P_LO, P_HI, PI_H, N_USERS, rng)
POP = population(m1_main, m0_main, P_LO, P_HI, PI_H)
TRUE_ATE = POP["ate"]
print(df[["z", "d", "y"]].groupby(["z", "d"]).agg(users=("y", "size"), purchase_rate=("y", "mean")).round(4))
print(f"\ntrue population ATE {TRUE_ATE:.4f}; this sample's ATE from both potential outcomes {np.mean(df.y1 - df.y0):.4f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, p, lab in ((axes[0], P_LO, "competitor bidding (p = 0.30)"), (axes[1], P_HI, "competitor in holdout (p = 0.50)")):
    ax.plot(VG, m1_main(VG, p), color=ORANGE, lw=2, label="$m_1(v, p)$: if exposed")
    ax.plot(VG, m0_main(VG, p), color=BLUE, lw=2, label="$m_0(v, p)$: if not exposed")
    ax.plot(VG, m0_main(VG, P_LO), color=BLUE, lw=1, ls=":", alpha=0.8)
    ax.axvspan(0, p, color=LIGHT, alpha=0.6, lw=0)
    ax.axvline(p, color=MUTED, lw=1, ls="--")
    ax.text(p / 2, 0.47, "exposed\n($V \\leq p$)", ha="center", va="top", color=INK, fontsize=9)
    ax.text((1 + p) / 2, 0.47, "not exposed", ha="center", va="top", color=INK, fontsize=9)
    ax.set_xlabel("resistance to exposure $v$")
    ax.set_title(lab)
axes[0].set_ylabel("purchase probability")
axes[0].set_ylim(0, 0.5)
axes[0].legend(loc="lower left", fontsize=9)
axes[1].text(0.97, 0.09, "dotted: $m_0$ with the competitor bidding", ha="right", fontsize=8, color=MUTED)
fig.suptitle("The true response functions: the holdout widens the exposed group and lifts both curves");

# %% [markdown]
# The table shows the shape the platform's report is built on. In both groups of buckets the exposed
# users buy at about 36-37% and the unexposed at 17-18%. The figure shows why: purchase falls with
# resistance, so the exposed (the shaded left part) are the users who buy most regardless. Comparing the
# two panels, the holdout moves the threshold from 0.30 to 0.50, so the users between them become
# exposed, and it also raises both curves a little (the dotted line is the unexposed curve with the
# competitor bidding). That second shift is invisible in any table of the data, and it is the whole
# problem.
#
# ### Two point estimates, both wrong
#
# Everything the data identify is in eight cell frequencies: the share of users in each combination of
# holdout, exposure and purchase. The paper writes them through two functions of the exposure rate,
#
# $$H_1(p) = E[Y D \mid P = p] = \int_0^p m_1(v, p)\,dv, \qquad H_0(p) = E[Y(1 - D) \mid P = p] = \int_p^1 m_0(v, p)\,dv,$$
#
# the share of users who are exposed and buy, and the share who are unexposed and buy, in each group of
# buckets. The integrals follow from the threshold rule and index sufficiency. The **naive** comparison
# is the platform's number, $E[Y \mid D=1] - E[Y \mid D=0]$. The **Wald** estimate is
#
# $$\hat\beta_{\text{Wald}} = \frac{E[Y \mid Z=1] - E[Y \mid Z=0]}{p_H - p_L} = \frac{\{H_1(p_H) + H_0(p_H)\} - \{H_1(p_L) + H_0(p_L)\}}{p_H - p_L}.$$
#
# With our response functions the numerator can be computed by hand. Since $E[Y \mid P = p] = \int_0^1
# m_0(v,p)\,dv + \int_0^p \{m_1(v,p) - m_0(v,p)\}\,dv$, the Wald ratio is
#
# $$\underbrace{0.05}_{\text{direct effect / first stage}} \;+\; \underbrace{0.08 - 0.02\,(p_L + p_H)}_{\text{compliers' effect}} \;+\; \underbrace{0.03\,(p_L + p_H)}_{\text{ad works better without the competitor}} = 0.138.$$
#
# The holdout's direct lift of one percentage point, divided by a first stage of 0.2, contributes five
# points by itself. With an excludable instrument ($m_d$ free of $p$) only the middle term would remain:
# the effect on the compliers, a local average treatment effect.

# %%
def cell_summaries(theta, xp=np):
    """Map cell probabilities theta[..., 8] (index 4z + 2d + y) to the identified quantities."""
    t = lambda z, d, y: theta[..., 4 * z + 2 * d + y]
    piH = t(1, 0, 0) + t(1, 0, 1) + t(1, 1, 0) + t(1, 1, 1)
    piL = 1 - piH
    q = dict(piH=piH)
    q["pL"] = (t(0, 1, 0) + t(0, 1, 1)) / piL
    q["pH"] = (t(1, 1, 0) + t(1, 1, 1)) / piH
    q["H1L"], q["H1H"] = t(0, 1, 1) / piL, t(1, 1, 1) / piH
    q["H0L"], q["H0H"] = t(0, 0, 1) / piL, t(1, 0, 1) / piH
    return q


def point_estimates(q, xp=np):
    """Wald ratio, naive exposed-minus-unexposed gap, R1, R0 and Manski's no-assumption bounds."""
    piH, pL, pH = q["piH"], q["pL"], q["pH"]
    piL = 1 - piH
    dp = pH - pL
    out = {}
    out["R1"] = (q["H1H"] - q["H1L"]) / dp
    out["R0"] = (q["H0L"] - q["H0H"]) / dp
    out["wald"] = ((q["H1H"] + q["H0H"]) - (q["H1L"] + q["H0L"])) / dp
    EYD = piL * q["H1L"] + piH * q["H1H"]        # E[Y D]
    EY0 = piL * q["H0L"] + piH * q["H0H"]        # E[Y (1 - D)]
    PD = piL * pL + piH * pH                     # Pr(D = 1)
    out["naive"] = EYD / PD - EY0 / (1 - PD)
    out["manski_lo"] = EYD + YL * (1 - PD) - EY0 - YH * PD
    out["manski_hi"] = EYD + YH * (1 - PD) - EY0 - YL * PD
    return out


def empirical_theta(df):
    counts = np.bincount(4 * df.z + 2 * df.d + df.y, minlength=8)
    return counts, counts / counts.sum()


COUNTS, THETA_HAT = empirical_theta(df)
Q_HAT = cell_summaries(THETA_HAT)
EST = point_estimates(Q_HAT)
EST_POP = point_estimates(POP)
print("cell counts (z, d, y) in order 000 001 010 011 100 101 110 111:", COUNTS)
print(pd.DataFrame({"population": {k: float(EST_POP[k]) for k in ("naive", "wald", "R1", "R0")},
                    "this sample": {k: float(EST[k]) for k in ("naive", "wald", "R1", "R0")}}).round(4))
print(f"true ATE {TRUE_ATE:.4f};  estimated first stage pH - pL = {Q_HAT['pH'] - Q_HAT['pL']:.4f}")

# %% [markdown]
# The platform's comparison says **18.7 points** in this sample (18.2 in the population), two and a half
# times the true 7.1. The Wald estimate cuts that roughly in half, to **13.9**, and looks like a success:
# it is lower, it comes from a randomised shock, and its standard error (we will see it in part D) is
# under two points. It is still about double the truth, for the reason in the formula above. An analyst
# who stopped here would report a precise, well-motivated number that is wrong by a factor of two, and no
# diagnostic in the data would warn them, because a direct effect of the instrument leaves no trace in
# the first stage or in balance checks. Hold on to $R_1 = 0.35$ and $R_0 = 0.21$; they are the raw
# material of the paper's bounds.

# %% [markdown]
# ## B · The paper's closed-form bounds
#
# ### Manski first
#
# With no assumption at all beyond $Y \in [y_\ell, y_h] = [0, 1]$, the purchase rate the exposed would
# have had without exposure, and the unexposed would have had with it, can be anything in that range.
# Manski (1990) turns that into bounds on each potential mean,
#
# $$E[Y_1] \in \big[E[YD] + y_\ell \Pr(D=0),\; E[YD] + y_h \Pr(D=0)\big], \qquad
# E[Y_0] \in \big[E[Y(1-D)] + y_\ell \Pr(D=1),\; E[Y(1-D)] + y_h \Pr(D=1)\big],$$
#
# and the ATE bound is their difference. Its width is always $y_h - y_\ell = 1$, a full hundred
# percentage points, because a binary outcome leaves the missing potential purchase completely free. The
# bounds stay valid whatever the holdout does to purchase, which makes them the honest baseline for
# everything that follows. Manski's own IV bounds (intersecting over values of $Z$) are not available
# here: they assume the potential outcomes do not depend on $Z$, which is the assumption the media lead
# just rejected.
#
# ### Two signs and two finite differences
#
# The paper's two directional assumptions are about the unknown surfaces $m_d$. **Assumption 6**
# (known-direction conditional monotone IV): for a known $s_p \in \{-1, +1\}$, and every $v$, $d$ and
# $p' \ge p$,
#
# $$s_p\,\{m_d(v, p') - m_d(v, p)\} \ge 0.$$
#
# A higher exposure rate, meaning the competitor is out, never lowers purchase for a user of given
# resistance: $s_p = +1$. **Assumption 7** (known direction in resistance, used with a discrete
# instrument): for a known $s_v$, and every $p$ in the support, $d$ and $v' \ge v$,
#
# $$s_v\,\{m_d(v', p) - m_d(v, p)\} \ge 0.$$
#
# Harder-to-reach users buy less, with or without the ad: $s_v = -1$. Both are statements the media lead
# can defend from outside the data, and our simulation satisfies both (the curves in the figure fall
# with $v$ and rise with $p$).
#
# The data enter through two finite differences across the groups of buckets,
#
# $$R_1 = \frac{H_1(p_H) - H_1(p_L)}{p_H - p_L}, \qquad R_0 = \frac{H_0(p_L) - H_0(p_H)}{p_H - p_L}.$$
#
# Without a direct effect, $R_1$ would be the compliers' purchase rate when exposed and $R_0$ their rate
# when not, and $R_1 - R_0$ would be the Wald estimate. With one, they are contaminated. Writing the
# difference out with the integrals for $H_1$,
#
# $$H_1(p_H) - H_1(p_L) = \int_0^{p_L} \{m_1(v, p_H) - m_1(v, p_L)\}\,dv + \int_{p_L}^{p_H} m_1(v, p_H)\,dv.$$
#
# The second integral is $(p_H - p_L)A_1$, where $A_1$ is the compliers' average exposed purchase rate in
# the holdout. Under $s_p = +1$ the first integral is non-negative, the always-takers' extra purchases
# caused by the competitor's absence, so $R_1 \ge A_1$. The same argument for $H_0$ gives $R_0 \le A_0$,
# with $A_0$ the compliers' average unexposed rate with the competitor bidding. These are the paper's
# inequalities (9): $s_p(A_1 - R_1) \le 0$ and $s_p(A_0 - R_0) \ge 0$. $R_1$ is a ceiling on what exposed
# compliers buy, and $R_0$ a floor on what unexposed compliers buy.
#
# ### From compliers to everyone
#
# The resistance sign carries those complier statements to the users the data say nothing about. With
# $s_v = -1$, purchase falls with resistance, so the never-takers ($v > p_H$) would buy, if exposed, at
# most what exposed compliers buy: $m_1(v, p_H) \le \min_{u \in (p_L, p_H]} m_1(u, p_H) \le A_1 \le
# R_1$, and $m_1(v, p_L) \le m_1(v, p_H)$ by the first sign. Likewise the always-takers ($v \le p_L$)
# would buy, if unexposed, at least $R_0$. Everywhere else the outcome support is all we have. The upper
# endpoint integrates the largest $m_1$ minus the smallest $m_0$ over resistance:
#
# $$\overline{\text{ATE}}^{+,-} = p_L\,\{y_h - \max(y_\ell, R_0)\} + (p_H - p_L)(y_h - y_\ell) + (1 - p_H)\{\min(y_h, R_1) - y_\ell\}.$$
#
# The lower endpoint stays at $y_\ell - y_h = -1$: the signs only bound the missing potential outcomes from
# one side, so they cap the effect without flooring it. This is the paper's first lesson, and it fits
# the media lead's question well. A holdout that pushes purchase up can tell us how large the ad's effect
# could be at most, and that is the number needed to test the platform's 19 points.
#
# The other three sign combinations follow the same steps with the regions or the inequalities swapped.
# We checked the four endpoints in the paper's Appendix OA.4 by deriving each of them this way before
# coding them:
#
# | $(s_p, s_v)$ | tightened endpoint |
# |---|---|
# | $(+,+)$ | upper: $p_L\{\min(y_h, R_1) - y_\ell\} + (p_H - p_L)(y_h - y_\ell) + (1 - p_H)\{y_h - \max(y_\ell, R_0)\}$ |
# | $(+,-)$ | upper: $p_L\{y_h - \max(y_\ell, R_0)\} + (p_H - p_L)(y_h - y_\ell) + (1 - p_H)\{\min(y_h, R_1) - y_\ell\}$ |
# | $(-,+)$ | lower: $p_L\{y_\ell - \min(y_h, R_0)\} + (p_H - p_L)(y_\ell - y_h) + (1 - p_H)\{\max(y_\ell, R_1) - y_h\}$ |
# | $(-,-)$ | lower: $p_L\{\max(y_\ell, R_1) - y_h\} + (p_H - p_L)(y_\ell - y_h) + (1 - p_H)\{y_\ell - \min(y_h, R_0)\}$ |
#
# Each formula is written so that it works on NumPy arrays and on PyTensor tensors, which lets part D
# reuse it inside a PyMC model.

# %%
SIGNS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def prop4(q, sp, sv, xp=np):
    """Binary-instrument endpoints of Acerenza et al. (2026), Appendix OA.4. Returns (lower, upper)."""
    pe = point_estimates(q, xp)
    R1, R0, pL, pH = pe["R1"], pe["R0"], q["pL"], q["pH"]
    dp = pH - pL
    mn, mx = xp.minimum, xp.maximum
    zero = 0 * R1
    if (sp, sv) == (1, 1):
        return YL - YH + zero, pL * (mn(YH, R1) - YL) + dp * (YH - YL) + (1 - pH) * (YH - mx(YL, R0))
    if (sp, sv) == (1, -1):
        return YL - YH + zero, pL * (YH - mx(YL, R0)) + dp * (YH - YL) + (1 - pH) * (mn(YH, R1) - YL)
    if (sp, sv) == (-1, 1):
        return pL * (YL - mn(YH, R0)) + dp * (YL - YH) + (1 - pH) * (mx(YL, R1) - YH), YH - YL + zero
    return pL * (mx(YL, R1) - YH) + dp * (YL - YH) + (1 - pH) * (YL - mn(YH, R0)), YH - YL + zero


rows = []
for sp, sv in SIGNS:
    lo_p, hi_p = prop4(POP, sp, sv)
    lo_s, hi_s = prop4(Q_HAT, sp, sv)
    rows.append({"(s_p, s_v)": f"({sp:+d}, {sv:+d})", "population": f"[{lo_p:.3f}, {hi_p:.3f}]",
                 "this sample": f"[{lo_s:.3f}, {hi_s:.3f}]"})
rows.append({"(s_p, s_v)": "Manski", "population": f"[{EST_POP['manski_lo']:.3f}, {EST_POP['manski_hi']:.3f}]",
             "this sample": f"[{EST['manski_lo']:.3f}, {EST['manski_hi']:.3f}]"})
print(pd.DataFrame(rows).to_string(index=False))
print(f"\ntrue ATE {TRUE_ATE:.3f}; platform's naive gap {EST['naive']:.3f}; Wald {EST['wald']:.3f}")

# %% [markdown]
# Here is the first disappointment. Under the signs the media lead believes, $(+,-)$, the ceiling on the
# ad's effect is **0.616**: the campaign could have raised the purchase rate of the whole list by as much
# as 62 percentage points. Manski's ceiling, with no assumptions at all, is **0.647**. The paper's bound
# contains the truth, as it must, and it is tighter than Manski's on the side it is meant to tighten, but
# only by three points, and it is far above the platform's 18.7, so it cannot challenge the claim. On the
# other side the paper's floor is $-1$ while Manski's is $-0.35$: the closed-form interval, read alone, is
# much wider than the no-assumption one. Since Manski's bounds stay valid under any assumptions, the
# honest report is the intersection, $[-0.35, 0.62]$, which is a hundred-point-wide shrug.
#
# The formula explains the disappointment. The middle term $(p_H - p_L)(y_h - y_\ell)$ concedes the full
# outcome range for the compliers, and the outer terms use $R_1$ and $R_0$ for the always-takers and
# never-takers on only one side each. With a 0.2 first stage and purchase rates near 0.2-0.35, those
# concessions add up to more than half the support. A careful reader of the endpoint will also notice
# what it never uses: the levels $H_1(p_\ell)$ and $H_0(p_\ell)$ themselves. It sees only their
# differences across the buckets. That is where we look next.

# %% [markdown]
# ## C · Putting the levels back: Proposition 5 as a linear program
#
# ### The refinement
#
# The paper's Proposition 5 ("level-enhanced refinement") defines the sharp bound under the same
# assumptions: the smallest and largest ATE over all response surfaces $m_0, m_1$ that lie in $[y_\ell,
# y_h]$, obey both signs, and reproduce the four observed levels exactly,
#
# $$H_1(p_\ell) = \int_0^{p_\ell} m_1(v, p_\ell)\,dv, \qquad H_0(p_\ell) = \int_{p_\ell}^1 m_0(v, p_\ell)\,dv, \qquad \ell \in \{L, H\}.$$
#
# The paper proves this interval lies inside the closed-form one, but leaves the optimisation implicit.
# With a binary instrument it is small enough to solve exactly, by an argument that is our own reading
# rather than something the paper spells out. Split resistance into the three intervals $[0, p_L]$, $(p_L,
# p_H]$ and $(p_H, 1]$. The objective and all four level constraints depend on $m_d(\cdot, p_\ell)$ only
# through its averages over those intervals. Replacing a monotone function by its interval averages
# keeps it monotone in $v$ and keeps the ordering in $p$, so any feasible surface can be swapped for a
# step function with three steps per curve without changing anything that matters. (Step functions
# violate the paper's continuity condition in $v$, but they can be smoothed as closely as we like, so the
# infimum and supremum do not change.) Four curves ($d \in \{0,1\}$, $\ell \in \{L, H\}$) with three steps
# each make **12 unknowns**, bounded by $[y_\ell, y_h]$, with 8 monotonicity inequalities in $v$, 6 in $p$,
# and 4 equalities. Minimising and maximising the ATE is a pair of tiny linear programs, which
# `scipy.optimize.linprog` solves in a millisecond.
#
# The levels pin down things the differences could not. $H_1(p_L)/p_L$ is the always-takers' exposed
# purchase rate with the competitor bidding, observed directly. Combined with the resistance sign, it
# caps what everyone with higher resistance could buy when exposed. A program that has to honour all
# of this at once can rule out far more than the closed-form endpoint did.
#
# A linear program can also come back **infeasible**: no surface obeying the signs reproduces the data.
# That is a rejection of the assumptions, something the closed-form endpoint can never report.

# %%
def prop5(q, sp, sv):
    """Sharp bounds under Assumptions 1-3, 6, 7 and the four observed levels, as a 12-variable LP.

    a[d, l, j] is the average of m_d(v, p_l) over the j-th interval [0, pL], (pL, pH], (pH, 1].
    Returns (lower, upper), or (nan, nan) when no response surface fits the data (the signs are refuted)."""
    pL, pH, piH = float(q["pL"]), float(q["pH"]), float(q["piH"])
    w = np.array([pL, pH - pL, 1 - pH])
    piv = np.array([1 - piH, piH])
    ix = lambda d, l, j: 6 * d + 3 * l + j
    c = np.zeros(12)
    for l in range(2):
        for j in range(3):
            c[ix(1, l, j)] += piv[l] * w[j]
            c[ix(0, l, j)] -= piv[l] * w[j]
    A_ub = []
    for d in range(2):
        for l in range(2):
            for j in range(2):                       # s_v * (a[j+1] - a[j]) >= 0
                r = np.zeros(12); r[ix(d, l, j + 1)] = -sv; r[ix(d, l, j)] = sv; A_ub.append(r)
        for j in range(3):                           # s_p * (a[H] - a[L]) >= 0
            r = np.zeros(12); r[ix(d, 1, j)] = -sp; r[ix(d, 0, j)] = sp; A_ub.append(r)
    A_eq = np.zeros((4, 12))
    A_eq[0, ix(1, 0, 0)] = w[0]                                      # H1(pL) = int_0^pL m1(v, pL)
    A_eq[1, ix(1, 1, 0)], A_eq[1, ix(1, 1, 1)] = w[0], w[1]          # H1(pH) = int_0^pH m1(v, pH)
    A_eq[2, ix(0, 0, 1)], A_eq[2, ix(0, 0, 2)] = w[1], w[2]          # H0(pL) = int_pL^1 m0(v, pL)
    A_eq[3, ix(0, 1, 2)] = w[2]                                      # H0(pH) = int_pH^1 m0(v, pH)
    b_eq = [float(q["H1L"]), float(q["H1H"]), float(q["H0L"]), float(q["H0H"])]
    out = []
    for sgn in (1.0, -1.0):
        s = linprog(sgn * c, A_ub=np.array(A_ub), b_ub=np.zeros(len(A_ub)), A_eq=A_eq, b_eq=b_eq,
                    bounds=[(YL, YH)] * 12, method="highs")
        out.append(sgn * s.fun if s.status == 0 else np.nan)
    return tuple(out)


fmt = lambda b: "refuted (infeasible)" if np.isnan(b[0]) else f"[{b[0]:.3f}, {b[1]:.3f}]"
rows = []
for sp, sv in SIGNS:
    rows.append({"(s_p, s_v)": f"({sp:+d}, {sv:+d})", "population": fmt(prop5(POP, sp, sv)),
                 "this sample": fmt(prop5(Q_HAT, sp, sv))})
print(pd.DataFrame(rows).to_string(index=False))
P5_HAT = prop5(Q_HAT, 1, -1)
print(f"\nexposed purchase rate, competitor bidding: {Q_HAT['H1L'] / Q_HAT['pL']:.4f}; in holdout: {Q_HAT['H1H'] / Q_HAT['pH']:.4f}")
print(f"unexposed purchase rate, competitor bidding: {Q_HAT['H0L'] / (1 - Q_HAT['pL']):.4f}; in holdout: {Q_HAT['H0H'] / (1 - Q_HAT['pH']):.4f}")

# %% [markdown]
# Under $(+,-)$ the ceiling drops from 0.616 to **0.164**, below the platform's 18.7 points. The floor
# moves to Manski's $-0.353$ and no further: the two signs bound the missing outcomes from one side, and
# on the other side the levels can do no better than Manski does with them. The truth, 0.071, sits
# inside.
#
# The table holds two more lessons. With $(+,+)$, the belief that harder-to-reach users buy **more**, the
# program is infeasible in the population and in the sample. The reason is simple enough to say aloud.
# If purchase rose with resistance and with the exposure rate, then widening the exposed group from
# resistance 0.3 to 0.5 could only add users who buy at least as much as the old exposed group, and the
# competitor's absence could only add more on top. So the exposed purchase rate would have to be at least
# as high in the holdout buckets. It is lower: 36.1% against 37.1% in the sample. The data reject that
# pair of signs outright.
#
# The $(-,+)$ row is the cautionary one. Its signs are both wrong, the program is feasible, and the
# interval $[0.189, 0.647]$ **excludes the truth** while looking like a confident statement that the ads
# work. The data reject some wrong beliefs, not all of them. The signs are assumptions, and a wrong
# assumption can produce a tidy, wrong interval. Part F returns to this.

# %%
def interval_rows(ax, items, truth, marks):
    for k, (lab, lo, hi, col) in enumerate(items):
        ax.plot([lo, hi], [k, k], color=col, lw=7, solid_capstyle="butt", alpha=0.85)
        ax.text(1.03, k, f"[{lo:.2f}, {hi:.2f}]", va="center", fontsize=9, color=INK,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(items)), [it[0] for it in items])
    ax.axvline(truth, color=INK, lw=1.5, label=f"true ATE {truth:.3f}")
    for lab, x, col, ls in marks:
        ax.axvline(x, color=col, lw=1.5, ls=ls, label=f"{lab} {x:.3f}")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.invert_yaxis()


lo4, hi4 = prop4(Q_HAT, 1, -1)
items = [("Manski (no assumptions)", EST["manski_lo"], EST["manski_hi"], MUTED),
         ("closed form, (+,-)", lo4, hi4, BLUE),
         ("closed form and Manski", max(lo4, EST["manski_lo"]), min(hi4, EST["manski_hi"]), PURPLE),
         ("Proposition 5 LP, (+,-)", P5_HAT[0], P5_HAT[1], AQUA)]
fig, ax = plt.subplots(figsize=(10, 3.9))
interval_rows(ax, items, TRUE_ATE, [("Wald", EST["wald"], ORANGE, "--"), ("platform's gap", EST["naive"], RED, ":")])
ax.set_xlim(-1.05, 1.05)
ax.set_xlabel("average effect of exposure on the purchase rate")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=8, ncols=3)
ax.set_title("Bounds on the ad's effect from the competitor's holdout (plug-in estimates)");

# %% [markdown]
# The figure puts the four intervals on one axis. The closed-form endpoint and Manski's ceiling are
# nearly the same; their intersection is Manski's interval trimmed by three points. Proposition 5 is the
# only interval narrow enough to say something: the ad's average effect is at most about 16 points. The
# Wald estimate (dashed) sits inside it, at 13.9, so the bound cannot expose the Wald bias; the platform's
# 18.7 (dotted) sits just outside it. Whether "just outside" survives sampling noise is the question for
# the next part.

# %% [markdown]
# ## D · Uncertainty about the bounds, in PyMC
#
# ### A model of the eight cells
#
# Every quantity above is a function of eight cell probabilities $\theta_{zdy} = \Pr(Z=z, D=d, Y=y)$. The
# natural Bayesian model for 60,000 independent users is a multinomial likelihood for the cell counts
# with a Dirichlet prior on $\theta$,
#
# $$\theta \sim \text{Dirichlet}(1, \dots, 1), \qquad (n_{000}, \dots, n_{111}) \sim \text{Multinomial}(60{,}000, \theta).$$
#
# The Dirichlet(1) prior is flat on the simplex. The model is **saturated**: it says nothing about $m_0$,
# $m_1$, the signs or the holdout's direct effect. That is deliberate. Partial identification separates
# two things, what the data estimate (the cell probabilities) and what the assumptions do with them (the
# map from cells to an interval), and the model only does the first. Each bound is then a deterministic
# function of $\theta$, evaluated draw by draw. For the closed-form quantities we use the same Python
# functions as above with PyTensor's `minimum` and `maximum`; for Proposition 5 we solve the linear
# program on a thinned set of posterior draws in NumPy, since a linear program is not a PyTensor
# operation.
#
# The posterior is conjugate, Dirichlet$(1 + n)$, so NUTS is not needed here. We use it anyway, because
# the same model is the starting point for any version with structure (several holdout waves, covariate
# strata, a hierarchical prior across campaigns), and the conjugate draws give an exact check of the
# sampler.

# %%
CELL_LABELS = [f"z{z}d{d}y{y}" for z in (0, 1) for d in (0, 1) for y in (0, 1)]


def cell_model(counts):
    with pm.Model(coords={"cell": CELL_LABELS}) as m:
        theta = pm.Dirichlet("theta", a=np.ones(8), dims="cell")
        pm.Multinomial("n", n=int(counts.sum()), p=theta, observed=counts, dims="cell")
        q = cell_summaries(theta, pt)
        pe = point_estimates(q, pt)
        for k in ("piH", "pL", "pH"):
            pm.Deterministic(k, q[k])
        for k in ("R1", "R0", "wald", "naive", "manski_lo", "manski_hi"):
            pm.Deterministic(k, pe[k])
        pm.Deterministic("p4_hi", prop4(q, 1, -1, pt)[1])
    return m


model = cell_model(COUNTS)
with model:
    prior = pm.sample_prior_predictive(1000, random_seed=RANDOM_SEED)
pr = prior.prior
print(f"prior share of draws with pH <= pL: {float((pr['pH'] <= pr['pL']).mean()):.3f}")
for k in ("pH", "wald", "p4_hi"):
    print(f"prior 5/25/50/75/95% of {k:6s}:", np.round(np.quantile(pr[k].values, [0.05, 0.25, 0.5, 0.75, 0.95]), 2))

# %% [markdown]
# The prior predictive check is short but instructive. A flat prior on eight cells puts the exposure rate
# in the holdout anywhere from 0.14 to 0.86 (90% of draws), and half of its draws have $p_H \le p_L$: before the data,
# the holdout is as likely to lower exposure as raise it, and the bounds formulas (which assume $p_L <
# p_H$) are meaningless on those draws. The prior Wald ratio is spread over $\pm 6$ and beyond, because a
# near-zero first stage sits in its denominator. None of this matters once 60,000 users are observed; it
# is a reminder that the bound is only defined when the first stage is clearly positive, which the
# posterior will have to confirm.

# %%
with model:
    idata = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
    pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=RANDOM_SEED, progressbar=False)
post = idata.posterior
summ = az.summary(idata, var_names=["theta"], round_to=4)
print("sampler: nutpie, tuning steps:", idata.posterior.attrs.get("tuning_steps"),
      "| divergences:", int(idata.sample_stats["diverging"].sum()),
      f"| max r_hat {summ['r_hat'].max():.3f} | min bulk ESS {summ['ess_bulk'].min():.0f}")
print(summ[["mean", "sd", "ess_bulk", "r_hat"]])
print(az.summary(idata, var_names=["pL", "pH", "R1", "R0", "wald", "naive", "manski_lo", "manski_hi", "p4_hi"],
                 round_to=4)[["mean", "sd", "eti89_lb", "eti89_ub", "r_hat"]])
print(f"posterior Pr(pH > pL) = {float((post['pH'] > post['pL']).mean()):.3f}")

# %% [markdown]
# Sampling is uneventful: nutpie's default 400 tuning steps, no divergences, $\hat R$ below 1.01 and a
# bulk ESS above 2,000 for every cell. The first stage is unambiguous ($p_L \approx 0.300$, $p_H \approx
# 0.506$, every draw has $p_H > p_L$). The Wald estimate has posterior mean **0.139** with sd 0.017: its
# 95% interval, roughly 0.105 to 0.173, lies entirely above the true 0.071. More data would make it
# narrower around the wrong number. The platform's gap is estimated far more precisely (sd 0.004),
# because it does not divide by a first stage. The closed-form ceiling has posterior sd 0.008 around
# 0.616.
#
# ### Checks: posterior predictive and the exact posterior

# %%
ppc = idata.posterior_predictive["n"].values.reshape(-1, 8)
lo_, hi_ = np.quantile(ppc, [0.025, 0.975], axis=0)
print(pd.DataFrame({"observed": COUNTS, "pp 2.5%": lo_.round(), "pp 97.5%": hi_.round()}, index=CELL_LABELS))
exact = rng.dirichlet(1 + COUNTS, size=4000)
ex_pe = point_estimates(cell_summaries(exact))
ex_p4 = prop4(cell_summaries(exact), 1, -1)[1]
for k, ex in (("wald", ex_pe["wald"]), ("naive", ex_pe["naive"]), ("manski_hi", ex_pe["manski_hi"]), ("p4_hi", ex_p4)):
    print(f"{k:10s} NUTS mean {float(post[k].mean()):.4f} sd {float(post[k].std()):.4f} | "
          f"exact Dirichlet(1 + n) mean {ex.mean():.4f} sd {ex.std():.4f}")

# %% [markdown]
# Every observed count sits in the middle of its 95% posterior predictive interval, which for a
# saturated model is guaranteed and therefore says little: a saturated model cannot be wrong about the
# cells, and it cannot be right or wrong about the signs either, since nothing in the eight counts
# speaks to them except through infeasibility. The comparison with exact conjugate draws is the useful
# check. Means agree to the fourth decimal and standard deviations to within Monte Carlo error, so the
# NUTS draws are the posterior.
#
# ### The bounds draw by draw

# %%
ext = az.extract(idata, var_names=["theta", "p4_hi", "naive", "wald"], num_samples=1000, random_seed=RANDOM_SEED)
draws = ext["theta"].values.T
qd = cell_summaries(draws)
print("closed-form ceiling: deterministic vs NumPy max abs difference",
      float(np.max(np.abs(ext["p4_hi"].values - prop4(qd, 1, -1)[1]))))
p5 = np.array([prop5({k: val[i] for k, val in qd.items()}, 1, -1) for i in range(len(draws))])
naive_d = ext["naive"].values
print(f"infeasible draws: {int(np.isnan(p5[:, 0]).sum())} of {len(draws)}")
print("Proposition 5 floor   2.5/50/97.5%:", np.round(np.quantile(p5[:, 0], [0.025, 0.5, 0.975]), 4))
print("Proposition 5 ceiling 2.5/50/97.5%:", np.round(np.quantile(p5[:, 1], [0.025, 0.5, 0.975]), 4))
print(f"posterior Pr(ceiling < platform's gap)  = {np.mean(p5[:, 1] < naive_d):.3f}")
print(f"posterior Pr(ceiling < Wald estimate)   = {np.mean(p5[:, 1] < ext['wald'].values):.3f}")
print(f"95% credible set for the identified set: [{np.quantile(p5[:, 0], 0.025):.3f}, {np.quantile(p5[:, 1], 0.975):.3f}]")
print(f"Imbens-Manski style 95% for the ATE:     [{np.quantile(p5[:, 0], 0.05):.3f}, {np.quantile(p5[:, 1], 0.95):.3f}]")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
bins = np.linspace(0.08, 0.22, 60)
ax.hist(p5[:, 1], bins=bins, color=AQUA, alpha=0.75, label="ceiling, Proposition 5 (+,-)")
ax.hist(ext["wald"].values, bins=bins, color=ORANGE, alpha=0.6, label="Wald estimate")
ax.hist(naive_d, bins=bins, color=RED, alpha=0.6, label="platform's exposed-unexposed gap")
ax.axvline(TRUE_ATE, color=INK, lw=1.5, label="true ATE")
ax.set_xlabel("effect on the purchase rate")
ax.set_yticks([])
ax.legend(fontsize=8, loc="upper left")
ax.set_title("Posterior draws of three quantities")
ax = axes[1]
ax.hist(naive_d - p5[:, 1], bins=40, color=PURPLE, alpha=0.8)
ax.axvline(0, color=INK, lw=1)
ax.set_xlabel("platform's gap minus the ceiling (per draw)")
ax.set_yticks([])
ax.set_title(f"Pr(gap above the ceiling) = {np.mean(p5[:, 1] < naive_d):.2f}")
fig.suptitle("Posterior uncertainty about the bound, not about the effect");

# %% [markdown]
# All 1,000 thinned draws give a feasible program. The floor barely moves (sd about 0.002), the ceiling
# more: its posterior median is **0.164** and its 95% interval runs from about 0.144 to 0.181. The
# ceiling is noisier than the cell probabilities because the program leans on the compliers, who are only
# a fifth of the users in each group of buckets. In **every one** of the 1,000 draws the platform's gap
# lies above the ceiling, by between a fraction of a point and five points (right panel). The media lead
# can now say, with the signs as the only assumptions and sampling noise accounted for, that the
# platform's 19 points cannot be the average effect of the campaign on this list. The same draws put the
# ceiling above the Wald estimate in 99% of cases, so the data cannot rule out the Wald number; only the
# simulation knows it is twice the truth.
#
# Two kinds of uncertainty are on the table, and they are easy to conflate. The **identified set** is
# the interval the ATE would be known to lie in if we had infinitely many users, here about $[-0.35,
# 0.16]$. Its width comes from the assumptions and does not shrink with data. The posterior describes our
# uncertainty **about the endpoints** of that set, which does shrink, and is small here. A 95% credible
# region for the whole set takes the 2.5% quantile of the floor and the 97.5% quantile of the ceiling,
# $[-0.357, 0.181]$. If the target is the ATE itself rather than the set, Imbens & Manski (2004) point
# out that, when the set is wide relative to the sampling error, a one-sided 5% quantile at each end
# is enough, because the true value cannot be near both ends at once; that gives $[-0.357, 0.179]$, a
# little shorter. Moon & Schorfheide (2012) show that a Bayesian posterior for the ATE itself, as opposed
# to one for the set, depends on a prior over points inside the set that no data can update. We report
# the set and its endpoints, and leave points inside it alone.

# %% [markdown]
# ## E · How the bounds move with the design
#
# ### Instrument strength
#
# A stronger first stage usually buys a tighter answer. We keep the same response functions and
# competitor share, fix $p_L = 0.30$, and move the exposure rate in the holdout buckets from 0.32 to
# 0.95, computing every quantity in the population so that only the design changes. Then we hold the
# design fixed and scale the holdout's direct effect: $m_0(v, p) = 0.10 + 0.20(1 - v) + g\,p$, with the
# ad's extra lift in the holdout scaled to $0.6\,g\,p$, for $g$ from 0 (a valid instrument) to 0.3.

# %%
def all_bounds(m1, m0, pL, pH, piH, sp, sv):
    q = population(m1, m0, pL, pH, piH)
    pe = point_estimates(q)
    lo4, hi4 = prop4(q, sp, sv)
    lo5, hi5 = prop5(q, sp, sv)
    return dict(ate=q["ate"], wald=pe["wald"], naive=pe["naive"], p4_lo=lo4, p4_hi=hi4,
                man_lo=pe["manski_lo"], man_hi=pe["manski_hi"], p5_lo=lo5, p5_hi=hi5)


pHs = np.round(np.arange(0.32, 0.951, 0.01), 3)
sweep = pd.DataFrame([all_bounds(m1_main, m0_main, P_LO, ph, PI_H, 1, -1) | {"pH": ph} for ph in pHs])
cross = sweep.loc[sweep.p4_hi > sweep.man_hi, "pH"].min()
print(sweep.iloc[::9][["pH", "ate", "wald", "p4_hi", "man_hi", "p5_lo", "p5_hi"]].round(3).to_string(index=False))
print(f"closed-form ceiling first exceeds Manski's at pH = {cross:.2f}")


def make_direct(g):
    m0 = lambda v, p: 0.10 + 0.20 * (1 - v) + g * p
    m1 = lambda v, p: m0(v, p) + 0.08 - 0.04 * v + 0.6 * g * p
    return m1, m0


gs = np.round(np.linspace(0, 0.3, 31), 3)
sweep_g = pd.DataFrame([all_bounds(*make_direct(g), P_LO, P_HI, PI_H, 1, -1) | {"g": g} for g in gs])
print(sweep_g.iloc[::5][["g", "ate", "wald", "naive", "p4_hi", "man_hi", "p5_lo", "p5_hi"]].round(3).to_string(index=False))

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4), sharey=True)
for ax, s, x, xl in ((axes[0], sweep, "pH", "exposure rate in holdout buckets $p_H$ (with $p_L$ = 0.30)"),
                     (axes[1], sweep_g, "g", "direct effect of the exposure rate on purchase, $g$")):
    ax.fill_between(s[x], s.p5_lo, s.p5_hi, color=AQUA, alpha=0.3, lw=0, label="Proposition 5 set")
    ax.plot(s[x], s.p4_hi, color=BLUE, lw=2, label="closed-form ceiling")
    ax.plot(s[x], s.man_hi, color=MUTED, lw=2, ls="--", label="Manski ceiling")
    ax.plot(s[x], s.wald, color=ORANGE, lw=2, label="Wald")
    ax.plot(s[x], s.naive, color=RED, lw=1.5, ls=":", label="platform's gap")
    ax.plot(s[x], s.ate, color=INK, lw=2, label="true ATE")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel(xl)
axes[0].axvline(P_HI, color=LIGHT, lw=6, zorder=0)
axes[1].axvline(0.05, color=LIGHT, lw=6, zorder=0)
axes[0].set_ylabel("effect on the purchase rate")
axes[0].set_ylim(-0.5, 1.0)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.1), ncols=6,
           fontsize=8)
axes[0].set_title("Stronger instrument, same direct effect")
axes[1].set_title("Same instrument, larger direct effect")
fig.suptitle("Population bounds under (+,-); the grey band marks this campaign");

# %% [markdown]
# The left panel holds the result that surprised us most. The closed-form ceiling gets **looser** as the
# instrument gets stronger: from 0.50 at $p_H = 0.32$ to 0.91 at $p_H = 0.95$. The formula explains it.
# The compliers' interval enters with the full outcome width, $(p_H - p_L)(y_h - y_\ell)$, and the region
# where $R_1$ caps the never-takers, $(1 - p_H)$, shrinks as $p_H$ grows. Manski's ceiling moves the other
# way, because more of the list is exposed and fewer exposed outcomes are missing. The two cross at $p_H
# \approx 0.55$, so the closed form beats Manski only for a fairly weak instrument; our campaign, at
# 0.50, sits just on the winning side of the crossing, which is why it gained three points there. Proposition 5 hardly moves: its ceiling drifts from 0.164 to
# 0.156 across the whole range, and its floor follows Manski's. The Wald estimate sits between 0.136 and
# 0.142 throughout, never near the truth, because a stronger first stage shrinks the bias term only if the
# direct effect shrinks with it.
#
# The right panel scales the direct effect. At $g = 0$ the instrument is valid, and the Wald estimate,
# 0.064, is the compliers' effect, close to the ATE of 0.060 (the gap is the difference between
# compliers and everyone). As $g$ grows, Wald climbs much faster than the truth: at $g = 0.3$ it is
# 0.51 against an ATE of 0.13. The bounds stay valid throughout, as they must, since the signs hold for
# every $g \ge 0$, and the Proposition 5 ceiling rises with the truth, from 0.12 to 0.24. From $g
# \approx 0.1$ on, the Wald estimate climbs **above** the ceiling: once the direct effect is large
# enough, the bound itself shows the IV number to be impossible under the signs. The platform's gap
# stays above the ceiling across the whole range, by five points at $g = 0$ but by only a fraction of a
# point around $g = 0.1$ to 0.15, where sampling noise would decide the verdict.

# %% [markdown]
# ## F · A thousand worlds, and one wrong sign
#
# ### Random response surfaces
#
# One simulation can be lucky. To check the bounds as a method, we draw 1,000 random worlds. Each picks a
# sign pair uniformly from the four, $p_L$ between 0.05 and 0.6, $p_H$ between $p_L + 0.03$ and 0.95, a
# holdout share between 0.2 and 0.8, and response surfaces that are mixtures of two logistic curves,
# $m_d(v, p) = \lambda\,\text{expit}(a_1 + s_v b_1 v^{k_1} + s_p c_1 p) + (1 - \lambda)\,\text{expit}(a_2
# + s_v b_2 v^{k_2} + s_p c_2 p)$ with $b, c \ge 0$, drawn separately for $d = 0$ and $d = 1$. Every
# world satisfies the assumptions it is bounded under, so the bounds must contain the truth in every
# one. The worlds also vary the outcome rates widely (from rare to common purchase) and let the ad hurt
# in some of them, since nothing ties $m_1$ above $m_0$.

# %%
def random_dgp(rng):
    sp, sv = SIGNS[rng.integers(4)]
    pL = np.round(rng.uniform(0.05, 0.6) / 0.005) * 0.005
    pH = np.round(rng.uniform(pL + 0.03, 0.95) / 0.005) * 0.005

    def make():
        a, b, c = rng.normal(-1, 1.2, 2), rng.uniform(0, 4, 2), rng.uniform(0, 4, 2)
        k, lam = rng.uniform(0.3, 3, 2), rng.uniform()
        return lambda v, p: (lam * expit(a[0] + sv * b[0] * v ** k[0] + sp * c[0] * p)
                             + (1 - lam) * expit(a[1] + sv * b[1] * v ** k[1] + sp * c[1] * p))

    return make(), make(), pL, pH, rng.uniform(0.2, 0.8), sp, sv


rng_sw = np.random.default_rng(RANDOM_SEED + 1)
rec = []
for _ in range(1000):
    m1, m0, pL, pH, piH, sp, sv = random_dgp(rng_sw)
    rec.append(all_bounds(m1, m0, pL, pH, piH, sp, sv) | dict(sp=sp, sv=sv, dp=pH - pL))
sw = pd.DataFrame(rec)
tol = 1e-9
sw["closed form covers"] = (sw.p4_lo - tol <= sw.ate) & (sw.ate <= sw.p4_hi + tol)
sw["Manski covers"] = (sw.man_lo - tol <= sw.ate) & (sw.ate <= sw.man_hi + tol)
sw["Prop 5 covers"] = (sw.p5_lo - tol <= sw.ate) & (sw.ate <= sw.p5_hi + tol)
sw["Prop 5 infeasible"] = sw.p5_lo.isna()
sw["closed form beats Manski"] = np.where(sw.sp == 1, sw.p4_hi < sw.man_hi, sw.p4_lo > sw.man_lo)
sw["Wald inside Prop 5"] = (sw.p5_lo <= sw.wald) & (sw.wald <= sw.p5_hi)
sw["w_closed"] = sw.p4_hi - sw.p4_lo
sw["w_closed_and_manski"] = np.minimum(sw.p4_hi, sw.man_hi) - np.maximum(sw.p4_lo, sw.man_lo)
sw["w_prop5"] = sw.p5_hi - sw.p5_lo
flags = ["closed form covers", "Manski covers", "Prop 5 covers", "Prop 5 infeasible",
         "closed form beats Manski", "Wald inside Prop 5"]
print(sw[flags].mean().round(3).to_string())
print("\nmedian widths:", sw[["w_closed", "w_closed_and_manski", "w_prop5"]].median().round(3).to_dict())
print(f"median |Wald - ATE| {np.median(np.abs(sw.wald - sw.ate)):.3f};  share of worlds with |Wald| > 1:"
      f" {np.mean(np.abs(sw.wald) > 1):.3f}")
print("\nby sign pair:")
print(sw.groupby(["sp", "sv"])[["closed form beats Manski", "w_prop5"]].agg(["mean", "median"]).round(3))

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
ax = axes[0]
order = np.argsort(sw.ate.values)
xs = np.arange(len(sw))
ax.vlines(xs, sw.p5_lo.values[order], sw.p5_hi.values[order], color=AQUA, lw=0.6, alpha=0.7,
          label="Proposition 5 set")
ax.plot(xs, sw.ate.values[order], color=INK, lw=1.5, label="true ATE")
ax.scatter(xs, sw.wald.values[order], s=3, color=ORANGE, alpha=0.6, label="Wald")
ax.set_ylim(-1.05, 1.05)
ax.set_xlabel("1,000 random worlds, sorted by true ATE")
ax.set_ylabel("effect")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("Every set contains its truth; Wald often does not")
ax = axes[1]
b = np.linspace(0, 2, 41)
ax.hist(sw.w_closed, bins=b, color=BLUE, alpha=0.6, label="closed form")
ax.hist(sw.w_closed_and_manski, bins=b, color=PURPLE, alpha=0.6, label="closed form and Manski")
ax.hist(sw.w_prop5, bins=b, color=AQUA, alpha=0.7, label="Proposition 5")
ax.set_xlabel("width of the bound (outcome range is 1)")
ax.set_yticks([])
ax.legend(fontsize=8)
ax.set_title("How wide the bounds are");

# %% [markdown]
# All three bounds contain the truth in all 1,000 worlds, and Proposition 5 is feasible in every one,
# as it must be when the signs are right. That checks the four endpoint formulas, our derivation of
# them, and the linear program in one go.
#
# The width comparison is less kind to the closed form. It is tighter than Manski on its tightened side
# in only **8%** of worlds: never with matching signs, $(+,+)$ or $(-,-)$, and in about 16% of worlds
# with mixed signs. Since its other side always sits at the support bound, the closed-form interval on
# its own has a median width of 1.77, wider than Manski's fixed 1, and intersecting it with Manski's
# leaves Manski's interval in the median world. Proposition 5 halves that: median width **0.50**. The
# Wald estimate is off by a median 0.24 and falls outside the Proposition 5 set in **59%** of worlds (left
# panel), in two of them outside $[-1, 1]$ altogether, which is impossible for an effect on a
# probability. In those worlds the direct effect is large relative to the first stage, which a random
# draw produces easily; the bound then flags the IV answer as inconsistent with the signs, as in the
# right panel of part E.
#
# Our reading of why the closed form fares so badly against Manski: it is built to be analytic, using
# only the two differences $R_1$ and $R_0$ and conceding the full outcome range on the complier interval
# and on the other side. With an outcome in $[0, 1]$ and first stages that are not tiny, those
# concessions cost more than Manski's single concession of the missing potential outcome. The paper's
# value is in the structure, the result that a known direction tightens exactly one side, and in
# Proposition 5, which the closed form is a quick outer bound for. Reporting the closed form alone, without
# intersecting with Manski and without the levels, would give a wider interval than the one that needs no
# assumptions at all.
#
# ### One wrong sign
#
# The coverage check assumed the analyst writes down the right signs. Suppose instead the competitor's
# holdout coincided with a category slump: a widely reported product recall hit the category in the
# same weeks, the competitor paused its bidding because of it, and lapsed customers in the holdout
# buckets became much **less** likely to buy anything. Purchase now falls with the exposure rate,
# $m_0(v, p) = 0.75 + 0.20(1 - v) - 1.8\,p$, so moving from $p_L = 0.30$ to $p_H = 0.40$ costs 18
# points; the ad's own effect is as before, $0.08 - 0.04\,v$, with a true ATE of 0.060. The analyst
# still believes $s_p = +1$.

# %%
def m0_crash(v, p):
    return 0.75 + 0.20 * (1 - v) - 1.8 * p


def m1_crash(v, p):
    return m0_crash(v, p) + 0.08 - 0.04 * v


PL_C, PH_C = 0.30, 0.40
df_c = simulate(m1_crash, m0_crash, PL_C, PH_C, PI_H, N_USERS, np.random.default_rng(RANDOM_SEED + 2))
POP_C = population(m1_crash, m0_crash, PL_C, PH_C, PI_H)
pe_c = point_estimates(POP_C)
print(f"true ATE {POP_C['ate']:.3f}; population Wald {pe_c['wald']:.3f}; naive {pe_c['naive']:.3f}")
print("population closed-form (+,-):", np.round(prop4(POP_C, 1, -1), 3), "| Prop 5 (+,-):", fmt(prop5(POP_C, 1, -1)),
      "| Prop 5 with the true sign (-,-):", fmt(prop5(POP_C, -1, -1)))
counts_c, _ = empirical_theta(df_c)
model_c = cell_model(counts_c)
with model_c:
    idata_c = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
summ_c = az.summary(idata_c, var_names=["theta"], round_to=4)
print("divergences:", int(idata_c.sample_stats["diverging"].sum()), f"| max r_hat {summ_c['r_hat'].max():.3f}")
print(az.summary(idata_c, var_names=["wald", "naive", "manski_lo", "manski_hi", "p4_hi"], round_to=3)[
    ["mean", "sd", "eti89_lb", "eti89_ub"]])
ext_c = az.extract(idata_c, var_names=["theta"], num_samples=1000, random_seed=RANDOM_SEED)
qc = cell_summaries(ext_c.values.T)
p5c = np.array([prop5({k: val[i] for k, val in qc.items()}, 1, -1) for i in range(1000)])
p5c_true = np.array([prop5({k: val[i] for k, val in qc.items()}, -1, -1) for i in range(1000)])
print(f"share of posterior draws in which (+,-) is infeasible: {np.isnan(p5c[:, 0]).mean():.3f}")
print(f"with the true signs (-,-): infeasible {np.isnan(p5c_true[:, 0]).mean():.3f};"
      f" set median [{np.nanmedian(p5c_true[:, 0]):.3f}, {np.nanmedian(p5c_true[:, 1]):.3f}]")

# %% [markdown]
# The closed-form ceiling under the wrong sign is **$-0.21$** in the population and $-0.22$ (sd 0.04) in
# the posterior. Read at face value it says the campaign **lowered** purchase by at least 21 points, with
# a true effect of +6. The formula has no way to notice: $R_1$ comes out negative (exposed purchase in the
# holdout buckets fell, dragged down by the slump) and $R_0$ above one, and both are passed through
# $\min$ and $\max$ without complaint. The Wald estimate is $-1.73$, outside the range a difference of
# two probabilities can take, which at least is a visible alarm.
#
# Proposition 5 behaves differently. Under $(+,-)$ the program is infeasible in the population and in
# every one of the 1,000 posterior draws: no response surface that rises with the exposure rate can
# reproduce a holdout in which purchase among the exposed and the unexposed both fell this much. The
# data reject the sign. With the true signs $(-,-)$ the program is feasible and gives a set around $[-0.36,
# 0.17]$ containing the truth. This is the most practical argument for solving the program rather than
# stopping at the closed form. The closed form can turn a wrong assumption into a confident wrong answer
# with the opposite sign; the program, at least for a violation this strong, refuses to answer. Part C
# showed that the refusal is not guaranteed: the wrong pair $(-,+)$ on the main campaign was feasible and
# excluded the truth. A milder slump would be feasible under $(+,-)$ too, and the bound would then shift
# without any warning.

# %% [markdown]
# ## G · A continuous shock (Proposition 3)
#
# Holdouts are rarely as clean as two groups of buckets. If the competitor had varied its bidding
# continuously, say by throttling its budget by a random multiplier per bucket, each bucket would have
# its own exposure rate, and $P$ would be continuous. The paper's Propositions 1-3 handle that case
# through the **local instrumental variable** $\text{LIV}(p) = H_1'(p) + H_0'(p)$. Differentiating the
# integrals for $H_1$ and $H_0$ (Proposition 1),
#
# $$H_1'(p) = m_1(p, p) + \int_0^p \partial_p m_1(v, p)\,dv, \qquad -H_0'(p) = m_0(p, p) - \int_p^1 \partial_p m_0(v, p)\,dv.$$
#
# Under $s_p = +1$ the integrals are non-negative, so $H_1'(p)$ is a ceiling for $m_1(p, p)$ and $-H_0'(p)$
# a floor for $m_0(p, p)$: the same one-sided logic as the finite differences, now at each point of the
# diagonal. Proposition 3 integrates them against the distribution of $P$. For a user of resistance $v$,
# in a bucket whose exposure rate $p$ is at most $v$, $m_1(v, p) \le m_1(v, v) \le \min(y_h, H_1'(v))$;
# where $p$ is at least $v$, $m_0(v, p) \ge \max(y_\ell, -H_0'(v))$. Everywhere else only the support
# bounds apply. The result is
#
# $$\overline{\text{ATE}}^{+} = \int_0^1 F_P(v)\{U_1^{+}(v) - y_\ell\}\,dv + \int_0^1 \{1 - F_P(v)\}\{y_h - L_0^{+}(v)\}\,dv,$$
#
# with $U_1^+ = \min(y_h, H_1')$ and $L_0^+ = \max(y_\ell, -H_0')$. No resistance sign is needed here: the
# full support of $P$ (the paper's Assumption 4) lets every point of the diagonal be reached directly.
# We check this in the population of our main response functions with $P \sim \text{Beta}(2, 3)$, which
# has full support on $[0, 1]$ and mean 0.4. We compute $H_1$ and $H_0$ by Gauss-Legendre quadrature and
# their derivatives by central differences. We stop at the population: estimating $H_1'$ and $H_0'$ from
# data needs a smoother of the cell rates in $p$, which would take this notebook beyond its budget.

# %%
GL_X, GL_W = np.polynomial.legendre.leggauss(40)


def integ(f, a, b):
    """Gauss-Legendre integral of a smooth f on [a, b]."""
    x = 0.5 * (b - a) * GL_X + 0.5 * (b + a)
    return 0.5 * (b - a) * np.sum(GL_W * f(x))


def prop3(m1, m0, Pdist, eps=1e-5, n=400):
    """Proposition 3 upper endpoint (s_p = +1) from the population H1, H0 of a continuous P, with truth and Manski."""
    H1 = lambda p: integ(lambda v: m1(v, p), 0.0, p)
    H0 = lambda p: integ(lambda v: m0(v, p), p, 1.0)
    grid = (np.arange(n) + 0.5) / n
    dH1 = np.array([(H1(p + eps) - H1(p - eps)) / (2 * eps) for p in grid])
    dH0 = np.array([(H0(p + eps) - H0(p - eps)) / (2 * eps) for p in grid])
    U1, L0 = np.minimum(YH, dH1), np.maximum(YL, -dH0)
    F = Pdist.cdf(grid)
    upper = np.mean(F * (U1 - YL) + (1 - F) * (YH - L0))
    f = Pdist.pdf(grid)
    ate = np.mean(f * np.array([integ(lambda v: m1(v, p) - m0(v, p), 0.0, 1.0) for p in grid]))
    EYD = np.mean(f * np.array([H1(p) for p in grid]))
    EY0 = np.mean(f * np.array([H0(p) for p in grid]))
    PD = Pdist.mean()
    man = (EYD - EY0 - YH * PD + YL * (1 - PD), EYD - EY0 + YH * (1 - PD) - YL * PD)
    return dict(upper=upper, ate=ate, manski=man, grid=grid, U1=U1, L0=L0)


c3 = prop3(m1_main, m0_main, stats.beta(2, 3))
print(f"continuous P ~ Beta(2, 3): true ATE {c3['ate']:.4f}; Proposition 3 ceiling {c3['upper']:.3f};"
      f" Manski [{c3['manski'][0]:.3f}, {c3['manski'][1]:.3f}]")
gr = c3["grid"]
print(f"largest gap U1(v) - m1(v, v): {np.max(c3['U1'] - m1_main(gr, gr)):.3f};"
      f" largest gap m0(v, v) - L0(v): {np.max(m0_main(gr, gr) - c3['L0']):.3f};"
      f" smallest gaps: {np.min(c3['U1'] - m1_main(gr, gr)):.3f}, {np.min(m0_main(gr, gr) - c3['L0']):.3f}")

# %%
fig, ax = plt.subplots(figsize=(8.5, 3.8))
ax.plot(gr, m1_main(gr, gr), color=ORANGE, lw=2, label="$m_1(v, v)$ (true)")
ax.plot(gr, c3["U1"], color=ORANGE, lw=2, ls="--", label="$U_1^+(v) = \\min(1, H_1'(v))$")
ax.plot(gr, m0_main(gr, gr), color=BLUE, lw=2, label="$m_0(v, v)$ (true)")
ax.plot(gr, c3["L0"], color=BLUE, lw=2, ls="--", label="$L_0^+(v) = \\max(0, -H_0'(v))$")
ax2 = ax.twinx()
ax2.fill_between(gr, stats.beta(2, 3).pdf(gr), color=LIGHT, alpha=0.5, lw=0)
ax2.set_yticks([])
ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)
ax.set_xlabel("resistance $v$ (= exposure rate on the diagonal)")
ax.set_ylabel("purchase probability")
ax.legend(fontsize=8, loc="upper right")
ax.set_title("Proposition 2's one-sided bounds on the diagonal (grey: density of P)");

# %% [markdown]
# The dashed curves sit on the correct side of the true diagonal everywhere. The gaps are the derivative
# terms of Proposition 1, which with $\partial_p m_1 = 0.08$ and $\partial_p m_0 = 0.05$ are $0.08\,v$
# for the ceiling on exposed purchase and $0.05\,(1 - v)$ for the floor on unexposed purchase: zero at
# one end, eight and five points at the other. The ATE
# ceiling is **0.506** against Manski's 0.634 and a truth of 0.072: tighter than Manski on the
# tightened side by 13 points, more than the binary closed form managed. The continuous instrument gives
# the bound a point of the diagonal at every resistance, so the "complier interval" that cost the
# binary version its full width shrinks to nothing. The integrand's support terms still concede the full
# range wherever $p$ falls on the wrong side of $v$, which is why the ceiling stays far above the truth.

# %% [markdown]
# ## What goes to the media lead
#
# The media lead asked whether the platform's 19 points can be the campaign's effect. With the
# competitor's holdout as a randomised shock, and two directions the media lead is prepared to defend
# (the competitor's absence never lowers our purchase rate; harder-to-reach users buy less), the answer
# is no. The sharp bound of Acerenza et al.'s Proposition 5 puts the average effect of exposure on the
# list at **no more than about 16 points**, with a 95% posterior interval for that ceiling of roughly 14
# to 18, and the platform's own gap lies above the ceiling in every posterior draw.
#
# The same analysis cannot say the campaign worked. The floor is about $-35$ points, Manski's, because
# the holdout's direct effect pushes purchase up and a push in one direction can only cap an effect. The
# Wald estimate of 14 points, which a standard IV analysis would have reported with a two-point standard
# error, is inside the bound and twice the truth; nothing in the data could have shown that. If the brand
# needs a floor, it has to come from a design that controls exposure directly: a randomised holdout of
# its own, run on the same list, would identify the effect without any of these assumptions.
#
# Two procedural recommendations follow. First, solve the linear program instead of stopping at the
# closed-form endpoint, and always intersect with Manski: in this campaign the closed form alone was
# about as informative as no assumptions at all. Second, write down the signs before looking at the
# data, and treat an infeasible program as a finding. When the holdout coincided with a category slump,
# the closed-form endpoint turned a wrong sign into "the ads cost 21 points"; the program declined to
# give an interval, which is the correct response.

# %% [markdown]
# ## Summary
#
# - **The Wald estimate was precise and wrong.** On 60,000 simulated users with a true ATE of 0.071, the
#   holdout's one-point direct lift, divided by a first stage of 0.2, put the Wald estimate at 0.139
#   (posterior sd 0.017, 95% interval excluding the truth). The platform's exposed-minus-unexposed gap was
#   0.187. *Limit:* the bias formula assumes our linear response functions; its sign and size in general
#   depend on the unknown direct effect.
# - **The closed-form endpoints are valid and loose.** Under the correct signs $(+,-)$ the ceiling was
#   0.616 against Manski's 0.647, and the floor stayed at $-1$. Over 1,000 random worlds all four
#   endpoint formulas covered the truth every time, but beat Manski's ceiling or floor in only 8% of
#   worlds. In the main design the closed form beat Manski only for $p_H$ below about 0.55, and it got
#   looser as the instrument got stronger. *Limit:* a binary outcome is the hardest case for a
#   support-based bound.
# - **Proposition 5, solved as a 12-variable linear program, did the work.** Using the observed levels
#   it cut the ceiling to 0.164 (posterior 95% interval about 0.144 to 0.181), below the platform's gap in
#   all 1,000 draws, and halved the median width over the random worlds (0.50). *Limit:* the reduction to
#   three steps per curve is our own reading for the binary case, and the floor did not move past
#   Manski's $-0.35$.
# - **Wrong signs can be refuted, or can mislead.** The pair $(+,+)$ was infeasible on the main
#   campaign because the exposed purchase rate fell in the holdout buckets; in a campaign hit by a
#   category slump, $(+,-)$ was infeasible in all 1,000 posterior draws while the closed form reported
#   $-0.21$ for a true effect of $+0.06$. The wrong pair $(-,+)$, however, gave a feasible interval
#   $[0.19, 0.65]$ that excluded the truth.
# - **A continuous shock helps the closed form.** With $P \sim$ Beta(2, 3), Proposition 3's ceiling was
#   0.506 against Manski's 0.634 (truth 0.072). *Limit:* checked only in the population; estimating the
#   local IV from data needs a smoother.
#
# ## Try it yourself
#
# 1. **A rarer outcome.** Cut purchase rates to about 2-4% (scale $m_0$ and $m_1$ by 0.1) and rerun parts
#    B and C. Manski's interval keeps width 1, but how do the closed-form ceiling and the Proposition 5
#    ceiling compare with a platform gap that is now a couple of points, and does the program still reject
#    $(+,+)$ at 60,000 users?
# 2. **Three holdout arms.** Give the competitor's test three bidding levels, so $P$ takes three values,
#    and extend `prop5` to the general discrete case of the paper (four intervals, six curves). Does the
#    extra arm tighten the ceiling, and does Proposition 4's adjacent-difference version with the index
#    sets $\mathcal K_d^{s_p s_v}$ match your program's answer on the side it tightens?
# 3. **A mild slump.** In part F, shrink the slump's slope from $-1.8$ towards 0 and find the value at
#    which the $(+,-)$ program first becomes feasible in most posterior draws. Between that value and 0,
#    how far is the reported ceiling from the truth, and would anything in the data have warned you?

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
