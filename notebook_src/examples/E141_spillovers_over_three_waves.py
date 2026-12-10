# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E141 · When friends get the offer: localized doubly robust spillover effects over three waves
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: a **"bring a friend" loyalty offer** at a grocery delivery app, **240 customers** on a friendship ring (each linked to two friends), three monthly waves of engagement, offer and spend, with the offer **targeted** on engagement and past spend. The design and every coefficient come from the simulation of Li & Liu (2026, Section 6.1); 400 further networks for the repeated-sampling study. No public panel records who was offered what and who is friends with whom, and only a simulation can grade estimates of effects under policies nobody ran |
# | **You will learn** | **Interference**: why a customer's outcome can depend on friends' treatments, and **exposure mappings** that summarise it · **mixed interventions** (fix one customer's own offer path, offer everyone else at random with rate $\alpha$) and the **direct** and **spillover** effects they define · a **Bayesian parametric g-formula** in PyMC: a joint model of the observed waves, then forward simulation of the network under each policy · why the treatment model drops out of a likelihood-based g-formula · **localized g-computation** by backward recursion and **localized AIPW** with cumulative exposure weights (Li & Liu 2026, arXiv 2612.07015) · **double robustness** in four working-model scenarios · a **graph sandwich** variance for dependent contributions · coverage over 400 simulated networks · what a no-interference (SUTVA) model does to a spillover posterior · **positivity** as the roll-out share moves away from what was observed, and **weight truncation** |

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
from scipy.special import expit

RANDOM_SEED = 141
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
# The CRM lead at a grocery delivery app has a budget fight coming. For three months a pilot city has
# run a "bring a friend" offer: each month the CRM team picks customers to receive free delivery plus a
# credit for every friend who places a first order. Offered customers spend more, which nobody disputes.
# The expansion plan is a different claim. Finance has been asked to approve offering the scheme to 55%
# of the customer base instead of 30%, and the case rests on **spillover**: a customer whose friends hold
# the offer sees shared baskets, hears about the credit, and spends more even when not offered. If the
# spillover is real and sizeable, widening the roll-out pays for itself through customers who never
# receive a coupon. If it is zero, the extra quarter of the base is a pure cost.
#
# Two features of the pilot make the numbers hard to read. The first is **interference**: a customer's
# spend depends on friends' offers as well as their own, so the usual "treated versus untreated"
# comparison is not even defined until we say what everybody else received (Hudgens & Halloran 2008).
# The second is **targeting over time**: the CRM team offered the scheme to engaged customers and to
# last month's big spenders, and engagement itself moves with last month's offer and spend. Each month's
# offer is confounded by a history that earlier offers helped create, which is the setting of Robins'
# (1986) g-formula and of sequential doubly robust estimation (Bang & Robins 2005).
#
# **Li & Liu (2026), "Localized Doubly Robust Estimation and Inference for Longitudinal Causal Effects
# under Network Interference" (arXiv 2612.07015)** put the two together. The estimand is a **mixed
# intervention**: fix one customer's own offer path $\bar a = (a_0, a_1, a_2)$, and offer everyone else
# independently with probability $\alpha$ each month. Averaging the customer's month-3 spend under that
# policy over the network gives $\Psi(\bar a, \alpha)$. The **direct effect** compares a customer kept on
# the offer with one never offered at the same roll-out, $\mathrm{DE} = \Psi((1,1,1), 0.55) -
# \Psi((0,0,0), 0.55)$, and the **spillover effect** compares two roll-outs for a customer kept on it,
# $\mathrm{IE} = \Psi((1,1,1), 0.55) - \Psi((1,1,1), 0.30)$. The second number is the one finance cares
# about. The paper's contribution is to make estimation **local**: a customer's exposure is summarised by
# an exposure mapping over the immediate neighbourhood (Aronow & Samii 2017), here "own offer, and how
# many of the two friends were offered", and both the outcome regressions and the weights are written in
# terms of that local exposure and a local history. They prove that the resulting augmented
# inverse-probability-weighted (AIPW) estimator is **doubly robust**, consistent if either the whole
# chain of outcome regressions or the whole exposure mechanism is right, and they give a **graph sandwich**
# variance that allows contributions of customers within two steps of each other to be correlated.
# Ogburn et al. (2024) review causal inference on network data more broadly.
#
# The paper's estimator is an estimating equation, not a likelihood, and PyMC cannot fit it. What PyMC can
# do honestly is the other half of the doubly robust pair: a **Bayesian parametric g-formula**. We write a
# joint generative model of the three observed months, fit it with NUTS, and push each posterior draw
# forward through the network under each policy. That gives full posteriors for $\Psi$, DE and IE, and it
# is the right answer when the model is right. The doubly robust correction is computed alongside in
# NumPy on the same data. We do not build a "Bayesian doubly robust" estimator, and the paper does not
# either. In a likelihood-based posterior the treatment model and the outcome model separate, so the
# treatment model's posterior never touches a g-formula answer; Robins & Ritov (1997) built their case
# against purely likelihood-based inference in such problems on this separation. Bayesian routes to
# double robustness exist, for example a Bayesian bootstrap of the estimating equation (Saarela, Belzile
# & Stephens 2016), but they are a different construction from the one this paper studies. The practical
# question is what each half buys: the model-based answer is precise and assumes a lot, the correction is
# noisy and assumes less, and the notebook measures both.
#
# We keep the paper's **ring** network: customer $i$ is friends with $i-1$ and $i+1$, and the ring closes.
# Every customer has exactly two friends, so every customer faces the same exposure law, there are no
# edge effects, and the truth is the same number for every customer. Real friendship graphs have hubs
# with dozens of friends, where positivity is much harder; one of the exercises at the end goes there.
#
# | part | question | tool |
# |---|---|---|
# | A | What does the pilot look like, and what are the true effects? | the paper's simulation, an exact truth, a Monte Carlo check |
# | B | What does a model of the three months say? | a Bayesian g-formula in PyMC: prior check, NUTS, posterior predictive check, forward simulation |
# | C | What does the localized doubly robust estimator say? | exposure states, cumulative weights, backward recursion, AIPW, graph sandwich, four scenarios on one network |
# | D | How do the estimators behave over many networks? | 400 networks: bias, spread, coverage, naive against graph standard errors |
# | E | Where does each one break? | a no-interference model in PyMC; roll-out shares far from the observed one; weight truncation |

# %% [markdown]
# ## A · Customers on a ring
#
# ### The pilot as a generative process
#
# Each customer $i$ has, in month $t \in \{0, 1, 2\}$, an engagement score $L_{t,i}$ (app sessions,
# standardised), an offer indicator $A_{t,i}$ and a spend $Y_{t,i}$ (in tens of dollars above the
# customer's own pre-pilot level). Within a month the order is engagement, then the CRM team's decision,
# then spend. The friends' offers enter through the count $U_{t,i} = A_{t,i-1} + A_{t,i+1}$, which takes
# the values 0, 1 or 2. The equations are those of Li & Liu's Section 6.1, with their Table 1 values:
#
# $$L_{0,i} = 0.7\,\zeta_i + 0.2\,\bar\zeta_i + e, \qquad \zeta_i \sim N(0,1),\ \bar\zeta_i = \tfrac12(\zeta_{i-1} + \zeta_{i+1}),$$
#
# $$\operatorname{logit} \Pr(A_{t,i} = 1) = 0.20\,L_{t,i} + 0.10\,A_{t-1,i} + 0.05\,Y_{t-1,i},$$
#
# $$Y_{t,i} = \beta_{0t} + 0.7\,L_{t,i} + 0.8\,A_{t,i} + 0.6\,U_{t,i} + 0.5\,A_{t,i}U_{t,i} + 0.4\,Y_{t-1,i} + e,$$
#
# $$L_{t+1,i} = 0.6\,L_{t,i} + 0.3\,A_{t,i} + 0.25\,U_{t,i} + 0.3\,Y_{t,i} + e,$$
#
# with $\beta_{0t} = (0, 0.1, 0.2)$, unit-variance noise everywhere, and $A_{-1} = Y_{-1} = 0$. The latent
# shock $\zeta$ makes friends' baseline engagement mildly correlated, as homophily would. The offer is
# targeted on engagement, last month's offer and last month's spend, which is the time-varying
# confounding: an offer raises spend, spend raises next month's engagement, and engagement raises the
# chance of next month's offer. The spillover runs through two channels, a direct one ($0.6\,U$, plus
# $0.5\,AU$ for customers who hold the offer themselves, since two offered friends can redeem each other's
# credits) and a slow one through next month's engagement ($0.25\,U$).
#
# ### The truth, two ways
#
# Under the mixed intervention, customer $i$'s own offers are fixed and each friend is offered with
# probability $\alpha$, so $U_{t,i} \sim \mathrm{Binomial}(2, \alpha)$ independently each month. Every
# equation is linear and the only product, $A\,U$, has $A$ fixed, so expectations follow the same
# recursion as the variables: $E[U] = 2\alpha$ replaces $U$ and the noise drops out. That gives $\Psi$
# exactly. As a check that the recursion encodes the right policy, we also simulate it on whole rings,
# with every even-numbered customer following $\bar a$ and every odd-numbered one offered at random with
# probability $\alpha$; each even customer's two friends are then odd, so each one sees exactly the
# mixed intervention.

# %%
WAVES = 3  # t = 0, 1, 2
PAR = dict(l0=0.0, l1=0.7, l2=0.2, sL0=1.0,                                   # baseline engagement
           g0=np.zeros(WAVES), gL=0.20, gA=0.10, gY=0.05,                      # who the CRM team targets
           b0=np.array([0.0, 0.1, 0.2]), bL=0.7, bA=0.8, bU=0.6, bAU=0.5, bY=0.4, sY=1.0,  # spend
           d0=0.0, dL=0.6, dA=0.3, dU=0.25, dY=0.3, sL=1.0)                    # next month's engagement


def nbr_sum(x):
    """Sum over the two ring neighbours i-1 and i+1 (last axis = unit)."""
    return np.roll(x, 1, -1) + np.roll(x, -1, -1)


def simulate(R, N, rng, p=PAR):
    """R independent ring networks of N customers observed for three waves. Arrays are (R, wave, unit)."""
    zeta = rng.standard_normal((R, N))
    L, A, U, Y = (np.empty((R, WAVES, N)) for _ in range(4))
    L[:, 0] = p["l0"] + p["l1"] * zeta + p["l2"] * nbr_sum(zeta) / 2 + p["sL0"] * rng.standard_normal((R, N))
    A_prev, Y_prev = np.zeros((R, N)), np.zeros((R, N))
    for t in range(WAVES):
        prob = expit(p["g0"][t] + p["gL"] * L[:, t] + p["gA"] * A_prev + p["gY"] * Y_prev)
        A[:, t] = rng.random((R, N)) < prob
        U[:, t] = nbr_sum(A[:, t])
        Y[:, t] = (p["b0"][t] + p["bL"] * L[:, t] + p["bA"] * A[:, t] + p["bU"] * U[:, t] + p["bAU"] * A[:, t] * U[:, t]
                   + p["bY"] * Y_prev + p["sY"] * rng.standard_normal((R, N)))
        if t < WAVES - 1:
            L[:, t + 1] = (p["d0"] + p["dL"] * L[:, t] + p["dA"] * A[:, t] + p["dU"] * U[:, t] + p["dY"] * Y[:, t]
                           + p["sL"] * rng.standard_normal((R, N)))
        A_prev, Y_prev = A[:, t], Y[:, t]
    return {"L": L, "A": A, "U": U, "Y": Y}


def truth_closed(abar, alpha, p=PAR):
    """Exact Psi(abar, alpha): every equation is linear, so expectations follow the same recursion."""
    EL, EY_prev = p["l0"], 0.0
    for t in range(WAVES):
        a, eu = abar[t], 2 * alpha  # E[U] = 2 alpha when both friends are offered with probability alpha
        EY = p["b0"][t] + p["bL"] * EL + p["bA"] * a + p["bU"] * eu + p["bAU"] * a * eu + p["bY"] * EY_prev
        EL = p["d0"] + p["dL"] * EL + p["dA"] * a + p["dU"] * eu + p["dY"] * EY
        EY_prev = EY
    return EY


def truth_monte_carlo(abar, alpha, R, N, rng, p=PAR):
    """Simulate the intervention on whole rings: even units follow abar, odd units are offered with prob. alpha.
    Every even unit's two friends are odd, so each even unit sees exactly the mixed intervention."""
    zeta = rng.standard_normal((R, N))
    L = p["l0"] + p["l1"] * zeta + p["l2"] * nbr_sum(zeta) / 2 + p["sL0"] * rng.standard_normal((R, N))
    focal = (np.arange(N) % 2 == 0)
    Y_prev = np.zeros((R, N))
    for t in range(WAVES):
        A = np.where(focal, float(abar[t]), (rng.random((R, N)) < alpha).astype(float))
        U = nbr_sum(A)
        Y = (p["b0"][t] + p["bL"] * L + p["bA"] * A + p["bU"] * U + p["bAU"] * A * U + p["bY"] * Y_prev
             + p["sY"] * rng.standard_normal((R, N)))
        L = p["d0"] + p["dL"] * L + p["dA"] * A + p["dU"] * U + p["dY"] * Y + p["sL"] * rng.standard_normal((R, N))
        Y_prev = Y
    return Y[:, focal].mean(), Y[:, focal].std() / np.sqrt(focal.sum() * R)


TARGETS = {"stay on, 55% roll-out": ((1, 1, 1), 0.55), "never offered, 55% roll-out": ((0, 0, 0), 0.55),
           "stay on, 30% roll-out": ((1, 1, 1), 0.30)}
CONTRAST = np.array([[1.0, -1.0, 0.0], [1.0, 0.0, -1.0]])  # rows: DE, IE
PSI_TRUE = np.array([truth_closed(ab, al) for ab, al in TARGETS.values()])
DE_TRUE, IE_TRUE = CONTRAST @ PSI_TRUE
rng_truth = np.random.default_rng(RANDOM_SEED + 1)
for (name, (ab, al)), psi in zip(TARGETS.items(), PSI_TRUE):
    mc, se = truth_monte_carlo(ab, al, R=1000, N=240, rng=rng_truth)
    print(f"Psi({ab}, {al:.2f})  {name:28s} exact {psi:.4f}   Monte Carlo {mc:.4f} (MC se {se:.4f})")
print(f"\ndirect effect DE = {DE_TRUE:.3f}; spillover effect IE = {IE_TRUE:.3f}")

# %% [markdown]
# The exact recursion gives $\Psi((1,1,1), 0.55) = 5.388$, the value Li & Liu report (5.387 to 5.388
# across their network sizes), and the whole-ring simulation over 120,000 focal customers per policy
# lands within two Monte Carlo standard errors of each exact value. A customer kept on the offer at a
# 55% roll-out spends **5.39** (tens of dollars above baseline) in month 3; never offered, **2.08**; kept on
# at a 30% roll-out, **4.03**. So the direct effect is **3.31** and the spillover effect of widening the
# roll-out from 30% to 55% is **1.35**, about 40% as large as the direct effect. That is the number the
# expansion case needs, and it is the number we will try to recover from one pilot.
#
# The pilot city has 240 customers on the ring. We draw one network and look at it the way an analyst
# would before modelling anything.

# %%
N = 240
d_one = simulate(1, N, rng)
obs = {k: v[0] for k, v in d_one.items()}  # (wave, unit) for the one network we analyse
print("share offered by month:", obs["A"].mean(axis=1).round(3))
print("mean spend by month:   ", obs["Y"].mean(axis=1).round(2))
print(f"customers on the offer all three months: {int(obs['A'].all(axis=0).sum())}; "
      f"never offered: {int((obs['A'] == 0).all(axis=0).sum())}")
cells = pd.DataFrame({"wave": np.repeat(np.arange(1, 4), N), "own": obs["A"].ravel().astype(int),
                      "friends": obs["U"].ravel().astype(int), "spend": obs["Y"].ravel()})
print("\nmean spend by month, own offer (rows) and friends offered (columns):")
print(cells.pivot_table(index=["wave", "own"], columns="friends", values="spend", aggfunc="mean").round(2).to_string())

# %%
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.1, 1.3]})
ax = axs[0]
idx = np.arange(30)
for t in range(WAVES):
    yv = 2 - t
    ax.plot(idx, np.full(idx.size, yv), color=LIGHT, lw=1, zorder=0)
    on = obs["A"][t, idx] == 1
    ax.scatter(idx[on], np.full(on.sum(), yv), s=55, color=BLUE, zorder=2)
    ax.scatter(idx[~on], np.full((~on).sum(), yv), s=55, facecolor="white", edgecolor=MUTED, zorder=2)
    ax.text(-1.2, yv, f"month {t + 1}", ha="right", va="center", fontsize=9)
ax.add_patch(plt.Rectangle((10.55, -0.45), 2.9, 2.9, fill=False, ec=ORANGE, lw=1.5))
ax.text(12, -0.75, "customer 12 and its two friends", ha="center", fontsize=8, color=ORANGE)
ax.set_xlim(-6, 30)
ax.set_ylim(-1.0, 2.6)
ax.axis("off")
ax.set_title("30 of the 240 customers on the ring (filled = offered)")
ax = axs[1]
for a_, col in [(0, MUTED), (1, BLUE)]:
    for t, mk in zip(range(3), ["o", "s", "^"]):
        sub = cells[(cells.own == a_) & (cells.wave == t + 1)].groupby("friends")["spend"].mean()
        ax.plot(sub.index + (t - 1) * 0.06, sub.values, marker=mk, color=col, lw=1,
                label=f"{'offered' if a_ else 'not offered'}, month {t + 1}")
ax.set_xticks([0, 1, 2])
ax.set_xlabel("friends offered that month (U)")
ax.set_ylabel("mean spend that month")
ax.legend(fontsize=8, ncol=2)
ax.set_title("Observed spend by own offer and friends' offers");

# %% [markdown]
# Half the customers were offered in month 1 and close to two thirds by month 3, because the offer raises
# spend and engagement and the CRM team targets both. Only 50 of the 240 customers held the offer in all
# three months and 24 never did; those are the customers whose own path matches the two policies we care
# about, and they will matter a great deal in part C. The raw cell means already show the shape of the
# problem. Spend rises with the number of friends offered, more steeply for customers who hold the offer
# themselves, and everything drifts upward month by month. None of these gaps is an effect: a customer
# with two offered friends tends to be more engaged, because engagement is mildly shared between friends
# and the friends' offers last month raised this month's engagement. The comparison has to condition on
# history and then put the history back together under the policy, which is what the g-formula does.

# %% [markdown]
# ## B · A Bayesian g-formula in PyMC
#
# ### The model
#
# The parametric g-formula needs a model for every variable that the policy does not set: baseline
# engagement, spend in each month, and engagement in the next month. The offers are set by the policy,
# so the model of how the CRM team targeted them is not needed for the g-formula at all. We include it
# anyway, as one more likelihood term, because it makes a point that matters later: the joint
# likelihood factorises into four independent blocks,
#
# $$p(L_0)\,\prod_t p(A_t \mid L_t, A_{t-1}, Y_{t-1})\, p(Y_t \mid L_t, A_t, U_t, Y_{t-1})\, p(L_{t+1} \mid L_t, A_t, U_t, Y_t),$$
#
# and with independent priors the posterior factorises the same way. The treatment block's parameters are
# a posteriori independent of the others and appear in no formula for $\Psi$. However carefully we model
# the CRM team, the g-formula's answer cannot use it, which is why the model-based answer carries the
# whole risk of the outcome and covariate models.
#
# The blocks are a Normal for baseline engagement, a pooled logistic regression for the offer with a
# separate intercept per month, a linear Gaussian regression for spend with own offer, friends offered
# and their product, and a linear Gaussian regression for next month's engagement. These are the true
# functional forms; part E removes the neighbour terms to see what a wrong model does. Priors are
# $N(0, 2)$ on intercepts, $N(0, 1)$ on slopes and $\mathrm{HalfNormal}(2)$ on noise scales.

# %%
def lagged(A, Y):
    """A_{t-1} and Y_{t-1}, with A_{-1} = Y_{-1} = 0 (last axis = unit, second to last = wave)."""
    pad = np.zeros_like(A[..., :1, :])
    return np.concatenate([pad, A[..., :-1, :]], -2), np.concatenate([pad, Y[..., :-1, :]], -2)


def gformula_model(d, neighbours=True):
    """Joint model of the observed months: baseline engagement, targeting, spend and next month's engagement."""
    L, A, U, Y = d["L"], d["A"].astype(int), d["U"], d["Y"]
    A_prev, Y_prev = lagged(d["A"], Y)
    coords = {"wave": [1, 2, 3], "wave_next": [2, 3], "unit": np.arange(L.shape[1])}
    with pm.Model(coords=coords) as m:
        mu0 = pm.Normal("mu0", 0.0, 2.0)
        s0 = pm.HalfNormal("s0", 2.0)
        pm.Normal("L0", mu0, s0, observed=L[0], dims="unit")
        # who gets the offer (the CRM team's targeting rule)
        g0 = pm.Normal("g0", 0.0, 1.5, dims="wave")
        gL, gA, gY = (pm.Normal(k, 0.0, 1.0) for k in ("gL", "gA", "gY"))
        pm.Bernoulli("A", logit_p=g0[:, None] + gL * L + gA * A_prev + gY * Y_prev, observed=A, dims=("wave", "unit"))
        # monthly spend
        b0 = pm.Normal("b0", 0.0, 2.0, dims="wave")
        bL, bA, bY = (pm.Normal(k, 0.0, 1.0) for k in ("bL", "bA", "bY"))
        mu_y = b0[:, None] + bL * L + bA * A + bY * Y_prev
        if neighbours:
            bU, bAU = pm.Normal("bU", 0.0, 1.0), pm.Normal("bAU", 0.0, 1.0)
            mu_y = mu_y + bU * U + bAU * A * U
        pm.Normal("Y", mu_y, pm.HalfNormal("sY", 2.0), observed=Y, dims=("wave", "unit"))
        # next month's engagement
        d0 = pm.Normal("d0", 0.0, 2.0)
        dL, dA, dY = (pm.Normal(k, 0.0, 1.0) for k in ("dL", "dA", "dY"))
        mu_l = d0 + dL * L[:-1] + dA * A[:-1] + dY * Y[:-1]
        if neighbours:
            mu_l = mu_l + pm.Normal("dU", 0.0, 1.0) * U[:-1]
        pm.Normal("L_next", mu_l, pm.HalfNormal("sL", 2.0), observed=L[1:], dims=("wave_next", "unit"))
    return m


PARAMS = ["mu0", "s0", "g0", "gL", "gA", "gY", "b0", "bL", "bA", "bU", "bAU", "bY", "sY", "d0", "dL", "dA", "dU", "dY", "sL"]
model = gformula_model(obs)
n_par = sum(int(np.prod(model.initial_point()[v.name].shape)) or 1 for v in model.value_vars)
print(f"{n_par} parameters; {N} + {WAVES * N} + {WAVES * N} + {(WAVES - 1) * N} observed values (L0, offers, spend, next engagement)")

# %% [markdown]
# ### From a posterior draw to a policy answer
#
# For one parameter draw $\theta$, the g-formula answer is the mean month-3 spend of customers simulated
# forward under the policy: draw $L_0$ from its model, then for each month set the customer's own offer to
# $a_t$, draw the two friends' offers as Bernoulli($\alpha$) coins, draw spend and next month's engagement
# from their models. Simulating the whole ring once per focal customer would be wasteful, and the model
# says it is unnecessary. Under the fitted model a customer's path depends on the rest of the network only
# through the friends' offers, and the policy draws those as independent coins whatever else happens. So
# one pass in which every simulated customer gets its own private pair of coins gives exactly the
# per-customer answer, which is the localisation idea of the paper applied to the model. We simulate 4,000
# customers per draw, with common random numbers across the three policies so that the contrasts DE and IE
# are not swamped by simulation noise.
#
# Because this particular model is linear, there is also an exact route with no simulation: push the
# means through the recursion, as we did for the truth. We compute both. Agreement checks the simulation
# code; the simulation is the general tool, and it is what we would need if spend entered on a log scale
# or the offer interacted with engagement.

# %%
def draws_of(group, names, every=1):
    """Flatten (chain, draw, ...) posterior or prior arrays into (S, ...) NumPy arrays."""
    out = {}
    for k in names:
        if k in group:
            v = group[k].values
            out[k] = v[:, ::every].reshape(-1, *v.shape[2:])
    return out


def g_formula_sim(th, abar, alpha, K=4000, seed=0):
    """Forward-simulate K customers per parameter draw under the mixed intervention (abar, alpha).

    Under the fitted model a customer's path depends on the rest of the network only through the two
    friends' offers, which the intervention draws as Bernoulli(alpha) whatever else happens. So one pass in
    which every simulated customer gets its own pair of friends' offers equals N separate network runs.
    The same seed gives common random numbers across interventions (draws of noise and friends' coins).
    """
    r = np.random.default_rng(seed)
    S = th["mu0"].shape[0]
    col = lambda k: th.get(k, np.zeros(S))[:, None]
    L = col("mu0") + col("s0") * r.standard_normal((S, K))
    Y_prev = np.zeros((S, K))
    for t in range(WAVES):
        U = (r.random((S, K)) < alpha).astype(float) + (r.random((S, K)) < alpha)
        a = float(abar[t])
        Y = (th["b0"][:, t, None] + col("bL") * L + col("bA") * a + col("bU") * U + col("bAU") * a * U
             + col("bY") * Y_prev + col("sY") * r.standard_normal((S, K)))
        L = col("d0") + col("dL") * L + col("dA") * a + col("dU") * U + col("dY") * Y + col("sL") * r.standard_normal((S, K))
        Y_prev = Y
    return Y.mean(axis=1)


def g_formula_mean(th, abar, alpha):
    """The same g-formula without simulation: the model is linear, so means follow the recursion exactly."""
    S = th["mu0"].shape[0]
    col = lambda k: th.get(k, np.zeros(S))
    EL, EY_prev = col("mu0"), 0.0
    for t in range(WAVES):
        a, eu = float(abar[t]), 2 * alpha
        EY = th["b0"][:, t] + col("bL") * EL + col("bA") * a + col("bU") * eu + col("bAU") * a * eu + col("bY") * EY_prev
        EL = col("d0") + col("dL") * EL + col("dA") * a + col("dU") * eu + col("dY") * EY
        EY_prev = EY
    return EY


def effects(th, sim=True, **kw):
    """Psi for the three targets, then DE and IE, as an (S, 5) array."""
    psi = np.stack([g_formula_sim(th, ab, al, **kw) if sim else g_formula_mean(th, ab, al) for ab, al in TARGETS.values()], -1)
    return np.concatenate([psi, psi @ CONTRAST.T], -1)


COLS5 = ["Psi(1,1,1; .55)", "Psi(0,0,0; .55)", "Psi(1,1,1; .30)", "DE", "IE"]
TRUE5 = np.concatenate([PSI_TRUE, [DE_TRUE, IE_TRUE]])

# %% [markdown]
# ### Prior predictive check
#
# The priors are weak on purpose, and the check is whether they are weak in a sensible way for the
# quantities we report. We draw 1,000 parameter sets from the prior and push each through the same
# forward simulation.

# %%
with model:
    prior = pm.sample_prior_predictive(draws=1000, random_seed=RANDOM_SEED)
th_prior = draws_of(prior.prior, PARAMS)
eff_prior = effects(th_prior, K=2000, seed=1)
q = np.quantile(eff_prior, [0.05, 0.5, 0.95], axis=0)
print("prior 90% intervals of the estimands (median in the middle):")
print(pd.DataFrame(q.T, index=COLS5, columns=["5%", "50%", "95%"]).round(1).to_string())

# %% [markdown]
# The prior allows month-3 spend anywhere from about $-19$ to $+24$, a direct effect from $-9$ to $+7$
# and a spillover from $-4$ to $+4$, all centred on zero. That is far wider than any CRM lead would
# believe (a spillover of 4 would be three times the true value), but it is symmetric and rules nothing
# out, so the answer will come from 2,160 data points rather than from us. The prior has no opinion on
# the sign of the spillover, which is the right stance for a quantity whose existence is in dispute.
#
# ### Fit and diagnostics
#
# We sample with nutpie, PyMC's default here, four chains of 1,000 draws after 400 tuning steps.

# %%
t0 = time.time()
with model:
    idata = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
print(f"sampled in {time.time() - t0:.1f} s; tuning steps {idata.posterior.attrs.get('tuning_steps')}; "
      f"divergences {int(idata.sample_stats['diverging'].sum())}")
TRUE_PAR = {"mu0": 0.0, "s0": np.sqrt(0.49 + 0.04 / 2 + 1.0), "gL": 0.2, "gA": 0.1, "gY": 0.05, "bL": 0.7, "bA": 0.8,
            "bU": 0.6, "bAU": 0.5, "bY": 0.4, "sY": 1.0, "d0": 0.0, "dL": 0.6, "dA": 0.3, "dU": 0.25, "dY": 0.3, "sL": 1.0}
summ = pd.concat([az.summary(idata, var_names=[k], round_to=3) for k in PARAMS])
summ.insert(0, "truth", [TRUE_PAR.get(k.split("[")[0], np.nan) if "[" not in k else
                         {"g0": 0.0, "b0": PAR["b0"][int(k[-2]) - 1]}[k.split("[")[0]] for k in summ.index])
print(summ[["truth", "mean", "sd", "eti89_lb", "eti89_ub", "r_hat", "ess_bulk"]].to_string())

# %% [markdown]
# No divergences, $\hat R$ at most about 1.01 and a bulk ESS of at least about 550 for every parameter; the
# lowest ESS belongs to the spend intercepts and the offer, friends and interaction slopes, which trade
# off against each other because those regressors are correlated. The spend block is recovered well: the
# friends slope (truth 0.6) and the interaction (0.5) both sit within their 89% intervals, and so does the
# own-offer slope at 0.65 against a true 0.8 (interval 0.42 to 0.88). The baseline mean $\mu_0$ comes out at about $-0.11$ against
# a true 0: these 240 customers happen to start a little less engaged than the population, and that will
# pull every $\Psi$ level down a little while leaving the contrasts alone. The targeting block is the
# noisiest (the engagement slope of the offer model is about half its true value, 0.11 against 0.2, with
# an interval reaching almost to zero), which costs the g-formula nothing, as the factorisation said.
#
# ### Posterior predictive check
#
# The g-formula only works if the spend model reproduces how spend varies with own and friends' offers,
# because those are exactly the conditional means the policy recombines. So we check the cell means: for
# each month, own offer and number of friends offered, the observed mean spend against the posterior
# predictive distribution of the same mean (spend replicated given the observed engagement and offers).

# %%
with model:
    ppc = pm.sample_posterior_predictive(idata, var_names=["Y"], random_seed=RANDOM_SEED, progressbar=False)
y_rep = ppc.posterior_predictive["Y"].values.reshape(-1, WAVES, N)
fig, ax = plt.subplots(figsize=(11, 3.8))
x_ = 0
ticks, labels = [], []
n_out = 0
for t in range(WAVES):
    for a_ in (0, 1):
        for u_ in (0, 1, 2):
            sel = (obs["A"][t] == a_) & (obs["U"][t] == u_)
            rep = y_rep[:, t, sel].mean(axis=1)
            lo, hi = np.quantile(rep, [0.03, 0.97])
            n_out += not (lo <= obs["Y"][t, sel].mean() <= hi)
            ax.plot([x_, x_], [lo, hi], color=BLUE if a_ else MUTED, lw=4, alpha=0.5)
            ax.scatter(x_, obs["Y"][t, sel].mean(), color=INK, s=14, zorder=3)
            ticks.append(x_)
            labels.append(f"{'on' if a_ else 'off'} {u_}\nn={sel.sum()}")
            x_ += 1
    ax.axvline(x_ - 0.5, color=LIGHT, lw=0.8)
    ax.text(x_ - 0.7, 0.03, f"month {t + 1}", fontsize=9, color=MUTED, ha="right", transform=ax.get_xaxis_transform())
ax.set_xticks(ticks, labels, fontsize=7)
ax.set_ylabel("mean spend in the cell")
ax.set_title("Posterior predictive check: cell means by own offer (on/off) and friends offered (0-2); bars 94%, dots observed");
print(f"cells whose observed mean lies outside the 94% predictive interval: {n_out} of {len(ticks)}")

# %% [markdown]
# Every one of the 18 observed cell means lies inside its 94% predictive interval, including the thin
# cells (six customers off the offer with no offered friends in month 2, eleven in month 3). The fan-out
# with friends offered, steeper for customers who hold the offer, is reproduced month by month. A check
# like this cannot prove the model right; it can catch a model that misses the interaction, and this
# one does not.
#
# ### The policy answers

# %%
th_post = draws_of(idata.posterior, PARAMS, every=4)  # 1,000 of the 4,000 draws
t0 = time.time()
eff_post = effects(th_post, K=4000, seed=2)
eff_exact = effects(th_post, sim=False)
print(f"forward simulation of 3 policies x 1,000 draws x 4,000 customers: {time.time() - t0:.1f} s")
tab = pd.DataFrame({"truth": TRUE5, "posterior mean": eff_post.mean(0), "sd": eff_post.std(0),
                    "2.5%": np.quantile(eff_post, 0.025, 0), "97.5%": np.quantile(eff_post, 0.975, 0),
                    "mean, exact recursion": eff_exact.mean(0), "sd, exact recursion": eff_exact.std(0)}, index=COLS5)
print(tab.round(3).to_string())

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
for ax, j, title in zip(axs, [0, 3, 4], ["stay on, 55% roll-out", "direct effect DE", "spillover effect IE"]):
    ax.hist(eff_post[:, j], bins=40, color=BLUE, alpha=0.7)
    ax.axvline(TRUE5[j], color=INK, ls="--", label="truth")
    ax.set_title(title)
    ax.set_yticks([])
axs[0].legend()
fig.suptitle("Bayesian g-formula on one network of 240 customers (posterior draws, forward simulation)");

# %% [markdown]
# The posterior puts the direct effect at **3.31** with a 95% interval of about 2.9 to 3.8 (truth 3.31),
# and the spillover at **1.39**, interval about 1.2 to 1.6 (truth 1.35). The spillover is pinned down to
# within about two tenths of a unit of spend: on this network, with the right model, a 25-point wider
# roll-out raises the month-3 spend of a customer kept on the offer by between twelve and sixteen dollars.
# The level $\Psi((1,1,1), 0.55)$ comes out at 5.15 against a true 5.39, in the upper tail of the
# posterior but inside the 95% interval (4.80 to 5.50); that is the low baseline engagement of this sample at work, and it
# cancels in both contrasts. Simulation and exact recursion agree to within 0.001 in means, and the
# simulation adds at most about 2.5% to the posterior standard deviations, so 4,000 customers per draw
# was enough. The posterior used 2,160 numbers and under ten seconds of sampling. It also assumed that we
# wrote down the right model, which is the assumption the next part removes.

# %% [markdown]
# ## C · Localized g-computation and AIPW
#
# ### Exposure states and local histories
#
# Li & Liu replace the network with two local summaries per customer and month. The **exposure state**
# $S_{t,i} = (A_{t,i}, U_{t,i})$ takes six values: own offer on or off, and 0, 1 or 2 friends offered. The
# **working history** $H_{t,i}$ is what was known just before the month's offers within the closed
# neighbourhood: this month's engagement and last month's offer and spend, for the customer and both
# friends. Two laws on the exposure state carry the whole method. The **observed exposure law**
# $\pi_{t,i}(s \mid h) = \Pr(S_{t,i} = s \mid H_{t,i} = h)$ is what the CRM team's targeting produced.
# Because offers are independent across customers given their own histories,
#
# $$\pi_{t,i}(a, u \mid h) = p_{t,i}^{a}(1-p_{t,i})^{1-a}\sum_{|J| = u}\ \prod_{j \in J} p_{t,j}\prod_{j \notin J}(1 - p_{t,j}),$$
#
# where $p_{t,j}$ is customer $j$'s offer probability and $J$ runs over subsets of the two friends. The
# **target law** $q_{t,i}(a, u \mid h) = \mathbb 1\{a = a_t\}\,\binom{2}{u}\alpha^u(1-\alpha)^{2-u}$ is what
# the policy would produce. The cumulative weight
#
# $$\bar W_{t,i} = \prod_{u=0}^{t} \frac{q_{u,i}(S_{u,i} \mid H_{u,i})}{\pi_{u,i}(S_{u,i} \mid H_{u,i})}$$
#
# is zero for any customer whose own offers left the policy's path by month $t$, and otherwise measures
# how much more likely the policy would have made the friends' offers that the customer actually saw.
#
# ### Backward recursion and the correction
#
# **Localized g-computation** is iterated regression, run backwards. Start from $R_{3,i} = Y_{2,i}$. For
# $t = 2, 1, 0$: regress $R_{t+1,i}$ on the history and exposure state, $m_t(h, s) = E[R_{t+1} \mid H_t = h,
# S_t = s]$, pooled over customers; average the fitted regression over the target law,
# $Q_{t,i} = \sum_s m_t(H_{t,i}, s)\,q_{t,i}(s \mid H_{t,i})$; and set $R_{t,i} = Q_{t,i}$. The estimate is the
# mean of $R_{0,i}$. With the paper's correct working model, $m_t$ is linear in $(1, L_t, Y_{t-1}, a, u, au)$,
# and averaging over $q$ amounts to setting $a = a_t$ and $u = 2\alpha$. This is a frequentist cousin of
# part B: it regresses each month's value of the future on the present instead of modelling every
# variable, but it trusts the outcome regressions just as completely.
#
# **Localized AIPW** adds the weighted residuals of every regression:
#
# $$\varphi_i = R_{0,i} + \sum_{t=0}^{2} \bar W_{t,i}\,\big(R_{t+1,i} - m_t(H_{t,i}, S_{t,i})\big),\qquad \hat\Psi_{\mathrm{AIPW}} = \frac1N\sum_i \varphi_i .$$
#
# If the regressions are right, the residuals average to zero whatever the weights. If the regressions are
# wrong but the exposure law is right, the weighted residuals repair them, because the weights turn the
# observed exposure law into the target law. That is the double robustness of their Theorem 4.1.
#
# ### A graph sandwich
#
# Customers who share a friend share that friend's offer, and friends' engagement is correlated, so the
# $\varphi_i$ are not independent. The paper's variance sums cross-products over pairs within graph
# distance two, $D(i) = \{j : d(i, j) \le 2\}$, which on the ring is five customers:
#
# $$\hat\sigma^2 = \frac1N\sum_i\sum_{j \in D(i)} \hat\xi_i\hat\xi_j,\qquad \hat\xi_i = \varphi_i - \hat\Psi,\qquad \widehat{\mathrm{se}} = \sqrt{\hat\sigma^2/N}.$$
#
# For DE and IE we stack the three policies' contributions into vectors, form the matrix version
# $\hat\Sigma = N^{-1}\sum_i\sum_{j\in D(i)}\hat\xi_i\hat\xi_j^\top$, and use the contrast matrix
# $C = \begin{pmatrix}1 & -1 & 0\\ 1 & 0 & -1\end{pmatrix}$, so that $\mathrm{Var} = C\hat\Sigma C^\top/N$. The
# naive alternative treats the $\varphi_i$ as independent (distance zero).
#
# ### Four scenarios
#
# The paper grades the estimator in four scenarios. **E1**: both working models correct. **E2**: correct
# outcome model, wrong treatment model (the offer regression keeps the month indicators and engagement
# but drops last month's offer and spend). **E3**: wrong outcome model, $(1, L_t, Y_{t-1})$ only, which
# ignores both the customer's own offer and the friends', so every g-computation contrast is exactly zero;
# correct treatment model. **E4**: both wrong. There is no cross-fitting, as in the paper. Everything is
# written for a batch of networks at once, which part D will need; here the batch has one network.

# %%
def ols(X, y):
    """Batched least squares: X (R, n, k), y (R, n) -> (R, k)."""
    return np.linalg.solve(np.einsum("rnk,rnl->rkl", X, X), np.einsum("rnk,rn->rk", X, y)[..., None])[..., 0]


def logistic(X, y, iters=30):
    """Batched logistic regression by Newton-Raphson (IRLS)."""
    b = np.zeros((X.shape[0], X.shape[2]))
    for _ in range(iters):
        p = expit(np.einsum("rnk,rk->rn", X, b))
        H = np.einsum("rnk,rn,rnl->rkl", X, p * (1 - p), X)
        step = np.linalg.solve(H, np.einsum("rnk,rn->rk", X, y - p)[..., None])[..., 0]
        b = b + step
        if np.abs(step).max() < 1e-10:
            break
    return b


def propensity(d, correct=True):
    """Pooled logistic model of the offer: month indicators + L_t (+ A_{t-1}, Y_{t-1} when correct)."""
    R, T_, n = d["A"].shape
    A_prev, Y_prev = lagged(d["A"], d["Y"])
    cols = [np.broadcast_to((np.arange(T_) == t)[None, :, None], (R, T_, n)).astype(float) for t in range(T_)] + [d["L"]]
    if correct:
        cols += [A_prev, Y_prev]
    X = np.stack(cols, -1).reshape(R, T_ * n, -1)
    return expit(np.einsum("rnk,rk->rn", X, logistic(X, d["A"].reshape(R, -1)))).reshape(R, T_, n)


def exposure_law(p):
    """pi(a, u | H): own offer times the number of the two friends offered, (..., unit, 2, 3)."""
    pl, pr = np.roll(p, 1, -1), np.roll(p, -1, -1)
    p_u = np.stack([(1 - pl) * (1 - pr), pl * (1 - pr) + (1 - pl) * pr, pl * pr], -1)
    p_a = np.stack([1 - p, p], -1)
    return p_a[..., :, None] * p_u[..., None, :]


def binom2(alpha):
    return np.array([(1 - alpha) ** 2, 2 * alpha * (1 - alpha), alpha ** 2])


def outcome_features(L, Y_prev, a, u, t, kind):
    """Working outcome model at month t: 'correct' (1, L, Y_prev, a, u, a u), 'sutva' (1, L, Y_prev, a),
    'wrong' (1, L, Y_prev). Y_prev is identically 0 at t = 0, so it is left out there."""
    cols = [np.ones_like(L), L] + ([Y_prev] if t > 0 else [])
    cols += {"correct": [a, u, a * u], "sutva": [a], "wrong": []}[kind]
    return np.stack(cols, -1)


def localized_dr(d, pi, abar, alpha, kind="correct", eps=0.0):
    """Localized g-computation and AIPW for Psi(abar, alpha) on R networks at once.

    Returns the g-computation estimate (R,), the AIPW contributions phi (R, N) and the weights Wbar (R, T, N).
    """
    R, T_, n = d["A"].shape
    _, Y_prev = lagged(d["A"], d["Y"])
    q_u = binom2(alpha)
    if eps > 0:  # truncation: pi_eps = max(pi, eps), renormalised over the six exposure states
        pi = np.maximum(pi, eps)
        pi = pi / pi.sum(axis=(-2, -1), keepdims=True)
    a_obs, u_obs = d["A"].astype(int), d["U"].astype(int)
    pi_obs = np.take_along_axis(pi.reshape(R, T_, n, 6), (3 * a_obs + u_obs)[..., None], -1)[..., 0]
    q_obs = (a_obs == np.array(abar)[None, :, None]) * q_u[u_obs]
    Wbar = np.cumprod(q_obs / pi_obs, axis=1)
    R_next = d["Y"][:, -1]                    # R_{T+1} = Y_T
    correction = np.zeros((R, n))
    for t in range(T_ - 1, -1, -1):          # backward: t = 2, 1, 0
        X = outcome_features(d["L"][:, t], Y_prev[:, t], d["A"][:, t], d["U"][:, t], t, kind)
        beta = ols(X, R_next)
        m_obs = np.einsum("rnk,rk->rn", X, beta)
        Q = 0.0
        for u in range(3):                    # average m_t over the target law q_t(s | h)
            Xu = outcome_features(d["L"][:, t], Y_prev[:, t], np.full((R, n), float(abar[t])), np.full((R, n), float(u)), t, kind)
            Q = Q + q_u[u] * np.einsum("rnk,rk->rn", Xu, beta)
        correction += Wbar[:, t] * (R_next - m_obs)
        R_next = Q
    return R_next.mean(axis=1), R_next + correction, Wbar


def graph_cov(xi, hops=2):
    """(1/N) sum_i sum_{j within `hops` of i on the ring} xi_i xi_j^T for centred xi (R, N, K)."""
    S = np.einsum("rnk,rnl->rkl", xi, xi)
    for s in range(1, hops + 1):
        M = np.einsum("rnk,rnl->rkl", xi, np.roll(xi, s, 1))
        S = S + M + np.swapaxes(M, 1, 2)
    return S / xi.shape[1]


def analyse(d, pi, kind, eps=0.0):
    """g-computation and AIPW for the three targets, DE and IE, with graph-sandwich and naive standard errors."""
    g, phi = [], []
    for ab, al in TARGETS.values():
        g_, phi_, _ = localized_dr(d, pi, ab, al, kind, eps)
        g.append(g_)
        phi.append(phi_)
    g, phi = np.stack(g, -1), np.stack(phi, -1)          # (R, 3), (R, N, 3)
    n = phi.shape[1]
    est = phi.mean(axis=1)
    xi = phi - est[:, None]

    def se(S):
        V = np.concatenate([np.diagonal(S, axis1=1, axis2=2), np.einsum("ij,rjk,ik->ri", CONTRAST, S, CONTRAST)], 1) / n
        return np.sqrt(np.maximum(V, 0.0))

    full = lambda x: np.concatenate([x, x @ CONTRAST.T], 1)
    return {"gcomp": full(g), "aipw": full(est), "se_graph": se(graph_cov(xi)), "se_iid": se(graph_cov(xi, hops=0))}


SCEN = {"E1": ("correct", True), "E2": ("correct", False), "E3": ("wrong", True), "E4": ("wrong", False)}
pi_hat = {c: exposure_law(propensity(d_one, c)) for c in (True, False)}
res_one = {s: analyse(d_one, pi_hat[pc], kind) for s, (kind, pc) in SCEN.items()}
rows = []
for s, r in res_one.items():
    for j, name in enumerate(COLS5):
        rows.append({"scenario": s, "target": name, "truth": TRUE5[j], "g-comp": r["gcomp"][0, j], "AIPW": r["aipw"][0, j],
                     "graph se": r["se_graph"][0, j], "naive se": r["se_iid"][0, j]})
one = pd.DataFrame(rows).set_index(["scenario", "target"])
print(one.round(3).to_string())

# %% [markdown]
# With both working models right (E1), localized g-computation agrees with the Bayesian posterior means to
# within 0.03: 5.16 for the level, 3.31 for DE, 1.42 for IE. AIPW lands close by for the level (5.18) and
# DE (3.34) but puts the spillover at **1.76** with a graph standard error of 0.35, against 1.42 from
# g-computation and 1.35 in truth. Nothing is wrong: AIPW pays for its insurance with variance, and its
# standard errors are one and a half to three and a half times the posterior standard deviations of part B
# (0.32 against 0.23 for DE, 0.35 against 0.10 for IE). The wrong treatment model of E2 changes AIPW only
# slightly, because the dropped terms (last month's offer and spend) carry small coefficients in the
# targeting rule.
#
# E3 is the scenario that matters for the budget fight. An outcome model that ignores every offer gives
# the same level, 3.89, for all three policies, so g-computation reports a direct effect and a spillover
# of exactly zero. AIPW, with the same useless regressions and the correct exposure model, recovers a
# direct effect of 3.09 and a spillover of 2.15 (standard error 0.57): the right sign, and an interval that
# covers the truth, rebuilt entirely from weighted residuals. With both models wrong (E4) the spillover
# estimate drifts further, to 2.49 with a standard error of 0.70. The graph standard errors differ from
# the naive ones by 5 to 25%, mostly upward and most in E3 and E4; part D asks whether that matters.
#
# ### Who carries the correction
#
# The correction term is a weighted sum over the customers whose own offers followed the policy's path.
# For the "stay on" policies that is the 50 customers on the offer in all three months; for "never
# offered", the 24 who never were. Their weights decide how much information the correction has.

# %%
_, _, W = localized_dr(d_one, pi_hat[True], (1, 1, 1), 0.55)
_, _, W0 = localized_dr(d_one, pi_hat[True], (0, 0, 0), 0.55)
_, _, W3 = localized_dr(d_one, pi_hat[True], (1, 1, 1), 0.30)
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
for Wx, col, lab in [(W, BLUE, "stay on, 55%"), (W0, MUTED, "never offered, 55%"), (W3, ORANGE, "stay on, 30%")]:
    w = Wx[0, -1]
    ess = w.sum() ** 2 / (w ** 2).sum()
    axs[0].hist(np.log10(w[w > 0]), bins=25, color=col, alpha=0.55, label=f"{lab}: {int((w > 0).sum())} non-zero, ESS {ess:.0f}")
    print(f"{lab:20s} non-zero weights {int((w > 0).sum()):3d} of {N}; largest {w.max():6.1f}; mean {w.mean():.2f}; ESS {ess:.1f}")
axs[0].set_xlabel("log10 cumulative weight $\\bar W_{2,i}$ (customers with weight 0 left out)")
axs[0].legend(fontsize=8)
axs[0].set_title("Weights after three months")
ax = axs[1]
for Wx, col, lab in [(W, BLUE, "stay on, 55%"), (W3, ORANGE, "stay on, 30%")]:
    w = Wx[0, -1]
    order = np.argsort(-w)
    ax.plot(np.arange(1, N + 1), np.cumsum(w[order]) / w.sum(), color=col, label=lab)
ax.set_xscale("log")
ax.set_xlabel("customers, largest weight first")
ax.set_ylabel("share of total weight")
ax.legend(fontsize=8)
ax.set_title("How few customers carry the correction");

# %% [markdown]
# For the 55% roll-out the weights of the 50 customers on the offer throughout are fairly even (largest
# about 10, effective sample size 45 of 240). The 30% roll-out is a different story. The CRM team offered
# 50 to 63% of customers, so a friend offered with probability 0.3 is a rarer event under the policy than
# it was in the pilot for customers whose friends were likely targets, and the ratios compound over three
# months: the largest weight is about 100, a single customer carries about a third of the total weight,
# and the effective sample size is **7**. The spillover estimate
# leans on the difference between these two weighted sums, which is why its standard error (0.35) is so
# much larger than the posterior standard deviation of 0.10. The figure below puts every estimate on one
# axis.

# %%
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
labels_f = ["Bayesian g-formula (PyMC)"] + [f"g-comp {s}" for s in SCEN] + [f"AIPW {s}" for s in SCEN]
for ax, j, title in zip(axs, [0, 3, 4], ["stay on, 55% roll-out", "direct effect DE", "spillover effect IE"]):
    lo, hi = np.quantile(eff_post[:, j], [0.025, 0.975])
    ax.plot([lo, hi], [0, 0], color=PURPLE, lw=3)
    ax.scatter(eff_post[:, j].mean(), 0, color=PURPLE, zorder=3)
    for k, s in enumerate(SCEN):
        ax.scatter(res_one[s]["gcomp"][0, j], 1 + k, color=ORANGE, marker="D", zorder=3)
        m_, se_ = res_one[s]["aipw"][0, j], res_one[s]["se_graph"][0, j]
        ax.plot([m_ - 1.96 * se_, m_ + 1.96 * se_], [5 + k, 5 + k], color=BLUE, lw=3)
        ax.scatter(m_, 5 + k, color=BLUE, zorder=3)
    ax.axvline(TRUE5[j], color=INK, ls="--", lw=1)
    ax.set_title(title)
axs[0].set_yticks(range(9), labels_f)
axs[0].invert_yaxis()
fig.suptitle("One network, four working-model scenarios: 95% posterior interval, point g-computation, AIPW $\\pm$ 1.96 graph se (dashed: truth)");

# %% [markdown]
# On one network the picture is the one the theory promises: the model-based answers are tight and right
# when the model is right (top three rows) and confidently wrong when it is not (g-computation E3 and E4,
# at zero for both contrasts), while AIPW intervals are wide and cover the truth in all four scenarios.
# One network is one draw, though. The level panel shows every method a little below the truth, because
# they all see the same 240 slightly disengaged customers; whether the methods are biased, and whether the
# AIPW intervals have the coverage they claim, needs many networks.

# %% [markdown]
# ## D · Four hundred networks
#
# ### A model-based answer we can afford to repeat
#
# Refitting the PyMC model 400 times would take hours of sampling, so for the repeated study we use its
# large-sample twin. With flat priors and Gaussian regressions the posterior of each regression block is
# close to $N(\hat\beta, \hat\sigma^2 (X^\top X)^{-1})$, the baseline mean is close to
# $N(\bar L_0, s_{L_0}^2/N)$, and the exact recursion turns 1,000 coefficient draws into 1,000 draws of
# each estimand. Before trusting it, we compare it with the PyMC posterior on the network we already have.

# %%
def gformula_normal(d, rng, S=1000, neighbours=True):
    """Flat-prior large-sample version of the PyMC g-formula: OLS posteriors pushed through g_formula_mean."""
    R, T_, n = d["A"].shape
    A_prev, Y_prev = lagged(d["A"], d["Y"])

    def post(X, y):
        XtX = np.einsum("rnk,rnl->rkl", X, X)
        b = np.linalg.solve(XtX, np.einsum("rnk,rn->rk", X, y)[..., None])[..., 0]
        s2 = ((y - np.einsum("rnk,rk->rn", X, b)) ** 2).sum(1) / (X.shape[1] - X.shape[2])
        Lc = np.linalg.cholesky(np.linalg.inv(XtX) * s2[:, None, None])
        return b[:, None, :] + np.einsum("rkl,rsl->rsk", Lc, rng.standard_normal((R, S, X.shape[2])))

    tt = [np.broadcast_to((np.arange(T_) == t)[None, :, None], (R, T_, n)).astype(float) for t in range(T_)]
    names_y = ["b0_0", "b0_1", "b0_2", "bL", "bA"] + (["bU", "bAU"] if neighbours else []) + ["bY"]
    cols_y = tt + [d["L"], d["A"]] + ([d["U"], d["A"] * d["U"]] if neighbours else []) + [Y_prev]
    By = post(np.stack(cols_y, -1).reshape(R, T_ * n, -1), d["Y"].reshape(R, -1))
    names_l = ["d0", "dL", "dA"] + (["dU"] if neighbours else []) + ["dY"]
    cols_l = [np.ones_like(d["L"][:, :-1]), d["L"][:, :-1], d["A"][:, :-1]] + ([d["U"][:, :-1]] if neighbours else []) + [d["Y"][:, :-1]]
    Bl = post(np.stack(cols_l, -1).reshape(R, (T_ - 1) * n, -1), d["L"][:, 1:].reshape(R, -1))
    th = {k: By[..., i].ravel() for i, k in enumerate(names_y)} | {k: Bl[..., i].ravel() for i, k in enumerate(names_l)}
    th["b0"] = np.stack([th.pop(f"b0_{t}") for t in range(T_)], -1)
    L0 = d["L"][:, 0]
    th["mu0"] = (L0.mean(1)[:, None] + L0.std(1)[:, None] / np.sqrt(n) * rng.standard_normal((R, S))).ravel()
    return effects(th, sim=False).reshape(R, S, -1)


rng_check = np.random.default_rng(RANDOM_SEED + 2)
eff_norm = gformula_normal(d_one, rng_check)[0]
print("PyMC posterior vs flat-prior normal approximation on the same network (mean, sd):")
print(pd.DataFrame({"PyMC mean": eff_exact.mean(0), "approx mean": eff_norm.mean(0), "PyMC sd": eff_exact.std(0),
                    "approx sd": eff_norm.std(0)}, index=COLS5).round(3).to_string())

# %% [markdown]
# Means agree to within about 0.02 and standard deviations to within about 0.01, so the priors of part B
# were indeed negligible and the shortcut is a fair stand-in for refitting. (The shortcut exists only
# because this model is linear; for a nonlinear model the repeated study would need the full fit.)
#
# ### The study
#
# We simulate 400 rings of 240 customers from the same process, fit both offer models on each, and run
# g-computation and AIPW under the four scenarios, plus a fifth row, **SUTVA**, whose outcome working
# model keeps the customer's own offer but ignores the friends, $(1, L_t, Y_{t-1}, a)$, with the correct
# exposure model. That is the regression an analyst who assumes no interference would write, and it
# returns in part E. A 95% interval over 400 networks has a Monte Carlo standard error of about 0.011 on
# its coverage.

# %%
R_SIM = 400
rng_sim = np.random.default_rng(RANDOM_SEED + 3)
t0 = time.time()
d_sim = simulate(R_SIM, N, rng_sim)
pi_sim = {c: exposure_law(propensity(d_sim, c)) for c in (True, False)}
SCEN_ALL = SCEN | {"SUTVA": ("sutva", True)}
res_sim = {s: analyse(d_sim, pi_sim[pc], kind) for s, (kind, pc) in SCEN_ALL.items()}
bayes_sim = {"correct": gformula_normal(d_sim, rng_sim), "SUTVA": gformula_normal(d_sim, rng_sim, neighbours=False)}
print(f"{R_SIM} networks of {N}: simulated and analysed in {time.time() - t0:.1f} s")


def cover(est, se, truth):
    return (np.abs(est - truth) < 1.96 * se).mean(0)


rows = []
for s, r in res_sim.items():
    for j in (0, 3, 4):
        rows.append({"scenario": s, "target": COLS5[j], "g-comp bias": r["gcomp"][:, j].mean() - TRUE5[j],
                     "g-comp sd": r["gcomp"][:, j].std(), "AIPW bias": r["aipw"][:, j].mean() - TRUE5[j],
                     "AIPW sd": r["aipw"][:, j].std(), "graph se": r["se_graph"][:, j].mean(),
                     "cover (graph)": cover(r["aipw"][:, j], r["se_graph"][:, j], TRUE5[j]),
                     "cover (naive)": cover(r["aipw"][:, j], r["se_iid"][:, j], TRUE5[j])})
sim_tab = pd.DataFrame(rows).set_index(["scenario", "target"])
print(sim_tab.round(3).to_string())
print(f"\nMonte Carlo se of a 95% coverage over {R_SIM} networks: {np.sqrt(0.95 * 0.05 / R_SIM):.3f}")

# %% [markdown]
# The paper's headline holds. In E1 AIPW is unbiased for the level (bias $-0.013$), with a spread of 0.25,
# a mean graph standard error of 0.24 and 93% coverage; Li & Liu report a bias of 0.007, a spread of
# 0.241, a standard error of 0.235 and 94.5% coverage for the same design. In E3 g-computation is off by
# **$-1.34$** for the level (the paper reports $-1.344$ at 60 customers) and by the full truth for both
# contrasts, while AIPW stays within 0.05 of every target, with coverage of 93-99%. E4 shows that double
# robustness is no free lunch when both models are wrong: the direct effect picks up a bias of 0.14, small
# here only because the wrong treatment model is close to the right one.
#
# Two further things are worth seeing. First, the price of the insurance: in E1 the g-computation spread
# is 0.17 for the level and **0.10 for the spillover**, against 0.25 and **0.39** for AIPW, so the doubly
# robust spillover is about four times as variable as the model-based one when the model is right. Second,
# the spillover's standard error runs low: 0.29 on average against an actual spread of 0.39 in E1.
# Coverage still reaches 93%, which points to a spread inflated by a minority of networks with extreme
# weights (the 30% roll-out again) rather than a uniformly wider distribution; we have not checked this
# network by network. In the SUTVA row the same thing goes
# further: AIPW's spillover is unbiased (0.003) but its intervals cover only **84%** of the time. Finally,
# the graph sandwich gives no visible gain over the naive standard error in this design; the two coverages
# differ by at most about two Monte Carlo standard errors, in either direction.
#
# The model-based answer gets the same treatment.

# %%
rows = []
for name, B in bayes_sim.items():
    lo, hi = np.quantile(B, [0.025, 0.975], axis=1)
    for j in (0, 3, 4):
        rows.append({"outcome model": name, "target": COLS5[j], "bias of posterior mean": B[:, :, j].mean(1).mean() - TRUE5[j],
                     "sd of posterior mean": B[:, :, j].mean(1).std(), "mean posterior sd": B[:, :, j].std(1).mean(),
                     "95% coverage": ((lo[:, j] <= TRUE5[j]) & (TRUE5[j] <= hi[:, j])).mean()})
print(pd.DataFrame(rows).set_index(["outcome model", "target"]).round(3).to_string())

# %% [markdown]
# With the correct model the Bayesian g-formula is the best estimator in the study: no bias to two
# decimals, posterior standard deviations that match the spread of the posterior means across networks
# (0.163 against 0.159 for the level, 0.095 against 0.093 for the spillover), and 95% intervals that
# cover 95-96% of the time. With the SUTVA model it is the worst: the spillover posterior is a point mass
# at zero in every one of the 400 networks, so its interval never covers the truth, and even the level's
# interval covers only 81% of the time because the posterior is narrower than the error it is making.

# %%
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
for ax, j, title in zip(axs, [0, 3, 4], ["stay on, 55% roll-out", "direct effect DE", "spillover effect IE"]):
    data, labs, cols = [bayes_sim["correct"][:, :, j].mean(1) - TRUE5[j]], ["Bayes g-formula"], [PURPLE]
    for s in SCEN:
        data += [res_sim[s]["gcomp"][:, j] - TRUE5[j], res_sim[s]["aipw"][:, j] - TRUE5[j]]
        labs += [f"g-comp {s}", f"AIPW {s}"]
        cols += [ORANGE, BLUE]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.6, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    ax.axvline(0, color=INK, ls="--", lw=1)
    ax.set_title(title)
    ax.set_xlabel("estimate minus truth")
axs[0].set_yticks(range(1, len(labs) + 1), labs)
axs[0].invert_yaxis()
fig.suptitle(f"Errors over {R_SIM} simulated networks of {N} customers (boxes: quartiles, whiskers: 1.5 IQR)");

# %% [markdown]
# ### When does the graph sandwich earn its keep?
#
# The graph sandwich exists for networks where contributions of nearby customers are correlated. In the
# paper's design that correlation is weak: baseline engagement correlates about 0.09 between friends and
# not at all between a customer and a friend's friend. We rerun the E1 study with a stronger shared shock,
# $L_0 = \zeta_i + 1.5\,\bar\zeta_i + e$, everything else unchanged, to see whether the distinction ever
# matters. This variant is ours, chosen after the baseline study showed no difference.

# %%
P_HOM = PAR | {"l1": 1.0, "l2": 1.5}
rng_hom = np.random.default_rng(RANDOM_SEED + 4)
d_hom = simulate(R_SIM, N, rng_hom, P_HOM)
TRUE5_HOM = np.array([truth_closed(ab, al, P_HOM) for ab, al in TARGETS.values()])
TRUE5_HOM = np.concatenate([TRUE5_HOM, CONTRAST @ TRUE5_HOM])
r_hom = analyse(d_hom, exposure_law(propensity(d_hom, True)), "correct")
rows = []
for lab, r, tr in [("baseline design", res_sim["E1"], TRUE5), ("strong shared shocks", r_hom, TRUE5_HOM)]:
    for j in (0, 3, 4):
        rows.append({"design": lab, "target": COLS5[j], "AIPW sd": r["aipw"][:, j].std(), "graph se": r["se_graph"][:, j].mean(),
                     "naive se": r["se_iid"][:, j].mean(), "cover (graph)": cover(r["aipw"][:, j], r["se_graph"][:, j], tr[j]),
                     "cover (naive)": cover(r["aipw"][:, j], r["se_iid"][:, j], tr[j])})
print(pd.DataFrame(rows).set_index(["design", "target"]).round(3).to_string())
for lab, dd in [("baseline", d_sim), ("shared shocks", d_hom)]:
    x = dd["L"][:, 0] - dd["L"][:, 0].mean(1, keepdims=True)
    c1 = (x * np.roll(x, 1, 1)).mean() / (x * x).mean()
    c2 = (x * np.roll(x, 2, 1)).mean() / (x * x).mean()
    print(f"{lab:14s}: correlation of baseline engagement with a friend {c1:.2f}, with a friend's friend {c2:.2f}")

# %% [markdown]
# With friends' baseline engagement correlated about 0.47 (0.17 two steps away), the level's AIPW spread
# rises to 0.29; the graph standard error follows it to 0.27 while the naive one stays at 0.25, and
# coverage is 92% against 90.5%. The gap is real but modest, a little over one Monte Carlo standard error,
# and the contrasts barely move, because a shared shock that raises both policies' contributions cancels
# in a difference. On a ring with two friends each, the dependence that the sandwich corrects is short and
# thin; on a graph with hubs and clustered friendships the cross terms multiply, and that is where the
# correction is needed.

# %% [markdown]
# ## E · Where it breaks
#
# ### Failure 1: a model that cannot see friends
#
# Suppose the analyst assumes no interference, the stable unit treatment value assumption (SUTVA), and
# writes the Bayesian model without the friends terms: spend depends on own offer, engagement and last
# month's spend, and engagement on own offer and spend. Everything else is as in part B. Under this model
# the roll-out share $\alpha$ has no route to anyone's spend, so the spillover is zero by construction.
# The question is what the posterior says about that, and what the localized AIPW does with the matching
# working regression $(1, L_t, Y_{t-1}, a)$ and the correct exposure model on the same network.

# %%
model_sutva = gformula_model(obs, neighbours=False)
t0 = time.time()
with model_sutva:
    idata_sutva = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
print(f"sampled in {time.time() - t0:.1f} s; divergences {int(idata_sutva.sample_stats['diverging'].sum())}; "
      f"max r_hat {float(az.rhat(idata_sutva.posterior).to_dataset().to_array().max()):.3f}")
eff_sutva = effects(draws_of(idata_sutva.posterior, PARAMS, every=4), K=4000, seed=2)
res_sutva_one = analyse(d_one, pi_hat[True], "sutva")
tab = pd.DataFrame({"truth": TRUE5, "neighbour-aware mean": eff_post.mean(0),
                    "SUTVA mean": eff_sutva.mean(0), "SUTVA 2.5%": np.quantile(eff_sutva, 0.025, 0),
                    "SUTVA 97.5%": np.quantile(eff_sutva, 0.975, 0),
                    "AIPW, SUTVA outcome model": res_sutva_one["aipw"][0], "graph se": res_sutva_one["se_graph"][0]}, index=COLS5)
print(tab.round(3).to_string())

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, j, title in zip(axs, [3, 4], ["direct effect DE", "spillover effect IE"]):
    bins = np.linspace(min(eff_post[:, j].min(), eff_sutva[:, j].min(), -0.2), max(eff_post[:, j].max(), eff_sutva[:, j].max()) + 0.1, 60)
    ax.hist(eff_post[:, j], bins=bins, color=BLUE, alpha=0.6, label="Bayes, neighbour-aware model")
    ax.hist(eff_sutva[:, j], bins=bins, color=RED, alpha=0.6, label="Bayes, SUTVA model")
    m_, se_ = res_sutva_one["aipw"][0, j], res_sutva_one["se_graph"][0, j]
    ax.errorbar(m_, ax.get_ylim()[1] * 0.5, xerr=1.96 * se_, fmt="o", color=INK, capsize=4, label="AIPW, SUTVA outcome model")
    ax.axvline(TRUE5[j], color=INK, ls="--", lw=1)
    ax.set_title(title)
    ax.set_yticks([])
axs[1].legend(fontsize=8)
fig.suptitle("A model without the neighbour channel: the posterior is sure, the correction is not fooled");

# %% [markdown]
# The SUTVA model samples as cleanly as the right one (no divergences, $\hat R$ at most about 1.01). Its
# spillover posterior is a spike at **exactly zero**, and its two "stay on" policies give the same month-3
# spend, 5.16, whatever the roll-out. Its direct effect is 3.03, interval 2.6 to 3.4, still covering the
# truth on this network; over the 400 networks of part D the same model's direct effect is biased by
# about 0.11 and covers 91% of the time. Nothing in the sampler output warns that the most important
# number in the budget case has been assumed away, and the cell-mean check of part B would show it only to
# someone who thought to split the cells by friends offered. The posterior is certain because the model
# left no room for doubt, which is the general form of this failure: a Bayesian g-formula answers within
# its model, and the interval says nothing about the model.
#
# AIPW with the same blind regressions puts the spillover at **2.40** with a graph standard error of 0.76,
# an interval from about 0.9 to 3.9 that contains the truth. The friends' offers re-enter through the
# exposure weights, which know about them. Over the 400 networks of part D this estimator is unbiased for
# the spillover (0.003) but covers only 84% of the time, while the SUTVA posterior never covers. A
# reasonable reading for the CRM lead is that the doubly robust estimate is the one that can tell a
# no-spillover model is wrong, and the model-based estimate is the one that measures the spillover
# precisely once a model that allows it has been chosen.
#
# ### Failure 2: policies far from the pilot
#
# Double robustness leans on the exposure weights, and the weights need **positivity**: the policy's
# exposure states must be ones the pilot actually produced with reasonable probability. Finance may well
# ask about a 10% roll-out or a 90% one. We trace $\Psi((1,1,1), \alpha)$ over roll-out shares from 5% to
# 95% on our one network, with AIPW, the Bayesian g-formula (exact recursion on the part B posterior) and
# the truth, and record the effective sample size of the month-3 weights.

# %%
ALPHAS = np.round(np.linspace(0.05, 0.95, 19), 2)
psi_true_a = np.array([truth_closed((1, 1, 1), a) for a in ALPHAS])
psi_bayes_a = np.stack([g_formula_mean(th_post, (1, 1, 1), a) for a in ALPHAS], -1)
aipw_a, se_a, ess_a = [], [], []
for a in ALPHAS:
    _, phi, Wx = localized_dr(d_one, pi_hat[True], (1, 1, 1), a)
    est = phi.mean()
    aipw_a.append(est)
    se_a.append(np.sqrt(graph_cov((phi - est)[..., None])[0, 0, 0] / N))
    w = Wx[0, -1]
    ess_a.append(w.sum() ** 2 / (w ** 2).sum())
aipw_a, se_a, ess_a = map(np.array, (aipw_a, se_a, ess_a))
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
ax = axs[0]
ax.fill_between(ALPHAS, *np.quantile(psi_bayes_a, [0.025, 0.975], axis=0), color=PURPLE, alpha=0.25, label="Bayes g-formula 95%")
ax.errorbar(ALPHAS, aipw_a, yerr=1.96 * se_a, fmt="o", color=BLUE, ms=4, capsize=2, label="AIPW $\\pm$ 1.96 graph se")
ax.plot(ALPHAS, psi_true_a, color=INK, ls="--", label="truth")
ax.axvspan(obs["A"].mean(1).min(), obs["A"].mean(1).max(), color=LIGHT, alpha=0.6, label="observed monthly offer rates")
ax.set_xlabel("roll-out share $\\alpha$ for everyone else")
ax.set_ylabel("$\\Psi((1,1,1), \\alpha)$")
ax.legend(fontsize=8)
ax.set_title("Month-3 spend of a customer kept on the offer")
ax = axs[1]
ax.plot(ALPHAS, ess_a, marker="o", color=ORANGE)
ax.set_xlabel("roll-out share $\\alpha$")
ax.set_ylabel("effective sample size of $\\bar W_{2}$")
ax.set_title(f"Effective number of customers behind the correction (of {N})");
print(pd.DataFrame({"alpha": ALPHAS, "truth": psi_true_a, "AIPW": aipw_a, "graph se": se_a, "ESS": ess_a,
                    "Bayes sd": psi_bayes_a.std(0)}).iloc[[0, 1, 5, 10, 11, 15, 17, 18]].round(3).to_string(index=False))

# %% [markdown]
# The effective sample size peaks at about 45 near the pilot's own offer rate and collapses on either side:
# about 7 at a 30% roll-out, under 2 at 5-10%, about 6 at 95%. At $\alpha = 0.05$ AIPW's interval runs from
# below zero to about 6, a statement that month-3 spend is somewhere in the range the business has ever
# seen. The Bayesian band stays narrow everywhere (posterior standard deviation 0.17 to 0.25) and follows
# the truth, because the right linear model extrapolates correctly. That is a property of this simulation,
# in which the model is right by construction; in a real pilot, nobody can check a 5% roll-out against
# data that never contained one, and the narrow band would be an assumption dressed as a measurement.
#
# ### Truncation
#
# The paper offers an optional fix, truncating the fitted exposure law at a floor $\varepsilon$ and
# renormalising, $\hat\pi_\varepsilon(s \mid h) \propto \max\{\hat\pi(s \mid h), \varepsilon\}$. We run it on
# the 400 networks at four roll-out shares, for the correct outcome model and for the SUTVA one, with
# floors of 0.05 and 0.10 (the six exposure states would each get $1/6 \approx 0.17$ under a uniform law).

# %%
rows = []
for a in (0.1, 0.3, 0.55, 0.9):
    tr = truth_closed((1, 1, 1), a)
    for kind in ("correct", "sutva"):
        for eps in (0.0, 0.05, 0.10):
            g, phi, _ = localized_dr(d_sim, pi_sim[True], (1, 1, 1), a, kind, eps)
            est = phi.mean(1)
            se = np.sqrt(graph_cov((phi - est[:, None])[..., None])[:, 0, 0] / N)
            rows.append({"alpha": a, "outcome model": kind, "eps": eps, "g-comp bias": g.mean() - tr, "AIPW bias": est.mean() - tr,
                         "AIPW sd": est.std(), "median se": np.median(se), "coverage": cover(est, se, tr)})
pos = pd.DataFrame(rows).set_index(["alpha", "outcome model", "eps"])
print(pos.round(3).to_string())

# %% [markdown]
# At a 10% roll-out with the correct outcome model, AIPW is unbiased but its spread across networks is 1.29
# while its median standard error is 0.45; coverage holds at about 92% only because most networks are
# fine and a few are wildly off. With the SUTVA regressions the spread is 1.8 and coverage falls to 73%.
# Truncation at 0.10 cuts the spread (1.29 to 0.88, and 1.82 to 1.41) but, with the SUTVA regressions,
# buys it with bias (0.09 to 0.30) and coverage falls further, to 71%. With the correct outcome model
# truncation is nearly free, which is double robustness again: when the regressions are right, any
# weights give an unbiased answer, and truncating them only removes noise. The catch is that truncation
# is safest exactly when it is least needed. At a 90% roll-out it does nothing useful (the spread rises
# slightly), because the extreme weights there come from three months of moderate ratios multiplied
# together, and few single exposure probabilities are small enough for a floor to touch.
#
# Positivity is a design problem more than an estimation problem. The pilot could have randomised part of
# the offer at two or three roll-out shares; the estimators here can only report how little the
# observational pilot says about policies far from its own.

# %% [markdown]
# ## What goes to the finance team
#
# The CRM lead started with one disputed number and can now say what supports it. On the pilot network,
# the model that allows spillover puts it at **1.4** (95% interval about 1.2 to 1.6): widening the roll-out
# from 30% to 55% raises the month-3 spend of a customer kept on the offer by twelve to sixteen dollars,
# against a direct effect of the offer itself of about thirty-three. The doubly robust estimate agrees on
# the sign and the order of magnitude (1.8, standard error 0.35) with far fewer assumptions and far less
# precision. The two together are the honest summary: the model-based number for planning, the doubly
# robust number as the check that the model is not hiding the answer, and a disagreement between them as
# the signal to go back to the model.
#
# The no-interference model deserves a sentence in the memo of its own, because it is the default in most
# measurement stacks. It would have told finance, with a posterior as narrow as anyone could want, that
# the spillover is zero and the expansion is pure cost, and its sampler diagnostics would have looked
# perfect. The same risk applies, in milder form, to any marketing mix or attribution model that treats
# each market or customer as untouched by its neighbours' media.
#
# Finally, the pilot says little about roll-out shares far from the 50-63% that the CRM team actually
# produced. A 10% or 90% scenario can be read off the model, but only the model is speaking there. If
# finance wants those numbers measured rather than assumed, the next pilot should randomise the offer
# share across a few clusters of friends.

# %% [markdown]
# ## Summary
#
# - **The Bayesian g-formula was precise and right when its model was right.** On one network of 240
#   customers PyMC put the direct effect at 3.31 (95% interval about 2.9 to 3.8; truth 3.31) and the
#   spillover at 1.39 (1.2 to 1.6; truth 1.35), with no divergences and every cell mean inside its
#   posterior predictive interval. Over 400 networks its large-sample twin had no bias and 95-96% coverage.
#   *Limit:* the treatment model drops out of the likelihood-based answer, so all of the risk sits in the
#   outcome and covariate models.
# - **Localized AIPW was doubly robust, as Li & Liu prove.** With a useless outcome model (E3)
#   g-computation was off by $-1.34$ for the level and reported zero for both contrasts; AIPW stayed within
#   0.05 of every target with 93-99% coverage. With both models right it matched the paper (bias $-0.013$,
#   spread 0.25, standard error 0.24, coverage 93%). *Limit:* with both models wrong (E4) the direct
#   effect drifted by 0.14.
# - **The insurance costs a factor of four in spread for the spillover.** With correct models the AIPW
#   spillover varied with a standard deviation of 0.39 across networks against 0.10 for g-computation, and
#   its standard error ran low (0.29), carried on the pilot network by an effective sample of about 7
#   customers for the 30% roll-out.
# - **A no-interference model gave a certain zero.** The SUTVA posterior for the spillover was a point mass
#   at zero in every network, while AIPW with the same blind regressions recovered 2.4 (standard error
#   0.76) on the pilot and was unbiased over 400 networks. *Limit:* its intervals covered only 84%.
# - **The graph sandwich mattered little on a ring.** In the paper's design graph and naive standard errors
#   gave the same coverage within Monte Carlo error; with strongly shared shocks (friend correlation 0.47)
#   the graph version covered 92% against 90.5% for the level. *Limit:* one alternative design, chosen
#   by us after the first.
# - **Positivity, not modelling, limits the far roll-outs.** The weights' effective sample size fell from
#   about 45 near the pilot's offer rate to under 2 at 5-10%; at a 10% roll-out AIPW's spread was nearly
#   three times its standard error, and truncation at 0.10 traded spread for bias when the outcome model
#   was wrong (coverage 71%).
#
# ## Try it yourself
#
# 1. **Hubs.** Replace the ring with a graph in which a tenth of customers have ten friends (keep the
#    exposure mapping as own offer plus the *share* of friends offered, binned). Rewrite `exposure_law` as a
#    Poisson-binomial over each customer's friends and `graph_cov` over true graph distance two. How do the
#    effective sample sizes of hub customers compare with everyone else's, and does the graph sandwich now
#    separate from the naive standard error?
# 2. **A nonlinear outcome.** Make spend log-normal, $\log Y = \dots$, so that the exact recursion no longer
#    applies. Fit the PyMC model on the log scale and use `g_formula_sim` for the policies. Does the
#    forward simulation still agree with the truth computed by `truth_monte_carlo` (adapted to the new
#    equation), and which of the localized working models is now "correct"?
# 3. **Cross-fitting.** Split the ring into two halves of 120 consecutive customers, fit the propensity and
#    outcome regressions on one half and evaluate $\varphi_i$ on the other, then swap. Does cross-fitting
#    bring the spillover's standard error closer to its actual spread at a 30% roll-out, and what happens to
#    customers on the boundary between the halves, whose friends sit on both sides?

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
