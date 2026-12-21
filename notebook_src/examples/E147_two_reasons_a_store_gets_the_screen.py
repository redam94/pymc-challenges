# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E147 · Two reasons a store gets the screen: design-robust panel estimators when rollout follows both who a store is and how it just did
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: a grocery chain of **500 stores**, **60 four-week periods** before **160** of them get in-store retail-media screens and **5 periods** after. Untreated sales follow two latent factors (a growth trend and a quiet regional cycle), an autoregressive term and persistent shocks; the screens' effect builds through adstock-style carryover and through the sales dynamics. Rollout follows the factors, a sales dip in the last two periods, or both. **900** simulated chains for the bias study, **600** for jackknife coverage and **150** with a second rollout wave: a scaled-down version of the simulation in Wang & Xu (2026, arXiv 2612.19704). Only a simulation records both potential sales paths of every store |
# | **You will learn** | The two **assignment channels** in panel data: **strict exogeneity** (rollout follows stable latent traits) and **sequential ignorability** (rollout follows recent outcomes, Ashenfelter's dip) · why **FE (DID) imputation** and **interactive fixed effects (IFE) imputation** each cover at most one channel · why adding **lagged sales** to an IFE model throws away most of a carryover effect (post-treatment bias) · the **two-window IFE estimator** of Wang & Xu (2026): loadings from an early window, **entropy balancing** (Hainmueller 2012) on loadings and the last $q$ outcomes solved through its convex dual, and a **delete-one jackknife** · diagnostics: the balance table, choosing $r$, placebo launches and what a failed placebo can mean · a **Bayesian outcome-model analogue** in PyMC (five horizons jointly, LKJ residual covariance, QR-orthogonalised design) and what happens when one adjustment set is dropped · **sequential balancing** when comparison stores adopt later |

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

RANDOM_SEED = 147
rng = np.random.default_rng(RANDOM_SEED)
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
# A regional grocery chain sells screen time near its checkouts to the brands it stocks, the business
# the industry calls retail media. At the start of period 61 it switched on screens in 160 of its 500
# stores. Five four-week periods later the retail media lead has to recommend whether to put screens in
# the other 340 stores. The recommendation rests on one curve: the extra sales a screen store makes, per
# period, since its screens went up. Nobody expects that curve to be flat. Brand campaigns on the screens
# run for months and keep working after they stop (the carryover that media-mix models call adstock), and
# a shopper who adds an item this month tends to keep buying it next month, so this period's extra sales
# lift next period's too. The finance team will take the five-period curve and extrapolate it over the
# life of the hardware. A curve that is too steep buys 340 sets of screens that do not pay back; one that
# is too flat leaves money with the competitor down the road.
#
# How the 160 stores were chosen is the whole problem. There were two routes. The rollout committee picked
# large, fast-growing stores, where brands wanted screen time most. And regional managers nominated stores
# whose sales had slipped over the last two periods, hoping the screens would help them recover. Each
# route is a familiar story. The first is selection on stable traits that also drive sales, the setting
# fixed effects, interactive fixed effects (Bai 2009; Xu 2017) and synthetic control (Abadie, Diamond &
# Hainmueller 2010) are built for: conditional on each store's latent traits, the rollout is as good as
# random, which Wang & Xu call **strict exogeneity**. The second is Ashenfelter's (1978) dip, selection on
# recent outcomes, which calls for conditioning on lagged outcomes instead: **sequential ignorability**.
# Angrist & Pischke (2009) taught a generation that the two corrections bracket the truth. In practice both
# routes are open at once, and the usual patch is to put both in one model, an interactive fixed effects
# regression with lagged sales as a control. When effects carry over, that patch is a trap: last period's
# sales were already lifted by the screens, so conditioning on them removes part of the effect being
# measured.
#
# **Wang & Xu (2026), "Design-Robust Estimators for Causal Panel Analysis" (arXiv 2612.19704)** write down
# an outcome model in which both channels coexist and propose estimators that stay consistent whichever
# channel, or both, assigned treatment. Their two-window estimator learns each unit's latent traits from an
# early window, then reweights comparison units so that they match the treated units on those traits **and**
# on the last few outcomes before launch. Under their model the untreated outcome's conditional mean is
# linear in exactly those quantities, so matching their means removes the confounding from either source.
# They prove consistency and asymptotic normality as the pre-period grows and show in simulations that the
# estimator stays close to unbiased in settings where fixed effects, interactive fixed effects, lagged-
# outcome models and synthetic difference-in-differences each fail in at least one.
#
# We rebuild their argument on the retail chain. We simulate the chain with a known truth, watch three
# standard estimators go wrong for three different reasons, build the two-window estimator from scratch in
# NumPy (entropy balancing through its dual, jackknife standard errors), run its diagnostics, repeat the
# whole exercise on 900 simulated chains as in the paper's Figure 7, check the jackknife's coverage, write a
# Bayesian outcome-model version in PyMC, and end with a second rollout wave.
#
# | part | question | tool |
# |---|---|---|
# | A | What did the rollout look like, and what is the true effect? | the simulated chain; both potential sales paths |
# | B | What do the standard estimators say? | FE imputation, IFE imputation, IFE with lagged sales |
# | C | What does the two-window estimator say? | step 1 loadings, entropy balancing, jackknife |
# | D | Can we check it on the data? | balance table, step-1 quality, choice of $r$, placebo launches |
# | E | Was the chain typical? | 900 simulated chains, three rollout rules, two pre-period lengths |
# | F | Is the jackknife interval honest? | coverage over 600 chains |
# | G | What does a Bayesian outcome model add? | multivariate regression in PyMC, with and without each adjustment set |
# | H | What if comparison stores get screens later? | sequential balancing |
#
# ## A · The chain and its two routes to a screen
#
# ### Sales without screens
#
# Let $Y_{it}$ be store $i$'s sales in period $t$, measured against the chain's plan in thousands of
# dollars per four-week period (so it can be negative). Without screens,
#
# $$Y_{it}(0) = 1 + 0.8\,Y_{i,t-1}(0) + \lambda_{i1} f_{1t} + \lambda_{i2} f_{2t} + e_{it}, \qquad e_{it} = 0.8\,e_{i,t-1} + 0.5\,\nu_{it}, \quad \nu_{it} \sim N(0, 1).$$
#
# The first factor $f_{1t} = 1 + 0.03\,t$ is a slow trend, so a store's **growth loading** $\lambda_{i1}$
# sets both its level and how fast it grows. The second, $f_{2t}$, is a **regional cycle**, an AR(1) with
# coefficient 0.6 and innovation sd 0.4, deliberately quiet. Loadings are standard normal. The shocks
# $e_{it}$ are persistent: a store that has a bad period tends to have a bad next one. These are the
# ingredients of the paper's simulation (lagged-outcome coefficient 0.8, AR(0.8) shocks, two factors, the
# first a trend), with scales of our own.
#
# This is the paper's outcome model (their equation 4) in disguise. Substituting $e_{i,t-1} = Y_{i,t-1} -
# 1 - 0.8\,Y_{i,t-2} - \lambda_i' f_{t-1}$,
#
# $$Y_{it}(0) = 0.2 + 1.6\,Y_{i,t-1} - 0.64\,Y_{i,t-2} + \lambda_i'(f_t - 0.8 f_{t-1}) + 0.5\,\nu_{it}:$$
#
# an autoregression of order two with latent traits $U_i = \lambda_i$ whose coefficients
# $\beta_t = f_t - 0.8 f_{t-1}$ change over time, and a shock that is unpredictable given the traits and the
# last two outcomes. Wang & Xu's general form also lets treatment enter with carryover,
#
# $$Y_{it} = \mu + \tau_{it} D_{it} + \sum_{k<t} \tau^{(k)}_{it} D_{ik} + \sum_{k=t-q}^{t-1} \gamma^{(k)}_t Y_{ik} + U_i'\beta_t + \varepsilon_{it}, \qquad E[\varepsilon_{it} \mid U_i, Y_{i,t-q:t-1}, D_{i,1:t}] = 0.$$
#
# ### The screens
#
# A screen store gets a direct lift $\tau_i = 1 + 0.3\,\lambda_{i1} + 0.2\,\lambda_{i2}$ per period, larger in
# growing stores, with geometric carryover: $A_{it} = 0.5\,A_{i,t-1} + \tau_i D_{it}$. The extra sales also
# feed through the sales dynamics, $Y_{it} = Y_{it}(0) + E_{it}$ with $E_{it} = 0.8\,E_{i,t-1} + A_{it}$.
# After $h$ periods of screens the effect is $\tau_i$ times 1, 2.3, 3.59, 4.75 and 5.74: the contemporaneous
# lift, plus the direct carryover, plus what is transmitted through the outcome dynamics, the three pieces of
# the paper's cumulative estimand. Our target is its average on the screen stores,
#
# $$\text{ATT}_h = \frac{1}{N_1} \sum_{i:\,D_i = 1} \{Y_{i,T_0+h}(1) - Y_{i,T_0+h}(0)\}, \qquad h = 1, \dots, 5, \quad T_0 = 60.$$
#
# Because the screens' effect enters additively, both potential paths share the same shocks and the truth is
# exact for every simulated chain.
#
# ### Who got the screens
#
# The rollout is a logistic draw, $\Pr(D_i = 1) = \text{logit}^{-1}(-0.9 + 0.9\,\lambda_{i1} + 0.5\,\lambda_{i2}
# - 1.2\,z_i)$, where $z_i$ is the standardised change in sales between periods 58 and 60, the dip the
# managers saw. We call this rule **both**. Dropping the dip term gives the **factor** rule (strict
# exogeneity only); dropping the loadings gives the **recent** rule (sequential ignorability only). The
# paper's recent-outcome rule uses the last pre-treatment level; we use the two-period change because it is
# what a regional manager looks at. Both lie inside the last $q = 3$ periods, so the theory treats them alike.

# %%
H, Q, R = 5, 3, 2                   # post-launch horizons, recent-outcome window, number of factors
RHO, PHI, DELTA, SIG = 0.8, 0.8, 0.5, 0.5
BURN = 60
CYC = 0.4
SEL = {"factor": (0.9, 0.5, 0.0), "recent": (0.0, 0.0, 1.2), "both": (0.9, 0.5, 1.2)}


def simulate_chain(rng, N=500, T0=60, regime="both", second_wave=False):
    """A chain of N stores, T0 untreated periods and H periods after launch.

    Untreated sales follow Y0_t = 1 + RHO Y0_{t-1} + lam' f_t + eps_t with eps_t = PHI eps_{t-1} + SIG nu_t.
    The screens add tau_i per period with geometric carryover DELTA, and the extra sales feed through RHO.
    """
    T = T0 + H
    TT = BURN + T
    t = np.arange(1, T + 1)
    lam = rng.normal(size=(N, 2))
    f1 = np.concatenate([np.ones(BURN), 1 + 0.03 * t])          # size-and-growth factor
    f2 = np.zeros(TT)
    e = rng.normal(size=TT)
    for s in range(1, TT):
        f2[s] = 0.6 * f2[s - 1] + CYC * e[s]                    # regional cycle
    F = np.c_[f1, f2]
    nu = SIG * rng.normal(size=(N, TT))
    tau = 1.0 + 0.3 * lam[:, 0] + 0.2 * lam[:, 1]
    Y0 = np.zeros((N, TT))
    eps, y = np.zeros(N), np.full(N, 5.0)
    for s in range(TT):
        eps = PHI * eps + nu[:, s]
        y = 1.0 + RHO * y + lam @ F[s] + eps
        Y0[:, s] = y
    Y0 = Y0[:, BURN:]
    # wave 1: managers nominate stores that look strong (loadings) and stores that just dipped
    a1, a2, c = SEL[regime]
    dip = Y0[:, T0 - 1] - Y0[:, T0 - 3]
    zdip = (dip - dip.mean()) / dip.std()
    D = rng.random(N) < expit(-0.9 + a1 * lam[:, 0] + a2 * lam[:, 1] - c * zdip)
    adopt = np.where(D, T0, 10**6)
    D2 = np.zeros(N, bool)
    if second_wave:   # wave 2: two periods later, more stores are nominated after their own dip
        dip2 = Y0[:, T0 + 1] - Y0[:, T0 - 1]
        z2 = (dip2 - dip2[~D].mean()) / dip2[~D].std()
        D2 = ~D & (rng.random(N) < expit(-1.4 - 1.5 * z2))
        adopt[D2] = T0 + 2
    # the screens' effect path, the same for both potential paths' shocks: Y1 - Y0 is deterministic
    E = np.zeros((N, T))
    A, ef = np.zeros(N), np.zeros(N)
    for s in range(T):
        A = DELTA * A + tau * (s >= adopt)
        ef = RHO * ef + A
        E[:, s] = ef
    Y = Y0 + E
    return dict(Y=Y, Y0=Y0, D=D, D2=D2, T0=T0, lam=lam, tau=tau, F=F[BURN:],
                att=E[D][:, T0:].mean(0), att2=E[D2][:, T0 + 2:].mean(0) if D2.any() else None)


chain = simulate_chain(rng, N=500, T0=60, regime="both")
Y, D, T0 = chain["Y"], chain["D"], chain["T0"]
TRUE = chain["att"]
print(f"{D.sum()} of {len(D)} stores got the screens at period {T0 + 1}")
print("true effect on the treated stores, sales per store per period, horizons 1-5:", TRUE.round(2))
print("multiplier of tau by horizon:", (TRUE / chain["tau"][D].mean()).round(2))
print(pd.DataFrame({"screen stores": [chain["lam"][D, 0].mean(), chain["lam"][D, 1].mean(),
                                      (Y[D, T0 - 1] - Y[D, T0 - 3]).mean(), Y[D, :T0].mean()],
                    "other stores": [chain["lam"][~D, 0].mean(), chain["lam"][~D, 1].mean(),
                                     (Y[~D, T0 - 1] - Y[~D, T0 - 3]).mean(), Y[~D, :T0].mean()]},
                   index=["growth loading", "cycle loading", "dip over last two periods", "mean sales, pre"]).round(2))

# %%
per = np.arange(1, T0 + H + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
ax.plot(per, Y[~D].mean(0), color=BLUE, lw=2, label="other stores")
ax.plot(per, Y[D].mean(0), color=ORANGE, lw=2, label="screen stores (observed)")
ax.plot(per, chain["Y0"][D].mean(0), color=ORANGE, lw=1.5, ls="--", label="screen stores without screens")
ax.axvline(T0 + 0.5, color=MUTED, lw=1, ls=":")
ax.set_xlabel("period (four weeks)")
ax.set_ylabel("sales per store")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("The whole history")
ax = axes[1]
win = slice(T0 - 12, T0 + H)
ax.plot(per[win], (Y[D].mean(0) - Y[~D].mean(0))[win], color=INK, lw=2, label="gap: screen minus other")
ax.plot(per[win], (chain["Y0"][D].mean(0) - Y[~D].mean(0))[win], color=INK, lw=1.5, ls="--",
        label="gap without screens")
ax.axvline(T0 + 0.5, color=MUTED, lw=1, ls=":")
ax.set_xlabel("period")
ax.set_ylabel("difference in sales per store")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("The last year before launch and five periods after");

# %% [markdown]
# In this chain 160 stores got screens. Their true lift grows from **1.04** thousand per store in the first
# period to **5.95** in the fifth, and dividing by their average $\tau_i$ recovers the multipliers 1 to 5.74
# exactly. The table shows both fingerprints of the rollout. Screen stores load more on growth (0.21 against
# $-0.19$), and their sales fell by 0.72 over the last two pre-launch periods while the other stores' rose by
# 0.35. They also sold more than twice as much against plan before launch (7.16 against 3.15), which is the
# growth loading at work.
#
# The left panel is the picture a dashboard would show: screen stores pull away after period 60. The right
# panel zooms in on the gap between the two groups. It sat near 7 until period 57 and then fell to about
# 5.2 by period 60, the dip. The dashed line is what nobody gets to see, the gap the screen stores would
# have had without screens: it keeps sliding for two more periods to about 4.7 before it turns. Persistent
# shocks do not snap back the moment a manager acts. Any method that assumes the dip vanishes at launch,
# or that projects the pre-dip trend forward, will get the first periods wrong.
#
# ## B · Three false starts
#
# ### The analytics team's default and two upgrades
#
# The chain's analytics team starts with **imputation**: fit a model for untreated sales on every untreated
# store-period, predict each screen store's untreated sales after launch, and average observed minus
# predicted (Borusyak, Jaravel & Spiess 2024; Liu, Wang & Xu 2024). Three versions:
#
# - **FE imputation**, $Y_{it}(0) = \alpha_i + \xi_t$, the imputation form of difference-in-differences.
# - **IFE imputation**, $Y_{it}(0) = \alpha_i + \xi_t + \lambda_i' F_t$ with $r = 2$ factors, in the style
#   of Xu's (2017) generalised synthetic control: factors from the 340 comparison stores, each screen
#   store's loadings from its own 60 pre-launch periods. This handles selection on the growth loading.
# - **IFE + lagged sales**, $Y_{it}(0) = \alpha_i + \xi_t + \gamma\,Y_{i,t-1} + \lambda_i' F_t$, estimated
#   on the comparison stores with Bai's (2009) alternating iterations. This is the media-mix team's
#   suggestion: their models always carry a lagged KPI to soak up persistence, and it should absorb the dip.
#   After launch the prediction uses each screen store's observed last-period sales, as such models do.

# %%
def svd_loadings(W, r):
    """Loadings (units x r) and factors (periods x r) of a time-demeaned units x periods matrix."""
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    return U[:, :r] * s[:r] / np.sqrt(W.shape[1]), Vt[:r].T * np.sqrt(W.shape[1])


def impute(Y, D, T0, r):
    """FE (r = 0) or IFE imputation: factors from the never-treated stores, loadings from pre-launch fit."""
    co, tr = Y[~D], Y[D]
    alpha = co.mean(1, keepdims=True)
    xi = (co - alpha).mean(0)
    Fh = svd_loadings(co - alpha - xi, r)[1] if r > 0 else np.zeros((Y.shape[1], 0))
    Xa = np.c_[np.ones(Y.shape[1]), Fh]
    coef = np.linalg.lstsq(Xa[:T0], (tr - xi)[:, :T0].T, rcond=None)[0]
    Y0h = (Xa @ coef).T + xi
    return (tr[:, T0:] - Y0h[:, T0:]).mean(0)


def impute_ldv(Y, D, T0, r, iters=60):
    """IFE imputation with last period's sales as a regressor (Bai 2009 iterations on the controls)."""
    co, tr = Y[~D], Y[D]
    yc, lc = co[:, 1:], co[:, :-1]
    dc = lambda M: (M - M.mean(1, keepdims=True)) - (M - M.mean(1, keepdims=True)).mean(0)
    g = 0.0
    for _ in range(iters):
        Lh, Fh = svd_loadings(dc(yc - g * lc), r)
        rr, ll = dc(yc - Lh @ Fh.T), dc(lc)
        g_new = (rr * ll).sum() / (ll * ll).sum()
        done = abs(g_new - g) < 1e-8
        g = g_new
        if done:
            break
    Wm = yc - g * lc
    alpha = Wm.mean(1, keepdims=True)
    xi = (Wm - alpha).mean(0)
    Fh = svd_loadings(Wm - alpha - xi, r)[1]
    yt = tr[:, 1:] - g * tr[:, :-1] - xi        # after launch, tr[:, :-1] is sales WITH screens
    Xa = np.c_[np.ones(len(xi)), Fh]
    coef = np.linalg.lstsq(Xa[: T0 - 1], yt[:, : T0 - 1].T, rcond=None)[0]
    return (yt - (Xa @ coef).T)[:, T0 - 1:].mean(0), g


est_fe = impute(Y, D, T0, 0)
est_ife = impute(Y, D, T0, R)
est_ldv, gamma_hat = impute_ldv(Y, D, T0, R)
first = pd.DataFrame({"truth": TRUE, "FE imputation": est_fe, "IFE imputation": est_ife,
                      "IFE + lagged sales": est_ldv}, index=[f"h{h}" for h in range(1, H + 1)])
print(first.round(2).T)
print(f"estimated coefficient on last period's sales: {gamma_hat:.3f}")

# %% [markdown]
# All three are wrong, each in its own direction. **FE imputation** says 1.92 in the first period, almost
# double the truth, and 6.98 by the fifth against 5.95. Parallel trends ignore that the screen stores were
# growing faster: a store's pre-launch average sits below where its trend has taken it, so its imputed
# untreated sales are too low and the screens get credit for growth. The dip pushes the other way and
# does not offset it here.
#
# **IFE imputation** fixes the growth problem and creates another. It says the screens did nothing at all in
# their first period ($-0.09$) and reaches only 4.45 by the fifth, a quarter short. The factor model
# predicts each screen store back onto its own factor path, as if the dip had disappeared at launch. In
# fact the dip persists (the dashed line in the figure), so actual untreated sales stay below the path and
# the screens are blamed for the shortfall.
#
# **IFE with lagged sales** is the worst, and in an instructive way. It says 0.88, 1.31, 1.36, 1.17, 0.96:
# an effect that never builds, ending at 16% of the truth. The estimated coefficient on last period's sales
# is 0.986, so the model treats sales as close to a random walk, and after launch last period's sales
# already contain the screens' earlier lift. Conditioning on them hands the carryover and the dynamic
# transmission to $\gamma Y_{i,t-1}$, and what is left is roughly the lift of one more period of screens.
# That is a well-defined quantity, but it is not the cumulative effect the finance team will extrapolate.
# This is the post-treatment bias the paper warns about. A lagged dependent variable is a legitimate
# control only up to the moment treatment can reach it.
#
# ## C · The two-window estimator
#
# ### Why balancing on traits and recent sales is enough
#
# Iterate the outcome model forward from the launch. With no screens, a store's sales $h$ periods after
# launch are a linear function of its traits $U_i$ and its last $q$ pre-launch sales, plus future shocks
# that have mean zero given those:
#
# $$E[Y_{i,T_0+h}(0) \mid U_i, Y_{i,T_0-q+1:T_0}] = a_h + b_h' U_i + c_h' Y_{i,T_0-q+1:T_0}.$$
#
# Under either assignment channel, or both, the rollout depends on nothing else, so the same linear function
# holds among screen stores and comparison stores. Averaging over the screen stores, their mean untreated
# outcome is $a_h + b_h'\bar U_1 + c_h' \bar Y_1$, which depends on the screen stores only through the
# means $\bar U_1$ and $\bar Y_1$. Any weights $w_j \geq 0$ on comparison stores that sum to one and
# reproduce those two means reproduce the counterfactual mean too, whatever $a_h, b_h, c_h$ are. We do not
# need to estimate the outcome model at all, only to balance on the right things.
#
# $U_i$ is latent, so Algorithm 1 of the paper estimates it from a **first window** in which nobody is
# treated and which does not overlap the balancing window:
#
# 1. **Loadings.** Fit an $r$-factor model to periods $1, \dots, T_0 - q$ for every store; keep the loadings
#    $\hat U_i$. (We use the principal components of the time-demeaned sales, the Bai 2009 estimator with time
#    effects.)
# 2. **Balance.** Find entropy-balancing weights (Hainmueller 2012) on the comparison stores:
#    $\min \sum_j w_j \log w_j$ subject to $\sum_j w_j = 1$, $\sum_j w_j \hat U_j = \bar{\hat U}_1$ and
#    $\sum_j w_j Y_{jt} = \bar Y_{1t}$ for the **second window** $t = T_0 - q + 1, \dots, T_0$.
# 3. **Estimate.** $\hat\tau_h = \bar Y_{1, T_0+h} - \sum_j w_j Y_{j, T_0+h}$.
# 4. **Jackknife.** Delete one store at a time, redo steps 1 to 3, and use
#    $\widehat{se} = \{\tfrac{N-1}{N} \sum_i (\hat\tau^{(-i)} - \bar\tau)^2\}^{1/2}$.
#
# Entropy balancing is easiest through its dual. The weights take the form $w_j \propto \exp(\ell' x_j)$,
# and $\ell$ minimises the convex function $\log \sum_j \exp\{\ell'(x_j - \bar x_1)\}$, whose gradient is the
# weighted mean of the comparison stores minus the target. A damped Newton iteration on five coefficients
# converges in a handful of steps. If the target lies outside the convex hull of the comparison stores
# there is no solution, and the function says so instead of returning approximate weights.
#
# The jackknife needs step 1 redone 500 times. Rather than 500 SVDs, we downdate the Gram matrix of the
# early window, which gives the same loadings for a fraction of the cost. Finally, the paper chooses $r$
# by how well step 1 predicts the treated units' outcomes one period ahead; `r_cv` does that over the last
# five periods of the early window, recovering each period's factor from the comparison stores.

# %%
def ebal(X, target, tol=1e-9, maxit=100):
    """Entropy balancing (Hainmueller 2012) through its convex dual, solved by damped Newton.

    min sum w log w  s.t. sum w = 1, X' w = target. The dual is min_l log sum_j exp(l'(x_j - target)),
    and the weights are w_j proportional to exp(l' x_j)."""
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - target) / sd
    lam = np.zeros(Z.shape[1])

    def dual(l):
        s = Z @ l
        m = s.max()
        return m + np.log(np.exp(s - m).sum())

    def weights(l):
        s = Z @ l
        w = np.exp(s - s.max())
        return w / w.sum()

    for it in range(maxit):
        w = weights(lam)
        g = Z.T @ w
        if np.max(np.abs(g)) < tol:
            break
        Hm = (Z * w[:, None]).T @ Z - np.outer(g, g) + 1e-12 * np.eye(len(lam))
        step = np.linalg.solve(Hm, g)
        f0, a = dual(lam), 1.0
        while dual(lam - a * step) > f0 - 1e-4 * a * (g @ step) and a > 1e-10:
            a *= 0.5
        lam = lam - a * step
    w = weights(lam)
    return w, bool(np.max(np.abs(Z.T @ w)) < 1e-6)


def step1_loadings(Y, T0, r=R, q=Q):
    """Algorithm 1, step 1: an r-factor model on periods 1..T0-q, when nobody is treated yet."""
    W = Y[:, : T0 - q]
    return svd_loadings(W - W.mean(0), r)[0]


def two_window(Y, D, T0, r=R, q=Q, U=None):
    """Algorithm 1, steps 2-3: balance loadings and the last q outcomes, then difference post outcomes."""
    U = step1_loadings(Y, T0, r, q) if U is None else U
    X = np.c_[U, Y[:, T0 - q:T0]]
    w, ok = ebal(X[~D], X[D].mean(0))
    return Y[D, T0:].mean(0) - w @ Y[~D, T0:], w, ok


def recent_only(Y, D, T0, q=Q):
    """Balance the last q outcomes only (sequential ignorability alone)."""
    X = Y[:, T0 - q:T0]
    w, ok = ebal(X[~D], X[D].mean(0))
    return Y[D, T0:].mean(0) - w @ Y[~D, T0:], w, ok


def jackknife(Y, D, T0, r=R, q=Q):
    """Algorithm 1, step 4: delete one store at a time and redo steps 1-3.

    Step 1 is redone exactly through the Gram matrix of the early window, which is cheaper than an SVD."""
    n = len(D)
    W = Y[:, : T0 - q]
    G, S = W.T @ W, W.sum(0)
    reps = np.empty((n, Y.shape[1] - T0))
    idx = np.arange(n)
    for i in range(n):
        keep = idx != i
        m = (S - W[i]) / (n - 1)
        C = G - np.outer(W[i], W[i]) - (n - 1) * np.outer(m, m)
        V = np.linalg.eigh(C)[1][:, ::-1][:, :r]
        U = (W[keep] - m) @ V
        reps[i] = two_window(Y[keep], D[keep], T0, r, q, U=U)[0]
    return np.sqrt((n - 1) / n * ((reps - reps.mean(0)) ** 2).sum(0)), reps


# choosing r: fit step 1 on periods before s, recover the factor at s from the other stores,
# and predict the screen stores' sales at s, for the last five periods of the early window
def r_cv(Y, D, T0, rmax=5, q=Q, n_val=5):
    out = {}
    for r in range(rmax + 1):
        err = []
        for s in range(T0 - q - n_val, T0 - q):
            W = Y[:, :s]
            mu = W.mean(0)
            U = svd_loadings(W - mu, r)[0] if r > 0 else np.zeros((len(D), 0))
            Xc = np.c_[np.ones((~D).sum()), U[~D]]
            b = np.linalg.lstsq(Xc, Y[~D, s], rcond=None)[0]
            pred = np.c_[np.ones(D.sum()), U[D]] @ b
            err.append(np.mean((Y[D, s] - pred) ** 2))
        out[r] = np.mean(err)
    return pd.Series(out, name="one-step MSPE")


print(r_cv(Y, D, T0).round(3))

# %% [markdown]
# The criterion does not stop at the two factors the chain was built with. Its error drops from 202 with no
# factor to 11.3 with one and 8.3 with two, then keeps falling to 4.9 at five. Extra components are
# picking up each store's slow-moving shock history, which predicts next period's sales as well as any
# factor does: with persistent shocks and 57 periods, a factor model cannot tell a weak factor from a store
# that has been wandering below plan for a year. We keep $r = 2$ and check in part D whether the choice
# matters.

# %%
t_jk = time.time()
U_hat = step1_loadings(Y, T0)
est_tw, w_tw, ok_tw = two_window(Y, D, T0, U=U_hat)
se_tw, jk_reps = jackknife(Y, D, T0)
est_si, w_si, ok_si = recent_only(Y, D, T0)
print(f"entropy balancing converged: two-window {ok_tw}, recent-only {ok_si};"
      f" jackknife over {len(D)} stores took {time.time() - t_jk:.1f} s")
res = pd.DataFrame({"truth": TRUE, "two-window": est_tw, "jackknife se": se_tw,
                    "95% low": est_tw - 1.96 * se_tw, "95% high": est_tw + 1.96 * se_tw,
                    "recent-only": est_si}, index=[f"h{h}" for h in range(1, H + 1)])
print(res.round(2).T)
print(f"effective number of comparison stores: two-window {1 / (w_tw ** 2).sum():.0f},"
      f" recent-only {1 / (w_si ** 2).sum():.0f}, of {(~D).sum()}")

# %% [markdown]
# The two-window estimator says **1.08, 2.53, 3.88, 4.85, 5.53** against a truth of 1.04, 2.39, 3.73, 4.93,
# 5.95. Every horizon's 95% jackknife interval contains the truth; the fifth, 4.91 to 6.14, does so with
# the truth in its upper half. Balancing on recent sales alone gives nearly the same numbers on this chain
# (5.53 at the fifth horizon), a coincidence we come back to in part E. The weights spread over the
# equivalent of about 150 of the 340 comparison stores, so no handful of stores drives the answer.

# %%
hh = np.arange(1, H + 1)
fig, ax = plt.subplots(figsize=(9, 4))
ax.fill_between(hh, est_tw - 1.96 * se_tw, est_tw + 1.96 * se_tw, color=ORANGE, alpha=0.18, lw=0)
for lab, v, c, ls in (("FE imputation", est_fe, MUTED, "-"), ("IFE imputation", est_ife, BLUE, "-"),
                      ("IFE + lagged sales", est_ldv, PURPLE, "-"), ("recent-only balancing", est_si, AQUA, "--"),
                      ("two-window IFE (band: jackknife 95%)", est_tw, ORANGE, "-")):
    ax.plot(hh, v, "o", ls=ls, color=c, lw=2, ms=5, label=lab)
ax.plot(hh, TRUE, "_", color=RED, ms=28, mew=2.5, label="true effect")
ax.set_xticks(hh)
ax.set_xlabel("periods since launch")
ax.set_ylabel("extra sales per screen store")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("One chain, five answers");

# %% [markdown]
# Against the truth the estimator looks good. A real analyst has no truth column, so the next part asks what
# the data themselves can say.
#
# ## D · Diagnostics
#
# ### Balance, on what was balanced and on what was not
#
# Standardised mean differences between screen stores and their weighted comparison, for the five balanced
# variables and for four that were not used: two older stretches of sales and, because this is a
# simulation, the true loadings.

# %%
def smd(x, D, w=None):
    xt, xc = x[D], x[~D]
    mc = xc.mean() if w is None else w @ xc
    return (xt.mean() - mc) / np.sqrt((xt.var() + xc.var()) / 2)


bal_vars = {"loading 1 (estimated)": U_hat[:, 0], "loading 2 (estimated)": U_hat[:, 1],
            f"sales, period {T0 - 2}": Y[:, T0 - 3], f"sales, period {T0 - 1}": Y[:, T0 - 2],
            f"sales, period {T0}": Y[:, T0 - 1],
            "growth loading (true, not used)": chain["lam"][:, 0], "cycle loading (true, not used)": chain["lam"][:, 1],
            f"sales, period {T0 - 12} (not used)": Y[:, T0 - 13], "mean sales, periods 1-30 (not used)": Y[:, :30].mean(1)}
bal = pd.DataFrame({"raw": {k: smd(v, D) for k, v in bal_vars.items()},
                    "two-window weights": {k: smd(v, D, w_tw) for k, v in bal_vars.items()},
                    "recent-only weights": {k: smd(v, D, w_si) for k, v in bal_vars.items()}})
print("standardised mean differences, screen stores minus weighted comparison")
print(bal.round(3))

# %% [markdown]
# The five balanced variables start 0.40 to 0.51 standard deviations apart and end at zero, by
# construction. The checks that mean something are the variables left out. Sales in period 48 go from 0.54
# to 0.03, average sales over periods 1 to 30 from 0.35 to $-0.03$, and the true growth loading from 0.43 to
# $-0.03$. The true **cycle** loading tells a different story: $-0.28$ before weighting and $+0.29$ after.
# The weights overshot it. Balancing on an estimated loading balances the estimate, and the estimate of a
# store's exposure to a quiet cycle is poor, as the next cell shows.

# %%
lam_true = chain["lam"]
Xu = np.c_[np.ones(len(D)), U_hat]
for j, nm in enumerate(("growth", "cycle")):
    fit_ = Xu @ np.linalg.lstsq(Xu, lam_true[:, j], rcond=None)[0]
    print(f"R^2 of the true {nm} loading on the two estimated loadings: {1 - np.var(lam_true[:, j] - fit_) / np.var(lam_true[:, j]):.3f}")
rob = pd.DataFrame({f"r = {r}": two_window(Y, D, T0, r=r)[0] for r in range(0, 6)}, index=[f"h{h}" for h in range(1, H + 1)]).T
rob.loc["truth"] = TRUE
print(rob.round(2))

# %% [markdown]
# Step 1 recovers the growth loading almost perfectly ($R^2 = 0.97$) and the cycle loading only partly
# ($R^2 = 0.61$). The cycle's innovations have sd 0.4 against shocks of sd 0.5 that persist, so 57 periods
# of sales say only roughly how much each store moves with it. This is the bias from estimating $U_i$ that
# the paper's theorem says shrinks as the early window grows; the cost here is small because the cycle moves
# sales little, and part E puts a number on it. The second table answers the question left open by the
# one-step criterion: the estimates barely move with $r$. Every choice from 0 to 5 factors gives 1.06 to 1.09
# in the first period, 3.78 to 3.91 in the third and 5.51 to 5.53 in the fifth. On this chain recent sales
# carry most of the
# information, which is also why balancing on them alone did as well.
#
# ### Placebo launches
#
# The standard check for a panel estimator is a placebo: pretend the screens went up earlier, run the same
# estimator on pre-launch data only, and see whether it finds an "effect" where there was none. We move the
# launch three periods early (balancing on periods 55 to 57, "effects" in periods 58 to 60) and six periods
# early (balancing on 52 to 54, "effects" in 55 to 57).

# %%
# placebo: pretend the screens launched three periods early, so the "effects" fall on periods T0-2..T0
pl = {}
for name, fn in (("two-window", lambda Y_, D_, T_: two_window(Y_, D_, T_)[0]),
                 ("recent-only", lambda Y_, D_, T_: recent_only(Y_, D_, T_)[0]),
                 ("FE imputation", lambda Y_, D_, T_: impute(Y_, D_, T_, 0)),
                 ("IFE imputation", lambda Y_, D_, T_: impute(Y_, D_, T_, R))):
    for shift in (3, 6):
        pl[(name, shift)] = fn(Y[:, :T0], D, T0 - shift)[:3]
pl = pd.DataFrame(pl).T
pl.columns = ["1st", "2nd", "3rd placebo period"]
print(pl.round(2))
for shift in (3, 6):
    print(f"jackknife se of the two-window placebo, launch moved {shift} periods early:",
          jackknife(Y[:, :T0], D, T0 - shift)[0][:3].round(2))

# %% [markdown]
# The three-period placebo **fails**: $-0.18$, $-0.48$ and $-0.83$, with jackknife standard errors of 0.06,
# 0.12 and 0.17, three to five standard errors from zero. An analyst would be tempted to throw the
# estimator away. The failure is the rollout rule itself. Managers nominated stores because their sales fell
# between periods 58 and 60, and nothing in periods 55 to 57 can predict that fall, so a placebo whose
# "effect" window covers the nomination window must find the dip. The real estimator balances on periods
# 58 to 60 and absorbs it. Balancing on recent sales alone fails the same placebo the same way, IFE
# imputation finds $-0.94$ by period 60, and FE imputation reports a placebo effect of 1.3 to 2.4 because of
# the growth trend.
#
# Moving the launch six periods early takes the placebo window out of the nomination window. The
# two-window placebo is then 0.13, 0.25 and 0.19, small but not clean: the first two are about two standard
# errors from zero. We did not trace its source. FE imputation still reports about 3.1 and IFE imputation
# 0.38 to 0.52. The lesson is narrower than "run a placebo": a placebo tests the assumptions only in periods
# where the assignment rule did not act, and a failure inside the selection window can be evidence for the
# rollout story rather than against the estimator.
#
# ## E · Was the chain typical? 900 simulated chains
#
# One chain cannot separate an estimator's bias from its luck. Following the paper's Figure 7, we simulate
# 150 chains of 500 stores for each rollout rule (factor, recent, both) and each pre-period length
# ($T_0 = 30$ and 60), apply all five estimators, and average the error at each horizon. Every estimator is
# fast, so the 900 chains take well under a minute.

# %%
REGIMES = ["factor", "recent", "both"]
EST_NAMES = ["FE imputation", "IFE imputation", "IFE + lagged sales", "recent-only balancing", "two-window IFE"]


def all_estimates(Y, D, T0):
    return {"FE imputation": impute(Y, D, T0, 0), "IFE imputation": impute(Y, D, T0, R),
            "IFE + lagged sales": impute_ldv(Y, D, T0, R)[0],
            "recent-only balancing": recent_only(Y, D, T0)[0], "two-window IFE": two_window(Y, D, T0)[0]}


N_REP = 150
t_rep = time.time()
sim_rng = np.random.default_rng(RANDOM_SEED + 1)
rows, fails = [], 0
for T0_ in (30, 60):
    for reg in REGIMES:
        for rep in range(N_REP):
            s_ = simulate_chain(sim_rng, N=500, T0=T0_, regime=reg)
            ests = all_estimates(s_["Y"], s_["D"], T0_)
            for k, v in ests.items():
                for h in range(H):
                    rows.append((T0_, reg, k, h + 1, v[h], s_["att"][h]))
sim = pd.DataFrame(rows, columns=["T0", "regime", "estimator", "h", "est", "truth"])
sim["err"] = sim.est - sim.truth
print(f"{len(sim) // (len(EST_NAMES) * H)} simulated chains in {time.time() - t_rep:.0f} s")
bias = sim.groupby(["T0", "regime", "estimator", "h"]).err.mean().unstack("h")
rmse = sim.groupby(["T0", "regime", "estimator", "h"]).err.apply(lambda e: np.sqrt(np.mean(e ** 2))).unstack("h")
truth_tab = sim.groupby(["T0", "regime", "h"]).truth.mean().unstack("h")
print("mean true effect by horizon:")
print(truth_tab.round(2))
for h in (1, 5):
    print(f"\nbias at horizon {h}:")
    print(bias[h].unstack("estimator")[EST_NAMES].round(2))

# %%
fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey=True)
cols = dict(zip(EST_NAMES, [MUTED, BLUE, PURPLE, AQUA, ORANGE]))
for i, T0_ in enumerate((30, 60)):
    for j, reg in enumerate(REGIMES):
        ax = axes[i, j]
        ax.axhline(0, color=INK, lw=0.8)
        for k in EST_NAMES:
            ax.plot(range(1, H + 1), bias.loc[(T0_, reg, k)].values, "o-", color=cols[k], lw=2 if k == "two-window IFE" else 1.4,
                    ms=4, label=k)
        ax.set_title(f"rollout on {reg}, {T0_} pre-periods", fontsize=10)
        if i == 1:
            ax.set_xlabel("periods since launch")
        if j == 0:
            ax.set_ylabel("bias (sales per store)")
axes[0, 0].legend(fontsize=8, loc="lower left")
fig.suptitle(f"Bias of five estimators over {N_REP} simulated chains per panel");

# %% [markdown]
# Under the factor rule the true effect runs from 1.21 to 6.95 over the five horizons, under the recent rule
# from 0.96 to 5.5, under both from 1.14 to 6.5 (the paper's two reported ranges are 1.3 to 6.7 and 1.4 to
# 7.1). The figure is the paper's argument in six panels. Only the orange line stays on zero everywhere.
#
# **FE imputation** is biased in every regime, but in opposite directions: $+3.9$ at the fifth horizon under
# the factor rule with 60 pre-periods, $-2.5$ under the recent rule. Under the both rule with 30 pre-periods
# the two biases nearly cancel at the fifth horizon ($-0.10$); with 60 pre-periods the growth trend wins
# ($+1.33$). An estimator that is unbiased only by cancellation is unbiased by luck. **IFE imputation** is
# close under the factor rule (0.39 at the fifth horizon with 60 pre-periods) and off by $-0.8$ to
# $-1.8$ at the fifth horizon whenever the dip matters. **IFE with lagged sales** loses most of the effect
# in every regime. **Recent-only
# balancing** is unbiased under the recent rule and drifts up to 0.23 to 0.40 when loadings drive the
# rollout. **Two-window IFE** has a largest bias of 0.27 (both rule, 30 pre-periods, fifth horizon).

# %%
print("RMSE at horizon 5:")
print(rmse[5].unstack("estimator")[EST_NAMES].round(2))
print("\ntwo-window bias at horizon 5, 30 vs 60 pre-periods:",
      {reg: (round(float(bias.loc[(30, reg, "two-window IFE"), 5]), 2), round(float(bias.loc[(60, reg, "two-window IFE"), 5]), 2))
       for reg in REGIMES})
print("\nshare of the true horizon-5 effect lost by IFE + lagged sales:")
print((-bias[5].xs("IFE + lagged sales", level="estimator") / truth_tab[5]).round(2))

# %% [markdown]
# Two numbers from the paper's theory check out. The two-window bias at the fifth horizon falls from 0.27 to
# 0.15 (both rule) and from 0.25 to 0.13 (factor rule) when the pre-period doubles from 30 to 60, roughly
# halving, as the paper says it should when it comes from estimating $U_i$. Under the recent rule it is
# $-0.02$ at both lengths, since there the loadings are not needed. In root mean squared error at the fifth
# horizon with 60 pre-periods, two-window balancing (0.28 to 0.40) beats recent-only balancing (0.30 to
# 0.58) and IFE imputation (0.63 to 1.91) in every regime, so its robustness does not cost precision.
#
# Our numbers and the paper's agree in shape and differ in size in four places, which we report rather
# than tune away:
#
# - **IFE imputation under the factor rule** is biased by 0.39 to 0.73 at the fifth horizon here; the paper
#   reports it as nearly unbiased (0.11). A likely reason is our persistent shocks, which make the factors
#   estimated from comparison stores, and hence the treated loadings, noisier over 30 or 60 periods.
# - **IFE imputation under the recent rule** is off by up to 1.84 here against 0.60 in the paper; our
#   nomination rule (a dip, with coefficient 1.2) is a stronger form of selection on recent outcomes.
# - **Recent-only balancing under the factor rule** reaches 0.38 here against 0.83 in the paper. In our
#   chain recent sales are a good proxy for the loadings, as the robustness table in part D already hinted.
# - **IFE with lagged sales** loses **78 to 82%** of the true fifth-horizon effect here against 60 to 62% in
#   the paper, because our effect builds more strongly through the outcome dynamics (multiplier 5.74).
#
# The headline holds in our replication: the two-window estimator is the only one of the five that stays
# close to unbiased under all three rollout rules. We did not implement the paper's synthetic difference-in-
# differences comparison or its two-window synthetic-control variant.
#
# ## F · Is the jackknife interval honest?
#
# A point estimate that is right on average is half the story; the retail media lead will be shown an
# interval. We redo the jackknife on 100 chains per rollout rule, at 300 and at 500 stores, with 60
# pre-periods. This is the most expensive cell of the notebook (600 jackknifes, a few minutes).

# %%
N_COV = 100
t_cov = time.time()
cov_rows = []
cov_rng = np.random.default_rng(RANDOM_SEED + 2)
for n_st in (300, 500):
    for reg in REGIMES:
        for rep in range(N_COV):
            s_ = simulate_chain(cov_rng, N=n_st, T0=60, regime=reg)
            e_ = two_window(s_["Y"], s_["D"], 60)[0]
            se_ = jackknife(s_["Y"], s_["D"], 60)[0]
            for h in range(H):
                cov_rows.append((n_st, reg, h + 1, e_[h] - s_["att"][h], se_[h]))
cov = pd.DataFrame(cov_rows, columns=["stores", "regime", "h", "err", "se"])
cov["covered"] = np.abs(cov.err) < 1.96 * cov.se
print(f"{N_COV} chains per regime and chain size, 60 pre-periods, {time.time() - t_cov:.0f} s")
g_ = cov.groupby(["stores", "regime", "h"])
print(pd.concat({"coverage": g_.covered.mean().unstack("h"), "mean error": g_.err.mean().unstack("h"),
                 "sd of error": g_.err.std().unstack("h"), "mean jackknife se": g_.se.mean().unstack("h")},
                names=["quantity"]).round(2).to_string())

# %% [markdown]
# With 500 stores the 95% interval covers 95 to 98% of the time under the recent rule, 90 to 98% under the
# both rule, and **86 to 93%** under the factor rule. With 300 stores coverage is 88 to 92% under the both
# rule and 91 to 94% under the factor rule. With 100 chains each figure has a Monte Carlo standard error of
# about two points, so the pattern matters more than any single cell. Where the loadings drive the rollout,
# two things shorten the interval: a small leftover bias (0.09 to 0.14 at the fifth horizon) and a jackknife
# standard error about 15% below the actual spread of the estimates at 500 stores (0.31 against 0.37 under
# the factor rule). Under the recent rule the jackknife is slightly conservative. The paper's asymptotic
# theory promises nominal coverage as the pre-period grows; at 60 periods we are not quite there, and the
# honest summary for the retail media lead is "a 95% interval that behaves like a 90% one when store traits
# drive the rollout".
#
# ## G · A Bayesian outcome model
#
# ### The analogue of balancing
#
# The balancing estimator never fits the outcome model; it uses only the fact that the model is linear. A
# Bayesian analyst can write that linear model down. For the 340 comparison stores we regress the five
# post-launch outcomes jointly on the same five covariates (the two estimated loadings and sales in periods
# 58 to 60):
#
# $$\mathbf y_j = \mathbf a + B' \mathbf x_j + \boldsymbol\epsilon_j, \qquad \boldsymbol\epsilon_j \sim
# \text{MvNormal}(\mathbf 0, \Sigma), \qquad \Sigma = \text{diag}(\boldsymbol\sigma)\, \Omega\, \text{diag}(\boldsymbol\sigma),
# \quad \Omega \sim \text{LKJ}(2),$$
#
# with covariates and outcomes standardised on the comparison stores, $\mathbf a$ and the coefficients
# Normal(0, 1) and $\sigma_h$ HalfNormal(1). The joint residual covariance matters: a store that beats its
# prediction in period 61 is likely to beat it in period 62 too. Three consecutive periods of sales are
# nearly collinear, which makes the coefficients strongly correlated in the posterior; we fit on the
# QR-orthogonalised design ($X = Q^\ast R^\ast$, $\mu = \mathbf a + Q^\ast \theta$, $B = R^{\ast -1}\theta$), a
# reparameterisation that changes nothing in the likelihood. An earlier draft without it, on a slightly
# different simulated chain, mixed slowly.
#
# Because the model is linear, the average prediction over the screen stores is the prediction at their
# average covariates, the same two means the balancing weights matched. The posterior of the effect is the
# screen stores' observed mean minus that prediction, plus the average of their own residual shocks
# (a draw from $\text{MvNormal}(\mathbf 0, \Sigma / N_1)$), so it targets the effect on these 160 stores.
# Then we drop each adjustment set in turn: **loadings only** is the outcome-model cousin of IFE, **recent
# sales only** the cousin of recent-only balancing. First, the prior predictive.

# %%
COVS = ["U1", "U2", f"y{T0 - 2}", f"y{T0 - 1}", f"y{T0}"]
Xall = np.c_[U_hat, Y[:, T0 - Q:T0]]
x_mu, x_sd = Xall[~D].mean(0), Xall[~D].std(0)
Ypost = Y[:, T0:]
y_mu, y_sd = Ypost[~D].mean(0), Ypost[~D].std(0)


def outcome_model(cols):
    """Regress each post-launch period's sales of the comparison stores on the chosen covariates.

    The covariates are strongly correlated (three consecutive periods of sales), so the model is written
    on the QR-orthogonalised design: X = Qs Rs, mu = a + Qs theta, and B = Rs^-1 theta."""
    Xc = (Xall[~D][:, cols] - x_mu[cols]) / x_sd[cols]
    Yc = (Ypost[~D] - y_mu) / y_sd
    n = Xc.shape[0]
    Qm, Rm = np.linalg.qr(Xc)
    Qs, Rs = Qm * np.sqrt(n - 1), Rm / np.sqrt(n - 1)
    coords = {"qcov": [f"q{c + 1}" for c in range(len(cols))], "horizon": [f"h{h}" for h in range(1, H + 1)],
              "horizon_": [f"h{h}" for h in range(1, H + 1)], "store": np.arange(n)}
    with pm.Model(coords=coords) as m:
        Qd = pm.Data("Q", Qs, dims=("store", "qcov"))
        a = pm.Normal("a", 0.0, 1.0, dims="horizon")
        theta = pm.Normal("theta", 0.0, 1.0, dims=("qcov", "horizon"))
        chol, corr, sds = pm.LKJCholeskyCov("chol", n=H, eta=2.0, sd_dist=pm.HalfNormal.dist(1.0),
                                            compute_corr=True)
        pm.Deterministic("L", chol, dims=("horizon", "horizon_"))
        pm.Deterministic("resid_sd", sds, dims="horizon")
        pm.Deterministic("resid_corr", corr, dims=("horizon", "horizon_"))
        pm.MvNormal("y", mu=a + Qd @ theta, chol=chol, observed=Yc, dims=("store", "horizon"))
    m.Rinv = np.linalg.inv(Rs)
    m.cols = cols
    return m


def att_draws(idata, m, seed):
    """Posterior of the effect per horizon: observed mean of the screen stores minus their predicted
    untreated mean, including the average of their own residual shocks."""
    post = az.extract(idata, var_names=["a", "theta", "L"], group="posterior")
    a = post["a"].values.T                                   # draws x horizon
    th = np.moveaxis(post["theta"].values, -1, 0)            # draws x qcov x horizon
    L = np.moveaxis(post["L"].values, -1, 0)                 # draws x horizon x horizon
    cols = m.cols
    xt = (Xall[D][:, cols].mean(0) - x_mu[cols]) / x_sd[cols]
    qt = xt @ m.Rinv
    mu0 = a + np.einsum("c,dch->dh", qt, th)
    z = np.random.default_rng(seed).normal(size=mu0.shape)
    noise = np.einsum("dhk,dk->dh", L, z) / np.sqrt(D.sum())
    y0 = (mu0 + noise) * y_sd + y_mu
    return Ypost[D].mean(0) - y0


m_full = outcome_model([0, 1, 2, 3, 4])
with m_full:
    prior = pm.sample_prior_predictive(500, random_seed=RANDOM_SEED)
pr_y = prior.prior_predictive["y"].values.reshape(-1, H) * y_sd + y_mu
print("prior predictive 5/50/95% of a comparison store's sales, horizon 5:",
      np.round(np.quantile(pr_y[:, -1], [0.05, 0.5, 0.95]), 1),
      "| observed 5/50/95%:", np.round(np.quantile(Ypost[~D, -1], [0.05, 0.5, 0.95]), 1))

# %% [markdown]
# The prior predictive puts a comparison store's fifth-period sales between $-56$ and 60 (90% of draws),
# against an observed spread of $-19$ to 24: wide, on the right scale and centred in the right place. The
# Normal(0, 1) priors on standardised coefficients allow far more than the data will support, which is the
# intent.

# %%
fits, draws = {}, {}
for name, cols in (("loadings + recent sales", [0, 1, 2, 3, 4]), ("loadings only", [0, 1]),
                   ("recent sales only", [2, 3, 4])):
    m_ = m_full if name == "loadings + recent sales" else outcome_model(cols)
    with m_:
        idata_ = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
    summ = az.summary(idata_, var_names=["a", "theta", "resid_sd"], round_to=4)
    print(f"{name:24s} tuning {idata_.posterior.attrs.get('tuning_steps')}, divergences "
          f"{int(idata_.sample_stats['diverging'].sum())}, max r_hat {summ['r_hat'].max():.3f},"
          f" min bulk ESS {summ['ess_bulk'].min():.0f}")
    fits[name] = idata_
    draws[name] = att_draws(idata_, m_, RANDOM_SEED)
post_f = az.extract(fits["loadings + recent sales"], var_names=["theta"])
B_f = np.einsum("ck,khd->chd", m_full.Rinv, post_f.values)
print("coefficients B on the standardised covariates (rows) by horizon (columns), posterior means:")
print(pd.DataFrame(B_f.mean(-1), index=COVS, columns=[f"h{h}" for h in range(1, H + 1)]).round(2))

# %% [markdown]
# All three fits are clean under nutpie: 400 tuning steps, no divergences, $\hat R \leq 1.007$ and a bulk
# ESS of at least 600. The coefficients of the full model, mapped back from the QR scale, show the outcome
# model's structure. Sales in period 60 dominate (1.47 at the first horizon, 1.15 at the fifth), period 59
# enters negatively ($-0.41$ at the first horizon) and period 58 mildly so: the second-order dynamics of the
# data-generating process showing through. The growth loading's coefficient grows from 0.02 to 0.29 with
# the horizon, since the further the forecast reaches beyond the last observed sales, the more the store's
# trend matters. The cycle loading's coefficient stays near zero.

# %%
with m_full:
    ppc = pm.sample_posterior_predictive(fits["loadings + recent sales"], random_seed=RANDOM_SEED, progressbar=False)
yrep = ppc.posterior_predictive["y"].values.reshape(-1, (~D).sum(), H)
lo, hi = np.quantile(yrep, [0.05, 0.95], axis=0)
yobs = (Ypost[~D] - y_mu) / y_sd
print("share of comparison-store cells inside their 90% posterior predictive interval, by horizon:",
      np.round(((yobs >= lo) & (yobs <= hi)).mean(0), 3))
rc = fits["loadings + recent sales"].posterior["resid_corr"].mean(("chain", "draw")).values
rsd = fits["loadings + recent sales"].posterior["resid_sd"].mean(("chain", "draw")).values * y_sd
print("posterior mean residual sd by horizon (sales):", rsd.round(2))
print("posterior mean residual correlation h1-h2, h1-h5:", rc[0, 1].round(2), rc[0, 4].round(2))

# %% [markdown]
# The posterior predictive check on the comparison stores is satisfactory: 89 to 91% of store-periods fall
# inside their 90% intervals at every horizon. The residual sd grows from 0.50 in the first post-launch
# period to 2.21 in the fifth, and residuals are strongly correlated across horizons (0.83 between the
# first two, 0.47 between the first and fifth), which a horizon-by-horizon model would have ignored.

# %%
summ_rows = {}
for name, d in draws.items():
    for h in range(H):
        lo_, hi_ = np.quantile(d[:, h], [0.025, 0.975])
        summ_rows[(name, f"h{h + 1}")] = dict(mean=d[:, h].mean(), sd=d[:, h].std(), low=lo_, high=hi_,
                                              truth=TRUE[h], covers=lo_ <= TRUE[h] <= hi_)
summ_rows = pd.DataFrame(summ_rows).T
print(summ_rows.round(2))

# %%
fig, ax = plt.subplots(figsize=(10, 4.2))
offs = {"loadings + recent sales": 0.0, "loadings only": -0.22, "recent sales only": 0.22}
pcol = {"loadings + recent sales": ORANGE, "loadings only": BLUE, "recent sales only": AQUA}
for name, d in draws.items():
    lo_, hi_ = np.quantile(d, [0.025, 0.975], axis=0)
    ax.vlines(hh + offs[name], lo_, hi_, color=pcol[name], lw=6, alpha=0.5)
    ax.plot(hh + offs[name], d.mean(0), "o", color=pcol[name], label=f"PyMC, {name}")
ax.errorbar(hh + 0.08, est_tw, yerr=1.96 * se_tw, fmt="s", color=INK, ms=5, capsize=3, lw=1,
            label="two-window balancing, jackknife 95%")
ax.plot(hh, TRUE, "_", color=RED, ms=30, mew=2.5, label="true effect")
ax.set_xticks(hh)
ax.set_xlabel("periods since launch")
ax.set_ylabel("extra sales per screen store")
ax.legend(fontsize=8, loc="upper left", ncol=2)
ax.set_ylim(-0.6, 7.6)
ax.set_title("Posterior of the effect under three adjustment sets, against the balancing estimate");

# %% [markdown]
# The full model's posterior runs from **1.06** (sd 0.05) in the first period to **5.50** (sd 0.23, 95%
# interval 5.06 to 5.96) in the fifth, covering the truth at every horizon, the fifth only just. It agrees
# with the balancing estimate (5.53) and is narrower than the jackknife interval (sd 0.23 against 0.31).
# The narrowness is not a gift. The posterior treats the estimated loadings as known covariates and has no
# idea that they came from a first-stage factor model, while the jackknife redoes step 1 for every deleted
# store. Part F showed that even the jackknife understates the spread when loadings matter, so this
# posterior is more likely overconfident than not; we have not checked its coverage across chains.
#
# Dropping recent sales breaks the model the way it broke IFE imputation: the **loadings-only** posterior
# says 0.35 in the first period and 4.85 in the fifth, and its 95% intervals exclude the truth from the
# second horizon on. Dropping the loadings changes almost nothing on this chain (5.50 in the fifth period),
# because recent sales already carry most of what the loadings know. Part E says that on average that
# shortcut costs 0.30 against 0.15 at the fifth horizon under the both rule with 60 pre-periods. A bias of
# 0.15 is invisible in one chain with a posterior sd of 0.25, which is exactly why the design argument,
# balance on both, has to be made before looking at the estimate.
#
# ## H · A second wave
#
# ### Comparison stores that adopt later
#
# Rollouts rarely stop at one wave. Suppose that two periods after launch, at period 63, regional managers
# nominate a second batch of comparison stores, again after a sales dip of their own (between periods 60
# and 62). From period 63 on these stores are no longer untreated. Three ways to handle them when estimating
# the first wave's effect:
#
# - **Keep them** in the comparison group with their original weights, contaminating it with their own lift.
# - **Drop them and renormalise** the remaining weights.
# - **Sequential balancing** (Wang & Xu 2026): drop them and reweight the stores that stay so that they
#   match the **previous weighted comparison group, leavers included**, on the loadings and on the last $q$
#   periods before the second wave adopts (periods 60 to 62, when the leavers were still untreated). The
#   previous group's mean untreated path was the right counterfactual, and under the outcome model that path
#   depends only on those means, so matching them hands the counterfactual over to the stayers.
#
# We simulate 150 chains of 500 stores under the both rule, add the second wave, and estimate the first
# wave's effect all three ways.

# %%
# staggered adoption: a second wave adopts two periods after the first, after its own dip
def staggered(s, r=R, q=Q):
    Y_, D1, D2, T0_ = s["Y"], s["D"], s["D2"], s["T0"]
    U = step1_loadings(Y_, T0_, r, q)
    X0 = np.c_[U, Y_[:, T0_ - q:T0_]]
    pool0 = ~D1
    w0, ok0 = ebal(X0[pool0], X0[D1].mean(0))
    est = {}
    # (a) keep the second wave in the comparison group after it adopts
    est["keep the second wave"] = Y_[D1, T0_:].mean(0) - w0 @ Y_[pool0, T0_:]
    # (b) drop the second wave when it adopts and renormalise the old weights
    pool1 = ~D1 & ~D2
    w_drop = w0[~D2[pool0]] / w0[~D2[pool0]].sum()
    late = Y_[D1, T0_ + 2:].mean(0) - w_drop @ Y_[pool1, T0_ + 2:]
    est["drop and renormalise"] = np.r_[est["keep the second wave"][:2], late]
    # (c) sequential balancing: reweight the stayers to look like the previous comparison group,
    #     including the leavers, on loadings and the q periods before the second wave adopts
    X1 = np.c_[U, Y_[:, T0_ + 2 - q:T0_ + 2]]
    target = w0 @ X1[pool0]
    w1, ok1 = ebal(X1[pool1], target)
    late = Y_[D1, T0_ + 2:].mean(0) - w1 @ Y_[pool1, T0_ + 2:]
    est["sequential balancing"] = np.r_[est["keep the second wave"][:2], late]
    return est, ok0 and ok1, w0[D2[pool0]].sum()


st_rng = np.random.default_rng(RANDOM_SEED + 3)
st_rows, n_ok, n2, wshare = [], 0, [], []
for rep in range(150):
    s_ = simulate_chain(st_rng, N=500, T0=60, regime="both", second_wave=True)
    e_, ok_, ws_ = staggered(s_)
    n_ok += ok_
    wshare.append(ws_)
    n2.append((s_["D2"].sum(), s_["D2"].sum() / (~s_["D"]).sum()))
    for k, v in e_.items():
        for h in range(H):
            st_rows.append((k, h + 1, v[h] - s_["att"][h]))
st = pd.DataFrame(st_rows, columns=["method", "h", "err"])
print(f"second wave: {np.mean(n2, 0)[0]:.0f} stores on average ({np.mean(n2, 0)[1]:.0%} of the comparison pool),"
      f" carrying {np.mean(wshare):.0%} of the first-wave weights; balancing converged in {n_ok} of 150 chains")
print(st.groupby(["method", "h"]).err.agg(["mean", "std"]).unstack("h").round(2))

# %%
fig, ax = plt.subplots(figsize=(8.5, 3.6))
scol = {"keep the second wave": RED, "drop and renormalise": PURPLE, "sequential balancing": ORANGE}
stb = st.groupby(["method", "h"]).err.mean().unstack("h")
for k, c in scol.items():
    ax.plot(hh, stb.loc[k].values, "o-", color=c, lw=2, label=k)
ax.axhline(0, color=INK, lw=0.8)
ax.axvspan(2.5, H + 0.5, color=LIGHT, alpha=0.5, lw=0)
ax.text(2.6, -0.08, "second wave has adopted", fontsize=9, color=INK, va="top")
ax.set_xticks(hh)
ax.set_xlabel("periods since the first wave launched")
ax.set_ylabel("bias for the first wave")
ax.legend(fontsize=8, loc="lower left")
ax.set_title("What to do with comparison stores that adopt later (150 simulated chains)");

# %% [markdown]
# The second wave averages 88 stores, 27% of the comparison pool, and it carries 32% of the first wave's
# balancing weight. That is no accident: the weights lean on stores with a recent dip, to match the first
# wave, and stores with a recent dip are what managers nominate next. **Keeping** them biases the first
# wave's effect downward by 0.34, 0.76 and 1.17 in periods 3 to 5, their own lift leaking into the
# comparison. **Dropping and renormalising** is worse: $-1.7$ from the moment they leave, with a spread of 1.3
# across chains, because what remains is a comparison group stripped of the dipped stores that made it
# comparable. **Sequential balancing** stays within 0.04 of zero, with the same spread as the one-wave
# estimator. The first two periods are identical for all three, since nobody had left yet. We estimated only
# the first wave's effect; the second wave's own effect would use its own pre-window and the never-treated
# stores. Stores that switch screens off again (treatment reversal) need either first-onset coding or a
# bound on how long effects carry over, as the paper notes, and are not covered here.
#
#
# ## What goes to the retail media lead
#
# The screens lifted sales in the 160 screen stores by about **1.1** thousand dollars against plan in their
# first period, building to about **5.5** by the fifth (jackknife 95% interval 4.9 to 6.1; the simulation's
# truth is 1.04 and 5.95). The estimate holds whether stores got screens because they were growing, because
# they had just slipped, or both, and it does not depend on a model of how sales evolve. The three standard
# answers would have sent the lead in three directions: difference-in-differences said 7.0 by the fifth
# period, interactive fixed effects 4.5, and the media-mix team's lagged-sales model 1.0, an effect that
# never builds.
#
# The caveats travel with the number. Five periods of curve are what the data support; extrapolating it over
# the screens' lifetime needs a model of the carryover. The interval is a little short when store traits
# drive the rollout: in our simulations it covered 86 to 93% of the time under the trait-only rule. A
# placebo run over the nomination window fails, for the known reason that the nomination window is where the
# selection happened. And the curve is an effect on the stores that were chosen. The lift was built to be
# larger in growing stores, and the other 340 have lower growth loadings ($-0.19$ against 0.21), so with
# $\tau_i = 1 + 0.3\,\lambda_{i1} + 0.2\,\lambda_{i2}$ their per-period lift is about 0.97 against 1.04, some
# 6% smaller, before anything else differs. If the chain installs a second wave before the next read-out,
# sequential balancing keeps the first wave's estimate honest; keeping or simply dropping the new screen
# stores does not.
#
# ## Summary
#
# - **Each standard estimator covers at most one route to treatment.** On one simulated chain with a true
#   fifth-period lift of 5.95, FE imputation said 6.98, IFE imputation 4.45 and IFE with lagged sales 0.96.
#   Over 900 chains FE imputation was biased by $-2.5$ to $+3.9$ at the fifth horizon, IFE imputation by up to
#   $-1.8$ whenever recent sales drove the rollout. *Limit:* the sizes depend on our selection strengths.
# - **Lagged outcomes are post-treatment once effects carry over.** IFE with lagged sales lost 78 to 82% of
#   the fifth-horizon effect in every regime (the paper reports 60 to 62%). *Limit:* in our process the effect
#   builds strongly through the sales dynamics, which makes the loss larger.
# - **The two-window estimator was close to unbiased in every regime.** On the chain: 5.53 (jackknife 95%
#   interval 4.91 to 6.14) for a truth of 5.95. Over 900 chains: largest bias 0.27, halving to 0.15 when the
#   pre-period doubled, and the lowest fifth-horizon RMSE in every regime with 60 pre-periods (0.28 to 0.40).
#   *Limit:* the estimated cycle loading had $R^2 = 0.61$ with the truth and balancing left a 0.29-sd
#   imbalance on the true cycle loading.
# - **The jackknife interval runs slightly short when traits drive the rollout.** Coverage was 86 to 93%
#   under the factor rule and 90 to 98% under the both rule at 500 stores, 95 to 98% under the recent rule.
#   *Limit:* 100 chains per cell, so about two points of Monte Carlo error.
# - **Diagnostics need reading, not just running.** The placebo inside the nomination window failed by three
#   to five standard errors because that is where selection happened; six periods earlier it was small (0.13
#   to 0.25) but not zero. The one-step criterion for $r$ kept improving up to five factors, yet the estimate
#   moved by at most 0.13 across $r = 0, \dots, 5$ (0.02 at the fifth horizon).
# - **The PyMC outcome model agrees and shows what each adjustment set buys.** With loadings and recent
#   sales: 5.50 (95% 5.06 to 5.96) at the fifth horizon, no divergences, $\hat R \leq 1.007$. Without recent
#   sales the intervals excluded the truth from the second horizon on. *Limit:* the posterior ignores the
#   uncertainty in the estimated loadings and is narrower than the jackknife; its coverage was not checked.
# - **Sequential balancing handles a second wave.** Keeping later adopters in the comparison group biased the
#   first wave's effect by up to $-1.17$, dropping and renormalising by $-1.7$; sequential balancing stayed
#   within 0.04. *Limit:* block adoption in two waves only, no treatment reversal.
#
# ## Try it yourself
#
# 1. **Louder cycle, harder nomination.** Set `CYC = 0.8` and raise the dip coefficient in `SEL` from 1.2 to
#    2.0. How do the $R^2$ of the estimated cycle loading, the leftover imbalance on the true cycle loading
#    and the two-window bias change? Does recent-only balancing still keep up with two-window balancing on
#    the main chain?
# 2. **Calibrate the Bayesian version.** Wrap parts C and G in a function, run both on 50 chains under the both
#    rule, and compare the coverage of the posterior interval with the jackknife's. Then propagate step-1
#    uncertainty into PyMC by refitting on the jackknife (or a bootstrap) loadings and mixing the posteriors.
#    How much wider does the interval get, and does it reach 95%?
# 3. **The two-window synthetic control.** The paper's alternative replaces step 1 with approximate balance on
#    the early outcome path (synthetic-control weights) and keeps exact mean balance on the last $q$ periods.
#    Implement it with a quadratic program or penalised entropy balancing and add it to the 900-chain study.
#    Where does it beat the IFE version, and where does it lose?

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
