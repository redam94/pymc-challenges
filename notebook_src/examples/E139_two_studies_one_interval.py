# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E139 · Two studies, one interval: combining bounds on the same lift
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: two independent randomised lift studies of the **same** video campaign on the **same** prospect audience, 300,000 and 100,000 users, each losing the outcome for a different slice of users, so each study only **bounds** the lift. No public pair of ad studies records the outcomes that went missing, and coverage can only be graded against a known answer |
# | **You will learn** | **Worst-case (Manski) bounds** for a randomised test with missing outcomes · why the **intersection** of two identified sets is $[\max L_k, \min U_k]$ · why intersecting two **90% intervals** does not give a 90% interval for the intersection · the **Šidák** level and its equivalence with **Chernozhukov-Lee-Rosen intersection bounds** without inequality selection · **convex combinations** of bounds and their **oracle weight** (Balaji & Lehmann 2026) · **sample splitting** for data-driven weights · the downward bias of a minimum and the **half-median-unbiased** estimator · a **Dirichlet-multinomial** posterior in PyMC with $\max$ and $\min$ as deterministics, and what its interval does and does not promise · vectorised **coverage simulations** in closed form · what dependence between studies does to each method |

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
from scipy import special, stats

RANDOM_SEED = 139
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
# The measurement lead at the connected-fitness brand of E137 now has two answers to one question.
# After the leaky holdout of E137, the brand stopped resting a budget on a single test, and for its
# spring video campaign, aimed at a list of 2.4 million prospects, it paid for two lift studies. The
# streaming platform ran its own conversion-lift study on 300,000 prospects drawn at random from the
# list, half of them held out. The brand's data partner ran a second study in a clean room on another
# 100,000, drawn at random from the same list and split the same way. The outcome is the same in both,
# a sign-up for a free trial within 28 days, and so is the quantity the lead wants: $\theta$, the
# campaign's effect on the probability of a sign-up in the prospect audience. Both studies are
# randomised, and they are independent of each other: different users, different partners, different
# matching pipelines.
#
# Neither study sees every outcome. The platform matches sign-ups to users through its login graph,
# which it refreshes whenever it serves an ad. Held-out users are served nothing, their graph goes stale,
# and by the end of the flight 5% of them can no longer be matched, against under 1% of the test arm.
# The clean room joins the brand's customer records to the publisher's audience by hashed email and
# drops every user who filed a privacy deletion request before the join; a campaign that people
# actually see generates more of those requests, so 1.2% of the test arm vanish against 0.4% of the
# holdout. Whether the missing users signed up is unknown. Counting them as non-converters, which is
# what both pipelines do by default, is an assumption about exactly the people we know least about, and
# it is not even the same assumption in the two arms.
#
# Without it, each study still **bounds** the lift. A sign-up is 0 or 1, so a missing user's outcome
# lies somewhere between those two values, and the sign-up rate of an arm lies between what it would be
# if every missing user had not signed up and what it would be if every one had. These are the
# worst-case bounds of Manski (1990), and Horowitz & Manski (2000) worked them out for randomised
# experiments with missing outcomes. Each study gives a band $B_k = [L_k, U_k]$ of lifts consistent with
# its data. Both bands contain the same $\theta$, so $\theta$ also lies in their intersection
# $B_0 = [\max(L_1, L_2), \min(U_1, U_2)]$, which can be far narrower than either. Here it is: the
# platform loses outcomes mostly in its holdout, which loosens its lower bound, and the clean room loses
# them mostly in its test arm, which loosens its upper bound. Each study is sharp where the other is weak.
#
# The intersection is easy to write down and awkward to estimate. A maximum of two estimated lower
# bounds is biased upward and a minimum of two upper bounds downward, most of all when the two are close,
# and the obvious recipe, intersecting the two studies' 90% intervals, is not a 90% interval for
# $B_0$. Chernozhukov, Lee & Rosen (2013) built a general theory of inference on such **intersection
# bounds**. **Balaji & Lehmann (2026), "Combining Confidence Intervals Across Data Sources for Partially
# Identified Causal Effects" (arXiv 2612.04164)**, take up exactly the two-study case. They show that the
# naive intersection can under-cover; that intersecting the two intervals at a **Šidák**-adjusted level
# restores coverage, and that this equals the Chernozhukov-Lee-Rosen procedure without its adaptive
# selection of binding inequalities; and they propose a second route, a **convex combination** of the two
# bounds, which is always a valid bound and can be estimated more precisely than either. Its best weight
# depends on the unknown distance between the bounds, so a data-driven weight needs **sample splitting**:
# choose the weight on one part of the data and form the interval on the other. Their simulations find
# combinations shorter when the two bounds are close and the intersection shorter otherwise. We have
# only the paper's statements to work from, not its numbers, so every number below is our own.
#
# This notebook builds the two-study problem with a known truth, puts a posterior under it in PyMC, and
# then grades every interval, frequentist and Bayesian, by how often it contains the identified set and
# how wide it is. E137 derived sharp bounds for a single leaky test; here the question is what to do when
# two honest but partial tests must be read together.
#
# | part | question | tool |
# |---|---|---|
# | A | What does each study identify, and what do they identify together? | worst-case bounds with missing outcomes, a simulation with known bands |
# | B | What does a posterior say about the intersection? | a Dirichlet-multinomial in PyMC with the maximum and minimum as deterministics, a conjugate check, the bias of a minimum |
# | C | Which interval keeps its promise, and at what width? | naive and Šidák intersections, oracle, plug-in and split combinations, the Bayesian interval, vectorised coverage simulations |
# | D | What goes to the stakeholder? | the intervals on the observed data, cost per incremental trial, the price of the split |
# | E | Where does it need care? | dependent studies, unequal precision, the variance scaling of the split |

# %% [markdown]
# ## A · Two studies, two bands
#
# Take one arm of one study, holdout ($a = 0$) or test ($a = 1$). Every user falls into one of three
# cells: signed up and matched, did not sign up and matched, or missing. Call their shares $c_a$, $o_a$
# and $x_a$. If $q_a$ is the unknown sign-up rate among the missing users, the arm's true sign-up rate is
# $\mu_a = c_a + x_a q_a$, and since $q_a$ can be anything from 0 to 1, $c_a \le \mu_a \le c_a + x_a$.
# The lift $\theta = \mu_1 - \mu_0$ is largest when every missing test user signed up and no missing
# holdout user did, and smallest the other way round:
#
# $$L = c_1 - c_0 - x_0, \qquad U = c_1 + x_1 - c_0, \qquad U - L = x_0 + x_1 .$$
#
# Both ends are linear in the cell shares, which is what makes this a clean testbed: their estimates are
# differences of two sample proportions, with standard errors we can write down, and the only hard part
# left is the maximum and the minimum. The band's width is the total share of missing outcomes, so a
# study that loses 5% of one arm has a band at least 5 points wide, whatever its sample size.
#
# We set the truth. Without the campaign 7.0% of prospects sign up, with it 9.0%, so $\theta$ is 2.0
# points in both studies. The missing shares follow the story above, and the missing users sign up at
# 4% to 5% (the platform's stale holdout accounts) or 3% (the clean room's deletion requesters). Those
# rates only decide where $\theta$ sits inside each band; the bands themselves depend on observable cell
# shares alone.

# %%
THETA = 0.020                      # true lift in trial sign-ups: 7.0% -> 9.0%
MU = np.array([0.070, 0.090])      # P(sign-up) without and with the campaign, the same in both studies
STUDIES = ["platform", "clean room"]
ARMS = ["holdout", "test"]
CELLS3 = ["signed up", "did not", "missing"]
MISS = np.array([[0.050, 0.008],   # platform: share of users with no outcome, (holdout, test)
                 [0.004, 0.012]])  # clean room
Q_MISS = np.array([[0.04, 0.05],   # sign-up rate among the users whose outcome goes missing
                   [0.03, 0.03]])
N_PER_ARM = np.array([150_000, 50_000])

P_TRUE = np.stack([MU[None, :] - MISS * Q_MISS, 1 - MU[None, :] + MISS * Q_MISS - MISS, MISS], axis=-1)  # (study, arm, cell)


def band(p):
    """Worst-case bounds on the lift from cell shares indexed [..., arm, cell] (cell: signed up, did not, missing)."""
    c0, x0, c1, x1 = p[..., 0, 0], p[..., 0, 2], p[..., 1, 0], p[..., 1, 2]
    return c1 - c0 - x0, c1 + x1 - c0


L_TRUE, U_TRUE = band(P_TRUE)
L0_TRUE, U0_TRUE = L_TRUE.max(), U_TRUE.min()
tab = pd.DataFrame({"users per arm": N_PER_ARM, "missing, holdout": MISS[:, 0], "missing, test": MISS[:, 1],
                    "lower bound L": L_TRUE, "upper bound U": U_TRUE, "width": U_TRUE - L_TRUE}, index=STUDIES)
print(tab.round(4).to_string())
print(f"\ntrue lift {THETA:.4f}; intersection B0 = [{L0_TRUE:.4f}, {U0_TRUE:.4f}], width {U0_TRUE - L0_TRUE:.4f}")

# %% [markdown]
# The platform's band runs from $-2.8$ to $+3.0$ points, almost 6 points wide, because 5% of its holdout
# is missing. The clean room's runs from 1.6 to 3.2 points. Their intersection, **1.58 to 2.96 points**,
# takes its lower end from the clean room and its upper end from the platform, and is narrower than
# either band; the true 2.0 lies inside it. The two lower ends are 4.4 points apart, so which study
# binds there is never in doubt. The two upper ends are only 0.22 points apart, which is where the
# trouble will be.
#
# Now the data. We draw the three cell counts of each arm of each study at random from these shares, and
# estimate both ends with their standard errors,
# $s_U = \sqrt{(c_1 + x_1)(1 - c_1 - x_1)/n_1 + c_0(1 - c_0)/n_0}$ and the analogue for $L$.

# %%
counts = np.stack([np.stack([rng.multinomial(N_PER_ARM[k], P_TRUE[k, a]) for a in (0, 1)]) for k in (0, 1)])  # (study, arm, cell)


def ends(cnt):
    """Plug-in bounds and their standard errors from counts [..., arm, cell]; returns L, U, sL, sU."""
    nn = cnt.sum(axis=-1)
    p = cnt / nn[..., None]
    c0, x0, c1, x1 = p[..., 0, 0], p[..., 0, 2], p[..., 1, 0], p[..., 1, 2]
    n0, n1 = nn[..., 0], nn[..., 1]
    s_l = np.sqrt(c1 * (1 - c1) / n1 + (c0 + x0) * (1 - c0 - x0) / n0)
    s_u = np.sqrt((c1 + x1) * (1 - c1 - x1) / n1 + c0 * (1 - c0) / n0)
    return c1 - c0 - x0, c1 + x1 - c0, s_l, s_u


L_hat, U_hat, sL_hat, sU_hat = ends(counts)
obs = pd.DataFrame(counts.reshape(4, 3), columns=CELLS3,
                   index=pd.MultiIndex.from_product([STUDIES, ARMS], names=["study", "arm"]))
print(obs.to_string())
est = pd.DataFrame({"L hat": L_hat, "se(L)": sL_hat, "U hat": U_hat, "se(U)": sU_hat,
                    "true L": L_TRUE, "true U": U_TRUE}, index=STUDIES)
print("\n" + est.round(4).to_string())
print(f"\nupper ends: U1 - U2 = {U_hat[0] - U_hat[1]:+.4f} estimated, {U_TRUE[0] - U_TRUE[1]:+.4f} true; "
      f"in units of sqrt(s1^2 + s2^2): {(U_hat[0] - U_hat[1]) / np.hypot(*sU_hat):+.2f} and "
      f"{(U_TRUE[0] - U_TRUE[1]) / np.hypot(*sU_hat):+.2f}")
print(f"lower ends: L1 - L2 = {L_hat[0] - L_hat[1]:+.4f} estimated, in units: {(L_hat[0] - L_hat[1]) / np.hypot(*sL_hat):+.1f}")

# %%
ALPHA = 0.10
Z = stats.norm.ppf(1 - ALPHA / 2)  # one end of a two-sided 90% interval


def plot_bands(ax, rows, y0=0.0):
    for i, (lab, lo, hi, col, est_) in enumerate(rows):
        y = y0 - i
        ax.plot([lo * 100, hi * 100], [y, y], color=col, lw=7, alpha=0.35, solid_capstyle="butt")
        if est_ is not None:
            ax.errorbar(np.array(est_[:2]) * 100, [y - 0.18, y - 0.18],
                        xerr=[[est_[2] * 100, 0], [0, est_[3] * 100]], fmt="o", color=col, ms=4, capsize=3, lw=1)
        ax.text(min(lo, est_[0] - est_[2] if est_ else lo) * 100 - 0.2, y, lab, ha="right", va="center", fontsize=9)


fig, ax = plt.subplots(figsize=(10, 3.2))
plot_bands(ax, [("platform $B_1$", L_TRUE[0], U_TRUE[0], BLUE, (L_hat[0], U_hat[0], Z * sL_hat[0], Z * sU_hat[0])),
                ("clean room $B_2$", L_TRUE[1], U_TRUE[1], ORANGE, (L_hat[1], U_hat[1], Z * sL_hat[1], Z * sU_hat[1])),
                ("intersection $B_0$", L0_TRUE, U0_TRUE, PURPLE, None)])
ax.axvline(THETA * 100, color=INK, lw=1.5)
ax.text(THETA * 100, 0.6, " true lift", fontsize=9, va="bottom")
ax.axvline(0, color=MUTED, lw=0.8, ls=":")
ax.set_yticks([])
ax.set_ylim(-2.6, 0.9)
ax.set_xlim(-6.5, 4.0)
ax.set_xlabel("lift in trial sign-ups (percentage points)")
ax.set_title("What each study identifies (bars) and estimates (dots: plug-in ends; whiskers: one-sided 95% limits)", fontsize=11);

# %% [markdown]
# The standard errors are 0.10 to 0.11 points for the platform and 0.17 to 0.18 for the clean room, which
# has a third of the users. The lower ends are 19.5 standard errors apart, so the clean room's lower
# bound is the binding one with no room for doubt. The upper ends are another matter. In the population
# the platform's is lower by 0.22 points, about one combined standard error
# $\sigma = \sqrt{s_1^2 + s_2^2}$; in this sample the order is reversed, $\hat U_1 = 3.08$ against
# $\hat U_2 = 2.90$, so the plug-in minimum picks the wrong study. Nothing is wrong with the data: two
# noisy estimates one standard error apart come out in the wrong order about one time in seven.
#
# The clean room's estimated lower end, 1.31 points, is 1.6 of its standard errors below the true 1.58.
# That too is just this draw, and we keep it: part D reads these data as the lead would, and part C
# averages over many draws.

# %% [markdown]
# ## B · A posterior for both studies
#
# The two ends of each band are functions of six cell shares per study, three per arm. The simplest model
# that carries the sampling uncertainty through the maximum and the minimum is a flat **Dirichlet** prior
# on the three cells of each arm and a **multinomial** likelihood for the counts, with $L_k$, $U_k$, their
# maximum $L_0$ and minimum $U_0$ as deterministics. It is conjugate: the posterior of each arm's cells is
# $\mathrm{Dirichlet}(1 + \text{counts})$, so we can check NUTS against exact draws. The model is
# saturated, every cell has its own share, so a posterior predictive check of the counts cannot fail and
# tells us nothing; the checks that matter are the conjugate posterior and, in part C, frequency
# coverage.
#
# A flat prior on the cells is not flat on the bands. It spreads the missing share of each arm over
# the whole unit interval, so the prior band is two-thirds of a unit wide on average, and in a fifth of
# prior draws the two bands do not even overlap, an empty identified set, which would mean the studies
# cannot be measuring the same lift. With 50,000 and more users per arm the data overwhelm all of this,
# but the empty-set share is worth remembering: the intersection is only defined when the two studies
# are compatible, and a posterior can put mass on draws where they are not.

# %%
def bands_model(cnt):
    coords = {"study": STUDIES, "arm": ARMS, "cell": CELLS3}
    with pm.Model(coords=coords) as m:
        p = pm.Dirichlet("p", a=np.ones((2, 2, 3)), dims=("study", "arm", "cell"))
        pm.Multinomial("counts", n=cnt.sum(axis=-1), p=p, observed=cnt, dims=("study", "arm", "cell"))
        lo, hi = band(p)
        lo = pm.Deterministic("L", lo, dims="study")
        hi = pm.Deterministic("U", hi, dims="study")
        pm.Deterministic("L0", pt.max(lo))
        pm.Deterministic("U0", pt.min(hi))
        pm.Deterministic("width0", pt.min(hi) - pt.max(lo))
    return m


model = bands_model(counts)
with model:
    prior = pm.sample_prior_predictive(draws=2000, random_seed=RANDOM_SEED)
pr = prior.prior
fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
axs[0].hist(pr["U"].sel(study="platform").values.ravel() - pr["L"].sel(study="platform").values.ravel(), bins=50, color=MUTED)
axs[0].axvline(U_hat[0] - L_hat[0], color=INK, ls="--")
axs[0].set_title("width of the platform band $U_1-L_1$")
axs[1].hist(pr["U0"].values.ravel(), bins=50, color=MUTED)
axs[1].axvline(min(U_hat), color=INK, ls="--")
axs[1].set_title("upper end of the intersection $U_0$")
axs[2].hist(pr["width0"].values.ravel(), bins=50, color=MUTED)
axs[2].axvline(0, color=RED, lw=1)
axs[2].set_title("$U_0 - L_0$ (negative: empty intersection)")
fig.suptitle("Prior implied by a flat Dirichlet on the three cells of each arm (dashed: observed)");
print(f"prior mean width of one band {float((pr['U'] - pr['L']).mean()):.2f}; "
      f"prior share of empty intersections {(pr['width0'].values < 0).mean():.2f}")

# %%
t0 = time.time()
with model:
    idata = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
print(f"sampled in {time.time() - t0:.1f} s; tuning steps {idata.posterior.attrs.get('tuning_steps')}; "
      f"divergences {int(idata.sample_stats['diverging'].sum())}")
summ = pd.concat([az.summary(idata, var_names=[k_], round_to=5) for k_ in ["L", "U", "L0", "U0", "width0"]])
print(summ.to_string())
print(f"largest r_hat over the cells {float(az.rhat(idata.posterior['p'].to_numpy()).max()):.4f}")

# %% [markdown]
# No divergences, $\hat R$ at most about 1.01 for every cell share, bulk ESS in the thousands for
# the ends and above 1,500 for the width of the intersection. The posterior of $L_0$ is the posterior
# of the clean room's $L_2$, to every printed digit: the lower ends are so far apart that the maximum
# always picks the same study. The upper end is different. $U_0$ has a posterior mean just under 2.9
# points and a standard deviation of about 0.15, *smaller* than the 0.17 to 0.18 of $U_2$ alone; the
# minimum of two uncertain quantities is pulled down and squeezed.
#
# Exact draws from the conjugate posterior agree with NUTS to $10^{-4}$ in the means of $L_0$ and $U_0$
# and within a few per cent in their standard deviations.

# %%
post_U = az.extract(idata, var_names=["U"]).transpose("sample", "study").values
post_L = az.extract(idata, var_names=["L"]).transpose("sample", "study").values
S_POST = post_U.shape[0]


def conjugate_ends(cnt, size, rng_):
    """Exact posterior draws of (L, U) per study under Dirichlet(1, 1, 1) priors, from Beta marginals."""
    c0, o0, x0 = cnt[..., 0, 0], cnt[..., 0, 1], cnt[..., 0, 2]
    c1, o1, x1 = cnt[..., 1, 0], cnt[..., 1, 1], cnt[..., 1, 2]
    shp = (size,) + np.shape(c0)
    lo = rng_.beta(1 + c1, 2 + o1 + x1, size=shp) - rng_.beta(2 + c0 + x0, 1 + o0, size=shp)
    hi = rng_.beta(2 + c1 + x1, 1 + o1, size=shp) - rng_.beta(1 + c0, 2 + o0 + x0, size=shp)
    return lo, hi


ex_L, ex_U = conjugate_ends(counts, S_POST, rng)
chk = pd.DataFrame({"NUTS mean": [post_L.max(1).mean(), post_U.min(1).mean()],
                    "exact mean": [ex_L.max(1).mean(), ex_U.min(1).mean()],
                    "NUTS sd": [post_L.max(1).std(), post_U.min(1).std()],
                    "exact sd": [ex_L.max(1).std(), ex_U.min(1).std()]}, index=["L0 = max L", "U0 = min U"])
print(chk.round(5).to_string())

# %% [markdown]
# ### The bias of a minimum
#
# For two independent normal estimates $X_1 \sim N(a, s_1^2)$ and $X_2 \sim N(b, s_2^2)$, Clark (1961)
# gives the mean of their minimum in closed form. With $\tau = \sqrt{s_1^2 + s_2^2}$ and
# $\beta = (b - a)/\tau$,
#
# $$\mathrm{E}\,\min(X_1, X_2) = a\,\Phi(\beta) + b\,\Phi(-\beta) - \tau\,\varphi(\beta).$$
#
# When the two means are equal this is $\min(a, b) - \tau/\sqrt{2\pi}$, about 0.4 combined standard
# errors below the truth, and the bias vanishes as the means move apart. The plug-in $\min(\hat U_1, \hat
# U_2)$ is exactly such a minimum, and so is a posterior for $\min(U_1, U_2)$ built from two independent
# posteriors centred near $\hat U_1$ and $\hat U_2$. A maximum of lower bounds is biased upward in the
# mirror-image way. This **inf/sup bias** is what Chernozhukov, Lee & Rosen (2013) set out to correct.
# Their **half-median-unbiased** estimator adds a critical value to each estimate before taking the
# minimum, $\min_k(\hat U_k + k_V(1/2)\, s_k)$, with $k_V(p) = \Phi^{-1}(p^{1/2})$ for two independent
# estimates, so that it lands at or above the true minimum at least half the time. Here
# $k_V(1/2) = 0.545$.

# %%
def clark_min_mean(a, b, s1, s2):
    """E[min(X1, X2)] for independent X1 ~ N(a, s1^2), X2 ~ N(b, s2^2) (Clark 1961)."""
    th = np.hypot(s1, s2)
    al = (b - a) / th
    return a * special.ndtr(al) + b * special.ndtr(-al) - th * stats.norm.pdf(al)


K_HALF = stats.norm.ppf(0.5 ** 0.5)  # CLR critical value k_V(p) at p = 1/2
u0_post = post_U.min(axis=1)
hmu_U = np.min(U_hat + K_HALF * sU_hat)
hmu_L = np.max(L_hat - K_HALF * sL_hat)
print(f"upper end U0: true {U0_TRUE:.5f}; plug-in min(U hat) {U_hat.min():.5f}; posterior mean {u0_post.mean():.5f}, "
      f"median {np.median(u0_post):.5f}; half-median-unbiased {hmu_U:.5f} (k = {K_HALF:.3f})")
print(f"lower end L0: true {L0_TRUE:.5f}; plug-in max(L hat) {L_hat.max():.5f}; posterior mean {post_L.max(1).mean():.5f}; "
      f"half-median-unbiased {hmu_L:.5f}")
print(f"expected shortfall of min(U hat) below U0 at the TRUE ends and the design's standard errors: "
      f"{clark_min_mean(U_TRUE[0], U_TRUE[1], *sU_hat) - U0_TRUE:+.5f}; if the two ends were equal: "
      f"{-np.hypot(*sU_hat) / np.sqrt(2 * np.pi):+.5f}")

# %% [markdown]
# The true upper end of the intersection is 2.96 points. The plug-in minimum says 2.90, the posterior mean
# just under 2.9 and the median 2.90, all low, because in this sample the clean room's upper end came out below the
# platform's and the minimum follows it. The half-median-unbiased estimate, 3.00, lands above. At the true
# ends, one combined standard error apart, Clark's formula puts the expected shortfall of the plug-in
# minimum at 0.015 points; had the two ends been equal it would be 0.081 points, about 40% of a standard
# error. Small numbers on a 2-point lift, but they are biases in the direction that matters for coverage,
# and they come with an interval that is narrower than either study's.
#
# What does the posterior interval for $[L_0, U_0]$ promise? Under the flat Dirichlet prior, its 5% and 95%
# quantiles bracket each end with posterior probability 95%, so the interval contains the identified set
# with posterior probability at least 90%. That is a statement about this data set averaged over the
# prior, and it is a fair summary of what we believe if we believe the prior. It is not a promise about
# repeated studies at a fixed truth, and near the kink of a minimum the two promises part ways, as part C
# shows. Nor does it say where $\theta$ lies inside $B_0$: the data carry no information about that, and a
# posterior for $\theta$ itself would need a prior over positions inside the set. Moon & Schorfheide
# (2012) show that such credible sets for the parameter tend to sit inside the identified set while
# frequentist confidence sets contain it, so the two kinds of interval answer different questions. Here
# we stay with the set.

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
ax = axs[0]
bins = np.linspace(2.4, 3.5, 45)
ax.hist(post_U[:, 0] * 100, bins=bins, color=BLUE, alpha=0.45, density=True, label="$U_1$ (platform)")
ax.hist(post_U[:, 1] * 100, bins=bins, color=ORANGE, alpha=0.45, density=True, label="$U_2$ (clean room)")
ax.hist(u0_post * 100, bins=bins, histtype="step", color=PURPLE, lw=2, density=True, label="$U_0=\\min(U_1,U_2)$")
ax.axvline(U0_TRUE * 100, color=INK, lw=1.5, label="true $U_0$")
ax.axvline(U_hat.min() * 100, color=MUTED, ls="--", label="plug-in $\\min \\hat U_k$")
ax.axvline(hmu_U * 100, color=AQUA, ls="-.", label="half-median-unbiased")
ax.set_xlabel("upper end (points)")
ax.legend(fontsize=8)
ax.set_title("Posterior of the two upper ends and of their minimum")
ax = axs[1]
bins = np.linspace(-3.4, 2.2, 70)
ax.hist(post_L[:, 0] * 100, bins=bins, color=BLUE, alpha=0.45, density=True, label="$L_1$ (platform)")
ax.hist(post_L[:, 1] * 100, bins=bins, color=ORANGE, alpha=0.45, density=True, label="$L_2$ (clean room)")
ax.hist(post_L.max(1) * 100, bins=bins, histtype="step", color=PURPLE, lw=2, density=True, label="$L_0=\\max(L_1,L_2)$")
ax.axvline(L0_TRUE * 100, color=INK, lw=1.5, label="true $L_0$")
ax.set_xlabel("lower end (points)")
ax.legend(fontsize=8)
ax.set_title("The lower ends are far apart: the maximum is just $L_2$");

# %% [markdown]
# ## C · Which interval keeps its promise?
#
# We want an interval $[\hat\ell, \hat u]$ with $\Pr(\hat\ell \le L_0 \text{ and } \hat u \ge U_0) \ge 1 - \alpha$
# for $\alpha = 0.10$. The usual way is to ask each end to fail with probability at most $\alpha/2$, so
# each end is a one-sided 95% limit; we work with the upper end, and the lower end is its mirror image.
# Each study alone gives the Wald limit $\hat U_k + z\, s_k$ with $z = \Phi^{-1}(1 - \alpha/2) = 1.645$.
# Six candidates for the upper end of the intersection:
#
# **Naive intersection.** Intersect the two studies' 90% intervals: $\min_k(\hat U_k + z\, s_k)$. It
# covers $U_0$ only if the limit of the binding study covers *and* the other study's limit does not dip
# below $U_0$. When the two ends are equal that needs both limits to cover, which happens with
# probability $(1 - \alpha/2)^2 = 0.9025$ rather than 0.95.
#
# **Šidák intersection.** Raise the per-study level so that the product comes out right: intersect the
# intervals $C_1(\tilde\alpha) \cap C_2(\tilde\alpha)$ with $\tilde\alpha = 2\{1 - (1 - \alpha/2)^{1/2}\}$, which
# is 0.0506 here, and critical value $\tilde z = \Phi^{-1}((1 - \alpha/2)^{1/2}) = 1.955$. Since $U_0 \le
# U_k$ for both studies, if each study's limit covers its own $U_k$ the minimum covers $U_0$, and with
# independent studies both happen with probability $(1 - \tilde\alpha/2)^2 = 1 - \alpha/2$. Balaji & Lehmann
# note that this is the intersection-bounds procedure of Chernozhukov, Lee & Rosen (2013) with critical
# value $k_V(p) = \Phi^{-1}(p^{1/2})$ at $p = 1 - \alpha/2$, without CLR's adaptive step that drops
# inequalities that are clearly not binding. Without that step it pays the full Šidák price even when one
# study obviously binds, as both ends do in our design.
#
# **Oracle convex combination.** For any weight $\omega \in [0, 1]$, $U_0 = \min(U_1, U_2) \le
# U(\omega) = \omega U_1 + (1 - \omega) U_2$, so a valid upper limit for $U(\omega)$ is also one for
# $U_0$. Its estimate has variance $v_U(\omega) = \omega^2 s_1^2 + (1 - \omega)^2 s_2^2$ and upper limit
# $Q(\omega) = \hat U(\omega) + z\sqrt{v_U(\omega)}$, with the ordinary $z$: one estimate, one limit, no
# multiplicity. Minimising its population value $U(\omega) + z\sqrt{v_U(\omega)}$ over $\omega$ gives
# Balaji & Lehmann's oracle weight. With $\Delta_U = U_1 - U_2$,
#
# $$\omega^*_U = \begin{cases} 1 & \Delta_U \le -z s_1 \\ 0 & \Delta_U \ge z s_2 \\
# \dfrac{1}{s_1^2 + s_2^2}\left(s_2^2 - \dfrac{\Delta_U s_1 s_2}{\sqrt{z^2(s_1^2 + s_2^2) - \Delta_U^2}}\right) & \text{otherwise.}\end{cases}$$
#
# When the ends are far apart it puts all the weight on the binding study and pays $z$ rather than
# $\tilde z$; when they are equal it is the inverse-variance weight $s_2^2/(s_1^2 + s_2^2)$ and the
# standard error shrinks below either study's. The catch is in the name: $\omega^*_U$ needs $\Delta_U$,
# the very distance we are unsure of. For the lower end the same formula applies with $\Delta_U$
# replaced by $L_2 - L_1$.
#
# **Plug-in combination.** Replace $\Delta_U$ by $\hat U_1 - \hat U_2$ from the same data. No theorem
# covers this; we include it to see why one is needed.
#
# **Split combination.** Split each study's users at random into a training share $f$ and an evaluation
# share $1 - f$. Choose $\hat\omega$ from the training estimates, using the standard errors the evaluation
# split will have ($s_k/\sqrt{1 - f}$), and form $Q(\hat\omega)$ from the evaluation split alone. Because
# $\hat\omega$ is independent of the evaluation data, the limit is valid for whatever weight was chosen;
# this is the content of Balaji & Lehmann's Proposition 1, coverage at least $1 - \alpha/2$ for each end.
# We use $f = 1/2$.
#
# **Bayesian equal-tailed.** The 95% posterior quantile of $\min(U_1, U_2)$, as in part B.
#
# Before simulating, we check the closed-form oracle weight against brute-force minimisation over a grid
# of 200,001 weights.

# %%
Z_SIDAK = stats.norm.ppf((1 - ALPHA / 2) ** 0.5)  # k_V(1 - alpha/2) = Phi^{-1}((1 - alpha/2)^{1/2})
ALPHA_TILDE = 2 * (1 - (1 - ALPHA / 2) ** 0.5)
print(f"alpha = {ALPHA}; Sidak per-study alpha = {ALPHA_TILDE:.5f}; critical values: naive {Z:.3f}, Sidak/CLR {Z_SIDAK:.3f}, "
      f"Bonferroni {stats.norm.ppf(1 - ALPHA / 4):.3f}")


def omega_star(delta, s1, s2, z):
    """Oracle weight on study 1 minimising w U1 + (1 - w) U2 + z sqrt(w^2 s1^2 + (1 - w)^2 s2^2), delta = U1 - U2."""
    inner = np.maximum(z**2 * (s1**2 + s2**2) - delta**2, 1e-300)
    w = (s2**2 - delta * s1 * s2 / np.sqrt(inner)) / (s1**2 + s2**2)
    return np.clip(np.where(delta <= -z * s1, 1.0, np.where(delta >= z * s2, 0.0, w)), 0.0, 1.0)


def upper_comb(u1, u2, s1, s2, w, z):
    return w * u1 + (1 - w) * u2 + z * np.sqrt(w**2 * s1**2 + (1 - w) ** 2 * s2**2)


# check the closed form against a brute-force minimisation over a fine grid of weights
wgrid = np.linspace(0, 1, 200_001)
worst = 0.0
for delta, s1, s2 in [(0.0, 1.0, 1.0), (0.7, 1.0, 2.0), (-1.5, 1.0, 1.7), (2.5, 0.6, 1.0), (-3.0, 1.0, 1.0)]:
    f = upper_comb(delta, 0.0, s1, s2, wgrid, Z)
    w_cf = float(omega_star(delta, s1, s2, Z))
    worst = max(worst, abs(upper_comb(delta, 0.0, s1, s2, w_cf, Z) - f.min()))
    print(f"delta {delta:+.1f}, s1 {s1}, s2 {s2}: closed-form weight {w_cf:.4f}, grid {wgrid[f.argmin()]:.4f}")
print(f"largest gap in the minimised limit: {worst:.1e}")

# %% [markdown]
# Formula and grid agree to $10^{-11}$, including the corners where the weight is exactly 0 or 1.
#
# ### Coverage over the distance between the ends
#
# Coverage depends on the truth only through the distance between the two upper ends, so we put the
# platform's end at $\Delta$ and the clean room's at 0 and sweep $\Delta$ from $-4\sigma$ to $+4\sigma$,
# with $s_1$ and $s_2$ fixed at this design's standard errors (0.10 and 0.18 points). We use the normal
# approximation to each estimate, the setting of the paper's theory, and draw everything in closed form:
# a training half and an evaluation half of each study as independent normals with variances $s_k^2/f$ and
# $s_k^2/(1 - f)$, and the full-sample estimate as their weighted average, so that every method sees the
# same simulated data. The Bayesian limit solves $\{1 - \Phi((u - \hat U_1)/s_1)\}\{1 - \Phi((u - \hat
# U_2)/s_2)\} = \alpha/2$ by bisection, which is the flat-prior posterior with normal likelihoods.
# Everything is vectorised over 200,000 replicate pairs of studies per grid point; the Monte Carlo
# standard error of a coverage near 0.95 is 0.0005. On the plots, negative $\Delta$ means the precise
# platform binds and positive $\Delta$ the noisier clean room.

# %%
def bayes_min_quantile(u1, u2, s1, s2, tail, iters=45):
    """u with P(min(X1, X2) > u) = tail for X_k ~ N(u_k, s_k^2) independent (vectorised bisection)."""
    lo = np.minimum(u1, u2) - 8 * max(s1, s2)
    hi = np.minimum(u1 + 8 * s1, u2 + 8 * s2)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        surv = special.ndtr(-(mid - u1) / s1) * special.ndtr(-(mid - u2) / s2)
        lo, hi = np.where(surv > tail, mid, lo), np.where(surv > tail, hi, mid)
    return 0.5 * (lo + hi)


S1, S2 = float(sU_hat[0]), float(sU_hat[1])  # standard errors of the two upper ends in this design
SIG = np.hypot(S1, S2)
F_TRAIN = 0.5
R_SIM = 200_000
D_GRID = np.round(np.linspace(-4, 4, 33), 3)  # U1 - U2 in units of sqrt(s1^2 + s2^2)
METHODS = ["naive intersection", "Sidak intersection", "oracle combination", "plug-in combination",
           "split combination", "Bayes equal-tailed"]


def upper_limits(delta, rng_, s1=S1, s2=S2, f=F_TRAIN, r=R_SIM, rho=0.0):
    """One-sided upper limits for U0 = min(U1, U2) with U2 = 0 and U1 = delta, over r replicate pairs of studies."""
    e = rng_.standard_normal((4, r))
    e_t1, e_e1 = e[0], e[1]
    e_t2 = rho * e[0] + np.sqrt(1 - rho**2) * e[2]  # correlation rho between the two studies' estimates
    e_e2 = rho * e[1] + np.sqrt(1 - rho**2) * e[3]
    ut1, ue1 = delta + s1 / np.sqrt(f) * e_t1, delta + s1 / np.sqrt(1 - f) * e_e1
    ut2, ue2 = s2 / np.sqrt(f) * e_t2, s2 / np.sqrt(1 - f) * e_e2
    u1, u2 = f * ut1 + (1 - f) * ue1, f * ut2 + (1 - f) * ue2  # the full-sample estimates
    s1e, s2e = s1 / np.sqrt(1 - f), s2 / np.sqrt(1 - f)
    out = {
        "naive intersection": np.minimum(u1 + Z * s1, u2 + Z * s2),
        "Sidak intersection": np.minimum(u1 + Z_SIDAK * s1, u2 + Z_SIDAK * s2),
        "oracle combination": upper_comb(u1, u2, s1, s2, omega_star(delta, s1, s2, Z), Z),
        "plug-in combination": upper_comb(u1, u2, s1, s2, omega_star(u1 - u2, s1, s2, Z), Z),
        "split combination": upper_comb(ue1, ue2, s1e, s2e, omega_star(ut1 - ut2, s1e, s2e, Z), Z),
        "Bayes equal-tailed": bayes_min_quantile(u1, u2, s1, s2, ALPHA / 2),
        "_plug-in min": np.minimum(u1, u2),
        "_half-median-unbiased": np.minimum(u1 + K_HALF * s1, u2 + K_HALF * s2),
        "_posterior median": bayes_min_quantile(u1, u2, s1, s2, 0.5),
    }
    return out, min(delta, 0.0)


rng_c = np.random.default_rng(RANDOM_SEED + 1)
t0 = time.time()
rows = []
for d in D_GRID:
    lims, u0 = upper_limits(d * SIG, rng_c)
    for k_, v_ in lims.items():
        rows.append({"delta": d, "method": k_, "coverage": (v_ >= u0).mean(), "excess": (v_ - u0).mean(),
                     "bias": (v_ - u0).mean()})
grid = pd.DataFrame(rows)
print(f"{len(D_GRID)} grid points x {R_SIM:,} replicate pairs in {time.time() - t0:.1f} s")
cov = grid.pivot(index="delta", columns="method", values="coverage")
exc = grid.pivot(index="delta", columns="method", values="excess") / SIG
show = [0, 8, 12, 14, 16, 18, 20, 24, 32]
print("coverage of U0 (nominal 0.95 for this end):")
print(cov.iloc[show][METHODS].round(3).to_string())
print("\nmean distance of the limit above U0, in units of sqrt(s1^2 + s2^2):")
print(exc.iloc[show][METHODS].round(2).to_string())
print("\nP(point estimate >= U0):")
print(cov.iloc[[8, 16, 24]][["_plug-in min", "_posterior median", "_half-median-unbiased"]].round(3).to_string())

# %%
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
style = {"naive intersection": (RED, "-"), "Sidak intersection": (BLUE, "-"), "oracle combination": (AQUA, "--"),
         "plug-in combination": (ORANGE, ":"), "split combination": (AQUA, "-"), "Bayes equal-tailed": (PURPLE, "-.")}
for k_, (col, ls) in style.items():
    axs[0].plot(D_GRID, cov[k_], color=col, ls=ls, label=k_)
    axs[1].plot(D_GRID, exc[k_], color=col, ls=ls, label=k_)
axs[0].axhline(1 - ALPHA / 2, color=INK, lw=0.8)
axs[0].set_ylim(0.78, 1.005)
axs[0].set_ylabel("P(limit $\\geq U_0$)")
axs[0].set_title("Coverage of the upper end (nominal 0.95)")
axs[1].set_ylabel("mean (limit $- U_0$) / $\\sigma$")
axs[1].set_title("How far above the true end the limit sits")
for k_, col in [("_plug-in min", MUTED), ("_posterior median", PURPLE), ("_half-median-unbiased", AQUA)]:
    axs[2].plot(D_GRID, cov[k_], color=col, label=k_[1:])
axs[2].axhline(0.5, color=INK, lw=0.8)
axs[2].set_ylabel("P(estimate $\\geq U_0$)")
axs[2].set_title("Point estimates of $U_0=\\min(U_1,U_2)$")
for a_ in axs:
    a_.set_xlabel("$(U_1-U_2)/\\sigma$, $\\sigma=\\sqrt{s_1^2+s_2^2}$")
axs[0].legend(fontsize=8, loc="lower left")
axs[2].legend(fontsize=8, loc="lower right")
fig.suptitle("Upper limits for the intersection over 200,000 replicate pairs per point (design standard errors $s_1$, $s_2$)");

# %% [markdown]
# Six results, in the order of the legend.
#
# The **naive intersection** covers 0.903 when the two ends are equal, exactly the $(1 - \alpha/2)^2$ of
# the argument above, and 0.95 when they are far apart, where it is simply the binding study's own limit.
# Its failure is local, and it sits where it is hardest to see: when two bounds agree, nothing looks
# wrong.
#
# The **Šidák intersection** covers 0.950 at $\Delta = 0$, rising to 0.975 away from it. It is exact at its
# worst case and conservative elsewhere, because away from $\Delta = 0$ only one study can fail and it
# fails with probability $\tilde\alpha/2 = 0.025$. That conservatism is the price of not knowing which
# study binds: its limit sits 0.84$\sigma$ above $U_0$ at $\Delta = 0$, 0.97$\sigma$ when the platform
# binds clearly, 1.69$\sigma$ when the clean room does.
#
# The **oracle combination** covers 0.95, more where the weighted bound $U(\omega^*)$ sits above $U_0$
# (0.99 at $\Delta$ between 0.5 and 1), and it is shorter than Šidák at every distance: 0.71$\sigma$
# against 0.84$\sigma$ at $\Delta = 0$, 0.82 against 0.97 when the platform binds, 1.43 against 1.69 when
# the clean room does. Far apart, it is just the binding study at the ordinary level $z$. So the paper's
# finding that combinations beat the intersection when the bounds are close holds here for the oracle
# weight, and in this design the oracle wins far apart too, since knowing which study binds is exactly
# the information Šidák pays for.
#
# The **plug-in combination** shows why that information cannot be taken from the same data. It covers
# 0.886 at $\Delta = 0$, worse than the naive intersection: choosing the weight after seeing which
# estimate is lower tilts the limit toward the study that happens to look tighter, which is the minimum's
# bias again in a different coat.
#
# The **split combination** keeps its promise, 0.951 at $\Delta = 0$ and up to 0.98 elsewhere, as
# Proposition 1 says. But it is the widest valid limit at every distance: 1.19$\sigma$ above $U_0$ at
# $\Delta = 0$, 1.17$\sigma$ when the platform binds, about 2.1$\sigma$ when the clean room does. The
# evaluation half has standard errors $\sqrt 2$ times the full sample's, and in this design that costs
# more than the oracle weight gains. The paper reports that the intersection is narrower than the
# sample-splitting combination when the bounds are apart; in our simulation it is narrower when they are
# close as well. We return to the training share in part E.
#
# The **Bayesian equal-tailed** limit is the worst of all near the kink: 0.80 at $\Delta = 0$, 0.88 at
# $\Delta = -0.5\sigma$, 0.92 at $-\sigma$. It sits only 0.38$\sigma$ above $U_0$ on average at
# $\Delta = 0$, because the posterior of a minimum is both shifted down and narrowed. Far apart it covers
# 0.95, like the binding study's own interval.
#
# The right panel is the same story for point estimates. At $\Delta = 0$ the plug-in minimum lands at or
# above $U_0$ only 25% of the time (both estimates must) and the posterior median 16% of the time; the
# half-median-unbiased estimator 50%, as designed. Far apart, the plug-in and the posterior median are
# unbiased in the median sense (0.50) and the half-median-unbiased estimator is conservative (0.71).
#
# ### The full set in the actual design
#
# The grid is the normal approximation for one end. Our design is a specific point on it, true
# $\Delta_U \approx -1.1\sigma$ and lower ends 20$\sigma$ apart, and the real estimates are differences of
# multinomial proportions with estimated standard errors. So we replay the whole design 20,000 times from
# the true cell shares, with a training half and an evaluation half drawn for each study, and compute every
# interval for both ends, including each study on its own. For the Bayesian interval we draw 1,000 exact
# posterior draws per replicate from the conjugate Beta marginals (each end is a difference of two
# independent Betas, and the two studies are independent), for the first 4,000 replicates, in chunks.

# %%
def split_counts(cnt, f, rng_):
    """Random training split of each (study, arm) group, as multivariate hypergeometric draws."""
    tr = np.zeros_like(cnt)
    for k in range(cnt.shape[-3]):
        for a in range(2):
            tr[..., k, a, :] = rng_.multivariate_hypergeometric(cnt[k, a], int(f * cnt[k, a].sum()))
    return tr, cnt - tr


def all_intervals(full, train, evl, z=Z):
    """Lower and upper limits of every method from count arrays [..., study, arm, cell] (full = train + eval)."""
    L, U, sL, sU = ends(full)
    Lt, Ut, sLt, sUt = ends(train)
    Le, Ue, sLe, sUe = ends(evl)
    out = {}
    for j, nm in enumerate(STUDIES):
        out[f"{nm} alone"] = (L[..., j] - z * sL[..., j], U[..., j] + z * sU[..., j])
    for nm, zz in [("naive intersection", z), ("Sidak intersection", Z_SIDAK)]:
        out[nm] = ((L - zz * sL).max(axis=-1), (U + zz * sU).min(axis=-1))
    w_u = omega_star(U[..., 0] - U[..., 1], sU[..., 0], sU[..., 1], z)
    w_l = omega_star(L[..., 1] - L[..., 0], sL[..., 0], sL[..., 1], z)
    out["plug-in combination"] = (-upper_comb(-L[..., 0], -L[..., 1], sL[..., 0], sL[..., 1], w_l, z),
                                  upper_comb(U[..., 0], U[..., 1], sU[..., 0], sU[..., 1], w_u, z))
    # weights from the training split, with standard errors scaled to the size of the evaluation split
    sc = np.sqrt(train.sum(axis=-1)[..., 0] / evl.sum(axis=-1)[..., 0])  # (..., study)
    w_u = omega_star(Ut[..., 0] - Ut[..., 1], sUt[..., 0] * sc[..., 0], sUt[..., 1] * sc[..., 1], z)
    w_l = omega_star(Lt[..., 1] - Lt[..., 0], sLt[..., 0] * sc[..., 0], sLt[..., 1] * sc[..., 1], z)
    out["split combination"] = (-upper_comb(-Le[..., 0], -Le[..., 1], sLe[..., 0], sLe[..., 1], w_l, z),
                                upper_comb(Ue[..., 0], Ue[..., 1], sUe[..., 0], sUe[..., 1], w_u, z))
    return out


R_DES = 20_000
rng_d = np.random.default_rng(RANDOM_SEED + 2)
t0 = time.time()
tr_sim = np.zeros((R_DES, 2, 2, 3), dtype=np.int64)
ev_sim = np.zeros_like(tr_sim)
for k in (0, 1):
    for a in (0, 1):
        n_t = int(F_TRAIN * N_PER_ARM[k])
        tr_sim[:, k, a] = rng_d.multinomial(n_t, P_TRUE[k, a], size=R_DES)
        ev_sim[:, k, a] = rng_d.multinomial(N_PER_ARM[k] - n_t, P_TRUE[k, a], size=R_DES)
full_sim = tr_sim + ev_sim
ints = all_intervals(full_sim, tr_sim, ev_sim)

# the Bayesian equal-tailed interval from exact conjugate draws, on the first 4,000 replicates
R_BAYES, S_BAYES = 4_000, 1_000
b_lo, b_hi = np.empty(R_BAYES), np.empty(R_BAYES)
for i0 in range(0, R_BAYES, 500):
    lo_d, hi_d = conjugate_ends(full_sim[i0:i0 + 500], S_BAYES, rng_d)  # (draws, replicates, study)
    b_lo[i0:i0 + 500] = np.quantile(lo_d.max(axis=-1), ALPHA / 2, axis=0)
    b_hi[i0:i0 + 500] = np.quantile(hi_d.min(axis=-1), 1 - ALPHA / 2, axis=0)
ints["Bayes equal-tailed"] = (b_lo, b_hi)
print(f"{R_DES:,} replicate pairs of studies (Bayes: {R_BAYES:,} x {S_BAYES:,} draws) in {time.time() - t0:.1f} s")

rows = []
for nm, (lo, hi) in ints.items():
    rows.append({"method": nm, "covers B0": ((lo <= L0_TRUE) & (hi >= U0_TRUE)).mean(),
                 "lower end ok": (lo <= L0_TRUE).mean(), "upper end ok": (hi >= U0_TRUE).mean(),
                 "covers true lift": ((lo <= THETA) & (hi >= THETA)).mean(),
                 "mean lower": lo.mean() * 100, "mean upper": hi.mean() * 100, "mean width": (hi - lo).mean() * 100})
des = pd.DataFrame(rows).set_index("method")
print(des.round(3).to_string())

# %% [markdown]
# In this design the **naive intersection** covers $B_0$ 0.898 of the time, about its nominal 0.90. That
# is the design, not the method: the lower ends are so far apart that only one study matters there, and
# at the upper end the true distance of about one $\sigma$ is far enough from the kink to cost little. The
# **Šidák intersection** covers 0.948, conservative at both ends (0.974 each) because each end has one
# clearly binding study. The **split combination** covers 0.915, above the 0.90 that Proposition 1
# guarantees, and the **plug-in combination** 0.896. The **Bayesian** interval covers 0.877, short at the
# upper end (0.920 against 0.95), exactly where the two studies are close.
#
# Widths tell the rest. Each study alone gives a valid interval for $B_0$, since its own band contains
# $B_0$, but the platform's is 6.1 points wide and the clean room's 2.2. The Šidák intersection is 1.92
# points, so reading the two studies together buys about 0.26 points, 12%, over the better study alone.
# The split combination, at 2.05, gives back half of that. Every interval contains the true lift of 2.0
# in every replicate: $\theta$ sits well inside $B_0$, and an interval for the set is a cautious interval
# for the effect.

# %% [markdown]
# ## D · What we report for the campaign
#
# The lead's question is money. The campaign cost \$1.5M and reached the 2.4 million prospects on the
# list; finance values a free-trial sign-up at \$50 of expected margin. The campaign pays for itself if
# it added at least \$1.5M / (\$50 $\times$ 2.4M) = 1.25 points of sign-ups, and the cost per incremental
# trial at a lift $\theta$ is \$1.5M / ($\theta \times$ 2.4M). The true identified set, 1.58 to 2.96
# points, clears break-even entirely; the question is what the data can show. We compute every interval
# on the observed counts, with one random 50/50 split for the split combination, and translate the ends
# into cost per trial.

# %%
rng_s = np.random.default_rng(RANDOM_SEED + 3)
tr_one, ev_one = split_counts(counts, F_TRAIN, rng_s)
real = all_intervals(counts, tr_one, ev_one)
q_lo, q_hi = np.quantile(post_L.max(1), ALPHA / 2), np.quantile(post_U.min(1), 1 - ALPHA / 2)
real["Bayes equal-tailed"] = (q_lo, q_hi)
SPEND, AUDIENCE, VALUE = 1_500_000, 2_400_000, 50.0  # campaign cost, prospects reached by the campaign, margin per trial
breakeven = SPEND / (VALUE * AUDIENCE)
rep = pd.DataFrame({nm: {"lower": float(lo) * 100, "upper": float(hi) * 100, "width": float(hi - lo) * 100}
                    for nm, (lo, hi) in real.items()}).T
rep["cost per trial at upper ($)"] = SPEND / (rep["upper"] / 100 * AUDIENCE)
rep["cost per trial at lower ($)"] = np.where(rep["lower"] > 0, SPEND / (rep["lower"].clip(lower=1e-9) / 100 * AUDIENCE), np.inf)
print(rep.round(2).to_string())
print(f"\nbreak-even lift at ${VALUE:.0f} of margin per trial: {breakeven * 100:.2f} points; "
      f"true identified set [{L0_TRUE * 100:.2f}, {U0_TRUE * 100:.2f}]")

# %%
N_SPLITS = 2_000
tr_many = np.zeros((N_SPLITS, 2, 2, 3), dtype=np.int64)
for k in (0, 1):
    for a in (0, 1):
        tr_many[:, k, a] = rng_s.multivariate_hypergeometric(counts[k, a], int(F_TRAIN * N_PER_ARM[k]), size=N_SPLITS)
many = all_intervals(np.broadcast_to(counts, tr_many.shape), tr_many, counts - tr_many)
sp_lo, sp_hi = many["split combination"]
print(f"split combination over {N_SPLITS:,} random splits of the same data: upper limit "
      f"{np.quantile(sp_hi, 0.05) * 100:.2f} to {np.quantile(sp_hi, 0.95) * 100:.2f} points (5%-95%), "
      f"lower limit {np.quantile(sp_lo, 0.05) * 100:.2f} to {np.quantile(sp_lo, 0.95) * 100:.2f}")
print(f"Sidak upper limit {real['Sidak intersection'][1] * 100:.2f}; share of splits with a lower upper limit than Sidak: "
      f"{(sp_hi < real['Sidak intersection'][1]).mean():.2f}; with a higher lower limit than Sidak: "
      f"{(sp_lo > real['Sidak intersection'][0]).mean():.2f}; with a lower limit above break-even: {(sp_lo > breakeven).mean():.2f}")
# how often a study pair of this design would show payback at 90%, and with a larger clean room
print(f"in the {R_DES:,} simulated study pairs, the Sidak lower limit clears break-even in {(ints['Sidak intersection'][0] > breakeven).mean():.2f} "
      f"of them, the split combination in {(ints['split combination'][0] > breakeven).mean():.2f}")
for mult in (1, 2, 4):
    p_ = P_TRUE[1]
    s_ = np.sqrt(p_[1, 0] * (1 - p_[1, 0]) / (mult * N_PER_ARM[1]) + (p_[0, 0] + p_[0, 2]) * (1 - p_[0, 0] - p_[0, 2]) / (mult * N_PER_ARM[1]))
    print(f"clean room with {mult * N_PER_ARM[1]:,} users per arm: se(L2) {s_ * 100:.3f} points, expected Sidak lower limit "
          f"{(L_TRUE[1] - Z_SIDAK * s_) * 100:.2f}, P(lower limit > break-even) {stats.norm.cdf((L_TRUE[1] - Z_SIDAK * s_ - breakeven) / s_):.2f}")

# %%
fig, axs = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axs[0]
order = ["platform alone", "clean room alone", "naive intersection", "Sidak intersection", "plug-in combination",
         "split combination", "Bayes equal-tailed"]
cols = [BLUE, ORANGE, RED, BLUE, ORANGE, AQUA, PURPLE]
for i, (nm, col) in enumerate(zip(order, cols)):
    lo, hi = real[nm]
    ax.plot([lo * 100, hi * 100], [-i, -i], color=col, lw=4, alpha=0.8 if nm not in ("naive intersection", "plug-in combination") else 0.35)
    ax.text(-3.4, -i, nm + (" (not valid)" if nm in ("naive intersection", "plug-in combination") else ""),
            ha="right", va="center", fontsize=9)
ax.axvspan(L0_TRUE * 100, U0_TRUE * 100, color=PURPLE, alpha=0.08, lw=0)
ax.axvline(THETA * 100, color=INK, lw=1.2)
ax.axvline(breakeven * 100, color=RED, ls=":", lw=1.2)
ax.text(breakeven * 100, 0.7, "break-even", color=RED, fontsize=8, ha="center")
ax.set_yticks([])
ax.set_xlim(-6.8, 4.2)
ax.set_ylim(-len(order) + 0.4, 1.1)
ax.set_xlabel("lift in trial sign-ups (points); shaded: true $B_0$, black: true lift")
ax.set_title("90% intervals for the identified set from the observed data")
ax = axs[1]
ax.hist(sp_hi * 100, bins=50, color=AQUA, alpha=0.7)
ax.axvline(real["Sidak intersection"][1] * 100, color=BLUE, lw=2, label="Sidak upper limit")
ax.axvline(U0_TRUE * 100, color=INK, lw=1.2, label="true $U_0$")
ax.set_xlim(min(2.9, sp_hi.min() * 100 - 0.05), sp_hi.max() * 100 + 0.05)
ax.set_xlabel("upper limit of the split combination (points)")
ax.set_title(f"The same data, {N_SPLITS:,} random splits")
ax.legend(fontsize=8);

# %% [markdown]
# The **Šidák intersection** gives **0.97 to 3.25 points**: somewhere between about \$19 and \$64 per
# incremental trial. Its lower limit is below the 1.25-point break-even, so at 90% these data do not
# show that the campaign paid for itself, although in truth it did. The reason is visible in part A: the
# lower limit comes from the clean room alone, and in this sample its lower end landed 1.6 standard errors
# below the truth. The platform, three times larger, contributes nothing at the lower end; it only caps
# the upper. The naive intersection coincides with the clean room's own interval, because the clean room
# happened to bind at both ends, and the Bayesian interval, about 1.0 to 3.1, is a little shorter than
# Šidák at the top, which is where part C found it under-covering.
#
# The split combination happens to give a higher lower limit here, 1.12, and a higher upper one, 3.44. One
# split is one coin flip, so we repeat it 2,000 times on the same counts.

# %% [markdown]
# The answer depends on the coin. Over 2,000 splits of the same data, the split combination's upper
# limit ranges from 3.11 to 3.59 points (5% to 95%) and its lower limit from 0.61 to 1.18; 40% of splits
# give a lower upper limit than Šidák's 3.25 and 35% a higher lower limit than Šidák's 0.97, and only 2%
# of splits would have put the lower limit above break-even. Two analysts with the same data and the same
# method can report visibly different intervals. Proposition 1 holds for every split, so none of them is
# wrong, but this is a cost a stakeholder will notice. If the split is used, its seed belongs in the
# analysis plan, written before the data arrive.
#
# Across repeated studies of this design, the Šidák lower limit clears break-even in 47% of them and the
# split combination's in 37%. The bottleneck is the clean room's sample size: its standard error sets the
# lower limit, and the expected limit is about $L_2 - 1.955\, s_{L,2}$. Doubling the clean room to
# 100,000 users per arm would raise the chance of showing payback to about three in four, and quadrupling
# it to 0.96; a bigger platform study would change nothing at that end.
#
# One more temptation: compute both the Šidák and the split limit and report the shorter. Each is valid
# on its own. The minimum of two valid limits is not.

# %%
# Reporting whichever upper limit is lower, after looking at both, in the Gaussian grid
rng_p = np.random.default_rng(RANDOM_SEED + 4)
rows = []
for d in (-2.0, -1.0, 0.0, 1.0, 2.0):
    lims, u0 = upper_limits(d * SIG, rng_p)
    pick = np.minimum(lims["Sidak intersection"], lims["split combination"])
    rows.append({"(U1-U2)/sigma": d, "Sidak": (lims["Sidak intersection"] >= u0).mean(),
                 "split combination": (lims["split combination"] >= u0).mean(), "shorter of the two": (pick >= u0).mean()})
print("coverage of the upper end (nominal 0.95):")
print(pd.DataFrame(rows).round(3).to_string(index=False))

# %% [markdown]
# Picking the shorter of the two after looking covers 0.921 when the ends are equal, and below 0.95 also
# at $\Delta = -2\sigma$ and $-\sigma$ (0.946 and 0.949). It is the naive intersection's mistake one level
# up: a minimum over valid limits needs its own multiplicity correction. The choice of method, like the
# split, has to be made before the data are seen.
#
# What we would send to the lead, then, is the Šidák interval with one sentence on each end. *"The
# campaign raised trial sign-ups by between about 1.0 and 3.3 points, which is between \$19 and \$64 per
# incremental trial against a break-even of \$50. The lower end comes from the clean-room study alone and
# is not tight enough to show payback; a clean room twice the size would likely settle it. The two studies
# are combined without assuming anything about the missing outcomes."* If the MMM needs a calibration
# range for the video channel, this interval, not either study's plug-in lift, is the honest one.

# %% [markdown]
# ## E · Where it needs care
#
# ### Dependent studies
#
# Both constructions lean on independence between the studies. The Šidák level multiplies two coverage
# probabilities, and the combination's variance $\omega^2 s_1^2 + (1 - \omega)^2 s_2^2$ leaves out
# $2\omega(1 - \omega)\,\mathrm{Cov}(\hat U_1, \hat U_2)$. The common way to break it is a **shared
# control group**: had the clean room compared its test arm with the platform's holdout instead of its
# own, the same holdout sign-up rate would enter both upper ends with a minus sign and make them
# positively correlated. We rerun the equal-ends case ($\Delta = 0$) with a correlation $\rho$ between the
# two studies' estimates, in both the training and evaluation halves, and add a fourth limit: the oracle
# combination with the covariance put back into its variance.

# %%
rng_e = np.random.default_rng(RANDOM_SEED + 5)
RHOS = np.round(np.linspace(-0.8, 0.9, 18), 2)
rows = []
for rho in RHOS:
    for d in (0.0, -1.0):
        lims, u0 = upper_limits(d * SIG, rng_e, r=100_000, rho=rho)
        w = omega_star(d * SIG, S1, S2, Z)
        # the oracle combination with the covariance put back into its variance
        e = rng_e.standard_normal((2, 100_000))
        u1, u2 = d * SIG + S1 * e[0], S2 * (rho * e[0] + np.sqrt(1 - rho**2) * e[1])
        fixed = w * u1 + (1 - w) * u2 + Z * np.sqrt(w**2 * S1**2 + (1 - w) ** 2 * S2**2 + 2 * w * (1 - w) * rho * S1 * S2)
        rows.append({"rho": rho, "delta": d, "Sidak intersection": (lims["Sidak intersection"] >= u0).mean(),
                     "oracle combination": (lims["oracle combination"] >= u0).mean(),
                     "split combination": (lims["split combination"] >= u0).mean(),
                     "combination with covariance": (fixed >= u0).mean()})
dep = pd.DataFrame(rows)
sel = (dep["delta"] == 0.0) & np.isin(np.round(dep["rho"], 2), [-0.8, -0.4, 0.0, 0.3, 0.6, 0.9])
print(dep[sel].drop(columns="delta").round(3).to_string(index=False))
# correlation a shared holdout would create between the two upper-end estimates in this design
c0_share = P_TRUE[0, 0, 0]
n0_shared = N_PER_ARM[0]
var_c0 = c0_share * (1 - c0_share) / n0_shared
print(f"\nif the clean room compared its test arm with the platform's holdout, corr(U1 hat, U2 hat) would be about "
      f"{var_c0 / (S1 * np.sqrt(S2**2 - P_TRUE[1, 0, 0] * (1 - P_TRUE[1, 0, 0]) / N_PER_ARM[1] + var_c0)):.2f}")

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
d0 = dep[dep["delta"] == 0.0]
for k_, col, ls in [("Sidak intersection", BLUE, "-"), ("oracle combination", AQUA, "--"),
                    ("split combination", AQUA, "-"), ("combination with covariance", ORANGE, "-.")]:
    ax.plot(d0["rho"], d0[k_], color=col, ls=ls, label=k_)
ax.axhline(1 - ALPHA / 2, color=INK, lw=0.8)
ax.set_xlabel("correlation between the two studies' estimates of the upper end")
ax.set_ylabel("P(limit $\\geq U_0$)")
ax.set_title("Dependent studies, upper ends equal ($U_1=U_2$)")
ax.legend(fontsize=8);

# %% [markdown]
# A shared holdout in this design would create a correlation of about 0.28. The two constructions react
# to it in opposite ways.
#
# The **Šidák intersection** is conservative under positive correlation, 0.952 at $\rho = 0.3$ and 0.966
# at 0.9: two positively correlated limits tend to cover together, so the probability that both cover is
# above the product. Under strong negative correlation it slips a hair, to 0.948 at $\rho = -0.8$, and it
# cannot slip further: by the union bound it covers at least $1 - \tilde\alpha = 0.949$ under any
# dependence, which the simulated 0.948 matches within its Monte Carlo error. Bonferroni, which asks each
# one-sided limit to fail with probability $\alpha/4$, is valid under any dependence, and its critical
# value is 1.960 against Šidák's 1.955. For the intersection, dependence is a rounding issue: use 1.960
# when in doubt.
#
# The **combinations** are hurt by positive correlation: the oracle covers 0.928 at $\rho = 0.3$, 0.908 at
# 0.6 and 0.892 at 0.9, and the split version 0.936, 0.919 and 0.902, because the variance they use is too
# small. With the covariance term restored the oracle covers 0.95 at every $\rho$. Negative correlation
# makes them conservative. So a combination of studies that share anything, a control group, a panel, a
# conversion pipeline, needs the covariance estimated, which in turn needs access to both studies at the
# user level.
#
# ### Unequal precision
#
# Our clean room is 1.8 times noisier than the platform at the upper end. What if one study is far noisier
# than the other? We hold $s_1$ at the platform's value, let $s_2$ grow to ten times it, and measure the
# mean distance of each upper limit above $U_0$ in units of $s_1$, both with equal ends and with the noisy
# study's end two $s_1$ below the precise one's. For comparison we add the precise study's own one-sided
# limit, which is valid for $U_0$ because $U_1 \ge U_0$.

# %%
rng_u = np.random.default_rng(RANDOM_SEED + 6)
rows = []
for ratio in (1, 2, 4, 10):
    for d_in_s1 in (0.0, 2.0):
        s1, s2 = S1, S1 * ratio
        lims, u0 = upper_limits(d_in_s1 * s1, rng_u, s1=s1, s2=s2, r=100_000)
        rows.append({"s2/s1": ratio, "(U1-U2)/s1": d_in_s1,
                     "study 1 alone": ((d_in_s1 * s1 + s1 * rng_u.standard_normal(100_000) + Z * s1) - u0).mean() / s1,
                     **{k_: (lims[k_] - u0).mean() / s1 for k_ in ["Sidak intersection", "oracle combination", "split combination"]},
                     "split coverage": (lims["split combination"] >= u0).mean()})
print("mean distance of the upper limit above U0, in units of s1:")
print(pd.DataFrame(rows).round(2).to_string(index=False))

# %% [markdown]
# With equal precision and equal ends, intersecting is worth having: 1.39 against 1.65 for study 1 alone.
# Once study 2 is twice as noisy, the Šidák intersection at equal ends (1.72) is already longer than
# study 1 alone (1.65), and at ten times it is 1.81: the extra study adds almost no information but the
# multiplicity price is still paid. When the noisy study's bound is truly tighter by $2 s_1$, it helps at
# a ratio of 1 or 2 (1.91 and 3.04 against 3.64) and stops helping by a ratio of 10 (3.70 against 3.64).
# The oracle combination slides smoothly toward the precise study and is never worse than it, but it is an
# oracle; the split version pays twice the variance on every study and falls furthest behind, 3.65 and
# 5.89 at a ratio of 10. When one study is an order of magnitude noisier, decide before the data arrive
# whether it enters the analysis at all.
#
# ### The variance scaling of the split
#
# The split has two details that are easy to get wrong. The limit must be formed with the standard
# errors of the evaluation split, $s_k/\sqrt{1 - f}$, not the full-sample $s_k$; and the weight must not
# be chosen on the data that form the limit. We compare four versions at three distances and three
# training shares: the paper's recipe; the weight computed with full-sample standard errors (the limit
# still right); the limit formed with full-sample standard errors; and weight and limit both from the
# same half, which is the plug-in combination on less data.

# %%
def split_variants(delta, rng_, f=F_TRAIN, r=200_000, s1=S1, s2=S2):
    e = rng_.standard_normal((4, r))
    ut1, ue1 = delta + s1 / np.sqrt(f) * e[0], delta + s1 / np.sqrt(1 - f) * e[1]
    ut2, ue2 = s2 / np.sqrt(f) * e[2], s2 / np.sqrt(1 - f) * e[3]
    s1e, s2e = s1 / np.sqrt(1 - f), s2 / np.sqrt(1 - f)
    u0 = min(delta, 0.0)
    v = {"as in the paper": upper_comb(ue1, ue2, s1e, s2e, omega_star(ut1 - ut2, s1e, s2e, Z), Z),
         "weights from full-sample s": upper_comb(ue1, ue2, s1e, s2e, omega_star(ut1 - ut2, s1, s2, Z), Z),
         "limit with full-sample s": upper_comb(ue1, ue2, s1, s2, omega_star(ut1 - ut2, s1e, s2e, Z), Z),
         "weight and limit from one half": upper_comb(ut1, ut2, s1 / np.sqrt(f), s2 / np.sqrt(f),
                                                     omega_star(ut1 - ut2, s1 / np.sqrt(f), s2 / np.sqrt(f), Z), Z)}
    return {k_: ((x >= u0).mean(), (x - u0).mean() / np.hypot(s1, s2)) for k_, x in v.items()}


rng_v = np.random.default_rng(RANDOM_SEED + 7)
rows = []
for d in (-2.0, 0.0, 2.0):
    for f in (0.5, 0.2, 0.1):
        for k_, (c_, e_) in split_variants(d * SIG, rng_v, f=f).items():
            rows.append({"(U1-U2)/sigma": d, "training share": f, "variant": k_, "coverage": c_, "excess/sigma": e_})
var_tab = pd.DataFrame(rows).pivot_table(index=["variant", "training share"], columns="(U1-U2)/sigma",
                                         values=["coverage", "excess/sigma"])
print(var_tab.round(3).to_string())

# %% [markdown]
# The paper's recipe covers at least 0.95 at every distance and training share. Computing the weight with
# the wrong standard errors does no harm to coverage: any weight that does not look at the evaluation data
# is allowed, and a slightly worse weight only lengthens the limit a little. Forming the limit with the
# full-sample standard errors does harm: 0.877 at $\Delta = 0$ with a 50/50 split, because the evaluation
# half's estimates are $\sqrt 2$ times noisier than the standard error used. Choosing the weight on the
# same half that forms the limit drops to 0.88 to 0.89 at $\Delta = 0$ whatever the share.
#
# The training share trades the precision of the weight against the precision of the limit. At
# $\Delta = 0$ a 10% or 20% training share puts the limit about 1.07$\sigma$ above $U_0$ against 1.18 for
# a half; at $\Delta = +2\sigma$ the smaller shares also win (1.90 against 2.15), while at $-2\sigma$ the
# 20% share is best (1.20) and the 10% share worst (1.36), its weight being too noisy to find the binding
# study. None of them reaches the Šidák intersection of part C (0.84$\sigma$ at $\Delta = 0$, 0.97 at
# $-2\sigma$, 1.65 at $+2\sigma$). In this design and these simulations the split combination never paid
# for its split. It might in a design where the two bounds are nearly equal and much better estimated by
# one fixed weight than by either study, or with more than two studies, which we have not tried.
#
# The same structure turns up whenever several partial studies measure one effect: a geo test whose
# spill-over bounds the lift from one side next to a user-level test whose leakage bounds it from the
# other, or several platforms' lift studies of a cross-platform campaign. With $K$ independent studies the
# Šidák exponent becomes $1/K$ and the multiplicity price grows, while a well-chosen combination still
# pays $z$ once, which is where the combination's case is strongest.

# %% [markdown]
# ## Summary
#
# - **Two partial studies identify more together than either alone.** With worst-case bounds for
#   missing sign-ups, the platform study bounded the lift to $-2.8$ to $+3.0$ points and the clean room
#   to 1.6 to 3.2; their intersection, 1.58 to 2.96, took one end from each and contained the true 2.0.
#   *Limit:* the gain needs studies that are weak in different places; two studies that lose the same
#   users identify little more than one.
# - **Intersecting the two 90% intervals is not a 90% interval.** When the two ends are equal, each end
#   covers $(1 - \alpha/2)^2 = 0.9025$ instead of 0.95 (0.903 in simulation). In our design the ends were
#   about one standard error apart and the naive interval happened to cover 0.898 against a nominal 0.90,
#   which is why the failure is easy to miss.
# - **The Šidák intersection is the safe default.** Critical value 1.955 instead of 1.645, coverage 0.950
#   at its worst case and 0.975 elsewhere, 0.948 for the whole set in our design; it equals the
#   Chernozhukov-Lee-Rosen procedure without inequality selection. On the observed data it gave 0.97 to
#   3.25 points, \$19 to \$64 per incremental trial, short of showing payback (1.25 points). *Limit:*
#   conservative whenever one study clearly binds, as both ends did here.
# - **The oracle combination is always shorter; the computable one was not.** The oracle weight beat
#   Šidák at every distance (0.71 against 0.84 standard errors above $U_0$ at equal ends). The plug-in
#   weight under-covered (0.886); the sample-split weight kept its promise but was the widest valid limit
#   at every distance and training share we tried, and different random splits of the same data moved its
#   upper limit from 3.1 to 3.6 points. *Limit:* one two-study design and normal approximations for the
#   sweep.
# - **The posterior of a minimum is shifted and squeezed.** With flat Dirichlet priors and $\max$/$\min$
#   as deterministics, NUTS matched the conjugate posterior, but the equal-tailed interval covered the
#   upper end only 0.80 of the time at equal ends and the whole set 0.877 in our design. The
#   half-median-unbiased estimator ($k_V(1/2) = 0.545$) landed above the true end half the time where the
#   plug-in did a quarter of the time.
# - **Dependence hurts the combination, not the intersection.** A shared holdout correlates the studies
#   (about 0.28 here); the combination without the covariance term covered 0.93 at $\rho = 0.3$ and 0.89
#   at 0.9, while Šidák stayed at or above 0.948, and Bonferroni (1.960) is valid under any dependence.
#   A much noisier second study made the Šidák intersection longer than the precise study alone.
#
# ## Try it yourself
#
# 1. **Move the upper ends together.** Change `Q_MISS` or `MISS` so that the two studies' true upper ends
#    are equal, rerun part C's design replay, and compare the naive, Šidák and Bayesian coverage of $B_0$
#    with the 0.898, 0.948 and 0.877 above. Then make the lower ends close as well, so that both ends sit
#    at the kink.
# 2. **Add CLR's inequality selection.** Before the Šidák step, drop any study whose upper end exceeds
#    the smallest one by more than $2\,k_V(1 - 0.1/\log n)\,s$ (a rule in the spirit of Chernozhukov, Lee
#    & Rosen 2013), and use $z = 1.645$ when only one study remains. How much shorter is the interval in
#    our design, and does coverage survive at $\Delta$ near 0?
# 3. **Three studies.** Add a third study, for example a geo test with 2% missing in each arm and standard
#    errors twice the clean room's, use the Šidák exponent $1/3$, and extend the oracle weight to three
#    studies by minimising $Q(\omega)$ numerically over the simplex. Does the oracle's advantage over the
#    intersection grow, and does the split combination now pay for its split?

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
