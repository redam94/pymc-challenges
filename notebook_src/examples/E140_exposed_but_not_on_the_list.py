# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E140 · Exposed but not on the list: ad lift when only some exposed customers are labelled
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: **20,000 CRM customers**, two covariates (app engagement and loyalty membership) that drive both ad exposure and spend, a platform exposure log matched to the CRM at a **55% match rate**, and a small **audit panel** in which true exposure is known. No real campaign records which unmatched customers saw the ad, so only a simulation can grade a method whose subject is exactly those customers |
# | **You will learn** | What **positive-unlabelled treatment** data are and why the matched-versus-unmatched comparison is both **confounded** and **diluted** · the dilution factor $\Pr(A=0 \mid S=0, X)$ · the **SCAR** assumption and the **match rate** $c$ from positive-unlabelled learning (Elkan & Noto 2008) · the identification formula of **Lee & Choi (2026)** derived in three lines · a PyMC model in which every outcome enters the likelihood once and the effect is a **deterministic** · why the data say nothing about $c$ (its posterior is its prior) except a **feasibility bound** $c \ge \max_x \Pr(S=1 \mid x)$, and how masking infeasible draws conditions on it · a **sensitivity curve** of the effect against the match rate · the **AIPW** estimator from the efficient influence function, its robustness to a wrong outcome model and its lack of robustness to a wrong match rate · how a match rate that depends on the customer (**SAR**) and matched customers who spend differently bias the answer, and a one-line sensitivity formula for the second |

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

RANDOM_SEED = 140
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
# A subscription retailer has just finished a four-week video campaign on a large social platform,
# and its analytics lead wants to know what the campaign did to spend. Not the platform's attributed
# conversions, which count every purchase by anyone who saw an ad, but the causal answer: how much
# more did the average customer spend in the following month because the campaign reached them? The
# number matters because the retailer's marketing mix model needs a calibration point for social
# video, and next quarter's budget split will be read off that model.
#
# The data look promising at first. Through a clean room the platform shares its exposure log, and the
# retailer matches it to its own CRM by hashed email. Every customer who appears in the matched log was
# certainly exposed. The trouble is everyone else. A customer who is not in the matched log may never
# have seen the ad, or may have seen it on an account registered under a different email, a shared
# family login, or a device that was not signed in. The platform reports that about half of the
# exposed customers it could see were matched, and the retailer cannot tell which of its unmatched
# customers belong to the other half. So the CRM splits into a **labelled** group known to be treated
# and an **unlabelled** group that mixes treated and untreated customers in unknown proportions.
#
# Machine learning has a name for this shape of data: **positive-unlabelled (PU) learning**. Elkan &
# Noto (2008) showed that a classifier trained to separate labelled from unlabelled examples is,
# under one assumption, a constant multiple of the classifier one would have trained on the true
# classes. The assumption is that labelled positives are a random sample of all positives, **selected
# completely at random (SCAR)**, so that the labelling rate $c$ does not depend on the features. **Lee &
# Choi (2026), "Causal inference with positive-unlabeled treatments" (arXiv 2612.06966)**, carry this
# idea into causal inference. Their motivating example is smoking in pregnancy and low birth weight in
# the Future of Families and Child Wellbeing Study, where some mothers who smoked report that they did
# not: a self-reported smoker certainly smoked, a self-reported non-smoker may or may not have. They give
# an identification formula for the average treatment effect that uses the labelled group, the whole
# sample, and the labelling rate, derive its efficient influence function when the treatment propensity
# is known, and discuss what is left (bounds) when matched and unmatched treated units differ in their
# outcomes.
#
# This notebook does the same for the matched exposure log. We simulate a campaign with a known effect,
# show how the two obvious comparisons go wrong, derive the identification formula, and build a PyMC
# model that carries uncertainty about the match rate through to the effect. Most of the lesson is
# about $c$: the data identify almost nothing about it, a small audit panel identifies it roughly, and
# the effect turns out to depend on it steeply. We cross-check the Bayesian answer with the paper's
# augmented inverse-probability-weighted (AIPW) estimator over 200 simulated campaigns, and finish
# with the two ways the method fails that an analyst can do something about.
#
# | part | question | tool |
# |---|---|---|
# | A | What do a matched log and an unmatched remainder look like? | a simulation with a known effect; the raw and covariate-adjusted comparisons; the dilution factor |
# | B | What do the data identify if the match rate is known? | Lemma 1 of Lee & Choi derived; a PyMC model with three likelihood pieces; prior and posterior predictive checks |
# | C | What if the match rate is only known roughly? | a Beta prior from an audit panel; the feasibility bound; masked draws; the sensitivity curve |
# | D | Does a frequentist estimator agree? | AIPW from the efficient influence function; 200 simulated campaigns; a deliberately wrong outcome model |
# | E | Where does it break? | a match rate that depends on engagement (SAR); matched customers who spend differently; a sensitivity formula |

# %% [markdown]
# ## A · A log that only knows some of the exposed
#
# ### The simulated campaign
#
# Each customer has two covariates. **Engagement** $e \in [0, 1]$ is the share of the last quarter's
# weeks in which they opened the retailer's app, drawn from a Beta(2, 2); **membership** $m$ marks the
# 35% who are in the loyalty programme. Both push exposure up, because the platform's targeting
# favours active shoppers and the retailer uploaded its members as a seed audience, and both push
# spend up for reasons that have nothing to do with the ad. That is the confounding every
# observational ad study faces, and here we know the covariates that carry it.
#
# Write $A$ for true exposure and $S$ for appearing in the matched log. Every labelled customer is
# exposed, $\Pr(A=1 \mid S=1, X) = 1$, the PU assumption. The probability of a label factorises:
#
# $$\pi_S(X) = \Pr(S=1 \mid X) = \Pr(A=1 \mid X)\,\Pr(S=1 \mid A=1, X) = \pi_A(X)\, e(X),$$
#
# where $e(X)$ is the match rate among exposed customers with covariates $X$. Under SCAR the match
# rate is a constant, $e(X) = c$, and then $\pi_A(X) = \pi_S(X) / c$. We make the label propensity a
# logistic function of engagement and membership and set $c = 0.55$, so exposure itself runs from
# about 15% for the least engaged non-members to 85% for the most engaged members. A latent trait $L$,
# "has a platform account signed in with the same email as in the CRM", decides who would be matched
# if exposed; $S = A \cdot L$.
#
# Spend over the 30 days after the campaign is
#
# $$Y = 60 + 50\,e + 25\,m + \tau(X)\,A + \varepsilon, \qquad \tau(X) = 8 + 6\,m, \qquad \varepsilon \sim \mathcal N(0, 25^2),$$
#
# in dollars: the campaign adds \$8 a month for a non-member and \$14 for a member. The estimand is the
# average treatment effect over the 20,000 customers in the CRM, the mean of $\tau(x_i)$. Spend is
# treated as Gaussian for simplicity; nothing below depends on it, since every estimator here targets
# a mean.

# %%
N = 20_000
C_TRUE = 0.55  # match rate among exposed customers (SCAR)
G_TRUE = np.array([-2.44, 1.7, 0.62])  # logit Pr(S=1 | X): intercept, engagement, member


def expit(x):
    return special.expit(x)


def simulate(rng, n=N, match=None, kappa=0.0):
    """One campaign. match(engagement) gives a customer-level match rate (SAR); kappa makes matched
    customers spend more whatever their exposure (breaks sampling independence)."""
    engagement = rng.beta(2, 2, n)
    member = rng.binomial(1, 0.35, n)
    pi_s = expit(G_TRUE[0] + G_TRUE[1] * engagement + G_TRUE[2] * member)
    match_rate = np.full(n, C_TRUE) if match is None else match(engagement)
    pi_a = pi_s / match_rate
    A = rng.binomial(1, pi_a)
    L = rng.binomial(1, match_rate)  # would be matched if exposed
    S = A * L
    tau = 8.0 + 6.0 * member
    Y = 60 + 50 * engagement + 25 * member + tau * A + kappa * (L - match_rate) + rng.normal(0, 25, n)
    return {"engagement": engagement, "member": member, "A": A, "S": S, "Y": Y, "tau": tau,
            "pi_a": pi_a, "pi_s": pi_s, "match": match_rate}


d = simulate(rng)
TRUE_ATE = d["tau"].mean()
s1 = d["S"] == 1
print(f"customers {N:,}; truly exposed {d['A'].mean():.1%}; in the matched log {d['S'].mean():.1%}; "
      f"exposed among the unmatched {d['A'][~s1].mean():.1%}")
print(f"exposure propensity pi_A from {d['pi_a'].min():.2f} to {d['pi_a'].max():.2f}; "
      f"label propensity pi_S up to {d['pi_s'].max():.3f}")
print(f"true average effect over these customers (sample ATE): ${TRUE_ATE:.2f} a month")

# %% [markdown]
# About 39% of customers were exposed and 21% are in the matched log, so the unmatched group of
# about 15,800 holds roughly 3,600 exposed customers, close to a quarter of it. The average effect
# over these customers is **\$10.08 a month**, a little above \$10 because 35% of them are members.
# The figure
# shows what the analyst sees and what is hidden: by engagement decile, how much of the unmatched
# group was in fact exposed, and mean spend in the observed groups beside the true exposed and
# unexposed.

# %%
edges = np.quantile(d["engagement"], np.linspace(0, 1, 11))
dec = np.clip(np.searchsorted(edges, d["engagement"], side="right") - 1, 0, 9)
mid = np.array([d["engagement"][dec == k].mean() for k in range(10)])
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
ax = axs[0]
share = np.array([d["A"][(dec == k) & ~s1].mean() for k in range(10)])
ax.bar(np.arange(10), share, color=ORANGE, alpha=0.8, label="exposed but unmatched")
ax.bar(np.arange(10), 1 - share, bottom=share, color=LIGHT, label="not exposed")
ax.set_xticks(np.arange(10), [f"{x:.2f}" for x in mid], fontsize=8)
ax.set_xlabel("engagement decile (mean engagement)")
ax.set_ylabel("share of the unmatched group")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("Unmatched customers: who was exposed")
ax = axs[1]
for mask, col, ls, lab in [(s1, BLUE, "-", "matched log (S=1)"), (~s1, MUTED, "-", "unmatched (S=0)"),
                           (d["A"] == 1, BLUE, ":", "truly exposed (hidden)"), (d["A"] == 0, MUTED, ":", "truly unexposed (hidden)")]:
    ax.plot(mid, [d["Y"][mask & (dec == k)].mean() for k in range(10)], color=col, ls=ls, marker="o", ms=4, label=lab)
ax.set_xlabel("engagement")
ax.set_ylabel("mean 30-day spend (\\$)")
ax.legend(fontsize=8)
ax.set_title("Mean spend: observed groups and hidden truth")
fig.suptitle("A matched exposure log: every matched customer was exposed, the rest are a mixture");

# %% [markdown]
# The left panel is the whole problem in one picture. Among the least engaged decile of unmatched
# customers about one in nine was exposed; among the most engaged it is more than two in five, since
# that is where exposure concentrates. On the right, the matched line sits close to the true exposed
# line, as it should when matching is random among the exposed, while the unmatched line sits above
# the true unexposed line, pulled up by the exposed customers it hides, and by more where engagement
# is high.
#
# ### Two quick answers
#
# The dashboard answer is the difference in mean spend between matched and unmatched customers. The
# analyst who knows about confounding regresses spend on the covariates and the match indicator
# instead, treating $S$ as if it were the treatment. We also fit the regression an oracle could run,
# with the true exposure $A$ and its interaction with membership, to show what the data would say if
# nothing were hidden.

# %%
def basis(engagement, member):
    """Cubic in standardised engagement, separately for non-members and members (8 columns)."""
    u = (engagement - 0.5) / 0.22
    P = np.column_stack([np.ones_like(u), u, u**2, u**3])
    return np.column_stack([P * (1 - member)[:, None], P * member[:, None]])


BASIS_NAMES = [f"{g}:{p}" for g in ("non-member", "member") for p in ("1", "u", "u2", "u3")]
B = basis(d["engagement"], d["member"])
raw = d["Y"][s1].mean() - d["Y"][~s1].mean()
coef_s = np.linalg.lstsq(np.column_stack([B, d["S"]]), d["Y"], rcond=None)[0]
coef_a = np.linalg.lstsq(np.column_stack([B, d["A"], d["A"] * d["member"]]), d["Y"], rcond=None)[0]
oracle = coef_a[-2] + coef_a[-1] * d["member"].mean()
dilution = np.mean((1 - d["pi_a"]) / (1 - d["pi_s"]))
print(f"matched minus unmatched, raw:              ${raw:6.2f}")
print(f"regression on X and S (S as treatment):    ${coef_s[-1]:6.2f}")
print(f"oracle regression on X and true exposure:  ${oracle:6.2f}")
print(f"truth (sample ATE):                        ${TRUE_ATE:6.2f}")
print(f"average dilution factor Pr(A=0 | S=0, X):  {dilution:.3f}  -> diluted truth ${TRUE_ATE * dilution:.2f}")

# %% [markdown]
# The raw difference says **\$15.6**, half again the truth, because matched customers are the engaged
# ones and would have spent more anyway. Adjusting for the covariates removes the confounding and
# overshoots in the other direction: **\$7.7**, about a quarter below the truth. The oracle, which sees
# true exposure, recovers \$10.10, within a few cents of \$10.08.
#
# The second error is not noise and does not shrink with more customers; it is arithmetic. Within a
# covariate cell, the matched customers are a random sample of the exposed, so their mean is
# $\mu_1(X) = E(Y \mid A=1, X)$. The unmatched mean is a mixture: with $\pi_S = c\,\pi_A$,
#
# $$\mu_{S0}(X) = E(Y \mid S=0, X) = \frac{(1-c)\,\pi_A\,\mu_1 + (1-\pi_A)\,\mu_0}{1 - \pi_S},$$
#
# where $\mu_0(X) = E(Y \mid A=0, X)$. Subtracting,
#
# $$\mu_1 - \mu_{S0} = \frac{(1 - \pi_S)\mu_1 - (1-c)\pi_A\mu_1 - (1-\pi_A)\mu_0}{1-\pi_S}
# = \frac{1-\pi_A}{1-\pi_S}\,(\mu_1 - \mu_0),$$
#
# since $1 - \pi_S - (1-c)\pi_A = 1 - \pi_A$. The adjusted matched-versus-unmatched contrast is the
# true effect multiplied by $(1-\pi_A)/(1-\pi_S) = \Pr(A=0 \mid S=0, X)$, the share of the unmatched
# who are really unexposed. Averaged over customers that factor is 0.77 here, and the average of
# $\tau(X)$ times it, \$7.75, is what the regression is estimating. The more of the exposed the log misses, and the more
# exposure there is, the worse it gets. The same algebra is the key to the fix: if we know how much
# of the unmatched group is exposed, we can undo the dilution.

# %% [markdown]
# ## B · Identification when the match rate is known
#
# ### Lemma 1
#
# Lee & Choi's assumptions are the usual ones for an observational effect, consistency, no
# interference, no unmeasured confounding of exposure given $X$, and strict positivity for both $A$
# and $S$, plus two that are specific to labels. The PU assumption says labels are only given to the
# treated. **Sampling independence** says that among the exposed with the same covariates, matched and
# unmatched customers have the same outcome distribution, $S \perp Y \mid A=1, X$, so
# $E(Y \mid S=1, X) = E(Y \mid A=1, X) = \mu_1(X)$. This is the assumption that lets the matched group
# stand in for all the exposed, and in part E it is the one we break.
#
# The derivation takes three lines. By the law of total probability over the hidden exposure,
#
# $$E(Y \mid X) = \pi_A(X)\,\mu_1(X) + (1-\pi_A(X))\,\mu_0(X).$$
#
# Solve for $\mu_0$ and subtract it from $\mu_1$:
#
# $$\mu_1 - \mu_0 = \mu_1 - \frac{E(Y \mid X) - \pi_A \mu_1}{1 - \pi_A} = \frac{\mu_1 - E(Y\mid X)}{1-\pi_A}.$$
#
# Averaging over $X$ and using no unmeasured confounding to read $\mu_1 - \mu_0$ as the conditional
# effect gives their **Lemma 1**:
#
# $$\tau = E\left[\frac{E(Y \mid S=1, X) - E(Y \mid X)}{1 - \pi_A(X)}\right], \qquad \pi_A(X) = \pi_S(X)/c \text{ under SCAR}.$$
#
# Three functions are needed: the matched-group regression, the regression of spend on covariates in
# the whole sample, and the label propensity, which the data identify, plus the constant $c$, which
# they do not. The unexposed mean $\mu_0$ never appears, and neither does the unmatched mean
# $\mu_{S0}$ as such. Strict positivity matters in a very concrete way: the effect is weighted by
# $1/(1 - \pi_A)$, which blows up for customers who were almost certain to be exposed, because the
# unexposed version of them is almost never seen.
#
# ### A model in which every outcome counts once
#
# A Bayesian model needs a likelihood, and fitting one regression on the matched customers and
# another on everyone would use the matched customers' spend twice. We parameterise $E(Y \mid X)$
# through the two disjoint observed groups instead:
#
# $$E(Y \mid X) = \pi_S\,\mu_1 + (1-\pi_S)\,\mu_{S0}, \qquad\text{so}\qquad
# \tau = E\left[\frac{(1-\pi_S)\,\big(\mu_1 - \mu_{S0}\big)}{1 - \pi_S/c}\right],$$
#
# which is Lemma 1 written in the observed groups and, by the dilution identity above, exactly undoes
# the dilution. The model has three independent likelihood pieces: a logistic regression of the label
# on engagement and membership for all 20,000 customers, a regression of spend on the matched 4,200,
# and a regression of spend on the unmatched 15,800. Both spend regressions use the same flexible
# basis, a cubic in engagement for members and non-members separately, because $\mu_{S0}$ is a
# mixture whose shape is not linear even when $\mu_0$ and $\mu_1$ are. The effect is a deterministic,
# averaged over the 20,000 customers' covariates, so it targets the sample average effect we printed
# above.
#
# One flattering choice is worth saying aloud: we generated the label propensity as a logistic
# function of the two covariates, so the logistic label model is correctly specified. With real data
# the label model should be as flexible as the outcome models, since an error in $\pi_S$ is divided by
# $1 - \pi_S/c$ along with everything else.
#
# The priors are weakly informative on the dollar scale: the cubic's intercepts centre on \$90 with a
# standard deviation of \$40, higher-order terms shrink towards zero, and the label intercept centres
# on a 20% label rate.

# %%
def pu_model(d, c):
    """Lemma 1 of Lee & Choi (2026) as a PyMC model. c is a known match rate (float) or a Beta prior (a, b)."""
    n = len(d["Y"])
    Xg = np.column_stack([np.ones(n), d["engagement"], d["member"]])
    Bd = basis(d["engagement"], d["member"])
    lab = d["S"] == 1
    coords = {"label_coef": ["intercept", "engagement", "member"], "basis": BASIS_NAMES}
    b_mu, b_sd = np.tile([90.0, 0, 0, 0], 2), np.tile([40.0, 15, 8, 4], 2)
    with pm.Model(coords=coords) as m:
        g = pm.Normal("g", mu=np.array([-1.5, 0.0, 0.0]), sigma=1.5, dims="label_coef")
        eta = pt.dot(Xg, g)
        pm.Bernoulli("s", logit_p=eta, observed=d["S"])
        b1 = pm.Normal("b1", mu=b_mu, sigma=b_sd, dims="basis")
        sd1 = pm.HalfNormal("sd1", 40.0)
        pm.Normal("y1", mu=pt.dot(Bd[lab], b1), sigma=sd1, observed=d["Y"][lab])
        b0 = pm.Normal("b0", mu=b_mu, sigma=b_sd, dims="basis")
        sd0 = pm.HalfNormal("sd0", 40.0)
        pm.Normal("y0", mu=pt.dot(Bd[~lab], b0), sigma=sd0, observed=d["Y"][~lab])
        if isinstance(c, tuple):
            c = pm.Beta("c", alpha=c[0], beta=c[1])
        pi_s = pm.math.sigmoid(eta)
        pi_a = pi_s / c
        mu1, mu_s0 = pt.dot(Bd, b1), pt.dot(Bd, b0)
        pm.Deterministic("tau", pt.mean((1 - pi_s) * (mu1 - mu_s0) / (1 - pi_a)))
        pm.Deterministic("diluted", pt.mean(mu1 - mu_s0))  # the same formula at c = 1
        pm.Deterministic("max_pi_s", pt.max(pi_s))
        pm.Deterministic("mean_w", pt.mean(1 / (1 - pi_a)))  # E[1 / (1 - pi_A)], used in part E
    return m


model_b = pu_model(d, C_TRUE)
with model_b:
    prior_b = pm.sample_prior_predictive(draws=300, random_seed=RANDOM_SEED)
pr = prior_b.prior
pp = prior_b.prior_predictive
fig, axs = plt.subplots(1, 3, figsize=(13, 3.3))
axs[0].hist(pp["s"].values.mean(axis=-1).ravel(), bins=40, color=MUTED)
axs[0].axvline(d["S"].mean(), color=INK, ls="--")
axs[0].set_title("share in the matched log")
axs[1].hist(pp["y1"].values.mean(axis=-1).ravel(), bins=40, color=BLUE, alpha=0.6, label="matched")
axs[1].hist(pp["y0"].values.mean(axis=-1).ravel(), bins=40, color=MUTED, alpha=0.6, label="unmatched")
axs[1].axvline(d["Y"][s1].mean(), color=BLUE, ls="--")
axs[1].axvline(d["Y"][~s1].mean(), color=INK, ls="--")
axs[1].legend(fontsize=8)
axs[1].set_title("mean spend (\\$)")
axs[2].hist(pr["max_pi_s"].values.ravel(), bins=40, color=MUTED)
axs[2].axvline(C_TRUE, color=RED, ls="-", label="c = 0.55")
axs[2].legend(fontsize=8)
axs[2].set_title("largest label propensity in the CRM")
fig.suptitle("Prior predictive checks (dashed: observed)");
print(f"prior draws with some customer's pi_S above c (pi_A > 1 somewhere): {(pr['max_pi_s'].values > C_TRUE).mean():.2f}")
del prior_b, pr, pp

# %% [markdown]
# The prior allows label rates from almost none to almost all, with most of its mass below a half,
# and mean spends from about zero to \$170, a wide but not absurd range around what we observe. The
# third panel previews part C. In about a third of the prior draws (37%), some customer has a label
# propensity above $c = 0.55$, which would
# make their exposure probability $\pi_S/c$ greater than one. The logistic prior knows nothing about
# the constraint $\pi_S \le c$; the data will have to enforce it. We sample with nutpie, PyMC's default
# here, four chains of 1,000 draws.

# %%
t0 = time.time()
with model_b:
    idata_b = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
print(f"sampled in {time.time() - t0:.0f} s; tuning steps {idata_b.posterior.attrs.get('tuning_steps')}; "
      f"divergences {int(idata_b.sample_stats['diverging'].sum())}")
summ_b = pd.concat([az.summary(idata_b, var_names=[k_], round_to=4) for k_ in ["g", "sd1", "sd0", "tau", "diluted", "max_pi_s"]])
print(summ_b.to_string())
print(f"smallest bulk ESS over all free parameters: "
      f"{min(az.summary(idata_b, var_names=[k_])['ess_bulk'].min() for k_ in ['g', 'b1', 'b0', 'sd1', 'sd0']):.0f}")

# %% [markdown]
# The sampler has nothing to complain about: no divergences, $\hat R$ no larger than 1.005, and bulk ESS
# above 1,400 for every free parameter. The label coefficients land within about one posterior
# standard deviation of the true $(-2.44, 1.7, 0.62)$, both residual standard deviations at \$25.2
# against a true \$25, and the largest label propensity in the CRM is 0.45 (0.47 in truth), safely
# below $c = 0.55$. The effect itself is **\$10.2 with a posterior standard deviation of \$0.6**,
# and its 89% interval, \$9.2 to \$11.1, covers the true \$10.08. The diluted contrast, the same
# formula at $c = 1$, reproduces the regression's \$7.6 to \$7.7.
#
# Before we read more into the effect, a posterior predictive check. We replicate the labels and the
# spends from 400 posterior draws and compare, by engagement decile, the label rate and the mean spend
# of each group with what was observed.

# %%
thin_b = idata_b.isel(draw=slice(None, None, 10))
with model_b:
    ppc = pm.sample_posterior_predictive(thin_b, var_names=["s", "y1", "y0"], random_seed=RANDOM_SEED, progressbar=False)
ppd = ppc.posterior_predictive
s_rep = ppd["s"].values.reshape(-1, N)
y1_rep = ppd["y1"].values.reshape(-1, s1.sum())
y0_rep = ppd["y0"].values.reshape(-1, (~s1).sum())
oh = np.eye(10)[dec]
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
rate_rep = s_rep @ oh / oh.sum(axis=0)
axs[0].fill_between(mid, *np.quantile(rate_rep, [0.03, 0.97], axis=0), color=BLUE, alpha=0.3, lw=0, label="replicated (94%)")
axs[0].plot(mid, d["S"] @ oh / oh.sum(axis=0), "o", color=INK, ms=4, label="observed")
axs[0].set_xlabel("engagement")
axs[0].set_title("share in the matched log")
axs[0].legend(fontsize=8)
for rep, mask, col, lab in [(y1_rep, s1, BLUE, "matched"), (y0_rep, ~s1, MUTED, "unmatched")]:
    ohm = oh[mask]
    mean_rep = rep @ ohm / ohm.sum(axis=0)
    axs[1].fill_between(mid, *np.quantile(mean_rep, [0.03, 0.97], axis=0), color=col, alpha=0.3, lw=0)
    axs[1].plot(mid, d["Y"][mask] @ ohm / ohm.sum(axis=0), "o", color=col, ms=4, label=f"{lab}: observed")
axs[1].set_xlabel("engagement")
axs[1].set_title("mean spend (\\$), bands: replicated 94%")
axs[1].legend(fontsize=8)
fig.suptitle("Posterior predictive check by engagement decile");
cover = np.mean([(lo <= ob <= hi) for lo, hi, ob in zip(*np.quantile(rate_rep, [0.03, 0.97], axis=0), d["S"] @ oh / oh.sum(axis=0))])
print(f"label-rate deciles inside the 94% band: {cover:.0%}")
del ppc, ppd, s_rep, y1_rep, y0_rep, thin_b

# %% [markdown]
# The replicated label rates and group means follow the observed ones across the engagement range;
# all ten observed label rates sit inside their 94% bands.
# A check like this can only confirm that the model describes what was observed: the matched log and
# the two groups' spending. It cannot see the split of the unmatched group into exposed and unexposed,
# which is exactly what the match rate supplies from outside the data. The next figure puts the
# estimates side by side.

# %%
post_b = az.extract(idata_b, var_names=["tau", "diluted"])
tau_b = post_b["tau"].values
fig, ax = plt.subplots(figsize=(9, 3.2))
rows = [("raw matched - unmatched", raw, None), ("regression on X and S", coef_s[-1], None),
        ("Lemma 1 posterior, c known", np.median(tau_b), np.quantile(tau_b, [0.03, 0.97])),
        ("oracle: regression on true A", oracle, None)]
for i, (lab, val, iv) in enumerate(rows):
    if iv is not None:
        ax.plot(iv, [i, i], color=BLUE, lw=4, alpha=0.5)
    ax.plot(val, i, "o", color=BLUE if iv is not None else MUTED, ms=7)
ax.axvline(TRUE_ATE, color=INK, lw=1.5, label="true average effect")
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.set_xlabel("effect on 30-day spend (\\$ per customer)")
ax.legend(fontsize=8, loc="center right")
ax.set_title("Four answers to one question (bar: 94% posterior interval)");
print(f"Lemma 1 posterior: median ${np.median(tau_b):.2f}, sd ${tau_b.std():.2f}, "
      f"94% interval [{np.quantile(tau_b, 0.03):.2f}, {np.quantile(tau_b, 0.97):.2f}]")

# %% [markdown]
# With the match rate known, the matched log and the unmatched remainder land where an analyst who
# could see every exposure lands: **\$10.2, 94% interval about \$9.0 to \$11.3**, beside the oracle's
# \$10.10. The price of the hidden exposures is variance, not bias: the unmatched group's mean has to
# be unmixed, and the unmixing weight $1/(1-\pi_A)$ inflates noise where exposure is likely. But all
# of this rests on knowing $c$ exactly, and nobody does.

# %% [markdown]
# ## C · The match rate is only known roughly
#
# ### What the data say about $c$
#
# Look at where $c$ enters the model: only in the deterministic. The label likelihood depends on
# $\pi_S$, the spend likelihoods on $\mu_1$ and $\mu_{S0}$, and none of them on how $\pi_S$ splits
# into $\pi_A$ and $c$. A customer in the log with exposure probability 0.4 and match rate 0.55
# produces the same data as one with exposure probability 0.55 and match rate 0.4. So the posterior of
# $c$ is its prior, with one exception: because $\pi_A = \pi_S / c$ is a probability, $c$ must be at
# least the largest label propensity among the customers, $c \ge \max_x \pi_S(x)$. That is all the
# observed data contribute.
#
# PU learning has a shortcut that we should not take. The simplest estimator of $c$ in Elkan & Noto
# (2008) averages the label classifier's output over the labelled examples. It is exact when every
# example that could be labelled is certainly positive, that is, when exposed and unexposed customers
# never share the same covariates. Causal inference requires the opposite, strict positivity, and
# under positivity this average is the mean of $c\,\pi_A(X)$ over the labelled, which is below $c$.

# %%
Xg = np.column_stack([np.ones(N), d["engagement"], d["member"]])


def logit_fit(X, s, iters=25):
    """Logistic regression by Newton's method."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = expit(X @ b)
        b += np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (s - p))
    return b


pi_s_hat = expit(Xg @ logit_fit(Xg, d["S"]))
c_en = pi_s_hat[s1].mean()
print(f"Elkan-Noto shortcut: c = {c_en:.3f}; largest fitted label propensity {pi_s_hat.max():.3f}; "
      f"customers whose pi_A would exceed 1: {(pi_s_hat > c_en).mean():.0%}")

# %% [markdown]
# The shortcut gives $c = 0.24$, less than half the truth, and it fails our own feasibility bound: it
# would make the exposure probability exceed one for a third of the customers. In a causal problem, $c$ has
# to come from outside the data.
#
# ### An audit panel
#
# The retailer has one outside source. For a small research panel the platform shared complete
# exposure through the clean room. Of the 60 panel members the platform knows were exposed, 33 turned
# up in the matched log. With a flat prior that gives $c \sim \mathrm{Beta}(34, 28)$, mean 0.55 and
# standard deviation 0.06, which we put into the model in place of the known value. The panel is
# assumed to be a random sample of exposed customers; part E shows what happens when it is not.

# %%
AUDIT_N, AUDIT_M = 60, 33
AUDIT = (1 + AUDIT_M, 1 + AUDIT_N - AUDIT_M)
print(f"audit prior Beta{AUDIT}: mean {AUDIT[0] / sum(AUDIT):.3f}, sd {stats.beta(*AUDIT).std():.3f}, "
      f"94% interval {np.round(stats.beta(*AUDIT).ppf([0.03, 0.97]), 3)}")
t0 = time.time()
with pu_model(d, AUDIT):
    idata_c = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
print(f"sampled in {time.time() - t0:.0f} s; divergences {int(idata_c.sample_stats['diverging'].sum())}; "
      f"max r_hat (free parameters) {max(float(az.summary(idata_c, var_names=[k_])['r_hat'].max()) for k_ in ['g', 'b1', 'b0', 'c']):.3f}")
post_c = az.extract(idata_c, var_names=["c", "tau", "max_pi_s"])
c_draw, tau_draw, maxs_draw = (post_c[k_].values for k_ in ("c", "tau", "max_pi_s"))
feasible = c_draw > maxs_draw
print(f"posterior of c: mean {c_draw.mean():.3f}, sd {c_draw.std():.3f} (the prior: {AUDIT[0] / sum(AUDIT):.3f}, {stats.beta(*AUDIT).std():.3f})")
print(f"draws with c below the largest label propensity (infeasible): {1 - feasible.mean():.3f}")
print(f"tau in infeasible draws: median {np.median(tau_draw[~feasible]):.1f}, range [{tau_draw[~feasible].min():.0f}, {tau_draw[~feasible].max():.0f}]")
tf = tau_draw[feasible]
print(f"tau in feasible draws: median ${np.median(tf):.2f}, 94% interval [{np.quantile(tf, 0.03):.2f}, {np.quantile(tf, 0.97):.2f}], "
      f"89% interval [{np.quantile(tf, 0.055):.2f}, {np.quantile(tf, 0.945):.2f}]")
print(f"feasible c: mean {c_draw[feasible].mean():.3f}, smallest {c_draw[feasible].min():.3f}")
print(f"largest label propensity: mean {maxs_draw.mean():.4f} over all draws, {maxs_draw[feasible].mean():.4f} over feasible draws")

# %% [markdown]
# Sampling is again clean, and the posterior of $c$ is the audit prior up to sampling error (mean 0.549
# against 0.548, standard deviation 0.066 against 0.063): the 20,000 customers taught the model nothing
# about the match rate. In about 7% of the draws $c$ fell
# below that draw's largest label propensity. Those draws are not merely unlikely, they describe a
# world in which some customer has an exposure probability above one, and the effect they compute is
# nonsense, running in some draws to hundreds of dollars or more, of either sign, because $1 - \pi_S/c$
# changes sign for some customers.
#
# We drop them. This is not a patch. The constraint $c \ge \max \pi_S$ is an indicator function that
# multiplies the joint posterior, and keeping only the draws that satisfy it is rejection sampling from
# exactly that constrained posterior. In principle it also shifts the posterior of the label model,
# since whether a draw is feasible depends on its $\pi_S$ as well as on $c$; rejection handles that
# too, and here the shift is negligible (the mean largest label propensity moves in the fourth
# decimal). The
# alternative, a `pm.Potential` of $-\infty$ outside the feasible set, would put a hard wall into the
# sampler's path and buy divergences for no gain. Rejection works here because only 7% of draws are
# lost; if most draws were infeasible, the audit and the data would be in conflict, and that conflict
# would be the finding.
#
# The feasible draws give an effect of **\$10.1 with a 94% interval from \$8.5 to about \$12.7**: the
# same centre as before and an interval nearly twice as wide, skewed upwards (about \$1.7 below the
# median and \$2.5 above). The figure shows why.

# %%
C_GRID = np.linspace(0.42, 1.0, 59)
gb = az.extract(idata_b, var_names=["g"], num_samples=500, random_seed=RANDOM_SEED).values.T
b1b = az.extract(idata_b, var_names=["b1"], num_samples=500, random_seed=RANDOM_SEED).values.T
b0b = az.extract(idata_b, var_names=["b0"], num_samples=500, random_seed=RANDOM_SEED).values.T
curve = np.full((len(gb), len(C_GRID)), np.nan)
for k_ in range(len(gb)):
    ps = expit(Xg @ gb[k_])
    a = (1 - ps) * (B @ b1b[k_] - B @ b0b[k_])
    ok = C_GRID > ps.max()
    curve[k_, ok] = (a[None, :] / (1 - ps[None, :] / C_GRID[ok, None])).mean(axis=1)
q_curve = np.nanquantile(curve, [0.03, 0.5, 0.97], axis=0)

fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axs[0]
ax.fill_between(C_GRID, q_curve[0], q_curve[2], color=BLUE, alpha=0.25, lw=0, label="effect if c were known (94%)")
ax.plot(C_GRID, q_curve[1], color=BLUE)
ax.scatter(c_draw[feasible][::8], tau_draw[feasible][::8], s=4, color=INK, alpha=0.35, label="posterior draws with the audit prior")
ax.axhline(TRUE_ATE, color=INK, lw=1.2, label="true effect")
ax.axvline(C_TRUE, color=RED, lw=1, alpha=0.7, label="true c")
ax.axvspan(*np.quantile(maxs_draw, [0.03, 0.97]), color=ORANGE, alpha=0.3, lw=0, label="feasibility bound max $\\pi_S$ (94%)")
ax.axvspan(*stats.beta(*AUDIT).ppf([0.03, 0.97]), color=LIGHT, alpha=0.5, lw=0, zorder=0, label="audit 94% interval for c")
ax.set_ylim(6, 16)
ax.set_xlabel("match rate c")
ax.set_ylabel("average effect (\\$)")
ax.legend(fontsize=7, loc="upper right")
ax.set_title("The effect as a function of the match rate")
ax = axs[1]
ax.hist(tau_b, bins=50, range=(6, 16), density=True, color=BLUE, alpha=0.5, label="c known")
ax.hist(tf, bins=50, range=(6, 16), density=True, color=ORANGE, alpha=0.5, label="c from the audit (feasible draws)")
ax.axvline(TRUE_ATE, color=INK, lw=1.2)
ax.set_xlabel("average effect (\\$)")
ax.legend(fontsize=8)
ax.set_title("Posterior of the effect")
fig.suptitle("A rough match rate: the data fix the curve, the audit decides where on it we stand");
for cv in (0.45, 0.50, 0.55, 0.60, 0.70, 1.0):
    j = int(np.argmin(np.abs(C_GRID - cv)))
    print(f"c = {cv:.2f}: effect median ${q_curve[1, j]:.2f} (94% [{q_curve[0, j]:.2f}, {q_curve[2, j]:.2f}]), "
          f"draws feasible {np.isfinite(curve[:, j]).mean():.2f}")

# %% [markdown]
# The left panel separates the two sources of uncertainty. The blue band is what the 20,000 customers
# identify: for each match rate, a range \$2 to \$3 wide. It runs from about \$7.7 at $c = 1$, the
# diluted contrast that pretends every exposed customer was matched, through \$10.2 at the true 0.55
# and \$11.2 at 0.50, to about \$12.8 at $c = 0.45$, and it turns upwards and widens as $c$ approaches the
# orange feasibility bound, where the customers most likely to be exposed get large weights
# $1/(1-\pi_A)$. At $c = 0.45$ only half of the posterior draws are still feasible. The black draws
# are the posterior with the audit prior: the same curve, smeared along its length by the audit's
# uncertainty about $c$. Because the curve is steeper on the left, the 22% of the audit's mass below
# 0.50 produces the longer upper tail of the posterior on the right.
#
# The asymmetry is the practical lesson. An audit that overstates the match rate makes the campaign
# look a little worse; one that understates it can make the campaign look much better, and near the
# feasibility bound the answer depends on a handful of customers who were almost certain to be
# exposed. The grey band narrows only with the square root of the panel size: a panel of 240 exposed
# customers at the same match rate would put $c$ within about 0.49 to 0.61. If the analytics lead has
# one thing to ask the platform for, it is a bigger audit, not more CRM rows.

# %% [markdown]
# ## D · A frequentist cross-check: AIPW
#
# ### The efficient influence function
#
# Lee & Choi derive the efficient influence function of $\tau$ when $\pi_A$ is known. With
# $\mu_1(X) = E(Y \mid S=1, X)$ it is
#
# $$\psi = \frac{1}{1-\pi_A(X)}\left\{\frac{S\,(Y - \mu_1(X))}{\pi_S(X)} + \mu_1(X) - Y\right\} - \tau,$$
#
# and the AIPW estimator is the sample mean of the braces divided by $1 - \hat\pi_A$, with fitted
# nuisance functions plugged in. It is worth seeing why it works. Given $X$, the first term in the
# braces has mean $\mu_1 - \tilde\mu_1$ for any working outcome model $\tilde\mu_1$, because the matched
# customers' residuals are reweighted by the inverse label propensity, and $\tilde\mu_1 - Y$ has mean
# $\tilde\mu_1 - E(Y\mid X)$. The working model cancels, leaving $(\mu_1 - E(Y \mid X))/(1 - \pi_A)$, the
# integrand of Lemma 1. So **a wrong outcome model does no harm if the label propensity is right**,
# and a wrong label propensity in the inverse weight does no harm if the outcome model is right,
# since then the weighted residuals have mean zero anyway. Neither statement covers the factor
# $1/(1-\pi_A)$ in front, which depends on $c$ and on $\pi_S$ together: an error in $c$ passes straight
# through to the answer. Notice also that the AIPW estimator needs no model for $E(Y \mid X)$ or for
# the unmatched group at all; the raw outcome $Y$ stands in for it.
#
# We fit the nuisance functions by maximum likelihood, the logistic label model by Newton's method and
# $\mu_1$ by least squares on the matched customers with the same cubic basis, and take the standard
# error as the standard deviation of $\psi$ over $\sqrt n$. That standard error treats $\pi_A$ as known,
# as Lemma 2 does, while we estimate it; a simulation will tell us whether that matters.

# %%
def nuisance(d, c, outcome="cubic"):
    n = len(d["Y"])
    X_ = np.column_stack([np.ones(n), d["engagement"], d["member"]])
    pi_s = expit(X_ @ logit_fit(X_, d["S"]))
    lab = d["S"] == 1
    B_ = basis(d["engagement"], d["member"]) if outcome == "cubic" else np.ones((n, 1))  # "flat": a wrong outcome model
    mu1 = B_ @ np.linalg.lstsq(B_[lab], d["Y"][lab], rcond=None)[0]
    mu_s0 = B_ @ np.linalg.lstsq(B_[~lab], d["Y"][~lab], rcond=None)[0]
    return pi_s, mu1, mu_s0, pi_s / c


def aipw(d, c, outcome="cubic", pi_a=None):
    """AIPW of Lee & Choi's Lemma 2; pi_a overrides pi_S / c (used for a stratified audit in part E)."""
    pi_s, mu1, _, pa = nuisance(d, c, outcome)
    pa = pa if pi_a is None else pi_a
    psi = (d["S"] * (d["Y"] - mu1) / pi_s + mu1 - d["Y"]) / (1 - pa)
    return psi.mean(), psi.std() / np.sqrt(len(psi))


def plug_in(d, c, outcome="cubic"):
    """Lemma 1 with regressions plugged in (the frequentist twin of the PyMC model)."""
    pi_s, mu1, mu_s0, pa = nuisance(d, c, outcome)
    return np.mean((1 - pi_s) * (mu1 - mu_s0) / (1 - pa))


est, se = aipw(d, C_TRUE)
print(f"AIPW, c known: ${est:.2f} +- {se:.2f} (95% CI [{est - 1.96 * se:.2f}, {est + 1.96 * se:.2f}]); "
      f"plug-in Lemma 1 ${plug_in(d, C_TRUE):.2f}")
print(f"Bayesian, c known: posterior mean ${tau_b.mean():.2f}, sd {tau_b.std():.2f}; truth ${TRUE_ATE:.2f}")

# %% [markdown]
# On this campaign AIPW gives **\$10.17 with a standard error of \$0.60**, the plug-in version of
# Lemma 1 gives the same \$10.17, and both match the Bayesian posterior mean and standard deviation
# within a few cents. With
# 20,000 customers and weakly informative priors that is what we should expect: the posterior is
# close to the sampling distribution of the efficient estimator.
#
# One campaign cannot show bias or coverage. We simulate 200 more from the same population, with new
# customers each time, and run four estimators on each: the plug-in and AIPW with the cubic outcome
# model, and both again with a deliberately wrong outcome model that ignores the covariates and fits a
# single mean per group.

# %%
rng_d = np.random.default_rng(RANDOM_SEED + 1)
REPS = 200
rec = []
t0 = time.time()
for r in range(REPS):
    dd = simulate(rng_d)
    row = {"truth": dd["tau"].mean()}
    for oc in ("cubic", "flat"):
        e_, s_ = aipw(dd, C_TRUE, oc)
        row[f"AIPW, {oc}"], row[f"se AIPW, {oc}"] = e_, s_
        row[f"plug-in, {oc}"] = plug_in(dd, C_TRUE, oc)
    rec.append(row)
rec = pd.DataFrame(rec)
print(f"{REPS} campaigns in {time.time() - t0:.0f} s")
rep_tab = []
for k_ in ["plug-in, cubic", "AIPW, cubic", "plug-in, flat", "AIPW, flat"]:
    err = rec[k_] - rec["truth"]
    row = {"estimator": k_, "bias": err.mean(), "sd over campaigns": err.std(), "rmse": np.sqrt((err**2).mean())}
    if k_.startswith("AIPW"):
        se_ = rec["se " + k_]
        row.update({"mean SE": se_.mean(), "95% coverage": (np.abs(err) < 1.96 * se_).mean()})
    rep_tab.append(row)
print(pd.DataFrame(rep_tab).round(3).to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(9, 3.4))
labs = ["plug-in, cubic", "AIPW, cubic", "plug-in, flat", "AIPW, flat"]
ax.boxplot([rec[k_] - rec["truth"] for k_ in labs], orientation="horizontal", widths=0.5,
           medianprops={"color": INK}, flierprops={"markersize": 3})
ax.set_yticks(range(1, 5), ["Lemma 1 plug-in, cubic outcome", "AIPW, cubic outcome",
                            "Lemma 1 plug-in, wrong outcome", "AIPW, wrong outcome"])
ax.axvline(0, color=RED, lw=1)
ax.set_xlabel("estimate minus true effect (\\$), 200 simulated campaigns")
ax.set_title("AIPW survives a wrong outcome model; the plug-in does not");

# %% [markdown]
# With the right outcome model both estimators are unbiased to within simulation noise (bias of
# $-$\$0.03 against a spread of \$0.60), and the AIPW standard error, \$0.61 on average, matches the
# spread across campaigns, with 95% intervals covering the truth in 95.5% of the 200 campaigns. Estimating $\pi_S$ does not spoil
# the standard error here, which is reassuring but specific to a correctly specified logistic label
# model with three coefficients.
#
# With the wrong outcome model the plug-in collapses: it is off by about \$11.5, because a single mean
# per group puts all the confounding back. AIPW is untouched, with the same bias and the same spread
# as before, since the inverse-propensity term repairs what the outcome model gets wrong. Its standard
# error becomes conservative (\$0.79 against an actual spread of \$0.60, coverage 99.5%). That
# is the double robustness of the influence function, and it is the main reason to prefer AIPW over
# the plug-in in practice. It does not extend to the match rate.
#
# ### Carrying the audit through AIPW
#
# To compare with part C, we recompute AIPW at each feasible match rate drawn from the audit prior and
# add the sampling noise of that estimate, a simple Monte Carlo mix of an estimator and a prior that
# no frequentist theorem endorses but which answers the same question as the Bayesian model.

# %%
rng_c = np.random.default_rng(RANDOM_SEED + 2)
pi_s_f, mu1_f, _, _ = nuisance(d, 1.0)
h = d["S"] * (d["Y"] - mu1_f) / pi_s_f + mu1_f - d["Y"]
c_mc = rng_c.beta(*AUDIT, 4000)
c_mc = c_mc[c_mc > pi_s_f.max()]
mix = []
for cv in c_mc:
    psi = h / (1 - pi_s_f / cv)
    mix.append(psi.mean() + rng_c.normal() * psi.std() / np.sqrt(N))
mix = np.array(mix)
print(f"feasible audit draws {len(c_mc)} of 4000; AIPW with the audit prior: median ${np.median(mix):.2f}, "
      f"94% interval [{np.quantile(mix, 0.03):.2f}, {np.quantile(mix, 0.97):.2f}]")
print(f"Bayesian with the audit prior (part C):      median ${np.median(tf):.2f}, "
      f"94% interval [{np.quantile(tf, 0.03):.2f}, {np.quantile(tf, 0.97):.2f}]")

# %% [markdown]
# The two routes agree: a median of about \$10.1 and a 94% interval from about \$8.5 to \$12.6. Whichever machinery we use, most of the width comes from the audit, not from the 20,000
# customers.

# %% [markdown]
# ## E · Where it breaks
#
# Lemma 1 rests on two assumptions the data cannot check: that the match rate is the same for every
# exposed customer (SCAR), and that matched exposed customers spend like unmatched exposed ones
# (sampling independence). Both are easy to doubt for a hashed-email match. Customers who use the
# platform signed in with their shopping email are not a random slice of the base.
#
# ### A match rate that depends on engagement (SAR)
#
# Suppose the match rate rises with engagement, from 0.25 for customers who never open the app to 0.85
# for those who open it every week: engaged customers are signed in and use one email. Under this
# **selected at random (SAR)** mechanism, $\pi_S = e(X)\,\pi_A$ with a match function $e(X)$ that
# Lemma 1, as written with a constant, does not know about, and that SAR alone does not restrict. We
# keep the label propensity exactly as before, so the matched log looks identical; what changes is
# who among the unmatched was exposed.
#
# An analyst who assumes SCAR plugs in one number. We give that analyst three audits: a
# **representative** panel, which measures the true average match rate among the exposed; an
# **engaged panel**, recruited from app users as research panels usually are, which measures the
# match rate among exposed panellists with engagement drawn from a Beta(4, 2); and a **stratified**
# panel, which reports a match rate for each engagement tercile, so that $\pi_A = \pi_S / e_{\text{tercile}}$.
# To isolate bias from audit noise we give each analyst the exact rate their panel would measure.
#
# ### Matched customers who spend differently
#
# Now keep SCAR but let the latent trait behind matching affect spend: customers whose platform account
# uses their CRM email spend \$5 a month more, $\kappa = 5$, whether or not they see the ad. Exposure is
# still unconfounded given $X$, since the trait is independent of exposure, and the true effect is
# unchanged. But $E(Y \mid S=1, X) = \mu_1(X) + \kappa(1-c)$, so the matched group overstates the
# exposed mean by $\Delta = \kappa(1-c) = \$2.25$, and Lemma 1 turns that into a bias of
#
# $$\Delta \cdot E\left[\frac{1}{1-\pi_A(X)}\right],$$
#
# by the same algebra as the derivation, with $E(Y\mid X)$ unaffected. This one-line formula is our
# own, not the paper's; Lee & Choi instead derive bounds on the effect without sampling independence,
# in their supplement, which we do not reproduce here.

# %%
def sar_match(engagement):
    return 0.55 + 0.6 * (engagement - 0.5)


rng_big = np.random.default_rng(RANDOM_SEED + 3)
big = simulate(rng_big, n=400_000, match=sar_match)
c_rep = big["pi_s"].mean() / big["pi_a"].mean()  # average match rate among the exposed
pan = rng_big.beta(4, 2, 400_000)
pan_pi_a = expit(G_TRUE[0] + G_TRUE[1] * pan + G_TRUE[2] * rng_big.binomial(1, 0.35, 400_000)) / sar_match(pan)
c_pan = np.sum(pan_pi_a * sar_match(pan)) / np.sum(pan_pi_a)
TERC = np.quantile(big["engagement"], [1 / 3, 2 / 3])
w_ex = big["pi_a"]
c_terc = np.array([np.sum((w_ex * big["match"])[t_]) / np.sum(w_ex[t_]) for t_ in
                   [big["engagement"] < TERC[0], (big["engagement"] >= TERC[0]) & (big["engagement"] < TERC[1]), big["engagement"] >= TERC[1]]])
print(f"SAR: match rate from {sar_match(0.0):.2f} to {sar_match(1.0):.2f}; representative audit c = {c_rep:.3f}; "
      f"engaged panel c = {c_pan:.3f}; tercile rates {np.round(c_terc, 3)}")
del big, pan, pan_pi_a, w_ex

rng_e = np.random.default_rng(RANDOM_SEED + 4)
REPS_E = 100
scen = {"SCAR, c known": [], "SAR, representative audit": [], "SAR, engaged panel": [], "SAR, stratified audit": [],
        "matched spend more (kappa = 5)": []}
for r in range(REPS_E):
    dd = simulate(rng_e)
    scen["SCAR, c known"].append(aipw(dd, C_TRUE)[0] - dd["tau"].mean())
    dd = simulate(rng_e, match=sar_match)
    scen["SAR, representative audit"].append(aipw(dd, c_rep)[0] - dd["tau"].mean())
    scen["SAR, engaged panel"].append(aipw(dd, c_pan)[0] - dd["tau"].mean())
    ps_ = nuisance(dd, 1.0)[0]
    c_i = c_terc[np.searchsorted(TERC, dd["engagement"])]
    scen["SAR, stratified audit"].append(aipw(dd, 1.0, pi_a=ps_ / c_i)[0] - dd["tau"].mean())
    dd = simulate(rng_e, kappa=5.0)
    scen["matched spend more (kappa = 5)"].append(aipw(dd, C_TRUE)[0] - dd["tau"].mean())
scen_tab = pd.DataFrame({k_: {"bias": np.mean(v_), "sd over campaigns": np.std(v_),
                              "bias / sd": np.mean(v_) / np.std(v_)} for k_, v_ in scen.items()}).T
print(scen_tab.round(2).to_string())

# %% [markdown]
# The baseline row is the check: with SCAR and the right $c$ the bias, $-$\$0.12, is within noise of
# zero (100 campaigns give the mean to about \$0.05; part D's 200 gave $-$\$0.03). Under SAR with a
# representative audit the bias is real but modest, **+\$0.60**, about one standard deviation of the
# estimator across campaigns: the analyst's $\hat\pi_A = \pi_S/\bar c$ is too high for engaged
# customers and too low for disengaged ones, the first error inflates the larger weights, and the two
# only partly cancel. The **engaged panel** reports a match rate of 0.655, right for its members and
# wrong for the CRM, and moves the estimate the other way, by **$-$\$0.74**. So the direction of the
# error depends on who was audited, and nothing in the matched log or the spend data would reveal
# either one. Both are smaller than the audit's own uncertainty from part C, which is worth saying
# plainly: in this design SAR is a second-order worry next to a 60-person panel. The **stratified
# audit** brings the bias down to \$0.11, within noise of the baseline. A match rate reported per
# engagement band is barely more work for the platform than a single number, and it is the version of
# the audit worth asking for.
#
# The violation of sampling independence is worse. A \$5 spending premium for matchable customers,
# half the size of the effect, biases AIPW upwards by **\$4.0**, close to the formula's
# $2.25 \times E[1/(1-\pi_A)]$, and six times the estimator's own spread. To see how this looks to an
# analyst, we fit the Bayesian model, with the match rate known, to one such campaign.

# %%
rng_k = np.random.default_rng(RANDOM_SEED + 5)
dk = simulate(rng_k, kappa=5.0)
t0 = time.time()
with pu_model(dk, C_TRUE):
    idata_k = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
post_k = az.extract(idata_k, var_names=["tau", "mean_w"])
tau_k, w_k = post_k["tau"].values, post_k["mean_w"].values
print(f"sampled in {time.time() - t0:.0f} s; divergences {int(idata_k.sample_stats['diverging'].sum())}; "
      f"max r_hat tau {float(az.summary(idata_k, var_names=['tau'])['r_hat'].max()):.3f}")
print(f"truth ${dk['tau'].mean():.2f}; posterior median ${np.median(tau_k):.2f}, 94% interval "
      f"[{np.quantile(tau_k, 0.03):.2f}, {np.quantile(tau_k, 0.97):.2f}]; E[1/(1-pi_A)] {np.median(w_k):.2f}")
DELTA = np.linspace(-1, 4, 51)
adj = tau_k[:, None] - DELTA[None, :] * w_k[:, None]
q_adj = np.quantile(adj, [0.03, 0.5, 0.97], axis=0)
for dv in (0.0, 1.0, 2.25, 3.0):
    j = int(np.argmin(np.abs(DELTA - dv)))
    print(f"Delta = {dv:.2f}: adjusted effect median ${q_adj[1, j]:.2f}, 94% [{q_adj[0, j]:.2f}, {q_adj[2, j]:.2f}]")

# %%
fig, axs = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.2, 1]})
ax = axs[0]
names = list(scen)
for i, k_ in enumerate(names):
    v_ = np.array(scen[k_])
    col = AQUA if ("known" in k_ or "stratified" in k_) else (ORANGE if "SAR" in k_ else RED)
    ax.plot(np.quantile(v_, [0.03, 0.97]), [i, i], color=col, lw=4, alpha=0.5)
    ax.plot(v_.mean(), i, "o", color=col, ms=7)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(range(len(names)), names)
ax.invert_yaxis()
ax.set_xlabel("AIPW minus truth (\\$); dot: mean, bar: 94% of 100 campaigns")
ax.set_title("Bias under broken assumptions")
ax = axs[1]
ax.fill_between(DELTA, q_adj[0], q_adj[2], color=PURPLE, alpha=0.25, lw=0, label="adjusted effect (94%)")
ax.plot(DELTA, q_adj[1], color=PURPLE)
ax.axhline(dk["tau"].mean(), color=INK, lw=1.2, label="true effect")
ax.axvline(5.0 * (1 - C_TRUE), color=RED, lw=1, ls="--", label="true $\\Delta$ = \\$2.25")
ax.axvline(0, color=MUTED, lw=1, ls=":", label="sampling independence ($\\Delta$ = 0)")
ax.set_xlabel("$\\Delta$: matched minus all exposed spend (\\$)")
ax.set_ylabel("average effect (\\$)")
ax.legend(fontsize=8)
ax.set_title("Sensitivity to a matched-customer premium");

# %% [markdown]
# The posterior is as confident as ever and centred on the wrong number: **\$13.6, 94% interval \$12.4 to
# \$14.8, against a truth of \$10.1**. The sampler is clean, the predictive checks would pass, and the
# interval excludes the truth by a wide margin, because the model's one unverifiable assumption is false.
# The right panel shows the formula as a sensitivity analysis: subtract $\Delta \cdot E[1/(1-\pi_A)]$
# for a range of plausible premiums $\Delta$. At the true $\Delta = \$2.25$ the adjusted effect is \$9.8
# (94% interval \$8.6 to \$10.9), back around the truth. An analyst does not know $\Delta$, but can argue about it, for instance from the
# spend of matched and unmatched customers *before* the campaign, among customers with the same
# covariates who were not targeted, and can report the effect over that range rather than at
# $\Delta = 0$. The weight $E[1/(1-\pi_A)] = 1.74$ says how hard each dollar of premium bites: here a
# dollar of difference between matched and unmatched exposed customers becomes \$1.74 of bias.

# %% [markdown]
# ## What to report
#
# The analytics lead asked for one number. The honest version is a curve and two caveats.
#
# **The matched comparison is not the answer.** The raw difference overstated the effect by half and
# the covariate-adjusted one understated it by a quarter, for two separate reasons, confounding and
# dilution. Any dashboard that compares matched against unmatched customers inherits both.
#
# **The effect depends on the match rate, and the data cannot supply it.** With $c$ known the effect is
# pinned to within about \$1.15 either side of \$10.2; with the 60-person audit it is \$8.5 to
# about \$12.7, skewed upwards, because the answer climbs steeply as the match rate falls towards the largest label
# propensity. For an MMM prior, the curve of the effect against $c$, with the audit's interval marked,
# is the object to hand over, and a larger, engagement-stratified audit is the cheapest way to narrow
# it.
#
# **Two assumptions carry the rest.** A match rate that varies with engagement biased the answer by
# +\$0.6 with a representative audit and $-$\$0.7 with an audit from engaged panellists. Matchable
# customers who spend \$5 more biased it by \$4. Neither shows up in any check of the data, so both need to be
# argued from outside: the first with a stratified audit, the second with a pre-period comparison
# and a sensitivity range for $\Delta$, or with the bounds Lee & Choi give for that case.

# %% [markdown]
# ## Summary
#
# - **Matched against unmatched is confounded and diluted.** On 20,000 simulated customers with a true
#   effect of \$10.08, the raw difference was \$15.6 and the covariate-adjusted one \$7.7: within a
#   covariate cell the contrast is the effect times $\Pr(A=0 \mid S=0, X)$, 0.77 on average here.
#   *Limit:* one simulated design with two covariates that carry all the confounding.
# - **Lemma 1 of Lee & Choi (2026) recovers the effect when the match rate is known.** A PyMC model
#   with three disjoint likelihood pieces (label, matched spend, unmatched spend) and the effect as a
#   deterministic gave \$10.2, 94% interval \$9.0 to \$11.3, with clean diagnostics and predictive
#   checks, matching an oracle that sees true exposure (\$10.10). *Limit:* the logistic label model was correctly specified by construction.
# - **The data say nothing about the match rate except a lower bound.** The posterior of $c$ equalled
#   the audit prior, Beta(34, 28); 7% of draws fell below the largest label propensity and were masked,
#   which is exact rejection sampling from the constrained posterior. The effect widened to \$8.5 to
#   about \$12.7, with the longer tail upwards from match rates near the bound. The PU-learning shortcut for
#   $c$ gave 0.24, infeasible under positivity. *Limit:* the audit is assumed representative.
# - **AIPW from the efficient influence function agreed and is robust to the outcome model.** Over
#   200 campaigns its bias was $-$\$0.03 with 95.5% coverage; with an outcome model that ignored the
#   covariates the plug-in was off by \$11.5 and AIPW was not (its standard error became conservative). *Limit:* no robustness to errors in
#   $c$, which enter through $1/(1-\pi_A)$.
# - **SAR and unequal spending bias the answer without a trace in the data.** An engagement-dependent
#   match rate moved AIPW by +\$0.60 with a representative audit and $-$\$0.74 with an engaged panel,
#   and a stratified audit removed most of it; a \$5 spending premium for matchable customers cost
#   \$4.0, which the formula $\Delta \cdot E[1/(1-\pi_A)]$ predicts and, given $\Delta$, undoes. *Limit:* the paper's bounds for the second case
#   are not reproduced here.
#
# ## Try it yourself
#
# 1. **Learn the match rate from the spend distribution.** Replace the unmatched group's flexible
#    regression with a two-component mixture: exposed customers with the matched group's mean and
#    residual spread, unexposed customers with their own linear mean, mixed with weight
#    $(1-c)\pi_A/(1-\pi_S)$, and give $c$ a flat prior. Does the posterior of $c$ concentrate? Then
#    change the simulated noise to a skewed one (a lognormal spend) and refit. Whatever $c$ the mixture
#    learns comes from the assumed shapes of the two components, not from the design.
# 2. **Size the audit.** Rerun part C with audit panels of 30, 120 and 480 exposed customers at the same
#    match rate. How fast does the 94% interval of the effect shrink, and at what panel size does the
#    share of infeasible draws stop mattering?
# 3. **A pre-period placebo for sampling independence.** Simulate a month of spend before the campaign
#    with the same $\kappa$ trait and run the whole pipeline on it, where the true effect is zero. Use
#    the placebo estimate to set a range for $\Delta$, and report the campaign effect over that range.

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
