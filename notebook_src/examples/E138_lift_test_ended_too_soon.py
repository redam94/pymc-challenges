# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E138 · The lift test that ended too soon: long-term effects from separate data
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: a platform **lift panel of 50,000 users** that records randomised ad exposure and visits in the four weeks after the campaign but no revenue, and a **CRM file of 50,000 customers** that records a randomised reminder email, the same visits and **12-month revenue** but not who saw the ad. Two worlds that differ in one coefficient: whether an unmeasured purchase intent also drives revenue. No public dataset holds both files with the answer attached, so only a simulation can grade the method |
# | **You will learn** | Why a lift test that measures only a **short-term outcome** cannot be read as long-term value · the **surrogate-index shortcut** (OLS of revenue on visits times the lift) and the two ways it fails · the **data fusion** setting of Liu & Ghassami (2026): exposure in one file, the long-term outcome in another, an **instrument** for the short-term outcome in the second · the **mediated effect** $\theta^M$ through an **IV bridge function**, robust to unmeasured confounding of visits and revenue · the **direct effect** $\theta^D$ from an **equi-covariance** condition and Theorem 3's covariance formula, derived in the linear case · one **joint PyMC model** whose two halves share no parameter and meet only in **deterministics** · moment-based **posterior predictive checks** that cannot see the failure · a **sensitivity sweep** and a **weak instrument** · how to report a long-term effect when only part of it is identified |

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
from matplotlib.patches import FancyArrowPatch, Rectangle

RANDOM_SEED = 138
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
# A meal-kit subscription brand ran a month of connected-TV and online video to its registered users,
# and it did the measurement properly. The video platform held out a random half of the audience and,
# through a data clean room, matched 50,000 of the brand's users to their exposure. Four weeks after
# the flight the clean room returned a tidy readout: exposed users made about **one more visit** to the
# site and app in the four weeks after the campaign than held-out users, on a base of six. Then the
# clean-room agreement ended, as these agreements do, and the user-level exposure logs stayed on the
# platform's side. Nobody will ever be able to join those 50,000 users to what they spend over the next
# year.
#
# The growth lead's question is about that year. Visits are not the business; revenue is. Finance has
# set the bar for renewing the campaign at **\$15 of 12-month revenue per exposed user**, which covers
# the media and the welcome discount the ads carried. One extra visit sounds good, but how many dollars
# is a visit worth, and does exposure do anything for revenue that visits do not carry? A meal-kit ad can
# send someone straight to a box in the app's reorder flow, to a retail freezer, or to a friend's
# referral link, none of which shows up as a site visit in the four weeks.
#
# The brand does hold twelve months of revenue, for the rest of its registered users, in its own CRM.
# The campaign reached those users too, under the same random holdout, but the platform will not say
# which of them were exposed. What the CRM does have is an experiment of its own: in the same month the
# lifecycle team sent a **reminder email** ("your favourites are back on the menu") to a random half of
# all registered users. The email moves visits. There is no reason to think it moves revenue in any
# other way than through the visits it causes, and it was assigned by a coin flip that knows nothing
# about the ad or about anyone's appetite for meal kits.
#
# So the brand has two files and neither answers the question. The **panel** links exposure $A$ to the
# short-term outcome $M$ (visits) and stops. The **CRM file** links $M$ to the long-term outcome $Y$
# (12-month revenue), and holds an instrument $Z$ for $M$, but has no $A$. This is the data-fusion
# problem studied by **Liu & Ghassami (2026), "Causal Inference for Long-Term Effects from Separate
# Treatment and Outcome Data" (arXiv 2612.00715)**. They split the effect of the treatment on the long-term
# outcome into the part that runs through the short-term outcome, $\theta^M$ (a natural indirect effect in
# the sense of Pearl 2001), and the rest, $\theta^D$, and give conditions for each. The mediated part needs
# an **IV bridge function**, a function $\tilde r(M)$ of the short-term outcome that reproduces how the
# instrument moves the long-term outcome, which is the nonparametric IV equation of Newey & Powell (2003).
# Because the bridge is identified through the instrument, visits and revenue may share unmeasured causes.
# The direct part needs more: no unmeasured cause in the outcome equation, and an **equi-covariance**
# condition linking the two files. Their estimators are nonparametric and multiply robust, built on
# influence functions; their application asks how a college scholarship affects grades, partly through
# the students it nudges into signing up for academic support.
#
# The usual workaround in industry is different and older. A **surrogate index** (Athey, Chetty,
# Imbens & Kang 2019) regresses the long-term outcome on the short-term outcomes in the file that has
# both, then applies the fitted relationship to the experiment. In the linear case that is the OLS slope
# of revenue on visits times the lift in visits. It assumes the short-term outcome carries all of the
# treatment's effect (surrogacy) and that the regression in the outcome file is causal. We will see
# both assumptions fail here, in different worlds, for different reasons.
#
# We work in the **linear case**, where every quantity of the paper has a closed form a reader can check
# by hand: the bridge is $\tilde r(M) = \beta M$, the mediated effect is a product, and Theorem 3 becomes a
# ratio of covariances. That is a simplification of their nonparametric bridge and their multiply robust
# estimator, not a replacement for it. The data are simulated, because grading a long-term effect
# needs the long-term truth, which no real campaign hands over. We use no baseline covariate: both files
# are random samples of the same registered-user base, so the transport condition, which the paper states
# conditionally on covariates, holds without them, and every formula stays a statement about plain means
# and covariances. The first Try-it-yourself puts a covariate back.
#
# | part | question | tool |
# |---|---|---|
# | A | What do the two files look like, and what is the truth? | a simulation of both files in two worlds, a causal diagram |
# | B | What does the surrogate shortcut say? | OLS of revenue on visits times the panel lift, against the slope the email identifies |
# | C | How much of the effect runs through visits? | one PyMC model: panel lift + IV bridge in the CRM, $\theta^M = \beta\gamma$ as a deterministic, prior and posterior predictive checks |
# | D | Is there a direct effect, and how big? | Theorem 3's covariance formula as deterministics, derived in the linear case, a repeated-sampling check |
# | E | Where does it break? | an unmeasured driver of revenue, a sweep over its strength, a weak email |
# | F | What goes to finance? | a report that separates what is identified from what is assumed |

# %% [markdown]
# ## A · Two files from one audience
#
# ### The data-generating process
#
# Every registered user has an exposure $A$ (seen the campaign or not, a 50/50 holdout), a reminder flag
# $Z$ (emailed or not, also 50/50), an unmeasured **purchase intent** $U$ (standardised), visits $M$ in
# the four weeks after the flight, and revenue $Y$ over the next twelve months. We write the two
# structural equations the paper's Assumption 5 allows, made linear:
#
# $$M = m_0 + \gamma A + \pi Z + \lambda U + \nu, \qquad Y = y_0 + \delta A + \beta M + \kappa U + \varepsilon,$$
#
# with $\nu$ and $\varepsilon$ independent noise. The campaign adds $\gamma = 1$ visit, the email adds
# $\pi = 2$, and a user one standard deviation higher in intent makes $\lambda = 1$ more visit. A visit is
# worth $\beta = \$12$ of 12-month revenue, and exposure adds $\delta = \$10$ that does not pass
# through visits (the reorder flow, the freezer aisle). The coefficient $\kappa$ is the one that differs
# between worlds. In **world (i)** intent also drives revenue directly, $\kappa = \$20$ per standard
# deviation: keen users both visit more and spend more, and visits get credit for spending they did not
# cause. In **world (ii)** $\kappa = 0$: intent moves visits, and revenue only through them. Both worlds
# use the same random draws, so their files differ in the revenue column and nowhere else. We treat visits
# as a continuous quantity, which keeps every formula linear.
#
# The truth is the same in both worlds. The natural indirect effect, what exposure does to revenue by
# changing visits, is $\theta^M = \beta\gamma = \$12$ per exposed user. The direct part is
# $\theta^D = \delta = \$10$, and the total effect of exposure on 12-month revenue is
# $\theta_{ATE} = \$22$. The campaign clears finance's \$15 bar, but only if the part that bypasses visits
# is counted: the mediated part alone falls short.
#
# Each file keeps only what it would really hold. The panel has $A$ and $M$; the email went to its users
# too, but the clean room never received the flag, and their revenue was never linked. The CRM file has
# $Z$, $M$ and $Y$; its users were exposed or held out like everyone else, but the platform keeps that.

# %%
N_PANEL, N_CRM = 50_000, 50_000
P_EXPOSE, Q_NUDGE = 0.5, 0.5  # share exposed by the platform, share sent the reminder email
TRUE = {"m0": 5.0, "gamma": 1.0, "pi": 2.0, "lam": 1.0, "s_nu": 1.0,  # visits
        "y0": 100.0, "beta": 12.0, "delta": 10.0, "s_eps": 30.0}  # 12-month revenue in dollars
KAPPA_INTENT = 20.0  # dollars of revenue per sd of unmeasured purchase intent, world (i) only
BREAK_EVEN = 15.0


def simulate(kappa, pi=TRUE["pi"], seed=RANDOM_SEED, n_panel=N_PANEL, n_crm=N_CRM):
    """One draw of the panel (R=1) and the CRM file (R=0) from the same population.

    Every user has an exposure A, a nudge Z, an unmeasured intent U, visits M and revenue Y;
    each file keeps only the columns it would really hold."""
    r = np.random.default_rng(seed)

    def population(n):
        a = r.binomial(1, P_EXPOSE, n)
        z = r.binomial(1, Q_NUDGE, n)
        u = r.normal(0.0, 1.0, n)
        m = TRUE["m0"] + TRUE["gamma"] * a + pi * z + TRUE["lam"] * u + r.normal(0.0, TRUE["s_nu"], n)
        y = TRUE["y0"] + TRUE["delta"] * a + TRUE["beta"] * m + kappa * u + r.normal(0.0, TRUE["s_eps"], n)
        return a, z, m, y

    a, _, m, _ = population(n_panel)
    panel = pd.DataFrame({"exposed": a, "visits": m})  # nudge and revenue exist but are not in the file
    _, z, m, y = population(n_crm)
    crm = pd.DataFrame({"nudged": z, "visits": m, "revenue": y})  # exposure exists but is not in the file
    return panel, crm


WORLDS = {"(i) intent drives revenue": KAPPA_INTENT, "(ii) no hidden driver of revenue": 0.0}
W1, W2 = list(WORLDS)
data = {w: simulate(k) for w, k in WORLDS.items()}
truth = {"theta_M": TRUE["beta"] * TRUE["gamma"], "theta_D": TRUE["delta"]}
truth["ate"] = truth["theta_M"] + truth["theta_D"]
print("truth in both worlds (dollars per exposed user):", {k: round(v, 2) for k, v in truth.items()})
for w, (panel, crm) in data.items():
    print(f"\n{w}")
    print("  panel:", panel.shape, panel.head(3).round(2).to_dict("records"))
    print("  CRM:  ", crm.shape, crm.head(3).round(2).to_dict("records"))
    print(f"  CRM revenue: mean {crm.revenue.mean():.1f}, sd {crm.revenue.std():.1f}; "
          f"visits: mean {crm.visits.mean():.2f}, sd {crm.visits.std():.2f}")

# %%
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axs[0]
pos = {"A": (0.0, 0.0), "M": (2.0, 0.0), "Y": (4.0, 0.0), "Z": (2.0, 1.75), "U": (3.0, -1.25)}
names = {"A": "A\nexposure", "M": "M\nvisits", "Y": "Y\nrevenue", "Z": "Z\nemail", "U": "U\nintent"}
for k, (x, y_) in pos.items():
    ax.add_patch(plt.Circle((x, y_), 0.36, color=LIGHT if k != "U" else "white", ec=INK if k != "U" else RED,
                            ls="-" if k != "U" else "--", lw=1.2, zorder=3))
    ax.text(x, y_, names[k], ha="center", va="center", fontsize=9, zorder=4)


def edge(a, b, lab, col=INK, ls="-", rad=0.0, off=(0.0, 0.12)):
    (x0, y0), (x1, y1) = pos[a], pos[b]
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color=col, ls=ls,
                                 lw=1.4, shrinkA=20, shrinkB=20, connectionstyle=f"arc3,rad={rad}", zorder=2))
    ax.text((x0 + x1) / 2 + off[0], (y0 + y1) / 2 + off[1], lab, ha="center", fontsize=10, color=col)


edge("A", "M", "$\\gamma$")
edge("M", "Y", "$\\beta$")
edge("Z", "M", "$\\pi$", off=(0.15, 0.25))
edge("U", "M", "$\\lambda$", off=(-0.2, -0.1))
edge("U", "Y", "$\\kappa$ (world i)", col=RED, ls="--", off=(0.55, -0.15))
edge("A", "Y", "$\\delta$ (direct)", rad=-0.35, off=(-1.05, 0.55))
ax.set_xlim(-0.6, 4.7)
ax.set_ylim(-1.8, 2.3)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("What causes what", fontsize=11)
ax = axs[1]
rows_ = ["A exposure", "Z email", "M visits (4 weeks)", "Y revenue (12 months)", "U intent"]
cols_ = ["panel (R=1)\n50,000 users", "CRM file (R=0)\n50,000 users"]
status = [["recorded", "not recorded"], ["not recorded", "recorded"], ["recorded", "recorded"],
          ["not recorded", "recorded"], ["never measured", "never measured"]]
colour = {"recorded": AQUA, "not recorded": LIGHT, "never measured": "white"}
for i, r_ in enumerate(rows_):
    for j in range(2):
        s_ = status[i][j]
        ax.add_patch(Rectangle((j, -i), 0.95, 0.9, facecolor=colour[s_], edgecolor=MUTED,
                               hatch="//" if s_ == "not recorded" else ""))
        ax.text(j + 0.475, -i + 0.45, s_, ha="center", va="center", fontsize=9, color="white" if s_ == "recorded" else INK)
    ax.text(-0.05, -i + 0.45, r_, ha="right", va="center", fontsize=9)
for j, c_ in enumerate(cols_):
    ax.text(j + 0.475, 1.05, c_, ha="center", va="bottom", fontsize=9)
ax.set_xlim(-1.4, 2.0)
ax.set_ylim(-4.2, 1.7)
ax.axis("off")
ax.set_title("What each file holds", fontsize=11)
fig.suptitle("The campaign's effect on revenue has to be assembled from two files that share only visits");

# %% [markdown]
# The two worlds have the same visits, by construction, and the same average revenue, about \$183 a
# year. What differs is the spread: revenue has a standard deviation of \$48 in world (i) and \$38 in world
# (ii), because in world (i) intent adds its own variation. An analyst who sees only one world has no way
# to know which one it is, and the rest of the notebook is about what that ignorance costs.

# %% [markdown]
# ## B · The surrogate shortcut
#
# The quickest answer goes like this. The panel says exposure adds $\hat\gamma$ visits. The CRM file
# says each extra visit goes with $\hat\beta_{OLS}$ more dollars, the slope of revenue on visits. Multiply,
# and that is the long-term value of exposure. It is the linear surrogate index, and it is what most
# "visits to value" conversion factors in a media plan amount to.
#
# Its slope is not causal in either world, for two reasons that show up in its probability limit,
#
# $$\beta_{OLS} = \frac{\mathrm{Cov}(Y, M)}{\mathrm{Var}(M)} = \beta + \frac{\gamma\delta\,p(1-p) + \lambda\kappa}{\mathrm{Var}(M)}.$$
#
# The second term in the numerator is the familiar one: intent drives both visits and revenue in world
# (i). The first is less obvious. In the CRM file the unlogged exposure $A$ is itself a common cause of
# visits and revenue, because it moves visits by $\gamma$ and revenue directly by $\delta$. A treatment that
# has a direct effect confounds the regression of its own long-term outcome on its own surrogate. And even
# if the slope were right, multiplying by $\gamma$ gives $\theta^M$ and nothing else: the shortcut has
# no place for a direct effect. Surrogacy assumes it away.
#
# The randomised email suggests the fix. Since $Z$ moves visits and touches revenue only through them,
# the difference in revenue between emailed and not emailed users, divided by the difference in their
# visits, is the causal value of a visit: the Wald ratio $\beta_{IV} = \Delta_Z Y / \Delta_Z M$. Below we
# compute both slopes in both worlds, with the plug-in versions of the estimates the rest of the notebook
# puts posteriors under.

# %%
def plug_in(panel, crm):
    """Moment estimates: lift on visits, OLS and IV slopes, the shortcut and the linear Theorems 1 and 3."""
    ex = panel.exposed.to_numpy()
    mv = panel.visits.to_numpy()
    p_hat = ex.mean()
    gamma = mv[ex == 1].mean() - mv[ex == 0].mean()
    z, m, y = crm.nudged.to_numpy(), crm.visits.to_numpy(), crm.revenue.to_numpy()
    first = m[z == 1].mean() - m[z == 0].mean()
    reduced = y[z == 1].mean() - y[z == 0].mean()
    beta_iv = reduced / first
    cov_ym = np.cov(y, m)[0, 1]
    beta_ols = cov_ym / m.var(ddof=1)
    cov_am = gamma * p_hat * (1 - p_hat)
    theta_d = (cov_ym - beta_iv * mv.var(ddof=1)) / cov_am
    return {"gamma": gamma, "beta_ols": beta_ols, "beta_iv": beta_iv, "shortcut": beta_ols * gamma,
            "theta_M": beta_iv * gamma, "theta_D": theta_d, "ate": beta_iv * gamma + theta_d}


plug = {w: plug_in(*d) for w, d in data.items()}
print(pd.DataFrame(plug).T[["gamma", "beta_ols", "beta_iv", "shortcut", "theta_M"]].round(2).to_string())

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
for ax, (w, (panel, crm)) in zip(axs, data.items()):
    m, y, z = crm.visits.to_numpy(), crm.revenue.to_numpy(), crm.nudged.to_numpy()
    edges = np.quantile(m, np.linspace(0, 1, 26))
    idx = np.clip(np.digitize(m, edges[1:-1]), 0, 24)
    mx = np.array([m[idx == k].mean() for k in range(25)])
    my = np.array([y[idx == k].mean() for k in range(25)])
    ax.scatter(mx, my, s=18, color=MUTED, label="CRM customers, binned by visits")
    xs = np.array([2.0, 11.0])
    b_ols = plug[w]["beta_ols"]
    ax.plot(xs, y.mean() + b_ols * (xs - m.mean()), color=ORANGE, lw=2, label=f"OLS slope: {b_ols:.1f} \\$/visit")
    gm = [m[z == k].mean() for k in (0, 1)]
    gy = [y[z == k].mean() for k in (0, 1)]
    b_iv = plug[w]["beta_iv"]
    ax.plot(xs, gy[0] + b_iv * (xs - gm[0]), color=BLUE, lw=2, label=f"through the two email groups: {b_iv:.1f} \\$/visit")
    ax.scatter(gm, gy, s=90, color=BLUE, zorder=5, edgecolor="white")
    ax.plot(xs, y.mean() + TRUE["beta"] * (xs - m.mean()), color=INK, lw=1, ls="--", label=f"true slope: {TRUE['beta']:.0f} \\$/visit")
    ax.set_title(w, fontsize=11)
    ax.set_xlabel("visits in the 4 weeks after the campaign")
    ax.legend(fontsize=8, loc="upper left")
axs[0].set_ylabel("12-month revenue (\\$)")
fig.suptitle("Revenue against visits in the CRM file: the regression slope and the slope the email identifies");

# %% [markdown]
# The panel's lift is $\hat\gamma = 0.99$ visits in both worlds (it is the same panel). In world (i)
# the OLS slope is **\$18.9 per visit**, more than half as large again as the true \$12, and the shortcut
# values exposure at **\$18.6**. That clears finance's bar, and the campaign does clear it, but for the
# wrong reason: the shortcut credits visits with the intent that comes with them and still misses the
# direct \$10. In world (ii) the slope is \$12.7, close to the truth but still pushed up by the unlogged
# exposure, as the formula says ($2.5 / 3.25 = 0.77$ in the population), and the shortcut says **\$12.5**,
# well under the bar, for a campaign worth \$22. Same method, same panel, opposite errors.
#
# The blue lines join the means of the two email groups (the large dots). Their slopes, \$12.2 and \$12.1,
# sit on the true slope in both worlds: the email shifts visits for reasons unrelated to intent or
# exposure, so the revenue that follows is caused by the visits. Multiplied by the lift they give about
# **\$12.0** for $\theta^M$ in both worlds. That is the paper's Theorem 1 in miniature. The next part
# writes it as a model, with uncertainty, and part D asks for the missing \$10.

# %% [markdown]
# ## C · The mediated effect: an IV bridge across two files
#
# ### Theorem 1 in the linear case
#
# Liu & Ghassami's Theorem 1 says that, under randomisation of $A$ in the panel (their Assumption 2), an
# instrument $Z$ in the outcome file that is independent of the unmeasured $U$ and of $A$ and moves $M$
# (Assumption 3), the same distribution of potential visits $M(a)$ in both files (Assumption 4,
# transport), and an outcome equation in which visits enter additively, with no interaction between $M$
# and $A$ or $U$ (Assumption 5), the mediated effect is
#
# $$\theta^M = E\{\tilde r(M) \mid A=1, R=1\} - E\{\tilde r(M) \mid A=0, R=1\},$$
#
# where the bridge $\tilde r$ solves $E(Y \mid Z, R=0) = E\{\tilde r(M) \mid Z, R=0\}$. In words: find a
# function of visits that reproduces how the email moves revenue in the CRM file, then ask how much the
# campaign moves that function in the panel. With $\tilde r(M) = c + \beta M$ the bridge equation evaluated
# at $Z = 1$ and $Z = 0$ gives $\Delta_Z Y = \beta\,\Delta_Z M$, so $\beta$ is the Wald ratio of part B,
# and the panel step is $\beta$ times the lift:
#
# $$\theta^M = \beta\,\gamma, \qquad \gamma = E(M \mid A=1, R=1) - E(M \mid A=0, R=1).$$
#
# Unmeasured confounding of visits and revenue is allowed, because the bridge never uses the
# observational association between them. The unlogged exposure in the CRM file is allowed too, for the
# same reason. What is not allowed is an email that changes revenue other than through visits, or a visit
# whose value depends on who makes it (an $M \times U$ interaction): the bridge is one function for
# everyone.
#
# ### One model, two likelihoods
#
# In the **panel**, visits given exposure are normal around a mean that shifts by $\gamma$,
#
# $$M_i = a_e + \gamma (A_i - \bar A) + e_i, \qquad e_i \sim N(0, \sigma_e^2).$$
#
# In the **CRM file** the IV model is a triangular system with correlated errors: a first stage for
# visits and a structural equation for revenue,
#
# $$M_j = a_m + \pi (Z_j - \bar Z) + u_j, \qquad Y_j = a_y + \beta (M_j - \bar M) + v_j, \qquad
# \begin{pmatrix} u_j \\ v_j \end{pmatrix} \sim N\!\left(0, \begin{pmatrix} \sigma_u^2 & \rho\sigma_u\sigma_v \\
# \rho\sigma_u\sigma_v & \sigma_v^2 \end{pmatrix}\right).$$
#
# The correlation $\rho$ is what lets visits be endogenous: whatever drives both, unlogged exposure or
# intent, lands in both errors. Because the map from $(u, v)$ to $(M, Y)$ is triangular with Jacobian 1,
# the bivariate normal on the errors is the exact likelihood, and we write it as a marginal for $u$ times
# a conditional for $v$ given $u$, $v \mid u \sim N(\rho\sigma_v u / \sigma_u,\ \sigma_v^2(1-\rho^2))$. That
# is the same density as `pm.MvNormal` with an `LKJCholeskyCov`, but each piece reads as a regression.
# For $\rho$ we use $2\,\mathrm{Beta}(2, 2) - 1$, which is exactly what LKJ($\eta = 2$) puts on the
# correlation of a $2 \times 2$ matrix. Centring $A$, $Z$ and $M$ makes the intercepts means, which removes
# the intercept-slope ridges that would otherwise slow the sampler.
#
# The two halves share **no parameter**. The joint posterior factorises,
#
# $$p(\theta_{panel}, \theta_{CRM} \mid D_{panel}, D_{CRM}) = p(\theta_{panel} \mid D_{panel})\;
# p(\theta_{CRM} \mid D_{CRM}),$$
#
# and the files meet only in the deterministic $\theta^M = \beta\gamma$. That is the right structure.
# Assumption 4 says the two files describe the same potential visits; it does not say any parameter of
# one file's likelihood should be learned from the other. It is also practical. The clean room does not
# need to release a single row: posterior draws of $\gamma$ and $\sigma_e$, or even a mean and a standard
# error for each, carry everything the CRM side needs, and the product can be formed draw by draw anywhere.
#
# We add the quantities part D will need as further deterministics, and two **transport checks**: the
# difference in mean visits between files and the ratio of their variances. Under Assumption 4 and the
# same 50/50 holdout in both audiences these are 0 and 1. That is a necessary condition, not a test of
# transport itself, since different populations can share two moments.
#
# Priors are on the business scale. The lift and the first stage get $N(0, 2)$ visits, a visit is worth
# $N(0, 20)$ dollars of 12-month revenue (a visit worth more than \$40 either way would be remarkable),
# mean revenue $N(150, 75)$, and the error scales half-normal priors several times larger than any
# plausible value. The prior check looks at what they imply for the two effects.

# %%
def long_term_model(panel, crm):
    ex, mv = panel.exposed.to_numpy().astype(float), panel.visits.to_numpy()
    z, m, y = crm.nudged.to_numpy().astype(float), crm.visits.to_numpy(), crm.revenue.to_numpy()
    p_hat, q_hat, m_bar = ex.mean(), z.mean(), m.mean()
    coords = {"panel_user": np.arange(len(panel)), "crm_user": np.arange(len(crm))}
    with pm.Model(coords=coords) as model:
        # panel (R=1): exposure randomised, visits recorded
        a_e = pm.Normal("a_e", 5.0, 5.0)  # mean visits in the panel
        gamma = pm.Normal("gamma", 0.0, 2.0)  # lift in visits from exposure
        s_e = pm.HalfNormal("s_e", 5.0)
        pm.Normal("visits_panel", a_e + gamma * (ex - p_hat), s_e, observed=mv, dims="panel_user")
        # CRM file (R=0): email randomised, visits and revenue recorded, errors correlated
        a_m = pm.Normal("a_m", 5.0, 5.0)  # mean visits in the CRM file
        pi_ = pm.Normal("pi", 0.0, 2.0)  # first stage: extra visits from the reminder email
        s_u = pm.HalfNormal("s_u", 5.0)
        a_y = pm.Normal("a_y", 150.0, 75.0)  # mean revenue
        beta = pm.Normal("beta", 0.0, 20.0)  # bridge: dollars of 12-month revenue per visit
        s_v = pm.HalfNormal("s_v", 60.0)
        rho = pm.Deterministic("rho", 2.0 * pm.Beta("rho_raw", 2.0, 2.0) - 1.0)  # = LKJ(eta=2) in 2-D
        u = m - a_m - pi_ * (z - q_hat)
        pm.Normal("visits_crm", a_m + pi_ * (z - q_hat), s_u, observed=m, dims="crm_user")
        pm.Normal("revenue_crm", a_y + beta * (m - m_bar) + rho * s_v / s_u * u, s_v * pt.sqrt(1.0 - rho**2),
                  observed=y, dims="crm_user")
        # where the two halves meet
        pm.Deterministic("theta_M", beta * gamma)
        var_m_panel = pm.Deterministic("var_m_panel", gamma**2 * p_hat * (1 - p_hat) + s_e**2)
        var_m_crm = pm.Deterministic("var_m_crm", pi_**2 * q_hat * (1 - q_hat) + s_u**2)
        cov_am = pm.Deterministic("cov_am_panel", gamma * p_hat * (1 - p_hat))
        cov_uv = pm.Deterministic("cov_uv", rho * s_u * s_v)
        cov_ym = pm.Deterministic("cov_ym_crm", beta * var_m_crm + cov_uv)
        theta_d = pm.Deterministic("theta_D", (cov_ym - beta * var_m_panel) / cov_am)
        pm.Deterministic("ate", beta * gamma + theta_d)
        pm.Deterministic("mean_gap", a_m - a_e)  # transport checks: same visit distribution in both files?
        pm.Deterministic("var_ratio", var_m_crm / var_m_panel)
    return model


SUMMARY_VARS = ["gamma", "s_e", "pi", "s_u", "beta", "s_v", "rho", "theta_M", "theta_D", "ate", "mean_gap", "var_ratio"]
model_1 = long_term_model(*data[W1])
with model_1:
    prior = pm.sample_prior_predictive(draws=2000, random_seed=RANDOM_SEED,
                                       var_names=["beta", "gamma", "theta_M", "theta_D", "a_y"])
pr = prior.prior
th_m, th_d = pr["theta_M"].values.ravel(), pr["theta_D"].values.ravel()
fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
axs[0].hist(th_m, bins=60, range=(-100, 100), color=MUTED)
axs[0].set_title("mediated effect $\\theta^M = \\beta\\gamma$ (\\$)")
axs[1].hist(th_d, bins=60, range=(-1000, 1000), color=MUTED)
axs[1].set_title("direct effect $\\theta^D$ (\\$, draws within $\\pm$1000)")
axs[2].hist(pr["a_y"].values.ravel(), bins=60, color=MUTED)
axs[2].set_title("mean 12-month revenue (\\$)")
for ax, v in zip(axs, [truth["theta_M"], truth["theta_D"], data[W1][1].revenue.mean()]):
    ax.axvline(v, color=INK, ls="--")
fig.suptitle("Prior implied by the model (dashed: truth, or the observed mean revenue)");
print(f"prior: theta_M 90% interval {np.round(np.quantile(th_m, [0.05, 0.95]), 1)}; "
      f"theta_D 50% interval {np.round(np.quantile(th_d, [0.25, 0.75]), 0)}; share of |theta_D| > 1000: {(np.abs(th_d) > 1000).mean():.2f}")

# %% [markdown]
# The prior on the mediated effect is broad and centred on zero, with a 90% interval of about
# $\pm\$64$ per exposed user, which is what independent priors on a lift and a per-visit value give.
# The prior on the direct effect is absurd, and instructively so: half its mass lies beyond about
# $\pm\$700$ and 43% beyond $\pm\$1{,}000$. $\theta^D$ is a ratio whose denominator, $\gamma\,p(1-p)$, the
# prior lets approach zero, the same pathology as a Wald ratio under a vague first stage. We leave it
# alone, because with 50,000 users in the panel the posterior of $\gamma$ will be far from zero, but it is
# a warning about how fragile this ratio is when the panel is small or the lift is weak.
#
# We sample world (i) with nutpie, PyMC's default here: four chains of 1,000 draws after 400 tuning
# steps.

# %%
def fit(model, **kw):
    t0 = time.time()
    with model:
        idata = pm.sample(random_seed=RANDOM_SEED, progressbar=False, **kw)
    summ = pd.concat([az.summary(idata, var_names=[v], round_to=4) for v in SUMMARY_VARS])
    print(f"sampled in {time.time() - t0:.0f} s; tuning steps {idata.posterior.attrs.get('tuning_steps')}; "
          f"divergences {int(idata.sample_stats['diverging'].sum())}; max r_hat {summ['r_hat'].max():.3f}; "
          f"min bulk ESS {summ['ess_bulk'].min():.0f}")
    return idata, summ


idata_1, summ_1 = fit(model_1)
print(summ_1[["mean", "sd", "eti89_lb", "eti89_ub", "r_hat", "ess_bulk"]].to_string())

# %% [markdown]
# No divergences, $\hat R$ at most about 1.01 and a bulk ESS close to 1,000 or above for every quantity. The panel
# half recovers a lift of **0.99 visits** (sd 0.015), the CRM half a first stage of 2.0 visits for the
# email and a value of **\$12.2 per visit** (89% interval 11.9 to 12.4). The error correlation is
# **0.40**, the CRM file's way of saying that visits there are strongly endogenous; it does not say why.
# The transport checks are quiet: mean visits differ between files by 0.01 (89% interval $-0.007$ to
# 0.025) and the variance ratio is 0.99 (0.978 to 1.006).
#
# Before reading the effects we check that the model reproduces the data. A posterior predictive draw
# from the conditional form would build revenue around the *observed* visits and look better than it is
# (E63 met this), so we simulate both files afresh from 200 posterior draws, errors and all, and compare
# six statistics with the data: the panel's lift and spread of visits, and in the CRM file the first
# stage, the reduced form (the revenue difference between email groups), the spread of revenue and the
# correlation of revenue with visits.

# %%
def ppc_stats(idata, panel, crm, n_draws=200, seed=RANDOM_SEED):
    """Replicate both files from posterior draws and compare summary statistics with the data (NumPy)."""
    r = np.random.default_rng(seed)
    post = az.extract(idata, var_names=["a_e", "gamma", "s_e", "a_m", "pi", "s_u", "a_y", "beta", "s_v", "rho"],
                      num_samples=n_draws, random_seed=seed)
    ex, z = panel.exposed.to_numpy(), crm.nudged.to_numpy()
    p_hat, q_hat = ex.mean(), z.mean()

    def stats(mv, m, y):
        return {"panel lift in visits": mv[ex == 1].mean() - mv[ex == 0].mean(), "panel sd of visits": mv.std(),
                "CRM first stage (visits)": m[z == 1].mean() - m[z == 0].mean(),
                "CRM reduced form (dollars)": y[z == 1].mean() - y[z == 0].mean(),
                "CRM sd of revenue": y.std(), "CRM corr(revenue, visits)": np.corrcoef(y, m)[0, 1]}

    obs = stats(panel.visits.to_numpy(), crm.visits.to_numpy(), crm.revenue.to_numpy())
    reps = []
    for k in range(n_draws):
        g = {v: float(post[v].values[k]) for v in post.data_vars}
        mv = g["a_e"] + g["gamma"] * (ex - p_hat) + r.normal(0, g["s_e"], len(ex))
        u = r.normal(0, g["s_u"], len(z))
        v = g["rho"] * g["s_v"] / g["s_u"] * u + r.normal(0, g["s_v"] * np.sqrt(1 - g["rho"] ** 2), len(z))
        m = g["a_m"] + g["pi"] * (z - q_hat) + u
        y = g["a_y"] + g["beta"] * (m - m.mean()) + v
        reps.append(stats(mv, m, y))
    return obs, pd.DataFrame(reps)


obs_1, reps_1 = ppc_stats(idata_1, *data[W1])
fig, axs = plt.subplots(1, 6, figsize=(16, 2.8))
for ax, (k, v) in zip(axs, obs_1.items()):
    ax.hist(reps_1[k], bins=25, color=LIGHT)
    ax.axvline(v, color=INK, lw=2)
    ax.set_title(k, fontsize=9)
    ax.set_yticks([])
fig.suptitle("Posterior predictive check, world (i): replicated statistics (grey) against the data (black)");
print("observed (share of replications above it):")
for k, v in obs_1.items():
    print(f"  {k:28s} {v:8.3f}  ({(reps_1[k] > v).mean():.2f})")

# %% [markdown]
# Every observed statistic sits in the middle of its replications, with roughly half of the
# replications above it in each case. The model fits both files. Hold on to that: the same check will pass, just as
# comfortably, in the world where part D's answer is eight and a half times too large.
#
# Now the effect itself. The left and middle panels are the two halves, the right panel their product.

# %%
def draws(idata, name):
    return idata.posterior[name].values.ravel()


fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
axs[0].hist(draws(idata_1, "gamma"), bins=50, color=PURPLE, alpha=0.7)
axs[0].axvline(TRUE["gamma"], color=INK, ls="--")
axs[0].set_title("$\\gamma$: visits per exposed user (panel)")
axs[1].hist(draws(idata_1, "beta"), bins=50, color=BLUE, alpha=0.7, label="IV bridge (posterior)")
axs[1].axvline(TRUE["beta"], color=INK, ls="--", label="truth")
axs[1].axvline(plug[W1]["beta_ols"], color=ORANGE, lw=2, label="OLS slope")
axs[1].set_title("$\\beta$: \\$ of 12-month revenue per visit (CRM)")
axs[1].legend(fontsize=8)
axs[2].hist(draws(idata_1, "theta_M"), bins=50, color=AQUA, alpha=0.8, label="$\\theta^M=\\beta\\gamma$ (posterior)")
axs[2].axvline(truth["theta_M"], color=INK, ls="--", label="true $\\theta^M$")
axs[2].axvline(plug[W1]["shortcut"], color=ORANGE, lw=2, label="shortcut")
axs[2].axvline(BREAK_EVEN, color=RED, lw=1, ls=":", label="break-even \\$15")
axs[2].set_title("mediated effect per exposed user (\\$)")
axs[2].legend(fontsize=8)
fig.suptitle("World (i): two independent halves, one product");
print(f"P(theta_M > break-even) = {(draws(idata_1, 'theta_M') > BREAK_EVEN).mean():.3f}; "
      f"corr(beta, gamma) in the posterior = {np.corrcoef(draws(idata_1, 'beta'), draws(idata_1, 'gamma'))[0, 1]:+.3f}")

# %% [markdown]
# In the world built to fool the shortcut, the mediated effect is **\$12.0 per exposed user** with a
# posterior standard deviation of \$0.24 and an 89% interval of \$11.6 to \$12.4, around the true \$12.
# The shortcut's \$18.6 is more than 25 posterior standard deviations away. The correlation between
# $\beta$ and $\gamma$ in the posterior is a few hundredths, zero up to Monte Carlo error, as it must be
# for two halves that share nothing: the uncertainty of
# the product is the two uncertainties combined, and here the lift and the bridge contribute about equally
# (a relative error of 1.6% on $\gamma$ and 1.3% on $\beta$).
#
# For finance this is half an answer. The part of the campaign's value that runs through visits is
# identified, robust to everything intent can do, and **below the \$15 bar** with posterior probability
# one. Whether the campaign pays back hangs on the part that does not run through visits.

# %% [markdown]
# ## D · The direct effect from a covariance
#
# ### Why more is needed
#
# The panel never sees revenue, and the CRM file never sees exposure. No experiment in either file moves
# exposure and records revenue, so the direct effect is not identified by randomisation alone. Liu &
# Ghassami get it from two extra conditions. **Assumption 9** strengthens the outcome equation: revenue
# is $Y = b + \delta A + r(M) + \varepsilon$ with no unmeasured cause in it, so that in the panel
# $\mathrm{Cov}(\varepsilon, M \mid R=1) = 0$ (in our notation, $\kappa = 0$). **Assumption 11**, the
# equi-covariance condition, says the covariance of revenue and visits is the same in both files,
# $\mathrm{Cov}(Y, M \mid R=0) = \mathrm{Cov}(Y, M \mid R=1)$, although it can only be computed in one of
# them. Add that exposure must move visits in the panel (Assumption 10, $\mathrm{Cov}(A, M \mid R=1) \neq 0$),
# and **Theorem 3** gives
#
# $$\theta^D = \frac{\mathrm{Cov}(Y, M \mid R=0) - \mathrm{Cov}\{\tilde r(M), M \mid R=1\}}{\mathrm{Cov}(A, M \mid R=1)}.$$
#
# ### The linear case, worked out
#
# With $\tilde r(M) = c + \beta M$ the subtracted term is $\beta\,\mathrm{Var}(M \mid R=1)$. For a binary
# exposure with $P(A=1) = p$,
#
# $$\mathrm{Cov}(A, M) = E(AM) - p\,E(M) = p\,E(M \mid A=1) - p\{p\,E(M \mid A=1) + (1-p)\,E(M \mid A=0)\} = p(1-p)\,\gamma,$$
#
# so the formula is
#
# $$\theta^D = \frac{\mathrm{Cov}(Y, M \mid R=0) - \beta\,\mathrm{Var}(M \mid R=1)}{\gamma\,p(1-p)}.$$
#
# Why does that equal $\delta$? Suppose the outcome equation of Assumption 9 held in the panel too, where
# revenue exists but is never recorded. Taking the covariance of each side with $M$ there gives
#
# $$\mathrm{Cov}(Y, M \mid R=1) = \delta\,\mathrm{Cov}(A, M \mid R=1) + \beta\,\mathrm{Var}(M \mid R=1) + \mathrm{Cov}(\varepsilon, M \mid R=1),$$
#
# and the last term is zero by Assumption 9. Solve for $\delta$, then replace the unobservable
# $\mathrm{Cov}(Y, M \mid R=1)$ by the observable $\mathrm{Cov}(Y, M \mid R=0)$, which is what Assumption
# 11 licenses. The result is the formula above. Each assumption does one job: Assumption 9 removes the
# unmeasured term, Assumption 11 moves the covariance from the file where it is needed to the file where
# it can be computed, and the bridge supplies $\beta$.
#
# In the model the pieces are all implied moments. The panel half gives $\mathrm{Var}(M \mid R=1) =
# \gamma^2 p(1-p) + \sigma_e^2$ and $\mathrm{Cov}(A, M \mid R=1) = \gamma\,p(1-p)$; the CRM half gives
# $\mathrm{Var}(M \mid R=0) = \pi^2 q(1-q) + \sigma_u^2$ and, from the triangular system,
#
# $$\mathrm{Cov}(Y, M \mid R=0) = \beta\,\mathrm{Var}(M \mid R=0) + \rho\,\sigma_u\sigma_v .$$
#
# When the two files have the same variance of visits, as transport and a common holdout imply, the
# formula collapses to $\theta^D = \rho\sigma_u\sigma_v / \{\gamma p(1-p)\}$. That is worth pausing on. The
# direct effect is read off the **error covariance of the IV model**, the part of the co-movement of
# visits and revenue in the CRM file that the email does not explain. In the CRM file the unlogged exposure
# sits in both errors: it adds $\gamma A$ to the visits error and $\delta A$ to the revenue error, so its
# contribution to their covariance is $\gamma\delta\,p(1-p)$. Divide by $\gamma\,p(1-p)$, which the panel
# supplies, and $\delta$ is left. The method treats every bit of endogeneity in the CRM file as the trace
# of exposure.
#
# We fit world (ii), where that is true, with the same model.

# %%
model_2 = long_term_model(*data[W2])
idata_2, summ_2 = fit(model_2)
print(summ_2[["mean", "sd", "eti89_lb", "eti89_ub", "r_hat", "ess_bulk"]].to_string())
d2 = draws(idata_2, "theta_D")
print(f"world (ii): P(theta_D > 0) = {(d2 > 0).mean():.3f}; P(theta_M > break-even) = "
      f"{(draws(idata_2, 'theta_M') > BREAK_EVEN).mean():.3f}; P(ate > break-even) = {(draws(idata_2, 'ate') > BREAK_EVEN).mean():.3f}")
print(f"90% intervals: theta_D {np.round(np.quantile(d2, [0.05, 0.95]), 2)}, ate {np.round(np.quantile(draws(idata_2, 'ate'), [0.05, 0.95]), 2)}; "
      f"posterior quantile of the true delta: {(d2 < truth['theta_D']).mean():.3f}")

# %% [markdown]
# Again a clean fit: no divergences, $\hat R \le 1.01$, bulk ESS near 1,500 or more. The mediated effect
# is \$12.0 as before. The error correlation is now small, **0.04**, because only the unlogged exposure is
# left to correlate the errors. The direct effect comes out at **\$6.1 with a posterior sd of \$2.0**
# (89% interval \$2.7 to \$9.3) and the total effect at **\$18.1** (\$14.8 to \$21.1). The posterior puts
# probability 0.999 on a positive direct effect and **0.94 on the campaign clearing the \$15 bar**.
#
# The true \$10 sits just outside the 90% interval, at the 98th percentile of the posterior. Two
# things deserve a look before we decide whether that is a problem. First, the precision. The direct
# effect is a small difference between two large numbers: $\mathrm{Cov}(Y, M \mid R=0)$ is about \$40
# here, and $\beta\,\mathrm{Var}(M \mid R=1)$ removes all but \$2.5 of it before the division by
# $\gamma\,p(1-p) = 0.25$ multiplies the remainder, and its error, by four. Fifty thousand users per file
# buy a standard error of \$2 on a \$10 effect, nine times the posterior sd of the mediated effect.
# Second, whether this draw was unlucky or the estimator is biased, a question a single simulation
# cannot settle and repeated simulation can. We draw 200 fresh pairs of files in each world and compute
# the plug-in estimates of part B, which match the posterior means to within about ten cents here.

# %%
t0 = time.time()
rep_rows = []
for w, kappa in WORLDS.items():
    for k in range(200):
        rep_rows.append({"world": w, **plug_in(*simulate(kappa, seed=10_000 + k))})
reps = pd.DataFrame(rep_rows)
rep_tab = reps.groupby("world")[["theta_M", "theta_D", "ate", "shortcut"]].agg(["mean", "std"]).round(2)
print(rep_tab.to_string())
print(f"\nposterior sd of theta_D in world (ii): {d2.std():.2f}; share of the 200 world-(ii) replications with theta_D "
      f"below this notebook's {plug[W2]['theta_D']:.2f}: {(reps.loc[reps.world == W2, 'theta_D'] < plug[W2]['theta_D']).mean():.3f}")
print(f"plug-in vs posterior mean in this notebook's files, world (ii): theta_D {plug[W2]['theta_D']:.2f} vs {d2.mean():.2f}; "
      f"world (i): {plug[W1]['theta_D']:.2f} vs {draws(idata_1, 'theta_D').mean():.2f}")
print(f"({time.time() - t0:.0f} s)")

# %% [markdown]
# Across 200 replications in world (ii) the direct-effect estimate averages **\$9.9** with a standard
# deviation of **\$2.1**, close to the posterior sd of \$2.0 from one dataset, and the mediated effect
# averages \$12.0. The estimator is unbiased, up to simulation noise, in the world where its assumptions
# hold, and the posterior has about the right width. Our draw sits in the lower tail: 3.5% of replications
# come out below \$6.1. We keep it, because a notebook that reran the simulation until the interval covered
# the truth would teach the wrong lesson. One 90% interval in ten misses, and a direct effect estimated
# through a covariance difference misses by dollars, not cents. The same table shows the shortcut
# averaging \$18.9 in world (i) and \$12.8 in world (ii), the population values of part B: its errors are
# bias, not noise.

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, (idt, w, col) in zip(axs, [(idata_2, W2, AQUA), (idata_1, W1, RED)]):
    ax.hist(draws(idt, "theta_D"), bins=50, color=col, alpha=0.7, density=True, label="posterior of $\\theta^D$, this dataset")
    rr = reps.loc[reps.world == w, "theta_D"]
    ax.hist(rr, bins=25, histtype="step", color=INK, lw=1.2, density=True, label="plug-in, 200 fresh datasets")
    ax.axvline(truth["theta_D"], color=INK, ls="--", label="true $\\delta$")
    ax.set_title(f"{w}", fontsize=10)
    ax.set_xlabel("direct effect (\\$ per exposed user)")
    ax.legend(fontsize=8)
fig.suptitle("Theorem 3 with the linear bridge: one posterior and 200 replications in each world");

# %% [markdown]
# The left panel is world (ii): the posterior from our one dataset, and the spread of the estimate over
# fresh datasets centred on the truth. The right panel is world (i), and it is the subject of the next
# part.

# %% [markdown]
# ## E · Where it breaks
#
# ### An unmeasured driver of revenue
#
# In world (i) the same model, with the same clean diagnostics and the same passing predictive check,
# reports a direct effect of **\$86** (89% interval \$82 to \$91) and a total effect of \$98 per exposed
# user, against a truth of \$10 and \$22. The posterior is as sure of that as it was of the right answer
# in world (ii). The 200 replications put the estimator's average near \$90, so this is no unlucky draw.
#
# Which assumption failed? Not transport: both files come from the same audience, and the checks in part
# C agree. Not equi-covariance either: the covariance of revenue and visits is the same in both files in
# world (i), because the files are drawn from one population. It is **Assumption 9**. Intent is in the
# revenue equation, so in the panel $\mathrm{Cov}(\varepsilon, M \mid R=1) = \lambda\kappa\,\mathrm{Var}(U) = 20$,
# not zero. In the derivation of part D that term was supposed to vanish; instead it stays in the
# numerator and is divided by $\gamma\,p(1-p) = 0.25$:
#
# $$\theta^D_{\text{formula}} = \delta + \frac{\lambda\kappa}{\gamma\,p(1-p)} = 10 + \frac{1 \times 20}{0.25} = \$90 .$$
#
# In terms of the model, the IV error covariance $\rho\sigma_u\sigma_v$ now has two sources, the
# unlogged exposure ($\gamma\delta p(1-p) = 2.5$) and intent ($\lambda\kappa = 20$), and the formula
# credits all of it to exposure. The data cannot separate them: both look like a common cause of visits
# and revenue that the email does not touch. The mediated effect survives, because the bridge never used
# that covariance.

# %%
for nm, idt in [(W1, idata_1), (W2, idata_2)]:
    cu = draws(idt, "cov_uv")
    print(f"{nm}: IV error covariance {cu.mean():.2f} (true {TRUE['gamma'] * TRUE['delta'] * P_EXPOSE * (1 - P_EXPOSE) + TRUE['lam'] * WORLDS[nm]:.2f}, "
          f"of which exposure {TRUE['gamma'] * TRUE['delta'] * P_EXPOSE * (1 - P_EXPOSE):.2f}); "
          f"Cov(A, M) in the panel {draws(idt, 'cov_am_panel').mean():.3f}; theta_D {draws(idt, 'theta_D').mean():.1f}; "
          f"theta_M {draws(idt, 'theta_M').mean():.2f}")

# %%
for nm, idt in [(W1, idata_1), (W2, idata_2)]:
    ca = draws(idt, "cov_am_panel")
    from_cov = draws(idt, "cov_uv") / ca
    from_var = draws(idt, "beta") * (draws(idt, "var_m_crm") - draws(idt, "var_m_panel")) / ca
    print(f"{nm}: theta_D = error covariance / Cov(A, M) {from_cov.mean():6.2f}  +  beta x variance gap / Cov(A, M) "
          f"{from_var.mean():+.2f}  =  {(from_cov + from_var).mean():6.2f}")

# %% [markdown]
# The posterior means track the decomposition: an error covariance of 21.6 against a true 22.5 in world
# (i), of which only 2.5 is exposure's, and 1.8 against 2.5 in world (ii). Splitting the formula into its
# two terms shows where our world-(ii) draw lost its \$4. The error covariance divided by
# $\mathrm{Cov}(A, M) \approx 0.25$ gives \$7.3 instead of \$10; and the variance of visits came out
# 0.8% lower in the CRM file than in the panel by sampling chance, which the formula multiplies by
# $\beta/\{\gamma p(1-p)\} \approx 49$, taking off another \$1.3. Neither is a flaw of the model. Both are
# what a covariance estimated from 50,000 rows looks like once it is magnified by four.
#
# ### How much intent does it take?
#
# A \$20 intent effect is large: in world (i) intent alone accounts for about a sixth of the variance of
# revenue. A natural hope is that a small amount of unmeasured confounding does a small amount of damage.
# We draw one fresh pair of files, with a different seed from the main one, and vary only $\kappa$ from 0
# to \$30, so the points differ through $\kappa$ and nothing else. At each value we compute the plug-in
# estimates, and draw the expected value of the direct-effect formula, $\delta + 4\kappa$ here, as a line.

# %%
KAPPAS = np.arange(0.0, 30.1, 2.5)
sweep_rows = []
for k in KAPPAS:
    pnl, crm_k = simulate(k, seed=RANDOM_SEED + 1)
    share = k**2 / crm_k.revenue.var()  # Var(kappa U) / Var(Y), with Var(U) = 1
    sweep_rows.append({"kappa": k, **plug_in(pnl, crm_k), "share of revenue variance from intent alone": share})
sweep = pd.DataFrame(sweep_rows).set_index("kappa")
print(sweep[["theta_M", "theta_D", "shortcut", "share of revenue variance from intent alone"]].round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 4.6))
cp = TRUE["gamma"] * P_EXPOSE * (1 - P_EXPOSE)
ax.plot(KAPPAS, truth["theta_D"] + TRUE["lam"] * KAPPAS / cp, color=RED, lw=1, ls="--", label="$\\theta^D$ formula, expected value")
ax.plot(KAPPAS, sweep["theta_D"], "o", color=RED, label="$\\theta^D$ formula, plug-in on a fresh draw")
ax.plot(KAPPAS, sweep["theta_M"], "o-", color=AQUA, label="$\\theta^M = \\beta_{IV}\\gamma$")
ax.plot(KAPPAS, sweep["shortcut"], "s-", color=ORANGE, label="shortcut $\\beta_{OLS}\\gamma$")
ax.axhline(truth["theta_D"], color=INK, lw=1, label="true $\\delta$ (solid) and true $\\theta^M$ (dotted)")
ax.axhline(truth["theta_M"], color=INK, lw=1, ls=":")
ax.set_xlabel("$\\kappa$: \\$ of 12-month revenue per sd of unmeasured intent")
ax.set_ylabel("estimate (\\$ per exposed user)")
ax.set_yscale("log")
ax.set_yticks([10, 12, 15, 20, 30, 50, 100], ["10", "12", "15", "20", "30", "50", "100"])
ax.minorticks_off()
ax.legend(fontsize=8)
ax.set_title("How an unmeasured driver of revenue moves each estimate (log scale)");

# %% [markdown]
# The mediated effect does not move: \$12.0 to \$12.1 at every $\kappa$. The shortcut drifts up by
# about 30 cents per dollar of $\kappa$. The direct effect moves by **four dollars per dollar of
# $\kappa$**. At $\kappa = \$2.50$, where intent alone explains **0.4% of the variance of revenue**, an
# amount no one could rule out and no check in part C could detect, the direct-effect estimate has doubled,
# from \$10.9 to \$20.9 on this draw. The sign of the bias is the sign of $\lambda\kappa$, so a hidden cause
# that raised visits and lowered revenue would shrink the direct effect, or flip its sign, just as fast.
#
# The amplification is the denominator. $\gamma\,p(1-p)$ is the covariance of a binary exposure with the
# visits it causes, 0.25 here. Anything that leaks into the numerator is multiplied by four; with a smaller
# lift, or a lopsided holdout (90/10 gives $p(1-p) = 0.09$), by more. A sensitivity analysis for this
# estimate is therefore simple to state and sobering to read: the bias is
# $\mathrm{Cov}(\varepsilon, M \mid R=1) / \mathrm{Cov}(A, M \mid R=1)$, and the panel tells you the
# denominator.
#
# ### A weak email
#
# The other thing that can go wrong is the instrument. Suppose the reminder email had moved visits by 0.1
# instead of 2, a twentieth of the first stage, which is nearer what many lifecycle emails achieve. With
# 50,000 users the first-stage F statistic is still well above the usual threshold of 10, so a routine
# check would pass it. We refit world (ii), where every assumption holds, on files drawn with the weak
# email. A weak instrument puts the IV posterior on a ridge between $\beta$ and $\rho$ (E63), so we use
# nutpie's low-rank mass matrix adaptation, as E63 did, with a target acceptance of 0.95 and 1,000 tuning
# steps: in a first run the low-rank adaptation alone gave 30 divergences, and the default diagonal one a
# bulk ESS of about 150.

# %%
PI_WEAK = 0.1
panel_w, crm_w = simulate(0.0, pi=PI_WEAK)


def first_stage_f(crm):
    z, m = crm.nudged.to_numpy(), crm.visits.to_numpy()
    d = m[z == 1].mean() - m[z == 0].mean()
    return (d / np.sqrt(m[z == 1].var() / (z == 1).sum() + m[z == 0].var() / (z == 0).sum())) ** 2


print(f"first-stage F: email adds 2 visits {first_stage_f(data[W2][1]):,.0f}; email adds {PI_WEAK} visits {first_stage_f(crm_w):.0f}")
idata_w, summ_w = fit(long_term_model(panel_w, crm_w), nuts={"adaptation": "low_rank"}, target_accept=0.95, tune=1000)
print(summ_w.loc[["beta", "rho", "theta_M", "theta_D", "ate"], ["mean", "sd", "eti89_lb", "eti89_ub", "r_hat", "ess_bulk"]].to_string())
print(f"weak email: P(theta_M > break-even) {(draws(idata_w, 'theta_M') > BREAK_EVEN).mean():.2f}; "
      f"P(ate > break-even) {(draws(idata_w, 'ate') > BREAK_EVEN).mean():.2f}; "
      f"Var(M | R=1) / Cov(A, M | R=1) = {(draws(idata_w, 'var_m_panel') / draws(idata_w, 'cov_am_panel')).mean():.1f} "
      f"(strong email: {(draws(idata_2, 'var_m_panel') / draws(idata_2, 'cov_am_panel')).mean():.1f})")

# %%
fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
for ax, nm in zip(axs, ["beta", "theta_M", "theta_D"]):
    for idt, col, lab in [(idata_2, AQUA, "email adds 2 visits"), (idata_w, ORANGE, f"email adds {PI_WEAK} visits")]:
        ax.hist(draws(idt, nm), bins=60, color=col, alpha=0.6, density=True, label=lab)
    ax.axvline({"beta": TRUE["beta"], "theta_M": truth["theta_M"], "theta_D": truth["theta_D"]}[nm], color=INK, ls="--")
    ax.set_title({"beta": "$\\beta$ (\\$ per visit)", "theta_M": "$\\theta^M$ (\\$)", "theta_D": "$\\theta^D$ (\\$)"}[nm])
axs[0].legend(fontsize=8)
fig.suptitle("World (ii) with a weak email: the same file sizes, a twentieth of the first stage");

# %% [markdown]
# The first-stage F drops from about 23,000 to **63**, comfortably "strong" by the rule of thumb. The
# sampler is clean (no divergences, $\hat R \le 1.01$), though the ridge keeps the bulk ESS near 280. The
# value of a visit is now $\beta =$ **\$14.3 with a posterior sd of \$2.4**, eighteen times the sd with the
# strong email, and the mediated effect inherits it: \$14.0 $\pm$ 2.4, still within a standard deviation of
# the truth, but no longer able to say on its own whether the visit channel clears \$15. The direct effect
# is gone: **$-$\$13 with a posterior sd of \$22**, an 89% interval from about $-$\$48 to +\$25. The total
# effect is centred near zero with an sd of about \$20, which says nothing about whether the campaign pays.
#
# The weak email hurts the direct effect far more than the mediated one. The mediated effect's sd goes
# from 2% to 20% of the true \$12; the direct effect's from 20% to over 200% of the true \$10. The reason
# is the same subtraction as before. $\theta^D$ subtracts $\beta\,\mathrm{Var}(M \mid R=1)$ from a
# covariance the CRM file pins down well, then divides by $\mathrm{Cov}(A, M \mid R=1)$, so every dollar of
# uncertainty in $\beta$ becomes $\mathrm{Var}(M)/\mathrm{Cov}(A, M)$ dollars of uncertainty in $\theta^D$,
# about 9 here and 13 with the strong email. An instrument good enough for the mediated effect can be far
# too weak for the direct one.

# %% [markdown]
# ## F · What goes to finance
#
# The growth lead does not know which world the brand lives in, and the data cannot say. What can be
# reported is a split between what the two files identify by design and what they identify only under
# an assumption that nothing in them can check. We collect the posterior numbers of both worlds, and then
# work out the one figure finance actually needs.

# %%
rows = []
for w, idt in [(W1, idata_1), (W2, idata_2)]:
    for est in ["theta_M", "theta_D", "ate"]:
        x = draws(idt, est)
        rows.append({"world": w, "estimand": est, "truth": truth[est], "posterior mean": x.mean(),
                     "5%": np.quantile(x, 0.05), "95%": np.quantile(x, 0.95), "P(> 15)": (x > BREAK_EVEN).mean()})
    rows.append({"world": w, "estimand": "shortcut (vs total)", "truth": truth["ate"], "posterior mean": plug[w]["shortcut"]})
print(pd.DataFrame(rows).round(2).to_string(index=False))
needed = BREAK_EVEN - draws(idata_2, "theta_M")  # direct effect the campaign needs on top of the mediated part
print(f"\ndirect effect needed to break even: {needed.mean():.2f} (90%: {np.round(np.quantile(needed, [0.05, 0.95]), 2)}); "
      f"world (ii): P(theta_D > needed) = {(draws(idata_2, 'theta_D') > needed).mean():.2f}")
tip = (draws(idata_2, "theta_D").mean() - needed.mean()) * draws(idata_2, "cov_am_panel").mean()
print(f"hidden covariance Cov(eps, M | R=1) that would pull the world-(ii) estimate down to that: {tip:.2f} dollar-visits "
      f"(for intent that adds 1 visit per sd, about {tip * 100:.0f} cents of revenue per sd)")

# %%
fig, ax = plt.subplots(figsize=(10, 4.8))
ypos = 0
labels, ticks = [], []
for w, idt, col in [(W1, idata_1, RED), (W2, idata_2, AQUA)]:
    tag = w.split(" ")[0]
    for est, lab in [("theta_M", "mediated $\\theta^M$"), ("theta_D", "direct $\\theta^D$"), ("ate", "total $\\theta^M+\\theta^D$")]:
        x = draws(idt, est)
        lo, md, hi = np.quantile(x, [0.05, 0.5, 0.95])
        ax.plot([lo, hi], [ypos, ypos], color=col, lw=3)
        ax.plot(md, ypos, "o", color=col)
        ax.plot(truth[est], ypos, "|", color=INK, ms=16, mew=2)
        labels.append(f"world {tag}: {lab}")
        ticks.append(ypos)
        ypos += 1
    ax.plot(plug[w]["shortcut"], ypos, "s", color=ORANGE)
    ax.plot(truth["ate"], ypos, "|", color=INK, ms=16, mew=2)
    labels.append(f"world {tag}: shortcut (vs total)")
    ticks.append(ypos)
    ypos += 1.6
ax.axvline(BREAK_EVEN, color=MUTED, ls=":")
ax.set_yticks(ticks, labels)
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xticks([2, 5, 10, 15, 20, 50, 100], ["2", "5", "10", "15", "20", "50", "100"])
ax.minorticks_off()
ax.set_xlabel("\\$ of 12-month revenue per exposed user, log scale (90% intervals; black ticks: truth; dotted: \\$15 break-even)")
ax.set_title("What each world lets us claim");

# %% [markdown]
# The figure shows the whole notebook at once. The mediated effect (top row of each block) lands on the
# truth in both worlds. The direct and total effects land on or near it in world (ii) and in world (i)
# miss by factors of eight and a half and four and a half, with intervals just as tight. The shortcut is wrong in both, once high and
# once low. Here is what we would send.
#
# **What the campaign does through visits is identified.** Exposure added one visit in four weeks, and
# the email experiment values a visit at about \$12 of 12-month revenue, so the campaign's effect through
# visits is **\$12.0 per exposed user (89% interval about \$11.6 to \$12.4, in either world)**. That needs the two randomisations,
# an email that affects revenue only through visits, the same visit behaviour in the panel and the CRM
# audience (which the two files agree on), and a value per visit that does not depend on who makes the
# visit. It does not need anything about hidden causes of revenue. On its own it is **below the \$15 bar**.
#
# **Whether the campaign pays back turns on one number the files cannot measure.** The campaign needs a
# direct effect of about **\$3 per exposed user** on top of the visit channel. If nothing besides exposure
# moves both visits and revenue, the covariance formula puts the direct effect at \$6 (90% interval \$2.6
# to \$9.4), and the probability that it clears the \$3 is 0.94. That condition is strong. A hidden
# driver of revenue that co-moves with visits by about 0.75 dollar-visits, an intent that adds one visit
# and 75 cents of revenue per standard deviation, would close the gap entirely, and nothing in either file
# would show it. The sentence that goes to finance is a tipping point rather than an estimate: *"the
# campaign pays for itself if exposure is worth at least \$3 a year per exposed user through channels
# other than site and app visits; the visit channel alone is worth \$12."*
#
# **The shortcut should be retired.** The conversion factor in the media plan, the OLS slope of revenue
# on visits, would have said \$18.6 or \$12.5 depending on the world, with no way to tell which error it
# was making.
#
# **The cheapest fix is in the contract, not the model.** A clean room that keeps the hashed exposure
# table for a year, and allows one join to revenue at the end, identifies the total effect directly,
# with no bridge and no equi-covariance. Short of that, pre-campaign order history in both files (the
# best available stand-in for intent) would let Assumption 9 be stated conditionally on it, which is
# the covariate version of the paper, and the lifecycle team's randomised emails are worth keeping: they
# are the only reason a visit has a causal price at all.

# %% [markdown]
# ## Summary
#
# - **The surrogate shortcut failed in both worlds, in opposite directions.** OLS of revenue on visits
#   times the panel lift gave \$18.6 per exposed user when unmeasured intent drives revenue (slope \$18.9
#   per visit against a true \$12) and \$12.5 when it does not (slope \$12.7, pushed up by the unlogged
#   exposure itself), against a true total of \$22. *Limit:* one linear data-generating process; the
#   direction of each bias follows the signs of the hidden effects.
# - **The mediated effect was identified and robust.** The IV bridge (\$12.1 to \$12.2 per visit from the
#   reminder email) times the panel lift gave $\theta^M =$ \$12.0 (89% intervals about \$11.6 to \$12.4) in both
#   worlds, within ten cents of the truth for every intent strength from \$0 to \$30. *Limit:* needs an
#   email that affects revenue only through visits, transport of visit behaviour between files, and no
#   $M \times U$ interaction.
# - **The two halves of the model shared no parameter.** The posterior factorised and the files met only
#   in deterministics, so the clean room never has to release a row; the posterior correlation of the lift
#   and the bridge was zero up to Monte Carlo error.
# - **Theorem 3's covariance formula recovered the direct effect when its assumptions held, imprecisely.**
#   In world (ii) the posterior was \$6.1 (sd \$2.0) for a true \$10, the truth at the 98th percentile;
#   200 replications averaged \$9.9 with sd \$2.1, so the estimator is unbiased and the miss was a
#   tail draw. The total effect came out \$18.1 with P(above \$15) = 0.94. *Limit:* its sd was nine times
#   that of the mediated effect, from a small covariance difference divided by $\gamma p(1-p) = 0.25$.
# - **An unmeasured driver of revenue broke the direct effect and nothing flagged it.** In world (i) the
#   formula gave \$86 (89% interval \$82 to \$91) for a true \$10, with clean diagnostics, passing
#   predictive checks and quiet transport checks. The failed condition was Assumption 9; transport and
#   equi-covariance held. The bias is $\mathrm{Cov}(\varepsilon, M)/\mathrm{Cov}(A, M)$, four dollars per
#   dollar of intent effect here, and intent explaining 0.4% of revenue variance doubled the estimate.
# - **A weak email widened everything, the direct effect most.** At a first-stage F of 63 the bridge's sd
#   grew from \$0.13 to \$2.4 per visit, the mediated effect became \$14.0 $\pm$ 2.4 and the direct effect
#   $-$\$13 $\pm$ 22, because each dollar of uncertainty in $\beta$ costs about nine in $\theta^D$.
#
# ## Try it yourself
#
# 1. **Put a covariate back.** Add a binary tenure flag $X$ (new or established customer) that changes
#    the lift $\gamma(X)$ and the value of a visit, and make new customers 70% of the panel but 30% of
#    the CRM file. Fit $\gamma$ by tenure in the panel and $\beta$ by tenure in the CRM, form
#    $\theta^M(X)$, and average it over the CRM's tenure mix as Theorem 1 says. How far off is the
#    unweighted product of part C, and do the transport checks catch the difference in mix?
# 2. **Break equi-covariance instead.** Keep world (ii) but run the campaign to 80% of the CRM audience
#    while the panel keeps its 50/50 holdout. Work out what $\mathrm{Cov}(Y, M \mid R=0)$ becomes, refit,
#    and see which of $\theta^M$ and $\theta^D$ moves. Does the variance-ratio check in the model notice?
# 3. **Let a visit be worth more to a keen customer.** Add an interaction $\eta\,MU$ to the revenue
#    equation of world (ii), which violates Assumption 5. First keep $\pi$ and $\gamma$ constant and check
#    that $\beta_{IV}\gamma$ still matches the natural indirect effect computed from simulated potential
#    outcomes, and work out why. Then let the email move lapsed customers more than keen ones ($\pi$
#    falling with $U$) while the campaign moves the keen ones ($\gamma$ rising with $U$), and explain the
#    gap that opens in terms of whose visits each experiment moves.

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
