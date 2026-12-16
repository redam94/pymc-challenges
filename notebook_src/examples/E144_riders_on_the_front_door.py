# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E144 · Riders on the front door: which logged variables a front-door estimate can carry
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: **ad exposure, site visits and spend** for 5,000 customers, with a hidden **purchase intent** that drives both who sees the ad and who buys, plus one extra logged variable per scenario (an **app install**, a **newsletter sign-up**, a **product review**, a **store visit**) and a **two-channel** variant with paid social and connected TV. Every graph on four nodes (34,752 of them) for the exhaustive check, random linear Gaussian models for each graph, and a binary version for the formula itself. Only a simulation knows the interventional answer, and the question here is about graphs, so the graphs are the data |
# | **You will learn** | The **front-door formula** $\varphi_Z$ and what it means for it to be **identifying** · **m-separation** in an acyclic directed mixed graph (ADMG) via the ancestral moral graph, written from scratch · **latent projection** · Pearl's **classical front-door criterion**, the **generalized criterion** of Wu & Robeva (2026), and the **necessary and sufficient** criterion of Freni, Henckel & Weichwald (2026, arXiv 2612.17270) with its **reduction rules** · a Bayesian front-door estimate in PyMC from two regressions, against the truth and the naive slope · why a variable that has nothing to do with purchase can break the estimate while another one that does is harmless · linear Gaussian models as a **complete test** of identification (Corollary 4.12) · the plug-in formula on binary data with a Dirichlet posterior · a **linear-time construction** of a valid mediator set from everything in the log (Theorem 4.13) |

# %%
import os

for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v_] = "1"  # nutpie runs chains as threads: a BLAS pool per chain would fight over the cores

import itertools
import logging
import sys
import time
import warnings

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
from matplotlib.patches import FancyArrowPatch
from scipy.special import expit

RANDOM_SEED = 144
rng = np.random.default_rng(RANDOM_SEED)
az.style.use("arviz-variat")
logging.getLogger("pymc").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="arviz")
sys.modules.pop("jax", None)  # arviz leaves a lazy jax stub that makes matplotlib import all of JAX
pd.set_option("display.width", 170)
T_START = time.time()

BLUE, ORANGE, AQUA, PURPLE, RED = "#2a78d6", "#eb6834", "#1baf7a", "#8c5ac8", "#c8384e"
INK, MUTED, LIGHT = "#222222", "#8a8984", "#d9d8d3"
print(f"PyMC {pm.__version__}, ArviZ {az.__version__}")

# %% [markdown]
# ## The setting
#
# A direct-to-consumer brand runs a paid social campaign and wants to know what one more unit of ad
# exposure does to a customer's spend. The obvious regression of spend on exposure is useless, and
# everyone on the team knows why: the platform's delivery algorithm shows the ad to people who look
# ready to buy. **Purchase intent** drives both exposure and spend, and nothing in the brand's data
# records it. There is no back door to close.
#
# There is a front door. The brand sells online, so an exposed customer who buys has, almost always,
# visited the site first, and site visits are logged. If exposure affects spend only through the visit,
# and intent does not reach the visit except through exposure, then Pearl's (1995) **front-door
# formula** recovers the causal effect from observational data:
#
# $$\varphi_Z(y \mid t) = \sum_z p(z \mid t) \sum_{t'} p(y \mid t', z)\, p(t').$$
#
# The first factor asks how exposure moves the visit, which is clean because nothing confounds exposure
# and visit. The inner sum asks how the visit moves spend, holding the confounded exposure fixed and
# averaging it back over its own distribution, which blocks the intent path. In a linear model the
# whole thing collapses to a product of two regression slopes, exposure on visits times visits on spend
# given exposure, and that is what most marketing scientists who have used the front door have computed.
#
# The trouble starts with the log. Next to the site visit sit an **app install**, a **newsletter
# sign-up**, a **product review**, a **store visit**. Someone argues that every one of them happens
# after exposure, so every one of them is a mediator, so they all belong in $Z$. Someone else wants to
# keep only the site visit because Pearl's three conditions are easy to check for one variable. Both
# positions are guesses. Adding a variable to the mediator set can be harmless, can be fatal, and can be
# the only thing that saves the estimate, and which of the three happens depends on the graph, sometimes
# on an edge that does not touch the added variable at all.
#
# **Freni, Henckel & Weichwald (2026), "Necessary and sufficient graphical conditions for front-door
# identification of interventional distributions" (arXiv 2612.17270)** settle the question. They call
# $\varphi_Z$ **identifying** for $Y$ given $do(T)$ in a graph $G$ if it equals $p(y \mid do(t))$ in every
# causal model of $G$ with a positive density, and they give a graphical condition that holds exactly
# when it is. Pearl's classical criterion is sufficient but rejects many identifying sets; the
# generalized criterion of Wu & Robeva (2026) accepts more and is still not necessary. The new criterion
# comes in two equivalent forms: a non-iterative one, four separation statements on the latent
# projection of the graph, and a reduced one, which first drops mediators by two simple rules until no
# rule applies and then checks Wu & Robeva's two conditions on what is left. They also show that
# **linear Gaussian models with the same graph are enough to test identification** (their Corollary
# 4.12), and give a construction that finds a valid mediator set among all recorded variables, if one
# exists, in time linear in the size of the graph (Theorem 4.13).
#
# This notebook is about graphs, so most of it runs on graphs. We write an m-separation checker from
# scratch, implement the three criteria and the reduction rules, and run them on nine versions of the
# campaign. Then we simulate data from each version and fit the two regressions of the front-door
# formula in PyMC, to see the posterior land on the true effect where the criterion says it should and
# miss it, with a bias that more data does not fix, where it says it should not. The last three parts
# test the criterion against linear algebra over many random models and every graph on four nodes,
# compute the formula itself on binary data, and let Theorem 4.13 pick a mediator set from the whole log.
#
# | part | question | tool |
# |---|---|---|
# | A | Which logged variables may join the site visit in the mediator set? | an m-separation checker, the classical, generalized and complete criteria, nine graphs |
# | B | Does the posterior agree with the verdicts? | simulated linear data, two regressions in PyMC, the front-door slope as a deterministic, more and more data |
# | C | Is the checker right, and what does the new criterion add? | exact covariance algebra over 500 random models per graph, all 34,752 graphs on four nodes |
# | D | What does the formula do on counts? | binary data, the plug-in sum, a Dirichlet posterior |
# | E | Can the log choose its own mediator set? | the construction of Theorem 4.13, three fits |

# %% [markdown]
# ## A · Graphs before data
#
# ### The campaign and its log
#
# We write graphs as **acyclic directed mixed graphs** (ADMGs). A directed edge $A \to B$ says $A$ is a
# direct cause of $B$; a bidirected edge $A \leftrightarrow B$ says some unrecorded variable causes both.
# Purchase intent is the bidirected edge $T \leftrightarrow Y$ between exposure and spend. Every
# criterion below is a set of **m-separation** statements, the ADMG version of d-separation: a path is
# blocked given $S$ if it has a non-collider in $S$ or a collider with no descendant in $S$ (Richardson
# 2003). We check them the way Lauritzen et al. (1990) check d-separation in a DAG. Replace each
# bidirected edge by a latent parent of its two ends, keep only the ancestors of the three sets
# involved, connect every pair of parents of a common child ("moralise"), drop the direction of every
# edge, delete the conditioning set, and ask whether the two sets are still connected. If they are not,
# they are m-separated.
#
# The criteria also cut edges. Following the paper, $G_{\underline{T}}$ is $G$ with the directed edges
# **out of** $T$ removed, so only paths that enter $T$ through an arrowhead remain (the back-door
# paths). $G_{\overline{T}}$ is $G$ with every edge that has an **arrowhead at** $T$ removed: directed
# edges into $T$ and every bidirected edge touching $T$. The new criterion also uses the **latent
# projection** $\Pi(G)$ onto the treatments, outcomes and mediators. A recorded variable that is not in
# the mediator set is treated like a latent: $A \to B$ in the projection if there is a directed path
# from $A$ to $B$ through dropped variables only, and $A \leftrightarrow B$ if a dropped variable (or a
# hidden cause) reaches both through such paths. The paper shows that these operations commute with the
# separation statements, so checking the criteria on the projection gives the same answers as checking
# them on $G$. The code below is short enough to read in a minute, and it is the only graph library this
# notebook uses.

# %%
class ADMG:
    """An acyclic directed mixed graph: directed edges a -> b and bidirected edges a <-> b."""

    def __init__(self, nodes, directed=(), bidirected=()):
        self.nodes = list(nodes)
        self.di = {(a, b) for a, b in directed}
        self.bi = {frozenset(e) for e in bidirected}

    def parents(self, v):
        return {a for a, b in self.di if b == v}

    def children(self, v):
        return {b for a, b in self.di if a == v}

    def cut_out(self, S):
        """G with the directed edges OUT of S removed (written with S underlined)."""
        S = set(S)
        return ADMG(self.nodes, {(a, b) for a, b in self.di if a not in S}, self.bi)

    def cut_in(self, S):
        """G with every edge that has an arrowhead AT S removed (S overlined): directed into S and S <-> ."""
        S = set(S)
        return ADMG(self.nodes, {(a, b) for a, b in self.di if b not in S}, [e for e in self.bi if not e & S])


def ancestors(g, S):
    out, stack = set(S), list(S)
    while stack:
        for p in g.parents(stack.pop()) - out:
            out.add(p)
            stack.append(p)
    return out


def msep(g, X, Y, S=()):
    """Are X and Y m-separated given S? Replace each <-> by a latent parent of both ends, keep the
    ancestors of X, Y and S, marry parents, drop S, and look for a path."""
    X, Y, S = set(X), set(Y), set(S)
    if X & Y:
        return False
    keep = ancestors(g, X | Y | S)
    adj = {v: set() for v in keep}
    pars = {v: [p for p in g.parents(v) if p in keep] for v in keep}
    for a, b in g.di:
        if a in keep and b in keep:
            adj[a].add(b); adj[b].add(a)
    for i, e in enumerate(g.bi):
        a, b = tuple(e)
        if a in keep and b in keep:
            u = ("latent", i)
            adj[u] = {a, b}; adj[a].add(u); adj[b].add(u)
            pars[a].append(u); pars[b].append(u)
    for v in keep:  # moralise
        for p, q in itertools.combinations(pars[v], 2):
            adj[p].add(q); adj[q].add(p)
    seen, stack = set(X), list(X)
    while stack:
        for w in adj[stack.pop()] - seen - S:
            if w in Y:
                return False
            seen.add(w); stack.append(w)
    return True


def project(g, W):
    """Latent projection onto W: a -> b for a directed path with hidden interior, a <-> b for two
    directed paths with hidden interiors out of a common hidden source (a node or a <-> latent)."""
    W = set(W)

    def reach(starts):
        out, stack, seen = set(), list(starts), set()
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            if v in W:
                out.add(v)
            else:
                stack.extend(g.children(v))
        return out

    di = {(a, b) for a in W for b in reach(g.children(a)) if b != a}
    sources = [reach(g.children(h)) for h in g.nodes if h not in W] + [reach(e) for e in g.bi]
    bi = {frozenset(p) for r in sources for p in itertools.combinations(sorted(r), 2)}
    return ADMG([v for v in g.nodes if v in W], di, bi)


print("m-separation checker ready")

# %% [markdown]
# ### Three criteria for one formula
#
# Write $T$ for the treatments (here one, ad exposure, or two channels later), $Y$ for the outcome and
# $Z$ for the mediator set handed to the formula.
#
# **Pearl's classical criterion** (Pearl 1995; Definition 3.1 in the paper) asks for three things.
# (P1) $Z$ intercepts every directed path from $T$ to $Y$. (P2) $T \perp Z$ in $G_{\underline{T}}$: no
# back-door path from the treatment to a mediator. (P3) $Z \perp Y \mid T$ in $G_{\underline{Z}}$: every
# back-door path from a mediator to the outcome is blocked by the treatment.
#
# **The generalized criterion** of Wu & Robeva (2026; Definition 3.2) keeps the second condition and
# replaces the other two by one: (G1) $T \perp Z$ in $G_{\underline{T}}$, and (G2) $T \perp Y \mid Z$ in
# $G_{\overline{T}}$. Once every arrowhead into $T$ is gone, the only paths left from $T$ to $Y$ start
# with an edge out of $T$, and (G2) asks the mediators to block all of them, causal or not.
#
# **The complete criterion** of Freni, Henckel & Weichwald (Definition 4.7) works on the projection
# $\Pi(G)$. Call an edge between an outcome and a treatment with an arrowhead at the treatment
# ($Y_0 \to T_0$ or $Y_0 \leftrightarrow T_0$) a **T-headed outcome edge**: in our story it is purchase
# intent. Let $T_{\leftarrow * Y}$ be the treatments that sit at such edges, and let $H$ be $\Pi(G)$ with
# these edges deleted. Then $\varphi_Z$ is identifying if and only if (Theorem 4.10)
#
# - (N1) $T \perp Y$ in $H_{\underline{T}}$: apart from the T-headed outcome edges themselves, there is no
#   back-door path from treatment to outcome;
# - (N2) $T \perp Y \mid Z$ in $H$: with those edges set aside, the mediators block everything else;
# - (N3) $T_{\leftarrow * Y} \perp Z$ in $\Pi(G)_{\underline{T}}$: a treatment that is confounded with the
#   outcome has no back-door path to any mediator;
# - (N4) $\Pi(G)$ has no path $Z_0 \mathrel{*\!\!\to} T_1 \leftrightarrow \dots \leftrightarrow T_k
#   \mathrel{\leftarrow\!\!*} Y_0$, a chain of treatments joined by hidden causes with an arrowhead from a
#   mediator at one end and from an outcome at the other.
#
# The reading of these conditions for a marketer is that the front door tolerates exactly one kind of
# confounding, the kind that sits on a treatment-outcome pair, and only as long as the treatments
# involved stay clean towards the mediators. Condition (N3) is (G1) restricted to the confounded
# treatments, which is where the new criterion can be more generous than Wu & Robeva's.
#
# **The reduced criterion** says the same thing as an algorithm. Rule A drops a mediator $Z_0$ from the
# current set $M$ if $Z_0 \perp Y \mid T \cup M \setminus \{Z_0\}$ (it carries no information about the
# outcome that the rest does not). Rule B drops it if $T \perp Z_0 \mid M \setminus \{Z_0\}$ (the
# treatment tells nothing about it beyond the rest). Neither rule changes the value of the formula
# (Lemma 4.2). Apply them until neither applies, then check (G1) and (G2) on what is left; by Corollary
# 4.11 the answer does not depend on the order. The function `verdicts` reports all of it, including
# which mediators the reduction dropped and by which rule.

# %%
def directed_path_avoiding(g, T, Y, Z):
    stack, seen = list(T), set()
    while stack:
        v = stack.pop()
        if v in Y:
            return True
        if v not in seen:
            seen.add(v)
            stack.extend(c for c in g.children(v) if c not in Z)
    return False


def classical(g, T, Y, Z):
    """Pearl (1995): P1 Z intercepts every directed T -> Y path; P2 T _||_ Z in G_{T underline};
    P3 Z _||_ Y | T in G_{Z underline}."""
    return dict(P1=not directed_path_avoiding(g, T, Y, set(Z)), P2=msep(g.cut_out(T), T, Z),
                P3=msep(g.cut_out(Z), Z, Y, T))


def generalized(g, T, Y, Z):
    """Wu & Robeva (2026): G1 T _||_ Z in G_{T underline}; G2 T _||_ Y | Z in G_{T overline}."""
    return dict(G1=msep(g.cut_out(T), T, Z), G2=msep(g.cut_in(T), T, Y, Z))


def complete(g, T, Y, Z):
    """Freni, Henckel & Weichwald (2026), Definition 4.7, on the projection onto T, Y and Z."""
    T, Y, Z = set(T), set(Y), set(Z)
    P = project(g, T | Y | Z)
    t_headed = {b for a, b in P.di if a in Y and b in T} | {t for e in P.bi if e & Y for t in e & T}
    H = ADMG(P.nodes, {(a, b) for a, b in P.di if not (a in Y and b in T)}, [e for e in P.bi if not (e & T and e & Y)])
    N1 = msep(H.cut_out(T), T, Y)
    N2 = msep(H, T, Y, Z)
    N3 = msep(P.cut_out(T), t_headed, Z) if t_headed and Z else True
    # N4: no path Z0 *-> T1 <-> ... <-> Tk <-* Y0 (arrowheads at the treatments)
    reached = {b for a, b in P.di if a in Z and b in T} | {t for e in P.bi if e & Z for t in e & T}
    stack = list(reached)
    while stack:
        v = stack.pop()
        for e in P.bi:
            if v in e and len(e - {v}) == 1:
                (w,) = e - {v}
                if w in T and w not in reached:
                    reached.add(w); stack.append(w)
    hit_by_y = {b for a, b in P.di if a in Y and b in T} | {t for e in P.bi if e & Y for t in e & T}
    return dict(N1=N1, N2=N2, N3=N3, N4=not (reached & hit_by_y))


def reduce_set(g, T, Y, Z):
    """Drop mediators by Rule A (Z0 _||_ Y | T, rest) or Rule B (T _||_ Z0 | rest) until neither applies."""
    M, steps, changed = list(Z), [], True
    while changed:
        changed = False
        for z0 in list(M):
            rest = [m for m in M if m != z0]
            for rule, ok in (("A", lambda: msep(g, [z0], Y, list(T) + rest)), ("B", lambda: msep(g, T, [z0], rest))):
                if ok():
                    M, changed = rest, True
                    steps.append(f"{z0} by rule {rule}")
                    break
            if changed:
                break
    return M, steps


def verdicts(g, T, Z, Y=("Y",)):
    c, ge, n = classical(g, T, Y, Z), generalized(g, T, Y, Z), complete(g, T, Y, Z)
    M, steps = reduce_set(g, T, Y, Z)
    red = generalized(g, T, Y, M)
    return {**c, **ge, **n, "classical": all(c.values()), "generalized": all(ge.values()),
            "complete": all(n.values()), "reduced": red["G1"] and red["G2"], "kept after reduction": " ".join(M),
            "dropped": ", ".join(steps) or "-"}


print("criteria ready")

# %% [markdown]
# ### Nine versions of the campaign
#
# Each scenario is the same campaign, exposure $T$ to site visit $Z_1$ to spend $Y$ with purchase intent
# behind exposure and spend, plus one logged variable $Z_2$ and a story for where it comes from.
#
# - **visit only.** The baseline: $T \to Z_1 \to Y$, $T \leftrightarrow Y$.
# - **app install.** The site prompts visitors to install the app ($Z_1 \to Z_2$), and loyal customers
#   both install and spend more, a hidden cause the brand does not record ($Z_2 \leftrightarrow Y$).
# - **newsletter.** Deal seekers click on promotions, so the delivery algorithm shows them more ads, and
#   they also sign up for the newsletter ($T \leftrightarrow Z_2$). The newsletter changes nothing about
#   spend.
# - **newsletter, no intent.** The same newsletter, but a broad-reach buy that is not targeted on
#   intent, so $T \leftrightarrow Y$ is gone. This is the shape of the paper's Example 3.6 as we read it:
#   $T \to Z_1 \to Y$ with a mediator candidate $Z_2$ joined to $T$ by a hidden cause.
# - **review.** Customers who buy more write more reviews ($Y \to Z_2$).
# - **store, left out** and **store, included.** The ad also sends people to the brand's one flagship
#   store ($T \to Z_2 \to Y$), and store visits are logged. The two scenarios share a graph and differ
#   only in whether $Z_2$ goes into the mediator set.
# - **two channels, CTV-linked install.** A second treatment, connected TV ($T_2$), bought by daypart
#   and region, so it is not targeted on intent. Both channels drive site visits. Streaming households
#   see more CTV and also install more apps ($T_2 \leftrightarrow Z_2$).
# - **two channels, social-linked install.** The same, except the hidden link to the install runs
#   through the intent-targeted paid social channel ($T_1 \leftrightarrow Z_2$), say heavy social-app
#   users who see more of the campaign and install more apps.

# %%
VISIT = [("T", "Z1"), ("Z1", "Y")]
SCEN = {  # name: (graph, treatments, mediator set handed to the formula)
    "visit only": (ADMG(["T", "Z1", "Y"], VISIT, [("T", "Y")]), ["T"], ["Z1"]),
    "app install": (ADMG(["T", "Z1", "Z2", "Y"], VISIT + [("Z1", "Z2")], [("T", "Y"), ("Z2", "Y")]), ["T"], ["Z1", "Z2"]),
    "newsletter": (ADMG(["T", "Z1", "Z2", "Y"], VISIT, [("T", "Y"), ("T", "Z2")]), ["T"], ["Z1", "Z2"]),
    "newsletter, no intent": (ADMG(["T", "Z1", "Z2", "Y"], VISIT, [("T", "Z2")]), ["T"], ["Z1", "Z2"]),
    "review": (ADMG(["T", "Z1", "Z2", "Y"], VISIT + [("Y", "Z2")], [("T", "Y")]), ["T"], ["Z1", "Z2"]),
    "store, left out": (ADMG(["T", "Z1", "Z2", "Y"], VISIT + [("T", "Z2"), ("Z2", "Y")], [("T", "Y")]), ["T"], ["Z1"]),
    "store, included": (ADMG(["T", "Z1", "Z2", "Y"], VISIT + [("T", "Z2"), ("Z2", "Y")], [("T", "Y")]), ["T"], ["Z1", "Z2"]),
    "two channels, CTV-linked install": (ADMG(["T1", "T2", "Z1", "Z2", "Y"], [("T1", "Z1"), ("T2", "Z1"), ("Z1", "Y")],
                                              [("T1", "Y"), ("T2", "Z2")]), ["T1", "T2"], ["Z1", "Z2"]),
    "two channels, social-linked install": (ADMG(["T1", "T2", "Z1", "Z2", "Y"], [("T1", "Z1"), ("T2", "Z1"), ("Z1", "Y")],
                                                 [("T1", "Y"), ("T1", "Z2")]), ["T1", "T2"], ["Z1", "Z2"]),
}
POS = {"T": (0, 0), "Z1": (1, 0), "Y": (2, 0), "Z2": (1, -0.9), "T1": (0, 0.45), "T2": (0, -0.45)}
POS_STORE = {"Z2": (1, -0.85)}
POS_TWO = {"Z1": (1, 0.45), "Z2": (0.9, -0.85), "Y": (2, 0.45)}


def draw(ax, g, Z, title, pos):
    for a, b in g.di:
        ax.add_patch(FancyArrowPatch(pos[a], pos[b], arrowstyle="-|>", mutation_scale=13, color=INK, lw=1.3,
                                     shrinkA=13, shrinkB=13))
    for e in g.bi:
        a, b = sorted(e, key=lambda v: pos[v][0] * 10 - pos[v][1])
        rad = -0.45 if abs(pos[a][1] - pos[b][1]) < 0.2 else -0.25
        ax.add_patch(FancyArrowPatch(pos[a], pos[b], arrowstyle="<|-|>", mutation_scale=11, color=RED, lw=1.1, ls="--",
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=13, shrinkB=13))
    for v in g.nodes:
        fc = AQUA if v in Z else (BLUE if v.startswith("T") else (ORANGE if v == "Y" else "white"))
        ax.scatter(*pos[v], s=520, color=fc, edgecolor=INK, zorder=3)
        ax.text(*pos[v], v, ha="center", va="center", fontsize=9, color="white" if fc != "white" else INK, zorder=4)
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10)


fig, axs = plt.subplots(3, 3, figsize=(12.5, 9.5))
for ax, (name, (g, T, Z)) in zip(axs.flat, SCEN.items()):
    pos = dict(POS)
    if name.startswith("store"):
        pos.update(POS_STORE)
    if name.startswith("two"):
        pos.update(POS_TWO)
    draw(ax, g, Z, name, pos)
fig.suptitle("Nine scenarios. Treatments blue, outcome orange, the mediator set handed to the formula green,\n"
             "a logged variable left out of the set white; dashed red = a hidden common cause", fontsize=10);

# %% [markdown]
# Before any data, the verdicts. Each row runs every condition of the three criteria and the reduction.

# %%
rows = {name: verdicts(g, T, Z) for name, (g, T, Z) in SCEN.items()}
table = pd.DataFrame(rows).T
cols = ["P1", "P2", "P3", "G1", "G2", "N1", "N2", "N3", "N4", "classical", "generalized", "complete", "reduced"]
print(table[cols].replace({True: "ok", False: "FAIL"}).to_string())
print()
print(table[["kept after reduction", "dropped"]].to_string())

# %% [markdown]
# The nine rows sort into three groups.
#
# **Harmless riders.** The app install breaks Pearl's (P3): loyalty is a back-door path from the
# mediator set to spend that conditioning on exposure does not block. Wu & Robeva accept the set, and so
# does the complete criterion; the reduction drops the install by rule B, because once the site visit is
# known the install says nothing more about exposure, and that is why it cannot hurt. In the two-channel
# scenario with the CTV-linked install, both Pearl and Wu & Robeva fail the set on (P2)/(G1): there is a
# back-door path from a treatment, CTV, to a mediator. The complete criterion accepts it, because CTV is
# not confounded with spend, and (N3) only asks the confounded treatment, paid social, to stay clean
# towards the mediators. Rule A drops the install there. "Newsletter, no intent" is the same story with
# one treatment: both older criteria reject the set and the complete one accepts it.
#
# **Fatal riders.** The newsletter row is the newsletter-no-intent row plus one edge, $T \leftrightarrow
# Y$, and that edge, which does not touch the newsletter, turns the verdict around. Now (N3) and (N4)
# both fail. In the outcome regression we condition on exposure, which is a collider on the path
# newsletter $\leftrightarrow$ exposure $\leftrightarrow$ spend, so the sign-up becomes a proxy for
# intent, while its association with exposure, which the formula reads as a causal effect, is pure deal
# seeking. The review fails on (N3) because it is a descendant of spend, and the social-linked install
# fails like the newsletter does. None of these three can be reduced away: no rule applies.
#
# **A rider that has to be there.** With the store visit left out of the set, the site visit no longer
# intercepts every causal path, (P1), (G2) and (N2) fail, and in the projection the store visit becomes
# a direct edge from exposure to spend. Put it in and every criterion passes. "Every post-exposure
# variable" and "only the site visit" are both wrong rules: the first lets the newsletter and the review
# in, the second leaves the store out.

# %% [markdown]
# ## B · Data from each graph, and a Bayesian front-door estimate
#
# Verdicts on a graph are claims about every model of that graph. We now draw data from one model of
# each graph and see what the formula does with it. Every variable is linear in its parents plus
# Gaussian noise; each hidden cause is a standard normal that loads on its two ends. The coefficients
# tell the campaign story in units a media team uses. One standard deviation of weekly ad exposure brings
# 0.8 site visits, and a visit is worth \$6 of spend, so the true effect is 0.8 times \$6, or \$4.8, per
# sd of exposure. Intent loads 0.8 on exposure and \$8 on spend, and spend has \$5 of its own noise. A
# store visit, where there is one, follows exposure with slope 0.6 and is worth \$8, which takes the
# total effect to \$9.6. Deal seeking loads 1.0 on exposure and 1.5 on the newsletter; a review appears at
# 0.12 per dollar spent; loyalty loads 0.8 on the install and \$5 on spend. In the two-channel graphs CTV
# brings 0.5 visits per sd, a true effect of \$3.0.
#
# For a linear SEM $V = BV + Lu + \varepsilon$ the covariance is $\Sigma = (I-B)^{-1}(LL^\top + D)(I-B)^{-\top}$,
# and the effect of $do(T)$ is the $(Y, T)$ entry of $(I - B_{\text{cut}})^{-1}$, where $B_{\text{cut}}$
# has the arrows into the treatments removed. The front-door formula has a closed form too. If
# $E[Z \mid t] = a_0 + a\,t$ and $E[Y \mid t', z] = b_0 + b\,t' + c^\top z$, then
# $E_{\varphi}[Y \mid t] = b_0 + b\,E[T] + c^\top(a_0 + a\,t)$, whose slope in $t$ is
#
# $$\frac{d}{dt} E_\varphi[Y \mid t] = c^\top a = \sum_k c_k a_k,$$
#
# the sum over mediators of (effect of treatment on mediator) times (coefficient of mediator in the
# outcome regression that also contains the treatment). With several treatments $a$ is a matrix and the
# slope a vector. Plugging the population regressions computed from $\Sigma$ into $c^\top a$ gives the
# value the estimate converges to with unlimited data, which we call the large-sample limit.

# %%
EDGE = {("T", "Z1"): 0.8, ("Z1", "Y"): 6.0, ("Z1", "Z2"): 0.5, ("Y", "Z2"): 0.12, ("T", "Z2"): 0.6, ("Z2", "Y"): 8.0,
        ("T1", "Z1"): 0.8, ("T2", "Z1"): 0.5}
HIDDEN = {frozenset(("T", "Y")): {"T": 0.8, "Y": 8.0},     # purchase intent
          frozenset(("T1", "Y")): {"T1": 0.8, "Y": 8.0},   # purchase intent, paid social only
          frozenset(("Z2", "Y")): {"Z2": 0.8, "Y": 5.0},   # brand loyalty
          frozenset(("T", "Z2")): {"T": 1.0, "Z2": 1.5},   # deal seeking
          frozenset(("T1", "Z2")): {"T1": 1.0, "Z2": 1.5},
          frozenset(("T2", "Z2")): {"T2": 1.0, "Z2": 1.5}}  # streaming household
NOISE = {"Y": 5.0}
MEAN = {"Y": 40.0, "Z1": 2.0, "Z2": 1.0}


def sem(g, edge=EDGE, hidden=HIDDEN, noise=NOISE):
    """Linear SEM matrices of g: V = B V + L u + D^(1/2) e (+ intercepts), u and e standard normal."""
    ix = {v: i for i, v in enumerate(g.nodes)}
    n = len(g.nodes)
    B = np.zeros((n, n))
    for a, b in g.di:
        B[ix[b], ix[a]] = edge[(a, b)]
    L = np.zeros((n, len(g.bi)))
    for j, e in enumerate(sorted(g.bi, key=sorted)):
        for v, load in hidden[e].items():
            L[ix[v], j] = load
    D = np.diag([noise.get(v, 1.0) ** 2 for v in g.nodes])
    return ix, B, L, D


def population(g, T, Z, B, L, D, ix):
    """Exact interventional slopes and the large-sample limits of the front-door and naive slopes."""
    n = len(g.nodes)
    Ainv = np.linalg.inv(np.eye(n) - B)
    S = Ainv @ (L @ L.T + D) @ Ainv.T
    t, z, y = [ix[v] for v in T], [ix[v] for v in Z], ix["Y"]
    Bc = B.copy(); Bc[t, :] = 0  # do(T): cut the arrows into T
    tau = np.linalg.inv(np.eye(n) - Bc)[y, t]
    a = S[np.ix_(z, t)] @ np.linalg.inv(S[np.ix_(t, t)])
    tz = t + z
    c = (S[y, tz] @ np.linalg.inv(S[np.ix_(tz, tz)]))[len(t):]
    naive = S[y, t] @ np.linalg.inv(S[np.ix_(t, t)])
    return tau, c @ a, naive


def simulate(g, n, rng, edge=EDGE, hidden=HIDDEN, noise=NOISE, mean=MEAN):
    ix, B, L, D = sem(g, edge, hidden, noise)
    mu = np.array([mean.get(v, 0.0) for v in g.nodes])
    eps = rng.standard_normal((n, len(g.bi))) @ L.T + rng.standard_normal((n, len(g.nodes))) * np.sqrt(np.diag(D))
    V = (mu + eps) @ np.linalg.inv(np.eye(len(g.nodes)) - B).T
    return pd.DataFrame(V, columns=g.nodes)


TRUTH = {}
for name, (g, T, Z) in SCEN.items():
    ix, B, L, D = sem(g)
    TRUTH[name] = population(g, T, Z, B, L, D, ix)
print(pd.DataFrame({k: {"true effect (first treatment)": v[0][0], "front-door limit": v[1][0], "naive limit": v[2][0]}
                    for k, v in TRUTH.items()}).T.round(3).to_string())

# %% [markdown]
# The truth and the limits agree with the verdicts to three decimals: every identifying scenario has a
# front-door limit equal to its true effect, and every other scenario misses. The misses differ in sign
# and size. The newsletter pulls the estimate down to \$3.94 (a fifth of the effect gone), the review
# pushes it up to \$6.67, leaving the store out gives \$4.80 against a true \$9.6 because the formula
# then only sees the online path. The naive slope sits at \$7.2 to \$8.7 for a true \$4.8, nearly double (and \$13.5 for a true \$9.6
# with the store),
# which is why anyone reaches for the front door in the first place; it is unbiased only in the
# no-intent scenario, where exposure is not targeted.
#
# We simulate 5,000 customers from each graph (the two store scenarios share one data set).
#
# ### The model
#
# For one graph, the posterior of the front-door slope needs posteriors of $a$ and $c$. Each logged
# mediator gets its own linear regression on the treatments,
#
# $$Z_{ik} \sim N(a_{0k} + a_k^\top T_i,\ \sigma_{z,k}),$$
#
# and spend gets one regression on treatments and mediators together,
#
# $$Y_i \sim N(b_0 + b^\top T_i + c^\top Z_i,\ \sigma_y),$$
#
# with the slope $c^\top a$ as a deterministic. Priors are weak on the scale of the problem: $N(0, 2)$ on
# mediator slopes, $N(0, 10)$ on the outcome slopes, $N(40, 20)$ on the spend intercept, half-normals on
# the noise scales. Residuals of different mediators are treated as independent. That is a
# simplification (given the treatments, the install and the visit are correlated when one follows the
# other), but with the same regressors in
# every equation the slope estimates of a seemingly unrelated regression equal the equation-by-equation
# ones, so it changes nothing that matters here (Zellner 1962). The same model also carries the naive regression of
# spend on exposure as a third, independent block on the same spend data. The likelihood factorises
# into blocks with separate parameters and the priors are independent, so the posterior of each block
# is exactly what a separate fit would give; it saves a compile per scenario.

# %%
def fd_model(df, T, Z):
    coords = {"obs": np.arange(len(df)), "treat": T, "med": Z}
    Tm, Zm, y = df[T].to_numpy(), df[Z].to_numpy(), df["Y"].to_numpy()
    with pm.Model(coords=coords) as m:
        # block 1: each logged mediator given the treatments
        a0 = pm.Normal("a0", 0.0, 5.0, dims="med")
        a = pm.Normal("a", 0.0, 2.0, dims=("med", "treat"))
        sz = pm.HalfNormal("sz", 5.0, dims="med")
        pm.Normal("Z", a0 + pm.math.dot(Tm, a.T), sz, observed=Zm, dims=("obs", "med"))
        # block 2: spend given treatments and mediators
        b0 = pm.Normal("b0", 40.0, 20.0)
        b = pm.Normal("b", 0.0, 10.0, dims="treat")
        c = pm.Normal("c", 0.0, 10.0, dims="med")
        sy = pm.HalfNormal("sy", 20.0)
        pm.Normal("Y", b0 + pm.math.dot(Tm, b) + pm.math.dot(Zm, c), sy, observed=y, dims="obs")
        pm.Deterministic("front_door", pm.math.dot(c, a), dims="treat")
        # block 3 (independent): the naive regression of spend on the treatments alone
        k0 = pm.Normal("k0", 40.0, 20.0)
        k = pm.Normal("naive", 0.0, 10.0, dims="treat")
        pm.Normal("Y_naive", k0 + pm.math.dot(Tm, k), pm.HalfNormal("sk", 20.0), observed=y, dims="obs")
    return m


N_OBS = 5000
DATA = {}
for name, (g, T, Z) in SCEN.items():
    key = name.split(",")[0] if name.startswith("store") else name  # both store scenarios share one data set
    if key not in DATA:
        DATA[key] = simulate(g, N_OBS, np.random.default_rng([RANDOM_SEED, len(DATA)]))
df0 = DATA["visit only"]
print(df0.describe().round(2).to_string())

# %% [markdown]
# ### Prior predictive check
#
# One prior check, on the baseline graph: what slopes and what spend values do these priors allow
# before seeing data?

# %%
m0 = fd_model(df0, ["T"], ["Z1"])
with m0:
    prior = pm.sample_prior_predictive(draws=1000, random_seed=RANDOM_SEED)
fd_prior = prior.prior["front_door"].values.ravel()
y_prior = prior.prior_predictive["Y"].values
print("prior front-door slope, 5/50/95%:", np.quantile(fd_prior, [0.05, 0.5, 0.95]).round(1))
print("prior predictive spend, 5/50/95% of all values:", np.quantile(y_prior, [0.05, 0.5, 0.95]).round(0))
print("observed spend, 5/50/95%:", np.quantile(df0["Y"], [0.05, 0.5, 0.95]).round(0))

# %% [markdown]
# The prior allows a front-door slope anywhere from about $-$\$33 to $+$\$31 per sd of exposure, centred
# on zero, and spend from about $-$\$24 to \$104 where the data sit between \$27 and \$76. That is wide
# but on the right scale: no sign is favoured, and nothing the data could say is ruled out. With 5,000
# customers per scenario the priors will not matter; the point of this notebook is somewhere else.
#
# ### Fit and diagnostics
#
# Nine fits with nutpie, four chains of 1,000 draws each. We keep only the slopes and the deterministic
# to keep the stored posterior small.

# %%
FITS, DIAG = {}, []
t0 = time.time()
for i, (name, (g, T, Z)) in enumerate(SCEN.items()):
    key = name.split(",")[0] if name.startswith("store") else name
    with fd_model(DATA[key], T, Z):
        idata = pm.sample(random_seed=RANDOM_SEED + i, progressbar=False, var_names=["a", "c", "b", "sz", "sy", "front_door", "naive"])
    summ = az.summary(idata, var_names=["a", "c", "b", "front_door", "naive"], round_to=4)
    DIAG.append({"scenario": name, "max r_hat": summ["r_hat"].max(), "min ess_bulk": summ["ess_bulk"].min(),
                 "divergences": int(idata.sample_stats["diverging"].sum()),
                 "tuning steps": idata.posterior.attrs.get("tuning_steps")})
    FITS[name] = {"fd": idata.posterior["front_door"].values.reshape(-1, len(T)),
                  "naive": idata.posterior["naive"].values.reshape(-1, len(T))}
    if name in ("visit only", "newsletter"):
        FITS[name]["idata"] = idata
print(f"{len(SCEN)} fits in {time.time() - t0:.0f} s")
print(pd.DataFrame(DIAG).set_index("scenario").to_string())

# %% [markdown]
# All nine fits are clean: no divergences, $\hat R$ at most 1.006, and a smallest bulk ESS of about 510
# among the reported slopes, after nutpie's 400 tuning steps. The whole batch takes well under a minute.
# Clean diagnostics say the sampler explored these posteriors; they say nothing about whether the
# regressions answer the causal question.
#
# ### Posterior predictive check
#
# A posterior predictive check for the two-regression model compares observed mean spend in each decile
# of exposure with the same mean in data replicated from the posterior, given the observed exposure and
# mediators. We show it for the baseline and for the newsletter scenario, where we know the formula is
# wrong.

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
for ax, name in zip(axs, ["visit only", "newsletter"]):
    g, T, Z = SCEN[name]
    df = DATA[name]
    with fd_model(df, T, Z):
        ppc = pm.sample_posterior_predictive(FITS[name]["idata"], var_names=["Y"], random_seed=RANDOM_SEED, progressbar=False)
    yr = ppc.posterior_predictive["Y"].values.reshape(-1, len(df))[::40]
    # residual-scale check: spend by decile of the fitted mean from the observed T and Z
    q = pd.qcut(df["T"], 10, labels=False)
    obs_m = df.groupby(q)["Y"].mean().to_numpy()
    rep_m = np.stack([pd.Series(r).groupby(q.to_numpy()).mean().to_numpy() for r in yr])
    lo, hi = np.quantile(rep_m, [0.03, 0.97], axis=0)
    centre = rep_m.mean(0)
    ax.vlines(np.arange(10), lo - centre, hi - centre, color=BLUE, lw=6, alpha=0.5, label="94% predictive interval")
    ax.scatter(np.arange(10), obs_m - centre, color=INK, s=18, zorder=3, label="observed")
    ax.axhline(0, color=LIGHT, lw=1)
    ax.set_xlabel("decile of ad exposure T")
    ax.set_ylabel("observed - predicted mean")
    ax.set_title(f"{name}: {(~((obs_m >= lo) & (obs_m <= hi))).sum()} of 10 deciles outside", fontsize=10)
    ax.legend(fontsize=8)
    del ppc
fig.suptitle("Posterior predictive check of spend by exposure decile", fontsize=10);

# %% [markdown]
# Both models reproduce spend by exposure decile. In the baseline one decile mean of ten sits just
# outside its 94% interval (the sixth decile, about \$0.6 above the predictive mean), which is what one
# expects about half the time from ten intervals at that level; in the newsletter scenario none does.
# That is the uncomfortable part of this lesson. The newsletter model is a correct description of the
# data: spend really is linear in exposure, visits and sign-ups, with these slopes and this noise. What
# is wrong is the claim that $c^\top a$ is a causal effect, and no check of fit can see that, because the
# data look the same under the causal story in which it is and the one in which it is not. Only the graph
# can tell them apart.
#
# ### Front-door posteriors against the truth

# %%
names = list(SCEN)
fig, ax = plt.subplots(figsize=(11, 5.6))
for i, name in enumerate(names):
    yv = len(names) - 1 - i
    truth, limit, naive_lim = (x[0] for x in TRUTH[name])
    for draws, off, col, lab in [(FITS[name]["fd"][:, 0], 0.13, BLUE, "front-door posterior, 94%"),
                                 (FITS[name]["naive"][:, 0], -0.13, MUTED, "naive regression, 94%")]:
        lo, hi = np.quantile(draws, [0.03, 0.97])
        ax.plot([lo, hi], [yv + off] * 2, color=col, lw=5, alpha=0.8, solid_capstyle="butt", label=lab if i == 0 else None)
        ax.scatter(np.median(draws), yv + off, color=col, s=16, zorder=3, edgecolor="white")
    ax.scatter(truth, yv, marker="|", s=420, color=INK, zorder=4, label="true effect" if i == 0 else None)
    ax.scatter(limit, yv + 0.13, marker="x", s=36, color=RED, zorder=5, label="front-door large-sample limit" if i == 0 else None)
ax.set_yticks(range(len(names)), [f"{n}  [{'identifying' if rows[n]['complete'] else 'not identifying'}]"
                                  for n in names][::-1], fontsize=9)
ax.set_xlabel("effect of one sd of exposure on spend (dollars); first treatment in the two-channel rows")
ax.legend(fontsize=8, loc="lower right")
ax.set_title("Where the criterion says identifying, the front-door posterior lands on the truth");

# %%
summary_rows = []
for name in names:
    truth, limit, naive_lim = (x[0] for x in TRUTH[name])
    fd = FITS[name]["fd"][:, 0]
    nv = FITS[name]["naive"][:, 0]
    summary_rows.append({"scenario": name, "verdict": "identifying" if rows[name]["complete"] else "not identifying",
                         "truth": truth, "limit": limit, "front-door mean": fd.mean(), "94% lo": np.quantile(fd, 0.03),
                         "94% hi": np.quantile(fd, 0.97), "covers truth": np.quantile(fd, 0.03) <= truth <= np.quantile(fd, 0.97),
                         "naive mean": nv.mean()})
    if len(SCEN[name][1]) == 2:
        fd2 = FITS[name]["fd"][:, 1]
        summary_rows.append({"scenario": name + " (CTV, T2)", "verdict": summary_rows[-1]["verdict"],
                             "truth": TRUTH[name][0][1], "limit": TRUTH[name][1][1], "front-door mean": fd2.mean(), "94% lo": np.quantile(fd2, 0.03),
                             "94% hi": np.quantile(fd2, 0.97),
                             "covers truth": np.quantile(fd2, 0.03) <= TRUTH[name][0][1] <= np.quantile(fd2, 0.97),
                             "naive mean": FITS[name]["naive"][:, 1].mean()})
print(pd.DataFrame(summary_rows).set_index("scenario").round(2).to_string())

# %% [markdown]
# The figure and the table say the same thing scenario by scenario. Where the complete criterion says
# identifying, the front-door posterior sits on the truth: \$4.79 (94% interval 4.58 to 5.00) in the
# baseline, \$5.01 (4.79 to 5.25) with the harmless app install, \$9.88 (9.59 to 10.17) with the store
# visit included, and \$4.81 and \$3.08 for the two channels with the CTV-linked install, against true
# values of \$4.8 and \$3.0. One identifying interval misses: in "newsletter, no intent" the posterior is
# \$5.01 (4.84 to 5.19), \$0.04 short of covering \$4.8. Its large-sample limit is exactly \$4.8, the naive
# slope in the same data is also high at \$4.87, and the next part shows the gap closing as data grow, so
# this is the one data set running high, the kind of miss six intervals at 94% will produce now and then.
# We report it as it came out rather than pick another seed.
#
# Where the criterion says not identifying, the posterior is confidently wrong, and it sits near its
# large-sample limit rather than near the truth. The newsletter gives \$4.14 (3.92 to 4.35), the review
# \$6.44 (6.25 to 6.64), the store left out \$4.91 against a true \$9.6, and the social-linked install
# \$3.87 (3.66 to 4.08) for paid social. The two channels show something finer: in the social-linked
# scenario the CTV slope is still right (\$3.11, interval 2.91 to 3.31, with a large-sample limit of
# exactly \$3.0), because the broken link involves paid social only. Identification is a statement
# about the whole $p(y \mid do(t_1, t_2))$, and it fails here, but the damage lands on the confounded
# channel. The naive slopes (grey) are off by \$2.3 to \$4.2 in every intent-targeted scenario and right only
# where exposure is not targeted (\$4.87 in "newsletter, no intent", \$3.06 for CTV). The bias of a wrong
# mediator set is smaller than the naive bias in three of these four rows, which makes it more dangerous: an
# estimate of \$4.14 or \$6.44 against a naive \$8 looks like a successful front-door correction.
#
# ### More data does not rescue a wrong set
#
# A posterior that misses the truth at 5,000 customers could, in principle, be a small-sample accident.
# The large-sample limits above say it is not, and we can watch it happen. For four scenarios we compute
# the front-door slope by least squares on 1,000 up to a million simulated customers, three runs each,
# and track its distance from the true effect.

# %%
def fd_ols(df, T, Z):
    X = np.column_stack([np.ones(len(df)), df[T].to_numpy()])
    a = np.linalg.lstsq(X, df[Z].to_numpy(), rcond=None)[0][1:]           # (treat, med)
    Xz = np.column_stack([X, df[Z].to_numpy()])
    c = np.linalg.lstsq(Xz, df["Y"].to_numpy(), rcond=None)[0][1 + len(T):]
    return c @ a.T


N_GRID = [1_000, 10_000, 100_000, 1_000_000]
grow = {}
for name in ["visit only", "app install", "newsletter", "review"]:
    g, T, Z = SCEN[name]
    errs = []
    for n_ in N_GRID:
        e_ = [fd_ols(simulate(g, n_, np.random.default_rng([7, n_, r])), T, Z)[0] - TRUTH[name][0][0] for r in range(3)]
        errs.append(e_)
    grow[name] = np.array(errs)
    print(f"{name:12s} error of the front-door slope, mean of 3 runs: "
          + "  ".join(f"n={n_:>9,}: {np.mean(e):+.3f}" for n_, e in zip(N_GRID, errs))
          + f"   (limit {TRUTH[name][1][0] - TRUTH[name][0][0]:+.3f})")

# %%
fig, ax = plt.subplots(figsize=(8.5, 4))
for (name, errs), col in zip(grow.items(), [AQUA, BLUE, RED, ORANGE]):
    ax.plot(N_GRID, np.abs(errs).mean(1), marker="o", color=col, label=name)
    lim = abs(TRUTH[name][1][0] - TRUTH[name][0][0])
    if lim > 1e-9:
        ax.axhline(lim, color=col, ls=":", lw=1)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("customers")
ax.set_ylabel("|front-door slope - true effect|")
ax.legend(fontsize=8)
ax.set_title("Identifying sets close in on the truth; the others stall at their bias (dotted)");

# %% [markdown]
# The two identifying sets shrink towards zero error (about \$0.005 at a million customers), roughly as
# $1/\sqrt{n}$ with the wobble one expects from three runs. The two non-identifying sets do not move
# past their limits: the newsletter error is $-$\$1.00, $-$\$0.88, $-$\$0.85 and $-$\$0.86 from a thousand to
# a million customers, against a limit of $-$\$0.86, and the review error settles at $+$\$1.87, its limit.
# More data buys a tighter interval around the wrong number.
#
# ## C · Every model of the graph
#
# ### Corollary 4.12 as a test
#
# The scenarios above use one hand-picked model per graph. Identification is a claim about all of them,
# and the paper's Corollary 4.12 makes that claim testable: for any graph, $\varphi_Z$ is identifying if
# and only if it is identifying for the linear Gaussian models with that graph. In a linear Gaussian
# model both the formula and the interventional distribution are Gaussians in $y$ for each $t$, so they
# agree exactly when their slopes in $t$ and their variances agree. The function `lin_gap` draws random
# models of a graph (every directed coefficient and every hidden-cause loading uniform on $\pm[0.5, 1.5]$
# with a random sign, noise variances uniform on $[0.5, 1.5]$), computes both Gaussians exactly from the
# covariance matrix with no sampling at all, and reports the largest difference in slope and in
# variance. Five hundred models per scenario.

# %%
def lin_gap(g, T, Z, rng, draws):
    """Gap between the front-door formula and p(y | do(t)) in random linear Gaussian models of g:
    slope and variance of the Gaussian that each one is, computed exactly from the covariance."""
    ix = {v: i for i, v in enumerate(g.nodes)}
    n = len(g.nodes)
    t, z, y = [ix[v] for v in T], [ix[v] for v in Z], ix["Y"]
    out = np.zeros((draws, 2))
    for d in range(draws):
        B = np.zeros((n, n))
        for a_, b_ in sorted(g.di):  # sorted: set order changes between Python processes
            B[ix[b_], ix[a_]] = rng.choice([-1, 1]) * rng.uniform(0.5, 1.5)
        L = np.zeros((n, len(g.bi)))
        for j, e in enumerate(sorted(g.bi, key=sorted)):
            for v in sorted(e):
                L[ix[v], j] = rng.choice([-1, 1]) * rng.uniform(0.5, 1.5)
        D = np.diag(rng.uniform(0.5, 1.5, n))
        Ainv = np.linalg.inv(np.eye(n) - B)
        S = Ainv @ (L @ L.T + D) @ Ainv.T
        Bc, Lc, Dc = B.copy(), L.copy(), D.copy()
        Bc[t, :] = 0; Lc[t, :] = 0; Dc[t, t] = 0
        Ac = np.linalg.inv(np.eye(n) - Bc)
        tau, var_do = Ac[y, t], (Ac @ (Lc @ Lc.T + Dc) @ Ac.T)[y, y]
        Stt = S[np.ix_(t, t)]
        if z:
            a = S[np.ix_(z, t)] @ np.linalg.inv(Stt)
            tz = t + z
            coef = S[y, tz] @ np.linalg.inv(S[np.ix_(tz, tz)])
            b, c = coef[:len(t)], coef[len(t):]
            s2 = S[y, y] - coef @ S[tz, y]
            slope, var_fd = c @ a, s2 + b @ Stt @ b + c @ (S[np.ix_(z, z)] - a @ Stt @ a.T) @ c
        else:
            slope, var_fd = np.zeros(len(t)), S[y, y]
        out[d] = np.max(np.abs(slope - tau)), abs(var_fd - var_do)
    return out


rng_lin = np.random.default_rng(RANDOM_SEED + 12)
GAPS = {name: lin_gap(g, T, Z, rng_lin, 500) for name, (g, T, Z) in SCEN.items()}
print(pd.DataFrame({name: {"verdict": "identifying" if rows[name]["complete"] else "not identifying",
                           "largest slope gap": f"{gp[:, 0].max():.1e}", "smallest slope gap": f"{gp[:, 0].min():.1e}",
                           "largest variance gap": f"{gp[:, 1].max():.1e}"} for name, gp in GAPS.items()}).T.to_string())

# %%
fig, ax = plt.subplots(figsize=(10, 4.6))
for i, name in enumerate(names):
    gp = np.maximum(GAPS[name][:, 0], 1e-16)
    col = AQUA if rows[name]["complete"] else RED
    ax.scatter(gp, len(names) - 1 - i + rng_lin.uniform(-0.25, 0.25, gp.size), s=4, color=col, alpha=0.5)
ax.set_xscale("log")
ax.set_yticks(range(len(names)), names[::-1], fontsize=9)
ax.axvline(1e-8, color=MUTED, ls=":", lw=1)
ax.set_xlabel("|front-door slope - interventional slope| over 500 random linear Gaussian models (floor 1e-16)")
ax.set_title("Green: identifying by N1-N4, gap at machine precision; red: not identifying, gap in every draw");

# %% [markdown]
# The split is complete. For the five identifying scenarios the largest slope gap over 500 random
# models is below $10^{-14}$ and the largest variance gap below $10^{-13}$: zero to machine precision,
# whatever the signs and sizes of the coefficients. For the four non-identifying scenarios every one of
# the 500 models shows a gap, the smallest being 0.004 (social-linked install) and the largest 2.2 (store
# left out), with variance gaps up to 22. In these graphs a non-identifying formula was wrong in every
# random model we drew, and by a lot in some. That is the
# practical content of Corollary 4.12: a few random linear Gaussian models are a cheap, decisive test of
# a graph, and they also give an independent check of the m-separation code.
#
# ### Every graph on four nodes
#
# Nine graphs chosen by a narrator prove little about a checker. The census below runs the three
# criteria and the reduction on **every** ADMG over four nodes, one treatment, two mediators and an
# outcome: the 543 directed acyclic graphs over four labelled nodes, each combined with each of the 64
# sets of bidirected edges, 34,752 graphs in all. On every tenth graph it also runs `lin_gap` with two
# random models and compares its answer with the complete criterion. Then the same census for two
# treatments and one mediator. This also lets us ask, from the data, what the new criterion adds over
# Wu & Robeva's in practice.

# %%
def all_dags(nodes):
    pairs = [(a, b) for a in nodes for b in nodes if a != b]
    out = []
    for mask in range(1 << len(pairs)):
        di = [pairs[i] for i in range(len(pairs)) if mask >> i & 1]
        if any((b, a) in di for a, b in di):
            continue
        g, left, ok = ADMG(nodes, di), set(nodes), True
        while left and ok:  # acyclic: peel off nodes with no parents left
            free = [v for v in left if not g.parents(v) & left]
            ok = bool(free)
            left -= set(free)
        if ok:
            out.append(di)
    return out


def census(nodes, T, Z, lin_every=0, rng=None):
    upairs = list(itertools.combinations(nodes, 2))
    recs, lin_bad, lin_n = [], 0, 0
    for di in all_dags(nodes):
        for bm in range(1 << len(upairs)):
            g = ADMG(nodes, di, [upairs[i] for i in range(len(upairs)) if bm >> i & 1])
            cl, ge, co = (all(f(g, T, ["Y"], Z).values()) for f in (classical, generalized, complete))
            M, _ = reduce_set(g, T, ["Y"], Z)
            red = all(generalized(g, T, ["Y"], M).values())
            naive_ok = msep(g.cut_out(T), T, ["Y"])  # no back-door path: the plain regression is already right
            t_headed = any(y_ == "Y" and t_ in T for y_, t_ in g.di) or any(e & {"Y"} and e & set(T) for e in g.bi)
            recs.append((cl, ge, co, red, naive_ok, t_headed))
            if lin_every and len(recs) % lin_every == 0:
                gp = lin_gap(g, T, Z, rng, 2)
                lin_n += 1
                lin_bad += (gp.max() < 1e-8) != co
    return pd.DataFrame(recs, columns=["classical", "generalized", "complete", "reduced", "naive ok", "T-headed edge"]), lin_bad, lin_n


t0 = time.time()
cen1, bad1, n1 = census(["T", "Z1", "Z2", "Y"], ["T"], ["Z1", "Z2"], lin_every=10, rng=np.random.default_rng(3))
print(f"one treatment, two mediators: {len(cen1):,} graphs in {time.time() - t0:.0f} s")
print(cen1.groupby(["classical", "generalized", "complete"]).size().rename("graphs").to_string())
print(f"complete criterion and reduced criterion disagree on {int((cen1.complete != cen1.reduced).sum())} graphs")
print(f"linear Gaussian check disagrees with the complete criterion on {bad1} of {n1} graphs tested")
gap1 = cen1[cen1.complete & ~cen1.generalized]
print(f"accepted by the complete criterion but not the generalized one: {len(gap1)}; "
      f"of these, with a T-headed outcome edge: {int(gap1['T-headed edge'].sum())}, "
      f"with an unbiased naive regression: {int(gap1['naive ok'].sum())}")

# %%
t0 = time.time()
cen2, bad2, n2 = census(["T1", "T2", "Z", "Y"], ["T1", "T2"], ["Z"], lin_every=10, rng=np.random.default_rng(4))
print(f"two treatments, one mediator: {len(cen2):,} graphs in {time.time() - t0:.0f} s")
print(cen2.groupby(["classical", "generalized", "complete"]).size().rename("graphs").to_string())
print(f"complete and reduced disagree on {int((cen2.complete != cen2.reduced).sum())}; "
      f"linear check disagrees on {bad2} of {n2}")
gap2 = cen2[cen2.complete & ~cen2.generalized]
print(f"accepted by the complete criterion but not the generalized one: {len(gap2)}; "
      f"of these, with a biased naive regression: {int((~gap2['naive ok']).sum())}")

# %% [markdown]
# Three results, all from the census itself.
#
# **The code agrees with itself and with the algebra.** The complete criterion (N1 to N4) and the reduced
# criterion (rules A and B, then G1 and G2) agree on all 34,752 graphs of each census, as Corollary 4.11
# says they must, and the linear Gaussian test agrees with the complete criterion on all 3,475 graphs
# where we ran it, in both censuses. Two independent routes, separation statements and covariance
# algebra, give the same verdicts.
#
# **Each criterion accepts more than the last.** With one treatment and two mediators, Pearl's criterion
# accepts 240 graphs, Wu & Robeva's 556 (240 + 316) and the complete criterion 856 (556 + 300). No graph
# is accepted by an older criterion and rejected by a newer one.
#
# **For one treatment, the extra graphs are ones that do not need a front door.** All 300 graphs that
# only the complete criterion accepts have no T-headed outcome edge, and in all 300 the naive regression
# of $Y$ on $T$ is already unbiased (there is no back-door path at all). This is our own reading of the
# census rather than a statement we found in the paper, and a short argument confirms it. With one
# treatment and a T-headed outcome edge, the confounded treatments are all of $T$, so (N3) is (G1); (N3)
# also rules out any edge with an arrowhead at $T$ from a mediator, so $H$ equals $\Pi(G)_{\overline{T}}$
# and (N2) is (G2). Without a T-headed outcome edge, $H$ is $\Pi(G)$ itself and (N1) says there is no
# back-door path from $T$ to $Y$, which is the back-door criterion with nothing to adjust for. So for a
# single confounded channel the complete criterion accepts exactly the sets Wu & Robeva accept. What it
# adds there is the guarantee: when it says no, no correction of the mediator set or the model can make
# $\varphi_Z$ identifying, and the reduction says which variable is to blame. "Newsletter, no intent" is
# one of those 300 graphs, and the naive slope there is fine.
#
# **With two treatments the gain is real.** Of the 308 graphs that only the complete criterion accepts
# with two treatments and one mediator, 132 have a biased naive regression: graphs like the CTV-linked
# scenario, where one channel is confounded with the outcome and another, unconfounded one has a hidden
# link to a mediator. A media mix with several channels, only some of them targeted on intent, is the
# ordinary case in marketing, which is where the new criterion earns its keep.
#
# ## D · The formula itself, on counts
#
# The linear examples reduce the formula to a product of slopes, which hides what it does. On binary
# data it is a finite sum we can compute by hand. We build two small worlds with two hidden binary
# traits, each present in half the customers. Intent raises the log-odds of exposure by 3 and of buying
# by 3; a visit follows exposure; buying follows the visit. In the app-install world the second trait is
# loyalty, which raises installs and buying, and the install also follows the visit. In the newsletter
# world the second trait is deal seeking, which raises both exposure and sign-ups by 4 on the log-odds
# scale. The true effect, the difference in the probability of buying between $do(T=1)$ and $do(T=0)$,
# is computed exactly by summing over the hidden traits.
#
# The data are 20,000 customers drawn from the exact joint distribution of $(T, Z_1, Z_2, Y)$, which has
# 16 cells. With a flat Dirichlet prior on the cell probabilities the posterior is again Dirichlet, with
# the counts added, so we draw 4,000 joint distributions directly from it and evaluate the formula on
# each. A PyMC model with a Dirichlet and a categorical likelihood would give the same posterior with
# added Monte Carlo noise; the conjugate draw is exact and takes a millisecond. The function
# `front_door` is the formula written out: $p(t)$, $p(z \mid t)$, $p(y \mid t', z)$, the inner sum over
# $t'$, the outer sum over $z$. Dropping $Z_2$ from the set means summing it out of the table first.

# %%
def binary_world(fatal):
    """Binary SEM with two hidden binary traits, each present in half the customers: intent U1 -> T, Y in both
    worlds; U2 is brand loyalty (-> app install Z2, Y; Z1 -> Z2) or deal seeking (-> T, newsletter Z2).
    Returns the exact joint p(T, Z1, Z2, Y) and the true risk difference p(Y=1 | do(T=1)) - p(Y=1 | do(T=0))."""
    P, p_do = np.zeros((2, 2, 2, 2)), np.zeros(2)
    for u1, u2 in itertools.product([0, 1], [0, 1]):
        pt1 = expit(-1.0 + 3.0 * u1 + (4.0 * u2 - 2.0 if fatal else 0.0))
        for t_, z1, z2, y_ in itertools.product([0, 1], repeat=4):
            pz1 = expit(-1.2 + 1.8 * t_)
            pz2 = expit(4.0 * u2 - 2.0) if fatal else expit(-1.0 + 2.0 * u2 + 1.2 * z1)
            py = expit(-2.0 + 1.6 * z1 + 3.0 * u1 + (0.0 if fatal else 1.5 * u2))
            pr = 0.25 * (pz1 if z1 else 1 - pz1) * (pz2 if z2 else 1 - pz2) * (py if y_ else 1 - py)
            P[t_, z1, z2, y_] += pr * (pt1 if t_ else 1 - pt1)
            if z2 == 0 and y_ == 1:  # under do(T = t): the T factor is gone; sum Z2 out (its factor sums to 1)
                p_do[t_] += pr / (1 - pz2)
    return P, p_do[1] - p_do[0]


def front_door(P, keep_z2):
    """phi_Z(y=1 | t) = sum_z p(z | t) sum_t' p(y=1 | t', z) p(t'); P has axes (T, Z1, Z2, Y), leading draw axes allowed."""
    if not keep_z2:
        P = P.sum(axis=-2, keepdims=True)
    pt = P.sum(axis=(-3, -2, -1))                           # p(t)
    pz_t = P.sum(axis=-1) / pt[..., None, None]             # p(z | t)
    py_tz = P[..., 1] / P.sum(axis=-1)                      # p(y=1 | t, z)
    inner = (py_tz * pt[..., None, None]).sum(axis=-3)      # sum_t' p(y=1 | t', z) p(t')
    phi = (pz_t * inner[..., None, :, :]).sum(axis=(-2, -1))
    return phi[..., 1] - phi[..., 0]


def naive_rd(P):
    py_t = P[..., 1].sum(axis=(-2, -1)) / P.sum(axis=(-3, -2, -1))
    return py_t[..., 1] - py_t[..., 0]


N_BIN = 20_000
rng_bin = np.random.default_rng(RANDOM_SEED + 40)
BIN = {}
for label, fatal in [("app install", False), ("newsletter", True)]:
    P, rd_true = binary_world(fatal)
    counts = rng_bin.multinomial(N_BIN, P.ravel()).reshape(P.shape)
    post = rng_bin.dirichlet(counts.ravel() + 1.0, size=4000).reshape(-1, *P.shape)  # conjugate posterior of the 16 cells
    BIN[label] = {"truth": rd_true, "Z1": front_door(post, False), "Z1+Z2": front_door(post, True), "naive": naive_rd(post),
                  "limit Z1": front_door(P, False), "limit Z1+Z2": front_door(P, True), "limit naive": naive_rd(P)}
    b = BIN[label]
    print(f"{label:12s} true risk difference {rd_true:.4f}")
    for k in ("Z1", "Z1+Z2", "naive"):
        print(f"   {k:6s} population limit {b['limit ' + k]:.4f}   posterior mean {b[k].mean():.4f}   "
              f"94% [{np.quantile(b[k], 0.03):.4f}, {np.quantile(b[k], 0.97):.4f}]")

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
for ax, (label, b) in zip(axs, BIN.items()):
    for k, col in [("Z1", AQUA), ("Z1+Z2", BLUE), ("naive", MUTED)]:
        ax.hist(b[k], bins=50, color=col, alpha=0.6, density=True, label={"Z1": "front door, {Z1}",
                "Z1+Z2": "front door, {Z1, Z2}", "naive": "naive p(y|T=1) - p(y|T=0)"}[k])
    ax.axvline(b["truth"], color=INK, ls="--", label="true risk difference")
    ax.set_title(f"binary {label}")
    ax.set_xlabel("effect of exposure on the probability of buying")
axs[0].legend(fontsize=8);

# %% [markdown]
# The binary worlds repeat the linear story with a formula that is not a product of slopes. In the
# app-install world the true risk difference is 0.095, and both mediator sets give exactly that in the
# population (0.0947 to four decimals): the install, which shares loyalty with buying, rides along
# harmlessly. In the newsletter world the truth is 0.100; the site visit alone gives 0.100 in the
# population, and adding the newsletter halves it to 0.048. The naive differences are 0.41 and 0.31, three
# to four times the effect.
#
# The posteriors follow the population values with one honest wrinkle. In the newsletter world the site
# visit's posterior is centred on the truth (0.0998, interval 0.093 to 0.106) and the newsletter set's
# sits at 0.052 (0.041 to 0.063), far from it. In the app-install world both posteriors sit a little high,
# at 0.102 and 0.1015 with intervals starting at 0.0957 and 0.0950, just above the truth of 0.0947. The
# population values are exact, so this is the one data set of 20,000 customers running high; the two
# sets move together because they are computed from the same counts. A second data draw would cover;
# we keep this one.
#
# ## E · A valid set from the whole log
#
# The last question is the one the analyst started with: given everything in the log, which mediator
# set should go into the formula? Theorem 4.13 of the paper answers it without search. Let $R$ be the
# recorded variables other than treatments and outcomes. Call a variable **forbidden** if the set
# containing only that variable violates (N1), (N3) or (N4) (our reading of the theorem's definition). Then
#
# $$Z_R = \big(\mathrm{an}(T \cup Y) \cap R\big) \setminus F,$$
#
# the recorded ancestors of the treatment or the outcome that are not forbidden, is identifying whenever
# any subset of $R$ is. If $Z_R$ fails, nothing in the log works. The paper computes it in time linear
# in the size of the graph; we compute it the slow and obvious way with our m-separation function,
# which is fine for seven nodes.
#
# The log has five candidates: site visit $Z_1$, app install $Z_2$, newsletter $Z_3$, review $Z_4$ and
# store visit $Z_5$, with the edges of the scenarios above all in one graph.

# %%
LOG = ADMG(["T", "Z1", "Z2", "Z3", "Z4", "Z5", "Y"],
           VISIT + [("Z1", "Z2"), ("Y", "Z4"), ("T", "Z5"), ("Z5", "Y")], [("T", "Y"), ("Z2", "Y"), ("T", "Z3")])
NAMES = {"Z1": "site visit", "Z2": "app install", "Z3": "newsletter sign-up", "Z4": "product review", "Z5": "store visit"}
R = list(NAMES)
anc = ancestors(LOG, ["T", "Y"])
forbidden = {}
for v in R:
    v_n = complete(LOG, ["T"], ["Y"], [v])
    forbidden[v] = [k for k in ("N1", "N3", "N4") if not v_n[k]]
Z_R = [v for v in R if v in anc and not forbidden[v]]
print(pd.DataFrame({"variable": NAMES, "ancestor of T or Y": {v: v in anc for v in R},
                    "singleton fails": {v: " ".join(forbidden[v]) or "-" for v in R}}).to_string())
print("\nconstructed set Z_R:", Z_R, "->", verdicts(LOG, ["T"], Z_R)["complete"])
print("everything in the log:", R, "->", verdicts(LOG, ["T"], R)["complete"])
for name, S in [("only the site visit", ["Z1"]), ("site visit + app install + store visit", ["Z1", "Z2", "Z5"])]:
    print(f"{name}: {verdicts(LOG, ['T'], S)['complete']}")

# %%
EDGE_LOG = {**EDGE, ("Y", "Z4"): 0.12, ("T", "Z5"): 0.6, ("Z5", "Y"): 8.0}
HIDDEN_LOG = {**HIDDEN, frozenset(("T", "Z3")): {"T": 1.0, "Z3": 1.5}}
df_log = simulate(LOG, N_OBS, np.random.default_rng(RANDOM_SEED + 50), edge=EDGE_LOG, hidden=HIDDEN_LOG)
ix_l, B_l, L_l, D_l = sem(LOG, EDGE_LOG, HIDDEN_LOG)
t0 = time.time()
LOG_FITS = {}
for label, S in [("constructed {Z1, Z5}", Z_R), ("everything", R), ("site visit only", ["Z1"])]:
    tau_l, lim_l, _ = population(LOG, ["T"], S, B_l, L_l, D_l, ix_l)
    with fd_model(df_log, ["T"], S):
        idl = pm.sample(random_seed=RANDOM_SEED + 60, progressbar=False, var_names=["front_door", "naive"])
    fdl = idl.posterior["front_door"].values.ravel()
    LOG_FITS[label] = fdl
    print(f"{label:22s} truth {tau_l[0]:.2f}  limit {lim_l[0]:.2f}  posterior {fdl.mean():.2f} "
          f"[{np.quantile(fdl, 0.03):.2f}, {np.quantile(fdl, 0.97):.2f}]  r_hat {float(az.rhat(idl)['front_door'].max()):.3f} "
          f"divergences {int(idl.sample_stats['diverging'].sum())}")
print(f"naive slope {idl.posterior['naive'].values.mean():.2f}; three fits in {time.time() - t0:.0f} s")

# %% [markdown]
# The construction keeps the site visit and the store visit, and the set it builds is identifying. The
# reasons it gives for the other three are worth reading. The newsletter is forbidden by (N3) and (N4)
# and the review by (N3), exactly as in the single-rider scenarios. The app install is not forbidden, but
# it is not an ancestor of exposure or spend, so the construction leaves it out; it could be added
# ($\{Z_1, Z_2, Z_5\}$ is also identifying), but nothing is gained. Two simpler rules fail: everything in
# the log is not identifying, and neither is the site visit alone.
#
# The fits agree. With the constructed set the posterior is \$9.47 (9.16 to 9.77) against a true \$9.6.
# With everything in the log it is \$10.39 (10.13 to 10.63), around a large-sample limit of \$10.53: the
# newsletter pulled the estimate down and the review pushed it up when each rode alone; together here
# the net bias is $+$\$0.9, a balance that a different campaign would not repeat. With the site visit alone it is \$4.88 (4.59 to 5.20), half
# the effect, because the store path is missing. The naive slope in this data set is \$11.89.
#
# ## Summary
#
# - **A front-door estimate is a claim about a graph, and the graph decides which logged variables may
#   join the mediator set.** Over nine versions of one campaign with a true effect of \$4.8 (or \$9.6 with
#   a store path), the PyMC posterior of the front-door slope covered the truth in five of six intervals
#   where the complete criterion said identifying (the sixth missed by \$0.04, with an exact large-sample
#   limit) and missed for the confounded channel in every scenario where it said not. *Limit:* linear Gaussian data and one
#   hand-picked model per graph.
# - **Harmless, fatal and necessary riders look alike in the log.** An app install that shares a hidden
#   cause with spend was harmless (rule B drops it); a newsletter sign-up that has no effect on spend but
#   shares a hidden cause with exposure pulled the estimate from \$4.8 to \$4.1, a review pushed it to
#   \$6.4, and leaving a store visit out halved a \$9.6 effect. *Limit:* the hidden edges are assumptions
#   that no check of fit can test; the posterior predictive check passed for the broken newsletter model.
# - **More data does not rescue a wrong set.** At a million customers the newsletter and review errors
#   sat at their large-sample limits, $-$\$0.86 and $+$\$1.87, while identifying sets were within \$0.01.
# - **Linear Gaussian models are a complete test (Corollary 4.12).** Over 500 random models per
#   scenario, identifying graphs showed slope and variance gaps below $10^{-13}$ and non-identifying
#   graphs a gap in every draw (smallest 0.004). On all 34,752 four-node graphs, the complete and reduced
#   criteria agreed everywhere and the linear test agreed on every graph checked.
# - **For one confounded treatment the complete criterion equals Wu & Robeva's; with several channels it
#   accepts more.** The 300 one-treatment graphs that only the new criterion accepts all have an unbiased
#   naive regression; with two treatments, 132 of 308 extra graphs have a biased one, like a CTV channel
#   whose hidden link to an app install does no harm. *Limit:* this is our reading of the census, argued
#   in a paragraph, not a theorem from the paper.
# - **The formula works on counts as it does on slopes.** In binary worlds the site visit recovered a risk
#   difference of 0.100 exactly in the population, while adding the newsletter halved it to 0.048; the
#   Dirichlet posterior followed, with one data set running slightly high in the app-install world.
# - **Theorem 4.13 picks a valid set from the whole log.** It kept the site and store visits, excluded the
#   newsletter and the review as forbidden and the install as unnecessary, and gave \$9.47 (9.16 to 9.77)
#   against \$9.6, where "everything" gave \$10.39 and "visit only" \$4.88. *Limit:* it needs the graph,
#   including every hidden link, and our implementation is the slow direct one, not the paper's
#   linear-time algorithm.
#
# ## Try it yourself
#
# 1. **Buy both channels from one planner.** Add a hidden cause between the two channels
#    ($T_1 \leftrightarrow T_2$) to the CTV-linked scenario. Before running anything, decide with (N4)
#    whether the install is still harmless, then check with `verdicts`, `lin_gap` and a PyMC fit. Which
#    single edge would you remove to save the estimate?
# 2. **Leave the linear world.** Make visits Poisson in exposure and spend log-normal in visits, keep the
#    graphs, and estimate $\varphi_Z$ by simulation from posterior draws of the two conditional models
#    (draw $z$ given $t$, then average the spend model over the observed exposures). Do the verdicts carry
#    over to the newsletter and app-install scenarios? They should, since identification does not depend
#    on the functional form; the biases will not be the same numbers.
# 3. **Order of reduction.** In the chain $T \to Z_1 \to Z_2 \to Y$ with $T \leftrightarrow Y$, rule A can drop
#    $Z_1$ and rule B can drop $Z_2$, but not both (the paper's own example in Section 4). Modify
#    `reduce_set` to try the rules in a different order, confirm that the end sets differ while the
#    verdict does not, and check with `lin_gap` that $\varphi_{\{Z_1\}}$, $\varphi_{\{Z_2\}}$ and
#    $\varphi_{\{Z_1, Z_2\}}$ are all identifying while $\varphi_\varnothing$ is not.

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
