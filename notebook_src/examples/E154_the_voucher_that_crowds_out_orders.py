# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # E154 · The voucher that crowds out its own orders: quickback experiments and augmented truncated policy gradients
#
# | | |
# |---|---|
# | **Type** | Advanced worked example - read, run, modify |
# | **Data** | Simulated with a known truth: a food-delivery city in **4,032 five-minute intervals** (two weeks) with a courier fleet that can carry 600 orders at once, a queue that carries over from one interval to the next, and orders that are cancelled if no courier claims them within three intervals. A voucher is switched on or off by a coin flip every interval. **400** simulated cities for every design, each with four earlier voucher-free weeks. The paper (McCloskey and co-authors 2026, arXiv 2612.32477) reports experiments on Uber's marketplace, which are not public, and we found no simulation in it, so **the marketplace and all its numbers are ours** |
# | **You will learn** | Why a **quickback** (a switchback that flips every few minutes) is easy to run and misleading to read · bias and variance of a conventional **switchback** as its blocks lengthen · the **policy gradient** identity that turns "always on against never on" into a sum of short windows, and its truncation $(k, l)$ · **augmentation**: subtracting any prediction made before the coin flip keeps the mean and removes noise, and two innocent-looking baselines that break it · why the best prediction is not quite the best baseline · **Newey-West** intervals and their coverage over 400 cities · a **distributed-lag displacement model** in PyMC with autoregressive errors, a softmax kernel and a physical bound on cannibalisation · when the slope at one half misses the whole effect, and when every short window misses it · turning the answer into dollars, for all day and for quiet hours only |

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
import nutpie
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

RANDOM_SEED = 154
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
print(f"PyMC {pm.__version__}, ArviZ {az.__version__}, nutpie {nutpie.__version__}")

# %% [markdown]
# ## The setting
#
# The operations lead of a food-delivery app has a voucher ready to go: \$2 or so off, shown on the home
# screen, used on roughly one order in five. Averaged over all orders it costs \$0.45 each while it is
# on, and a completed order earns \$6 before that cost. The regional director wants an answer in two
# weeks. If the voucher lifts orders enough it goes live everywhere, all day. If it does not, every day
# it runs costs the city money, on every order that would have come anyway.
#
# The lead's first idea is the usual one: turn the voucher on for whole afternoons, off for others, and
# compare. Two weeks of afternoons is a small sample, and a rainy Friday moves orders far more than any
# voucher does. The engineers offer something better. The app can flip the voucher every five minutes,
# by a coin, for two weeks. That is 4,032 coin flips instead of fourteen afternoons, and rain falls on
# both sides of the coin. The industry has started calling this a **quickback**. The dashboard fills up
# within days, and it is thrilling: intervals with the voucher complete about nine more orders than
# intervals without it, on a base of 61. At face value that is almost \$7,000 a day.
#
# The lead has run dinner shifts, though, and something nags. At seven in the evening every courier is
# already carrying food. If the voucher brings in thirteen more orders at 19:00, who delivers them?
# Couriers who would otherwise have taken the orders of 19:05 and 19:10, and the orders from 18:55 that
# were still waiting for someone to claim them. Those customers wait longer, see a longer quote or are
# cancelled, and most of them sit in intervals where the voucher was off. The comparison counts the
# voucher's gain on one side and books its damage to the other side. Both errors push the same way.
#
# This is interference over time, and the classical answer is the **switchback** with blocks long enough
# for the queue to forget. **McCloskey, Xing, Badanidiyuru, Becker, Harris, Wager & Johari (2026),
# "Augmented Truncated Policy Gradients for Quickback Experiments" (arXiv 2612.32477)** keep the
# five-minute flips and change the estimator. They start from the truncated policy gradient of Johari,
# Peng & Xing (2025), which credits each flip with everything that happens in a short window around it,
# and which has roughly the right mean and a hopeless variance. Their contribution is the augmentation:
# subtract from each window a prediction made before its coin was flipped. The mean does not move,
# whatever the prediction, and the noise shrinks by as much as the prediction is good. On Uber's
# marketplace they report intervals a median of 5.3 times narrower with a time-of-week average as the
# prediction, and a further 2.2 times narrower with a transformer trained on the marketplace's history.
#
# We build a city in which the true effect is known, watch the dashboard and the conventional switchback
# struggle, rebuild the estimator and try to break it. Then we ask what a Bayesian model of the queue's
# memory can add with the same two weeks of flips, and what neither can see.
#
# | part | question | tool |
# |---|---|---|
# | A | What does the voucher really do? | twin simulations with the same luck; one flip changed at a time |
# | B | What do the standard comparisons say? | on minus off at five minutes; switchbacks from 5 minutes to 8 hours |
# | C | Can five-minute flips recover the whole effect? | the policy gradient and its truncation $(k, l)$ |
# | D | Can the noise be removed for free? | augmentation; baselines that peek; the variance-optimal baseline |
# | E | Are the intervals honest? | Newey-West standard errors over 400 cities |
# | F | What does a model of the displacement add? | distributed lags with autoregressive errors in PyMC |
# | G | When does all of this miss? | a stronger voucher; a voucher that borrows from tonight |
# | H | Launch, or not? | profit per day, all day and in quiet hours |
#
# ## A · A city that can only carry so much
#
# ### Five minutes in the life of the app
#
# Every interval, customers open the app. The number who would order follows the clock (lunch, a bigger
# dinner, busier Fridays and Saturdays) and a slowly wandering mood of the city that nobody records, an
# autoregression on the log scale with a memory of a few hours. Two things then stand between a hungry
# customer and a completed order.
#
# The first is the **quoted wait**. The app quotes a time from a smoothed count of orders already in the
# system, and the longer the quote, the more customers close the app. The second is the **couriers**.
# The fleet can carry 600 orders at once and about 18% of rides end in any five minutes. A placed order
# is offered to free couriers in its own interval and in the three after it. If nobody has claimed it by
# then it is cancelled. The dashboard, like the acceptance metrics in the paper, books a completed order
# to the interval in which it was **placed**. That sounds like an accounting detail and will matter a
# great deal: the fate of an order placed at 18:55 is settled as late as 19:10, so a voucher that floods
# the queue at 19:05 can change an outcome that belongs to 18:55.
#
# The voucher raises the share of visits that end in a placed order by 15% in the intervals when it is
# on. It does nothing else. Everything that follows is the queue's doing. We chose the fleet, the lift
# and the costs so that the tempting answer and the right one lead to different decisions; the test is
# which method can tell them apart.
#
# `simulate` runs one city per row of a matrix of coin flips. (One of its arguments, `borrow`, stays at
# zero until part G.)

# %%
DAY, WEEK = 288, 2016              # five-minute intervals
T, T_PRE = 2 * WEEK, 4 * WEEK      # the experiment, and the promotion-free history before it
COURIERS = 600.0                   # orders the fleet can carry at once
LIFT = 0.15                        # the voucher's lift in the share of visits that place an order
DELAY = 3                          # an order still unclaimed three intervals after placing is cancelled


def visit_rate(T, start=0):
    """Expected orders placed per interval if nobody were put off by the quoted wait."""
    t = np.arange(start, start + T)
    h, dow = (t % DAY) / 12.0, (t // DAY) % 7
    r = (0.08 + 0.75 * np.exp(-(((h - 12.5) / 1.3) ** 2)) + 1.25 * np.exp(-(((h - 19.0) / 2.2) ** 2))
         + 0.10 * np.exp(-(((h - 15.5) / 4.5) ** 2)))
    r = np.where(h < 6, 0.35 * r + 0.03, r)
    return 300.0 * r * np.where(np.isin(dow, [4, 5]), 1.15, 1.0)


def simulate(seed, W, lift=LIFT, borrow=0.0, warm=DAY // 2):
    """Run one city per row of W. Returns completed orders (booked to the interval in which they were
    placed), orders placed, and the queue (waiting + on the road) at the start of every interval.
    `borrow` is the share of voucher orders that are taken from the next few hours (zero until part G)."""
    rng = np.random.default_rng(seed)
    W = np.c_[np.zeros((len(W), warm)), W]
    R, TT = W.shape
    rate = visit_rate(TT, WEEK - warm)
    mood = 0.2 * rng.normal(size=R)                 # weather, events: an AR(1) on the log scale
    road = np.full(R, 0.1 * COURIERS)               # orders being carried
    wait, done = np.zeros((DELAY, R)), np.zeros((DELAY, R))   # by age: still unclaimed, already claimed
    quote, debt = np.full(R, 0.1), np.zeros(R)
    Y, P, Q = np.zeros((R, TT)), np.zeros((R, TT)), np.zeros((R, TT))
    for s in range(TT):
        Q[:, s] = road + wait.sum(0)
        quote = 0.7 * quote + 0.3 * Q[:, s] / COURIERS                     # the app's smoothed wait quote
        mood = 0.98 * mood + 0.2 * np.sqrt(1 - 0.98**2) * rng.normal(size=R)
        mean = rate[s] * np.exp(mood) * (1 + lift * W[:, s]) / (1 + np.exp((quote - 1.15) / 0.2))
        mean = np.maximum(mean - debt / 36, 0)
        placed = np.maximum(np.round(mean + np.sqrt(mean) * rng.normal(size=R)), 0)
        debt += borrow * placed * lift * W[:, s] / (1 + lift * W[:, s]) - debt / 36
        pool = wait.sum(0) + placed
        claim = 1 - np.exp(-np.maximum(COURIERS - road, 1.0) / np.maximum(pool, 1.0))  # share claimed now
        road = 0.82 * (road + claim * pool)                                # 18% of rides end per interval
        P[:, s] = placed
        if s >= DELAY:
            Y[:, s - DELAY] = done[2] + claim * wait[2]                    # last chance; the rest cancel
        done[2], done[1], done[0] = done[1] + claim * wait[1], done[0] + claim * wait[0], claim * placed
        wait[2], wait[1], wait[0] = wait[1] * (1 - claim), wait[0] * (1 - claim), placed * (1 - claim)
    for j in range(DELAY):
        Y[:, TT - 1 - j] = done[j] + wait[j] * claim
    return np.round(Y[:, warm:]), P[:, warm:], Q[:, warm:]

# %% [markdown]
# ### The truth, from twin cities
#
# Only a simulation can run the same fortnight twice. We draw 400 fortnights and replay each with the
# voucher never on, always on, on at meal hours only (11:00 to 14:00 and 17:00 to 22:00) and on outside
# them, with the same weather and the same luck. The target is the paper's global effect,
#
# $$\tau = J(1) - J(0), \qquad J(p) = \text{average completed orders per interval when each interval is on with probability } p.$$
#
# A voucher that is on pays \$0.45 on every completed order, including those that would have come
# without it, so the lead also needs to know the gain that covers that bill.

# %%
hour = (np.arange(T) % DAY) / 12.0
meal = ((hour >= 11) & (hour < 14)) | ((hour >= 17) & (hour < 22))      # lunch and dinner hours
MARGIN, VOUCHER = 6.0, 0.45                # dollars per completed order: margin before voucher, voucher cost

always, never = np.ones((400, T)), np.zeros((400, T))
policy = {"never on": 0.0 * meal, "always on": 0.0 * meal + 1, "meal hours only": 1.0 * meal,
          "quiet hours only": 1.0 * ~meal}
world = {k: simulate(1, never + v) for k, v in policy.items()}          # same seed: same weather, same luck
base = world["never on"][0]
rows = {}
for k, (Y_, P_, _) in world.items():
    gain, cost = Y_.mean(1) - base.mean(1), VOUCHER * (Y_ * policy[k]).mean()
    rows[k] = {"completed orders": Y_.mean(), "gain": gain.mean(), "MC s.e.": gain.std() / 20,
               "gain needed": cost / MARGIN, "cancelled": 1 - Y_.sum() / P_.sum(),
               "profit, $ per day": DAY * (MARGIN * gain.mean() - cost)}
truth = pd.DataFrame(rows).T
print("per five-minute interval, averaged over 400 simulated fortnights:")
print(truth.round(3).to_string())
TAU = truth.loc["always on", "gain"]
NEED = truth.loc["always on", "gain needed"]
TAU_PART = truth.loc[["meal hours only", "quiet hours only"], "gain"].to_numpy()
print(f"\ntrue effect of always on against never on: {TAU:.2f} orders per interval;"
      f" needed to pay for itself: {NEED:.2f}")
print(f"baseline orders per interval at meal hours {base[:, meal].mean():.0f}, in quiet hours"
      f" {base[:, ~meal].mean():.0f}; meal hours are {meal.mean():.0%} of the day")
del world, always, never

# %% [markdown]
# Always on, the voucher adds **3.11** completed orders to a base of 61.1 per interval, about 5%. It
# needs **4.82** to cover its own cost, so launching it everywhere loses about \$2,950 a day. Hour by
# hour the story splits. Switched on only at meal hours it gains 0.35 orders per interval of the day:
# demand is there, and couriers are not. Switched on only in quiet hours it keeps 2.78 of the 3.11,
# needs 2.22, and earns about \$970 a day. There is a good decision hidden in this voucher, and it is
# neither yes nor no.
#
# Next we look at the mechanism directly. In 400 cities where the coin is flipping everywhere, we pick
# one interval in every sixty, replay the city with that single flip on and then off, and record what
# changes around it.

# %%
R = 400
bg = (np.random.default_rng(2).random((R, T)) < 0.5) * 1.0     # everyone else's coin flips
probe = np.zeros((R, T), bool)
for r in range(R):
    probe[r, 24 + (7 * r) % 60::60] = True                     # one probed interval every five hours
Wa, Wb = bg.copy(), bg.copy()
Wa[probe], Wb[probe] = 1, 0
dY = simulate(3, Wa)[0] - simulate(3, Wb)[0]                   # same luck, one flip changed
PULSE = np.arange(-6, 25)
rr, tt = np.nonzero(probe)
inside = (tt >= 6) & (tt < T - 25)
rr, tt = rr[inside], tt[inside]
resp = np.stack([dY[rr, tt + j] for j in PULSE], 1)
pulse = {"all": resp.mean(0), "meal hours": resp[meal[tt]].mean(0), "quiet hours": resp[~meal[tt]].mean(0)}
print(f"{len(tt)} probed intervals; largest Monte Carlo s.e. of a lag: {(resp.std(0) / len(tt) ** 0.5).max():.3f}")
tab = pd.DataFrame({k: [v[PULSE < 0].sum(), v[PULSE == 0].sum(), v[(PULSE > 0) & (PULSE <= 4)].sum(),
                        v[PULSE > 4].sum(), v.sum()] for k, v in pulse.items()},
                   index=["orders placed before the flip", "same interval", "next 4 intervals", "later", "total"])
print(tab.round(2).to_string())

# %%
Y1w, P1w, Q1w = simulate(5, (np.random.default_rng(4).random((1, T)) < 0.5) * 1.0)
W1w = (np.random.default_rng(4).random((1, T)) < 0.5)[0]
day = slice(4 * DAY, 5 * DAY)                                   # the first Friday
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
ax = axes[0]
ax.fill_between(hour[day], 0, Q1w[0, day], color=LIGHT, step="mid", label="orders in the queue or on the road")
ax.plot(hour[day], P1w[0, day], color=ORANGE, lw=1.1, label="orders placed per 5 min")
ax.plot(hour[day], Y1w[0, day], color=BLUE, lw=1.1, label="of those, eventually completed")
ax.axhline(COURIERS, color=INK, lw=0.9, ls="--")
ax.text(0.2, COURIERS + 12, "what the couriers can carry at once", fontsize=8, color=INK)
on_ = W1w[day]
ax.vlines(hour[day][on_], -42, -12, color=AQUA, lw=0.8)
ax.text(0.2, -78, "voucher on (coin flip every 5 min)", fontsize=8, color=AQUA)
ax.set_ylim(-95, 930)
ax.set_xlim(0, 24)
ax.set_xlabel("hour of the day, first Friday")
ax.set_ylabel("orders")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("One Friday in the experiment")
ax = axes[1]
show = (PULSE >= -5) & (PULSE <= 12)
ax.bar(PULSE[show] - 0.2, pulse["meal hours"][show], width=0.4, color=RED, label="flip at meal hours")
ax.bar(PULSE[show] + 0.2, pulse["quiet hours"][show], width=0.4, color=BLUE, hatch="//", edgecolor="white",
       label="flip in quiet hours")
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(range(-3, 13, 3))
ax.set_xlabel("intervals after the flip (below 0: already placed)")
ax.set_ylabel("change in completed orders")
ax.legend(fontsize=8)
ax.set_title("What one switched-on interval does");

# %% [markdown]
# The left panel is one Friday. The grey area is the queue. It rises past what the couriers can carry at
# lunch and again at dinner, and in those hours the blue line of completed orders runs flat under the
# orange line of placed ones: the city is delivering all it can.
#
# The right panel is the whole problem in one picture. A single switched-on interval at a meal hour adds
# 13.0 completed orders to itself. It also takes 3.0 from the three intervals **before** it, whose
# unclaimed orders lose their courier, and 10.2 from the next four. A small rebound follows (1.2) as the
# crowd that gave up clears the queue. The sum is 1.0: of thirteen orders gained, twelve were somebody
# else's. In quiet hours an interval gains 5.8 and keeps 4.2. Averaged over the day the gain is 8.2 in
# the interval itself and 3.1 all told.
#
# ## B · Two false starts
#
# ### On minus off
#
# The lead's city has now been flipping for two weeks. We simulate 400 such cities, each with its own
# flips, its own luck and its own four earlier weeks without vouchers; the first row is the lead's, and
# the other 399 tell us what else could have happened. The dashboard compares the average of the on
# intervals with the average of the off intervals.

# %%
coin = np.random.default_rng(10)
W = (coin.random((R, T)) < 0.5) * 1.0
Y, P, Q = simulate(11, W)                                             # 400 cities, two weeks of flips each
Y_pre, P_pre, Q_pre = simulate(12, np.zeros((R, T_PRE)))              # and four earlier weeks without vouchers


def diff_in_means(Y, W):
    return (Y * W).sum(1) / W.sum(1) - (Y * (1 - W)).sum(1) / (1 - W).sum(1)


def weekly_profile(A, width=7):
    """Average the history by time of week, then smooth with a centred moving average."""
    m, h = A.reshape(len(A), -1, WEEK).mean(1), width // 2
    c = np.cumsum(np.c_[np.zeros(len(A)), m[:, -h:], m, m[:, :h]], 1)
    return (c[:, width:] - c[:, :-width]) / width


def tile(profile, n=T):
    return np.tile(profile, (1, n // WEEK))


level = tile(np.maximum(weekly_profile(Y_pre), 1.0))                  # usual completed orders, by time of week
ME = 0                                                                # the lead's own city: the first row
naive = diff_in_means(Y, W)
se0 = np.sqrt(Y[ME, W[ME] == 1].var() / W[ME].sum() + Y[ME, W[ME] == 0].var() / (1 - W[ME]).sum())
print(f"the lead's city: on minus off = {naive[ME]:.2f} orders per interval (s.e. {se0:.2f}),"
      f" worth ${DAY * (MARGIN * naive[ME] - VOUCHER * (Y[ME].mean() + naive[ME] / 2)):,.0f} a day if true")
print(f"all 400 cities: mean {naive.mean():.2f}, sd {naive.std():.2f}; truth {TAU:.2f};"
      f" inflation {naive.mean() / TAU:.1f}x")

# %% [markdown]
# The lead's dashboard says 9.1 orders per interval with a standard error of 1.2, worth \$6,900 a day.
# Over the 400 cities the average is 8.21, which is the same-interval response of the pulse experiment
# and 2.6 times the truth. More data would not help. The comparison answers a real question, how much an
# on interval beats an off interval in a city that is flipping, and that is a different question from
# the director's.
#
# The paper's Uber experiments show the same trap. Across 48 pairs of experiments and metrics the
# authors report that the interval of the five-minute difference in means overlapped that of a matched
# switchback in only 26, and that in 7 the two were significant with opposite signs.
#
# ### Longer blocks
#
# If the trouble is spill-over between neighbours, make the neighbours alike: leave the voucher on or
# off for longer. Bias then comes only from the edges of a block and should fall as the block grows. The
# price is fewer coin flips. We rerun the 400 cities with blocks from five minutes to eight hours. To be
# fair to the design we also give it the correction any careful team would use: subtract each city's
# usual level for that time of the week, estimated on its four earlier weeks, before comparing.

# %%
rows = []
for b in (1, 3, 6, 12, 24, 48, 96):
    Wb = np.repeat((coin.random((R, T // b)) < 0.5) * 1.0, b, axis=1)
    Yb = simulate(20 + b, Wb)[0]
    raw, adj = diff_in_means(Yb, Wb), diff_in_means(Yb - level, Wb)
    rows.append({"block, minutes": 5 * b, "mean": adj.mean(), "MC s.e.": adj.std() / R**0.5, "bias": adj.mean() - TAU,
                 "sd, raw": raw.std(), "sd, adjusted": adj.std(), "RMSE, adjusted": np.sqrt(((adj - TAU) ** 2).mean())})
    if b == 24:
        sw2h = adj
switch = pd.DataFrame(rows).set_index("block, minutes")
print(switch.round(2).to_string())

# %%
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(switch))
ax.fill_between(x, switch["mean"] - 1.96 * switch["sd, raw"], switch["mean"] + 1.96 * switch["sd, raw"],
                color=LIGHT, alpha=0.7, lw=0, label="middle 95% of estimates, raw")
ax.fill_between(x, switch["mean"] - 1.96 * switch["sd, adjusted"], switch["mean"] + 1.96 * switch["sd, adjusted"],
                color=BLUE, alpha=0.35, lw=0, label="middle 95%, time-of-week adjusted")
ax.plot(x, switch["mean"], "o-", color=BLUE, lw=2, label="average estimate")
ax.axhline(TAU, color=RED, lw=1.8, label=f"truth, {TAU:.2f}")
ax.axhline(NEED, color=INK, lw=1.2, ls="--", label=f"needed to break even, {NEED:.2f}")
ax.set_xticks(x, [f"{m} min" if m < 60 else f"{m // 60} h" for m in switch.index])
ax.set_ylim(-11, 14)
ax.set_xlabel("length of an on or off block")
ax.set_ylabel("orders per interval")
ax.legend(fontsize=8, ncol=2, loc="lower left")
ax.set_title("Switchbacks: short blocks mislead, long blocks waver");

# %% [markdown]
# Both halves of the trade are visible. At 15 minutes the average estimate is still 6.5, at one hour
# 4.0, and by four hours the bias is down to 0.17 (Monte Carlo standard error 0.06). Meanwhile the raw
# standard deviation climbs from 1.3 to 9.7, three times the effect. That is the lead's whole-afternoon
# plan: nearly right on average, useless in any one city.
#
# The time-of-week correction changes the picture more than we expected. It cuts the raw spread by a
# factor of four to seven, and a two-hour switchback then has a bias of 0.40, a standard deviation of
# 0.91 and a root mean squared error of 1.00. We keep that number in view, because it is the bar the
# cleverer estimator has to clear. In this city a well-adjusted switchback with well-chosen blocks is a
# serious competitor, and we have not even given it the sharper prediction of part D. The difficulty is
# that the block length has to be chosen before the data come in, by someone who already knows how long
# the queue remembers. At 30 minutes the RMSE would have been 1.80, and the lead would have found out
# only by running another experiment.
#
# ## C · Credit each flip with its neighbourhood
#
# ### From a global effect to a slope, and from a slope to windows
#
# Five-minute flips give 4,032 independent coins. The idea of the policy gradient, borrowed from
# reinforcement learning, is to use each of them. First replace the global effect by a slope: $\tau =
# J(1) - J(0) \approx J'(1/2)$, which is exact if $J$ is linear or quadratic in $p$ and is the
# assumption that part G stresses. Then differentiate the average outcome with respect to the coin's
# bias. Each flip enters the likelihood as $p^{W_t}(1-p)^{1-W_t}$, whose score at $p = 1/2$ is $Z_t =
# 2(2W_t - 1)$, plus or minus two. The identity is
#
# $$J'(1/2) = \frac{1}{T} \sum_{t=1}^{T} \sum_{u=1}^{T} E[Z_t\, Y_u].$$
#
# In words: multiply every outcome by every coin. Where a coin has no influence on an outcome the
# product averages to zero, and where it has some, direct or through the queue, the product picks it up
# with its sign. The trouble is that the sum has 16 million terms, nearly all of them pure noise. So
# keep only the terms that can matter. The **truncated policy gradient** credits flip $t$ with the
# outcomes from $l$ intervals before it to $k$ intervals after it,
#
# $$\hat\tau_{k,l} = \frac{1}{T} \sum_t Z_t\, G_t, \qquad G_t = \sum_{u = t-l}^{t+k} Y_u.$$
#
# The forward window $k$ has to outlast the queue's memory. The backward window $l$ looks odd until one
# remembers how orders are booked: outcomes placed up to three intervals before the flip are still open
# when the coin lands. In our city $l = 3$ is exact by construction, because an order is settled within
# three intervals. The paper used $(k, l) = (4, 3)$ on Uber's five-minute grid.
#
# To see the bias clearly we need a quieter estimate than any single city gives. The column `mean`
# subtracts from each window its average over the 400 cities, which no analyst could do but which leaves
# the expectation alone. The column `sd` is the spread of the estimator as an analyst would compute it.
# The last column adds up the pulse responses of part A over the same window.

# %%
Z = 2 * (2 * W - 1)                                    # the score of a fair coin: +2 when on, -2 when off


def window_sum(A, k, l):
    """G_t: the outcomes from l intervals before t to k intervals after it, cut off at the ends of the data."""
    n = A.shape[-1]
    t = np.arange(n)
    c = np.cumsum(np.concatenate([np.zeros((*A.shape[:-1], 1)), A], -1), -1)
    return c[..., np.minimum(t + k + 1, n)] - c[..., np.maximum(t - l, 0)]


city_mean = Y.mean(0)                                  # average over the 400 cities, only used to grade the bias
rows = []
for l in (0, 3):
    for k in (0, 1, 2, 3, 4, 5, 6, 8, 12, 16):
        G = window_sum(Y, k, l)
        sharp = (Z * (G - window_sum(city_mean, k, l))).mean(1)
        rows.append({"l": l, "k": k, "mean": sharp.mean(), "MC s.e.": sharp.std() / R**0.5,
                     "sd": (Z * G).mean(1).std(), "from the pulses": pulse["all"][(PULSE >= -l) & (PULSE <= k)].sum()})
trunc = pd.DataFrame(rows).set_index(["l", "k"])
print(trunc.round(2).to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
ax = axes[0]
for l, c, mk in ((0, MUTED, "s"), (3, BLUE, "o")):
    d = trunc.loc[l]
    ax.errorbar(d.index, d["mean"], yerr=1.96 * d["MC s.e."], fmt=mk + "-", color=c, lw=1.8, ms=5, capsize=2,
                label=f"backward window l = {l}")
ax.axhline(TAU, color=RED, lw=1.6, label="truth")
ax.axhline(naive.mean(), color=ORANGE, lw=1.4, ls=":", label="difference in means")
ax.set_xlabel("forward window k, intervals")
ax.set_ylabel("average estimate")
ax.set_ylim(0, 9)
ax.set_xticks(range(0, 17, 4))
ax.legend(fontsize=8)
ax.set_title("Wider windows: less bias")
ax = axes[1]
ax.plot(trunc.loc[3].index, trunc.loc[3]["sd"], "o-", color=BLUE, lw=1.8, label="sd of the estimate, l = 3")
ax.axhline(TAU, color=RED, lw=1.6, label="size of the effect")
ax.set_ylim(0, 50)
ax.set_xticks(range(0, 17, 4))
ax.set_xlabel("forward window k, intervals")
ax.set_ylabel("orders per interval")
ax.legend(fontsize=8)
ax.set_title("Wider windows: more noise");

# %% [markdown]
# With $k = l = 0$ the estimator is a rescaled difference in means and says 8.2. Widening the forward
# window with $l = 0$ brings it down to about 4.2 and no further, however long the window: the damage
# done to orders already waiting is never charged to the voucher, and the estimate stays about 1.1 too
# high. With $l = 3$ the average reaches 3.11 (Monte Carlo standard error 0.08) at $k = 4$, against a
# truth of 3.11, and hovers between 3.0 and 3.3 beyond. The pulse responses, a separate simulation, add
# up to 2.99 over the same window and to 3.10 by $k = 16$, so the remaining truncation bias at $k = 4$
# is about a tenth of an order.
#
# The right panel is why nobody should stop here. At $(4, 3)$ one city's estimate has a standard
# deviation of **18.5** orders per interval, six times the effect. Each window holds eight intervals of
# 61 orders, so $G_t$ is about 490, and the estimator adds and subtracts numbers of that size at random.
# Chance alone decides whether slightly more dinners landed on heads than on tails. The estimator is
# right on average over 400 cities. The lead has one.
#
# ## D · Subtract what you already knew
#
# ### Any guess made before the flip is free
#
# Most of $G_t$ was never in doubt. On a Friday at 19:00 there will be a lot of orders whatever the coin
# does. Let $f_t$ be any prediction of $G_t$ computed from information available before flip $t$.
# Because the coin is fair and independent of that information, $E[Z_t f_t] = 0$, and so
#
# $$\hat\tau^{\,\text{aug}} = \frac{1}{T} \sum_t Z_t\,(G_t - f_t)$$
#
# has the same mean as before, for **any** $f_t$. A bad prediction costs precision and nothing else.
# That is a rare kind of guarantee: the black box may be as black as it likes, and randomisation still
# vouches for the answer.
#
# We compare three baselines. The first is none. The second is the **time-of-week** average of $G_t$
# over the city's four voucher-free weeks. The third is a **history** prediction: a ridge regression,
# fitted on the same four weeks, that corrects the time-of-week average with the state of the city just
# before the flip. It sees the queue at the start of the interval and the orders placed in each of the
# last twelve intervals, relative to the usual level, plus a few interactions with how busy the hour
# normally is. The paper trains a transformer for this job. Ours has 18 coefficients.

# %%
K, L = 4, 3
N_LAG = 12
prof_P, prof_Q = weekly_profile(P_pre), weekly_profile(Q_pre)


def history_features(P, Q, prof_P, prof_Q):
    """What is known before the flip at t: the queue now and the last hour of placed orders, all relative
    to the usual level for that time of the week, with a few interactions with how busy the hour usually is."""
    n = P.shape[1]
    dP, dQ = (P - tile(prof_P, n)) / 100, (Q - tile(prof_Q, n)) / 100
    lags = [np.c_[np.zeros((len(P), j)), dP[:, :-j]] for j in range(1, N_LAG + 1)]
    busy = tile(prof_Q, n) / prof_Q.mean(1, keepdims=True) - 1
    return np.stack([dQ, dQ**2, *lags, dQ * busy, *[x * busy for x in lags[:3]]], -1)


def ridge(X, y, penalty=1e-3):
    A = X.T @ X
    return np.linalg.solve(A + penalty * len(X) * X.var() * np.eye(len(A)), X.T @ y)


def baselines(Y, P, Q, extra_pre=None, extra=None):
    """Time-of-week and history-based predictions of G_t, both fitted on each city's own four earlier weeks."""
    G_pre = window_sum(Y_pre, K, L)
    usual = weekly_profile(G_pre)
    f = np.empty_like(Y)
    for i in range(len(Y)):
        one = slice(i, i + 1)
        X0 = history_features(P_pre[one], Q_pre[one], prof_P[one], prof_Q[one])[0]
        X1 = history_features(P[one], Q[one], prof_P[one], prof_Q[one])[0]
        if extra is not None:
            X0, X1 = np.c_[X0, extra_pre[i]], np.c_[X1, extra[i]]
        f[i] = X1 @ ridge(X0, G_pre[i] - tile(usual[one], T_PRE)[0])
    usual = tile(usual[: len(Y)])
    return usual, usual + f


G = window_sum(Y, K, L)
f_week, f_hist = baselines(Y, P, Q)
psi = {"no baseline": Z * G, "time of week": Z * (G - f_week), "history": Z * (G - f_hist)}
rows = {}
for name, v in psi.items():
    e = v.mean(1)
    rows[name] = {"lead's city": e[ME], "mean": e.mean(), "MC s.e.": e.std() / R**0.5, "sd": e.std(),
                  "RMSE": np.sqrt(((e - TAU) ** 2).mean())}
print(pd.DataFrame(rows).T.round(2).to_string())
print(f"truth {TAU:.2f}; share of the variance of G_t around its time-of-week average that history predicts:"
      f" {1 - ((G - f_hist) ** 2).mean() / ((G - f_week) ** 2).mean():.0%}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
ax = axes[0]
sat = slice(12 * DAY, 13 * DAY)                                       # the second Saturday
ax.plot(hour[sat], G[ME, sat], color=INK, lw=0.9, label="what happened: eight intervals of orders")
ax.plot(hour[sat], f_week[ME, sat], color=MUTED, lw=2, ls="--", label="time-of-week prediction")
ax.plot(hour[sat], f_hist[ME, sat], color=BLUE, lw=1.6, label="history prediction")
ax.set_xticks(range(0, 25, 6))
ax.set_xlabel("hour of the day, second Saturday")
ax.set_ylim(0, 1300)
ax.set_ylabel("orders in the window")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("Three views of the same window")
ax = axes[1]
bins = np.arange(-4, 13.01, 0.25)
ax.hist(psi["time of week"].mean(1), bins=bins, color=MUTED, alpha=0.6, label="time-of-week baseline")
ax.hist(psi["history"].mean(1), bins=bins, color=BLUE, alpha=0.6, label="history baseline")
ax.hist(naive, bins=bins, color=ORANGE, alpha=0.5, label="on minus off")
ax.axvline(TAU, color=RED, lw=1.8, label="truth")
ax.set_xticks(range(-4, 13, 2))
ax.set_xlabel("estimated effect, orders per interval")
ax.set_ylabel("cities out of 400")
ax.legend(fontsize=8)
ax.set_title("The same experiment in 400 cities");

# %% [markdown]
# The means are 3.93, 3.13 and 3.01, the first with a Monte Carlo standard error of 0.92 and the others
# with 0.09 and 0.05: all consistent with the 2.99 that the pulses give for this window, as the theory
# says. The spreads are 18.5, 1.90 and **0.95**. Knowing what day and hour it is removes nine tenths of
# the noise, and knowing the state of the queue halves what is left. On the Saturday in the left panel,
# demand between 3:00 and 9:00 ran well above its usual level. The history prediction (blue) followed
# the actual windows (black), and the time-of-week average had no way to know. The right panel puts the
# three answers a team might read side by side. The dashboard's estimates form a tight cluster in the
# wrong place.
#
# In the lead's own city the three say 26.4, 5.1 and 2.9.
#
# The RMSE of the augmented quickback is also 0.95, level with the best switchback of part B (1.00 at
# two hours). We had hoped for more. Its advantage in this city is of another kind. The windows $(k, l)$
# are chosen after the experiment, or varied to see where the estimate settles, whereas a switchback's
# block length is baked in on day one. And the baseline can be improved after the fact.
#
# ### Two baselines that peek
#
# "Before the flip" is easy to say and easy to violate, and two violations look like good modelling. The
# first adds the orders placed in interval $t$ itself, a splendid predictor of $G_t$. The second is
# subtler. It adds the completed orders of the last three intervals, which any lagged feature table
# would contain. But the value sitting in that table today is the **final** count, and orders placed at
# $t-1$ are settled up to three intervals later, after coin $t$ has landed. On the day, those counts did
# not exist yet.

# %%
def lagged(A, js):
    return np.stack([np.c_[np.zeros((len(A), j)), A[:, :-j]] if j else A for j in js], -1)


usual_Y = weekly_profile(Y_pre)
peeks = {"+ orders placed in interval t": (lagged((P_pre - tile(prof_P, T_PRE)) / 100, [0]),
                                          lagged((P - tile(prof_P)) / 100, [0])),
         "+ final counts of t-1, t-2, t-3": (lagged((Y_pre - tile(usual_Y, T_PRE)) / 100, [1, 2, 3]),
                                            lagged((Y - tile(usual_Y)) / 100, [1, 2, 3]))}
rows = {"history, known before the flip": psi["history"].mean(1)}
for name, (a, b) in peeks.items():
    rows[name] = (Z * (G - baselines(Y, P, Q, a, b)[1])).mean(1)
print(pd.DataFrame({k: {"mean": e.mean(), "MC s.e.": e.std() / R**0.5, "sd": e.std()} for k, e in rows.items()})
      .T.round(2).to_string())
print(f"truth {TAU:.2f}")
del peeks

# %% [markdown]
# The first leak turns the estimate negative, $-4.4$: the baseline has absorbed the voucher's own orders
# and subtracts them. The second moves it from 3.0 to **5.2**, past the break-even point, by handing the
# baseline part of the damage to waiting orders. Note the standard deviations. Both leaky versions are
# about as tight as the honest one, and the subtle leak has the smallest spread of the three. Nothing in
# the output warns the analyst. The defence is bookkeeping: every feature needs a timestamp for when its
# value became known, and backfilled tables are guilty until proven otherwise.
#
# ### The best prediction is not quite the best baseline
#
# It is natural to train $f$ to predict $G_t$ as well as possible. The paper points out that this is not
# exactly the right target. The windows of neighbouring flips overlap, so the terms $Z_t(G_t - f_t)$ are
# correlated over time, and the variance of their sum involves the cross terms. Minimising it over
# functions of the information $I_t$ available before flip $t$ gives
#
# $$f^\ast_t = \tfrac14\, E\Big[Z_t \sum_s Z_s G_s \,\Big|\, I_t\Big] = E[G_t \mid I_t] + \tfrac14 \sum_{s \neq t} E[Z_t Z_s G_s \mid I_t].$$
#
# The second piece is mostly about recent flips. For $s = t - j$, flip $s$ is already known and flip $t$
# still moves the window $G_s$ by some amount, so the optimal baseline leans on the recent coins
# themselves, by an amount proportional to that spill-over. To see it at work we use 200 cities as a
# pilot, fit both the best linear prediction and the best linear baseline on the same features (history
# plus the last eight flips), and grade both on the other 200. We do it for our voucher and for one that
# lifts orders by 50%.

# %%
def variance_optimal(lift, Y, P, Q, f_hist, train=slice(0, 200), test=slice(200, 400)):
    """Best linear prediction of G_t against the best linear baseline, on the same features (history and the
    last eight flips), fitted on 200 randomised cities and graded on the other 200."""
    r = window_sum(Y, K, L) - f_hist
    X = np.concatenate([history_features(P, Q, prof_P, prof_Q), lagged(Z / 2, range(1, 9)), np.ones((R, T, 1))], -1)
    F = X[train].reshape(-1, X.shape[-1])
    A = F.T @ F + 1e-6 * len(F) * np.eye(F.shape[1])
    v = Z * r
    past = sum(np.c_[np.zeros((R, j)), v[:, :-j]] for j in range(1, 13))   # earlier terms of the sum over s
    b_pred = np.linalg.solve(A, F.T @ r[train].ravel())
    b_shift = np.linalg.solve(A, F.T @ (Z * past / 4)[train].ravel())      # the cross-time part of f*
    out, est = {}, {}
    for name, b in (("best prediction", b_pred), ("variance-optimal", b_pred + b_shift)):
        u = r[test] - X[test] @ b
        est[name] = (Z[test] * u).mean(1)
        out[name] = {"lift": lift, "prediction RMSE": np.sqrt((u**2).mean()), "mean": est[name].mean(),
                     "sd of the estimate": est[name].std()}
    pick = np.random.default_rng(0).integers(0, 200, (2000, 200))
    ratio = est["variance-optimal"][pick].std(1) / est["best prediction"][pick].std(1)
    return pd.DataFrame(out).T, ratio, b_shift[-9:-1]


tabs = []
for lift in (LIFT, 0.5):
    data = (Y, P, Q, f_hist) if lift == LIFT else (lambda d: (*d, baselines(*d)[1]))(simulate(13, W, lift=lift))
    tab, ratio, shift = variance_optimal(lift, *data)
    tabs.append(tab)
    print(f"lift {lift}: sd ratio {tab['sd of the estimate'].iloc[1] / tab['sd of the estimate'].iloc[0]:.3f}"
          f" (bootstrap s.e. {ratio.std():.3f}); shift put on the last eight flips {shift.round(1)}")
del data
print(pd.concat(tabs).round(2).to_string())

# %% [markdown]
# The formula does what it says. The variance-optimal baseline is a **worse** predictor (RMSE 30.3
# against 29.8, and 42.1 against 38.8 with the stronger voucher) and gives a **tighter** estimate: 2%
# tighter for our voucher, a gain about the size of its own bootstrap error, and 11% (standard error 2.5
# points) for the 50% voucher. The shift falls on the last four flips, the ones whose forward windows
# still contain interval $t$, and is close to nothing on the four before those. For the small effects
# most marketplaces test, a good prediction is all one needs. With large effects the correction is worth
# having, though it needs randomised pilot data, which four voucher-free weeks are not. We carry on with
# the plain history baseline.
#
# ## E · Intervals
#
# ### Neighbouring terms are not independent
#
# The estimate is an average of $\psi_t = Z_t(G_t - f_t)$, and neighbours share outcomes. The paper uses
# a Newey-West long-run variance with bandwidth $H = k + l + 3$, ten lags here, and discusses a version
# that does not subtract the mean of $\psi$ and is therefore a little conservative. We compute both for
# the three baselines, check their coverage of the truth over the 400 cities, and do the same with no
# lags at all.

# %%
H_NW = K + L + 3


def newey_west_se(psi, H, centred=True):
    """Bartlett-weighted long-run standard error of each row's mean."""
    u = psi - psi.mean(1, keepdims=True) if centred else psi
    n = u.shape[1]
    s = (u * u).mean(1)
    for h in range(1, H + 1):
        s = s + 2 * (1 - h / (H + 1)) * (u[:, h:] * u[:, :-h]).sum(1) / n
    return np.sqrt(np.maximum(s, 0) / n)


rows, width = [], {}
for name, v in psi.items():
    e = v.mean(1)
    for centred in (True, False):
        se = newey_west_se(v, H_NW, centred)
        if centred:
            width[name] = 3.92 * se
        rows.append({"baseline": name, "centred": centred, "lead's city": f"{e[ME]:.2f} +/- {1.96 * se[ME]:.2f}",
                     "median width": np.median(3.92 * se), "mean s.e. / sd": se.mean() / e.std(),
                     "covers truth": (np.abs(e - TAU) < 1.96 * se).mean(),
                     "covers naive": (np.abs(e - naive.mean()) < 1.96 * se).mean(),
                     "excludes zero": (np.abs(e) > 1.96 * se).mean(),
                     "excludes break-even": (e + 1.96 * se < NEED).mean()})
print(pd.DataFrame(rows).set_index(["baseline", "centred"]).round(3).to_string())
short = newey_west_se(psi["history"], 0)
e = psi["history"].mean(1)
print(f"no lags at all (H = 0), history baseline: mean s.e. / sd {short.mean() / e.std():.2f},"
      f" covers the truth {(np.abs(e - TAU) < 1.96 * short).mean():.1%}")
print(f"median width ratio, no baseline / time of week: {np.median(width['no baseline'] / width['time of week']):.1f};"
      f" time of week / history: {np.median(width['time of week'] / width['history']):.2f}")
part = {"meal hours": psi["history"] * meal, "quiet hours": psi["history"] * ~meal}
for (name, v), tr in zip(part.items(), TAU_PART):
    e, se = v.mean(1), newey_west_se(v, H_NW)
    print(f"flips in {name}: lead's city {e[ME]:.2f} (s.e. {se[ME]:.2f}); 400 cities: mean {e.mean():.2f}, sd {e.std():.2f},"
          f" truth {tr:.2f}, coverage {(np.abs(e - tr) < 1.96 * se).mean():.1%}")

# %% [markdown]
# The standard errors match the actual spread to within about 2%, and 95% intervals with the history
# baseline cover the truth in 95.2% of cities, with a Monte Carlo error of about one point. The paper
# reports 95.2% too, in a different check: 200 re-randomisations of real data under no effect. Leaving
# $\psi$ uncentred widens the intervals by 1%, because the effect is tiny next to the noise in a single
# window. The lags turn out not to matter here either. With $H = 0$ the coverage is the same, since
# after a good baseline the cross terms nearly cancel in this city. That is a fact about this city and
# this voucher. With a stronger one, part D found cross terms large enough to exploit, and we would keep
# the lags.
#
# The narrowing can be set beside the paper's. A time-of-week baseline makes the median interval 9.9
# times narrower than none (the paper: 5.3), and the history baseline another 1.94 times (the paper:
# 2.2, from a transformer over a time-of-week baseline). The numbers measure how predictable each
# marketplace is, and their closeness says nothing about whether ours resembles Uber's. We think the
# first ratio is larger here because our city's demand follows the clock more faithfully than a real
# one.
#
# For the lead's own city the estimate is **2.94 plus or minus 1.99**. Zero is excluded, the dashboard's
# 8.2 is far outside, and the break-even gain of 4.82 lies just inside the upper end. In 46% of the
# cities the interval would exclude it. The last two lines split the flips by time of day, which answers
# "what if we only switch it on then?". Quiet-hour flips give 3.0 (standard error 0.8) for a truth of
# 2.78, with 95.5% coverage. For meal-hour flips the coverage falls to 86%: the window ends after four
# intervals and misses the small rebound that follows, a truncation bias of about $-0.4$ that is large
# next to a standard deviation of 0.5. The biases of the two parts offset each other in the total. That
# is worth remembering whenever a truncation that looks harmless overall is reused on a subgroup.
#
# ## F · A model of the displacement
#
# ### What we know that the estimator does not
#
# The policy gradient assumes nothing about how a flip spreads to its neighbours, and pays for that by
# adding up eight noisy intervals per flip as if each could hold anything. We know more than that. An
# extra order can push out another order, or none. It cannot push out two. And the orders it pushes out
# are close by. A model can say this.
#
# Let $m_t$ be the usual level of completed orders at that time of week, from the earlier weeks. We
# write the flip's effect as a kernel over lags $j = -3, \dots, 12$, proportional to the usual level at
# the time of the flip and different for meal and quiet hours,
#
# $$Y_t = m_t + \sum_{j=-3}^{12} \beta_{s(t-j),\,j}\; m_{t-j}\,(W_{t-j} - \tfrac12) + \sqrt{m_t}\,(\text{shift}_{s(t)} + e_t),$$
#
# with $e_t$ an autoregression of order eight whose coefficients depend on the part of the day $s(t)$.
# The autoregression plays the role of the history baseline: it learns how today departs from usual and
# carries that forward.
#
# The kernel carries the physics. In the interval itself, $\beta_{s,0} = \text{lift}_s$. Everywhere
# else,
#
# $$\beta_{s,j} = -\,\text{lift}_s \times \text{share}_s \times w_{s,j}, \qquad \text{share}_s \in [0, 1], \quad \sum_{j \neq 0} w_{s,j} = 1,$$
#
# so $\text{share}$ is the fraction of extra orders taken from the neighbours, and the total effect of a
# flip is $\text{lift} \times (1 - \text{share})$. The prior on $\text{share}$ is uniform: we have a
# bound, and no opinion inside it. (An earlier draft used Beta(2, 2), which pulled both parts of the day
# towards one half and biased them in opposite directions; the uniform prior was adopted after we saw
# that in a pilot of 60 cities.) $\text{lift}$ is HalfNormal(0.2), which allows a voucher to lift orders
# by up to about 40%. The weights are a softmax of a smooth random curve around a log-linear decay, so
# that displacement tends to fade with distance and adjacent lags look alike, without forcing a shape.
#
# One warning about what is **not** in the model. The queue at the start of interval $t$ served us well
# in part D, and it would be tempting to add it here as a covariate. It would be a mistake. The queue is
# the channel through which earlier flips act, so conditioning on it would erase the displacement we
# want to measure. As a baseline for flip $t$ alone the queue is safe, since it was set before the coin;
# as a regressor beside earlier flips it is a post-treatment variable. The policy gradient can use it
# and the regression cannot.
#
# We look at the prior first.

# %%
BACK, FWD, P_AR = 3, 12, 8
LAG = np.arange(-BACK, FWD + 1)
OTHER = LAG[LAG != 0]
part_of = np.where(meal, 0, 1)
coords = {"part": ["meal", "quiet"], "lag": LAG, "other_lag": OTHER, "ar": np.arange(1, P_AR + 1), "t": np.arange(T)}

log_w = np.log(np.r_[0.4, 0.6, 0.8, 0.8 ** np.arange(FWD)])            # displacement fades with distance
C = np.exp(-0.5 * ((OTHER[:, None] - OTHER) / 1.5) ** 2) + 1e-4 * np.eye(len(OTHER))
C_chol = np.linalg.cholesky(C)                                         # and neighbouring lags are alike


def design(W, m):
    """Column (part, j): the flip j intervals ago times the usual orders then, scaled like the outcome."""
    X = np.zeros((T, 2, len(LAG)))
    for s, mask in enumerate((meal, ~meal)):
        dose = (W - 0.5) * m * mask
        for i, j in enumerate(LAG):
            X[max(j, 0):T + min(j, 0), s, i] = dose[max(-j, 0):T - max(j, 0)]
    return (X / np.sqrt(m)[:, None, None]).reshape(T, -1)


def kernel_prior():
    lift = pm.HalfNormal("lift", 0.2, dims="part")                     # extra orders in the interval itself
    share = pm.Beta("share", 1.0, 1.0, dims="part")                    # share of them taken from neighbours
    u = pm.Normal("u", 0.0, 1.0, dims=("part", "other_lag"))
    w = pm.math.softmax(log_w + pt.dot(u, C_chol.T), axis=1)           # where the displaced orders sat
    taken = -(lift * share)[:, None] * w
    return pm.Deterministic("kernel", pt.concatenate([taken[:, :BACK], lift[:, None], taken[:, BACK:]], axis=1),
                            dims=("part", "lag"))


def exposure(m):
    return np.array([(m * meal).mean(), (m * ~meal).mean()])


with pm.Model(coords=coords):                                          # the prior alone, no data
    kernel_prior()
    prior = pm.sample_prior_predictive(4000, random_seed=RANDOM_SEED).prior
gain = ((prior["lift"] * (1 - prior["share"])).values * exposure(level[ME])).sum(-1).ravel()
taken = np.abs(prior["kernel"].sel(part="meal", lag=OTHER).values.reshape(-1, len(OTHER)))
taken = taken / taken.sum(1, keepdims=True)
late = taken[:, OTHER > 4].sum(1)
print("prior on the total effect, 5/50/95%:", np.quantile(gain, [0.05, 0.5, 0.95]).round(1),
      f"orders per interval, on a base of {level[ME].mean():.0f}")
print(f"prior share of the displacement that hits earlier orders: mean {taken[:, :BACK].sum(1).mean():.2f};"
      f" more than four intervals later: mean {late.mean():.2f},"
      f" 90% between {np.quantile(late, 0.05):.2f} and {np.quantile(late, 0.95):.2f}")

# %% [markdown]
# Before seeing data the model puts the total effect between 0.6 and 12 orders per interval (90%), with
# a median of 4. That covers both the dashboard's answer and almost nothing, and leaves no room for a
# voucher that loses orders. Displacement may fall mostly within the first four intervals or mostly
# after them.
#
# We fit the lead's two weeks twice. The first version has two noise levels, one per part of the day.
# The second gives each clock hour its own, partially pooled.

# %%
clock = np.floor(hour).astype(int)
z = (Y[ME] - level[ME]) / np.sqrt(level[ME])
X = design(W[ME], level[ME])


def flip_model(noise):
    """Scaled orders = displacement kernel + autoregressive errors. `noise`: one scale per part of the day,
    or one per clock hour with partial pooling."""
    with pm.Model(coords={**coords, "clock": np.arange(24)}) as m:
        kernel = kernel_prior()
        shift = pm.Normal("shift", 0.0, 1.0, dims="part")              # these weeks against the earlier ones
        phi = pm.Normal("phi", 0.0, 0.3, dims=("part", "ar"))
        if noise == "part":
            sigma = pm.HalfNormal("sigma", 2.0, dims="part")[part_of]
        else:
            spread = pm.HalfNormal("spread", 0.5)
            raw = pm.Normal("raw", 0.0, 1.0, dims="clock")
            typical = pm.HalfNormal("typical", 2.0)
            sigma = pm.Deterministic("sigma", typical * pt.exp(spread * raw), dims="clock")[clock]
        resid = z - pt.dot(X, kernel.flatten()) - shift[part_of]
        past = pt.stack([resid[P_AR - j:T - j] for j in range(1, P_AR + 1)], axis=1)
        mean = (past * phi[part_of[P_AR:]]).sum(1)
        pm.Potential("loglik", pm.logp(pm.Normal.dist(mean, sigma[P_AR:]), resid[P_AR:]).sum())
        pm.Deterministic("tau_part", m["lift"] * (1 - m["share"]) * exposure(level[ME]), dims="part")
        pm.Deterministic("tau", m["tau_part"].sum())
    return m


fits = {}
for noise in ("part", "clock"):
    t0 = time.time()
    with flip_model(noise):
        fits[noise] = pm.sample(random_seed=RANDOM_SEED, progressbar=False)
    s_all = az.summary(fits[noise], round_to=4)
    print(f"noise by {noise}: nutpie, {fits[noise].posterior.attrs.get('tuning_steps')} tuning steps,"
          f" {time.time() - t0:.0f} s; divergences {int(fits[noise].sample_stats['diverging'].sum())},"
          f" max r_hat {s_all['r_hat'].max():.3f}, min bulk ESS {s_all['ess_bulk'].min():.0f},"
          f" min tail ESS {s_all['ess_tail'].min():.0f}")

# %% [markdown]
# Both fits are clean: 400 tuning steps under nutpie, no divergences, $\hat R$ at most about 1.01, and
# bulk effective sample sizes in the hundreds at least. Whether they describe the city is a separate
# question. We simulate 200 replicated fortnights from each posterior, running the autoregressive errors
# forward, and compare two features the interval depends on: how spread out orders are at each hour, and
# how long departures from usual persist.

# %%
def replicate(idata, noise, n=200):
    """Posterior predictive series: the kernel's mean plus autoregressive errors simulated forward."""
    post = az.extract(idata, var_names=["kernel", "shift", "phi", "sigma"], num_samples=n, random_seed=RANDOM_SEED)
    get = lambda v, *d: post[v].transpose("sample", *d).values
    mean = get("kernel", "part", "lag").reshape(n, -1) @ X.T + get("shift", "part")[:, part_of]
    ph, sg = get("phi", "part", "ar"), get("sigma", noise)[:, part_of if noise == "part" else clock]
    eps = np.random.default_rng(RANDOM_SEED).normal(size=(n, T))
    err = np.zeros((n, T + P_AR))
    for t in range(T):
        err[:, t + P_AR] = (ph[:, part_of[t]] * err[:, t:t + P_AR][:, ::-1]).sum(1) + sg[:, t] * eps[:, t]
    return mean + err[:, P_AR:]


def acf(v, lags):
    v = v - v.mean(-1, keepdims=True)
    return np.stack([(v[..., j:] * v[..., :v.shape[-1] - j]).mean(-1) for j in lags], -1) / (v**2).mean(-1)[..., None]


H_LAG = np.arange(1, 25)
band = lambda a: np.quantile(a, [0.025, 0.975], 0)
sd_obs = np.array([z[clock == h].std() for h in range(24)])
ac_obs = acf(z, H_LAG)
sd_band, ac_band = {}, {}
for noise, fit in fits.items():
    z_rep = replicate(fit, noise)
    sd_band[noise] = band(np.stack([z_rep[:, clock == h].std(1) for h in range(24)], 1))
    ac_band[noise] = band(acf(z_rep, H_LAG))
    ok_s = (sd_obs >= sd_band[noise][0]) & (sd_obs <= sd_band[noise][1])
    ok_a = (ac_obs >= ac_band[noise][0]) & (ac_obs <= ac_band[noise][1])
    t_ = fit.posterior["tau"].values
    print(f"noise by {noise}: spread inside the 95% band in {ok_s.sum()} of 24 clock hours, autocorrelation at"
          f" {ok_a.sum()} of {len(H_LAG)} lags; total effect {t_.mean():.2f} (sd {t_.std():.2f})")
idata = fits["clock"]
print(az.summary(idata, var_names=["tau", "tau_part", "lift", "share", "shift", "typical", "spread"], ci_prob=0.95,
                 round_to=3).to_string())

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), width_ratios=[1.5, 1, 1])
ax = axes[0]
kd = idata.posterior["kernel"]
for s, (name, c, off, key) in enumerate((("meal", RED, -0.17, "meal hours"), ("quiet", BLUE, 0.17, "quiet hours"))):
    d = kd.sel(part=name).values.reshape(-1, len(LAG)) * exposure(level[ME])[s] / (meal.mean(), 1 - meal.mean())[s]
    lo_, hi_ = np.quantile(d, [0.025, 0.975], 0)
    ax.vlines(LAG + off, lo_, hi_, color=c, lw=5, alpha=0.4)
    ax.plot(LAG + off, d.mean(0), "o" if s == 0 else "s", color=c, ms=4, label=f"posterior, {key}")
    ax.plot(LAG + off, pulse[key][(PULSE >= -BACK) & (PULSE <= FWD)], "_", color=INK, ms=11, mew=2,
            label="true pulse response" if s else None)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(range(-3, 13, 3))
ax.set_xlabel("intervals after the flip")
ax.set_ylabel("change in completed orders")
ax.legend(fontsize=8)
ax.set_title("The shape of the displacement")
ax = axes[1]
ax.fill_between(range(24), *sd_band["clock"], color=LIGHT, step="mid", label="95% predictive, 24 noise levels")
ax.plot(range(24), sd_band["part"][0], color=ORANGE, lw=1, ls="--", drawstyle="steps-mid")
ax.plot(range(24), sd_band["part"][1], color=ORANGE, lw=1, ls="--", drawstyle="steps-mid", label="95% predictive, 2 noise levels")
ax.plot(range(24), sd_obs, "o", color=INK, ms=4, label="observed")
ax.set_ylim(0, None)
ax.set_xticks(range(0, 25, 6))
ax.set_xlabel("hour of the day")
ax.set_ylabel("sd of scaled orders")
ax.legend(fontsize=8)
ax.set_title("Check: spread by hour")
ax = axes[2]
ax.fill_between(H_LAG, *ac_band["clock"], color=LIGHT, label="95% predictive")
ax.plot(H_LAG, ac_obs, "o", color=INK, ms=4, label="observed")
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(range(0, 25, 6))
ax.set_xlabel("lag, intervals")
ax.set_ylabel("autocorrelation")
ax.legend(fontsize=8)
ax.set_title("Check: memory");

# %% [markdown]
# The memory of the series is reproduced at all 24 lags by both versions. The spread is another matter.
# With two noise levels only 12 of the 24 clock hours fall inside their 95% bands; the model is too
# noisy at night and misses the shoulders of the rush. With a level per hour the count rises to about
# 16, better and still not good: from 1:00 to 5:00 the city is quieter than the model thinks, and a few
# other hours do not fit. We think the cause is the square-root scaling, which is right for the
# randomness of counts and wrong for a mood that moves demand in proportion. The total effect barely
# responds to the change, 3.2 against 3.1, so we use the second version, knowing that it overstates the
# noise at night.
#
# The kernel is the reward. At meal hours the posterior (red) finds a gain of about 13 to 14 orders in
# the interval itself, losses before and after it, and the largest ones in the first two or three
# intervals, close to the pulse response that no analyst could observe (black ticks). It puts the share
# of extra orders taken from neighbours at **0.90**, 95% interval 0.71 to nearly 1. In quiet hours it
# finds a gain near 6, a share of about a third and a wide interval, 0.01 to 0.8. What it cannot draw is
# the small rebound five to eight intervals after a meal-hour flip, because the bound forbids positive
# values away from the flip.
#
# For the lead's city the total effect is **3.1** with a posterior standard deviation of 1.0 and a 95%
# interval of about 1 to 4.8. That is the same answer as the augmented gradient's, with much the same
# uncertainty.
#
# ### One hundred cities
#
# One city cannot tell us whether the model is any good, so we run it on the first hundred. A full fit
# takes about half a minute, too long to repeat. For the replicates we estimate the autoregression and
# the hourly noise levels by least squares, filter the data with them, and give PyMC only the resulting
# $X'X$ and $X'z$. The priors and kernel are unchanged, the model is compiled once, and each fit takes a
# fraction of a second. We check the shortcut against the full model on the lead's city. Beside it we
# put plain least squares on the same filtered data and the same lags, to see what the prior
# contributes.

# %%
def whitened(z, X):
    """Filter outcome and design with an autoregression fitted to least-squares residuals, by part of the day,
    scale by clock hour,
    and return X'X and X'z with the two intercepts projected out."""
    A = np.c_[X, meal, ~meal] * 1.0
    r = z - A @ np.linalg.lstsq(A, z, rcond=None)[0]
    lag = lambda M, j: np.concatenate([np.zeros_like(M[:j]), M[:-j]])
    past = np.stack([lag(r, j) for j in range(1, P_AR + 1)], 1)
    zw, Aw = z.copy(), A.copy()
    for m_ in (meal, ~meal):
        ph = np.linalg.lstsq(past[m_], r[m_], rcond=None)[0]
        inn = r - past @ ph
        sd = np.array([inn[clock == h].std() for h in clock[:DAY:12]])[clock[m_]]
        zw[m_] = (z - sum(ph[j - 1] * lag(z, j) for j in range(1, P_AR + 1)))[m_] / sd
        Aw[m_] = (A - sum(ph[j - 1] * lag(A, j) for j in range(1, P_AR + 1)))[m_] / sd[:, None]
    zw, Aw = zw[P_AR:], Aw[P_AR:]
    N = Aw[:, -2:]
    proj = lambda V: V - N @ np.linalg.solve(N.T @ N, N.T @ V)
    Xw, zw = proj(Aw[:, :-2]), proj(zw)
    return Xw.T @ Xw, Xw.T @ zw


with pm.Model(coords=coords) as quick:
    XtX = pm.Data("XtX", np.eye(2 * len(LAG)))
    Xtz = pm.Data("Xtz", np.zeros(2 * len(LAG)))
    b = kernel_prior().flatten()
    pm.Potential("loglik", pt.dot(Xtz, b) - 0.5 * pt.dot(b, pt.dot(XtX, b)))
quick_c = nutpie.compile_pymc_model(quick)


def quick_fit(Y1, W1, m, seed, draws=500):
    A, g = whitened((Y1 - m) / np.sqrt(m), design(W1, m))
    d = nutpie.sample(quick_c.with_data(XtX=A, Xtz=g), draws=draws, tune=400, chains=2, cores=2, seed=seed,
                      progress_bar=False)
    tp = (d.posterior["lift"] * (1 - d.posterior["share"])).values * exposure(m)
    rhat = max(float(az.rhat(d.posterior[v]).max()) for v in ("lift", "share"))
    return np.concatenate([tp.sum(-1, keepdims=True), tp], -1).reshape(-1, 3), int(d.sample_stats.diverging.sum()), rhat


d0, _, _ = quick_fit(Y[ME], W[ME], level[ME], 0, draws=2000)
full = np.r_[idata.posterior["tau"].values.mean(), idata.posterior["tau"].values.std()]
print(f"lead's city, total effect: full model {full[0]:.2f} (sd {full[1]:.2f}),"
      f" quick version {d0[:, 0].mean():.2f} (sd {d0[:, 0].std():.2f})")
N_FIT = 100
targets = np.r_[TAU, TAU_PART]
need_quiet = truth.loc["quiet hours only", "gain needed"]
t0, fit_mean, fit_sd, covers, div, rhats, p_pay, free = time.time(), [], [], [], 0, [], [], []
for i in range(N_FIT):
    d, dv, rh = quick_fit(Y[i], W[i], level[i], i)
    A, g = whitened((Y[i] - level[i]) / np.sqrt(level[i]), design(W[i], level[i]))
    tp = np.linalg.solve(A, g).reshape(2, -1).sum(1) * exposure(level[i])      # same lags, no prior at all
    free.append(np.r_[tp.sum(), tp])
    lo_, hi_ = np.quantile(d, [0.025, 0.975], 0)
    fit_mean.append(d.mean(0))
    fit_sd.append(d.std(0))
    covers.append((lo_ <= targets) & (targets <= hi_))
    p_pay.append([(d[:, 0] > NEED).mean(), (d[:, 2] > need_quiet).mean()])
    div, rhats = div + dv, rhats + [rh]
fit_mean, fit_sd, covers, p_pay = map(np.array, (fit_mean, fit_sd, covers, p_pay))
print(f"{N_FIT} quick fits in {time.time() - t0:.0f} s; divergences {div}, largest r_hat {max(rhats):.3f},"
      f" {np.mean(np.array(rhats) > 1.01):.0%} above 1.01")
h = psi["history"][:N_FIT]
atpg = np.stack([h.mean(1), (h * meal).mean(1), (h * ~meal).mean(1)], 1)
cols = pd.MultiIndex.from_product([["all day", "meal flips", "quiet flips"]])
rows = {}
for name, e in (("augmented policy gradient", atpg), ("same lags, least squares", np.array(free)), ("PyMC", fit_mean)):
    err_ = e - targets
    rows[name, "bias"], rows[name, "MC s.e."] = err_.mean(0), err_.std(0) / N_FIT**0.5
    rows[name, "sd"], rows[name, "RMSE"] = err_.std(0), np.sqrt((err_**2).mean(0))
rows["PyMC", "posterior sd"], rows["PyMC", "95% coverage"] = fit_sd.mean(0), covers.mean(0)
print(pd.DataFrame(rows, index=["all day", "meal flips", "quiet flips"]).T.round(2).to_string())
print(f"correlation of the two estimators' errors, all day: {np.corrcoef(atpg[:, 0], fit_mean[:, 0])[0, 1]:.2f}")

# %% [markdown]
# The shortcut agrees with the full model to within a tenth of an order. All hundred fits run without a
# divergence; 9% have an $\hat R$ slightly above 1.01, the largest 1.02, with two short chains each.
#
# The model's all-day errors have a standard deviation of **0.53**, against 0.86 for the augmented
# policy gradient on the same hundred cities, and an RMSE of 0.54 against 0.88. More than a third of the
# error has gone, an improvement that would cost the policy gradient more than twice as many weeks of
# flips. The gain comes from the prior on the kernel. Least squares on the same lags, with no prior, is
# unbiased and has a standard deviation of 1.71, twice the policy gradient's: sixteen free lags are too
# many for two weeks. The bound does much of the work. At meal hours, where nearly everything is
# displaced, knowing that the total cannot be negative pins it down (RMSE 0.15 against 0.72). In quiet
# hours the model is a little too pessimistic, with a bias of $-0.16$, and still ahead (0.53 against
# 0.75).
#
# The posterior does not claim as much as it delivers. Its standard deviation averages 0.86, and its 95%
# intervals cover in 99 or 100 cities out of a hundred. The prior spreads belief over the whole range of
# shares, while our city sits where the bound helps, so the estimates scatter less than the posterior
# expects. We would not shrink the intervals to match. In a city where the bound helped less, they would
# be needed.
#
# And the price is plain. If the bound is wrong the model is wrong, and randomisation will not rescue it
# as it rescues the policy gradient. A voucher that makes customers tell their friends, who order twenty
# minutes later, has a positive tail that this model would have to deny.
#
# ## G · Where the short windows miss
#
# ### A slope is not a step
#
# Everything so far estimates $J'(1/2)$, the effect of a slightly more generous coin in a city that is
# already half switched on. The director wants $J(1) - J(0)$. For a small voucher the curve between is
# nearly straight. We make the voucher stronger, up to one that triples orders, and compute both sides
# from twin cities, with the slope taken between $p = 0.4$ and $p = 0.6$.

# %%
def curve(lift, ps=(0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0), n=300):
    U = np.random.default_rng(30).random((n, T))                       # the same uniform draws at every p
    return {p: simulate(31, (U < p) * 1.0, lift=lift)[0] for p in ps}


by_hour = lambda A: np.array([A[:, clock == h].mean() for h in range(24)])
rows = []
for lift in (0.15, 0.5, 1.0, 2.0):
    J = curve(lift)
    local, whole = (J[0.6] - J[0.4]).mean() / 0.2, (J[1.0] - J[0.0]).mean()
    lh, wh = by_hour((J[0.6] - J[0.4]) / 0.2), by_hour(J[1.0] - J[0.0])
    one = (J[0.6] - J[0.4]).mean(1) / 0.2 - (J[1.0] - J[0.0]).mean(1)
    rows.append({"lift": lift, "J(1) - J(0)": whole, "J'(1/2)": local, "difference": one.mean(),
                 "MC s.e.": one.std() / 300**0.5, "relative": one.mean() / whole,
                 "worst hour, over": (lh - wh).max(), "worst hour, under": (lh - wh).min()})
    if lift == 1.0:
        g_ = (J[0.6] - J[0.4]) / 0.2 - (J[1.0] - J[0.0])
        se_big = np.array([g_[:, clock == h].mean(1).std() for h in range(24)]) / 300**0.5
        J_big, lh_big, wh_big = {p: v.mean() for p, v in J.items()}, lh, wh
    del J
print(f"largest Monte Carlo s.e. of an hourly gap at lift 1: {se_big.max():.2f}")
print(pd.DataFrame(rows).set_index("lift").round(3).to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
ax = axes[0]
ps = np.array(list(J_big))
js = np.array(list(J_big.values()))
ax.plot(ps, js, "o-", color=BLUE, lw=2, label="J(p): orders when a share p is on")
ax.plot([0, 1], [js[0], js[-1]], color=RED, lw=1.5, label="chord from never on to always on")
slope = (J_big[0.6] - J_big[0.4]) / 0.2
ax.plot([0, 1], J_big[0.5] + slope * (np.array([0, 1]) - 0.5), color=INK, lw=1.3, ls="--", label="local slope at p = 1/2")
ax.set_xlabel("share of intervals switched on, p")
ax.set_ylabel("orders per interval")
ax.legend(fontsize=8)
ax.set_title("A voucher that doubles demand")
ax = axes[1]
ax.bar(np.arange(24), lh_big - wh_big, yerr=1.96 * se_big, color=PURPLE, alpha=0.75, ecolor=INK,
       error_kw={"lw": 1})
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(range(0, 25, 6))
ax.set_xlabel("hour of the day")
ax.set_ylabel("slope minus true effect")
ax.set_title("The gap, hour by hour");

# %% [markdown]
# We expected a large gap and found a modest one. For our voucher the slope is 0.5% below the full
# effect. When the lift is 50% it is 1% below, when demand doubles 3%, and when it triples 4%. The curve
# in the left panel does bend, and the slope at the midpoint still nearly equals the chord, because for
# a quadratic curve the two are identical; only the third derivative and beyond can separate them.
# Choosing $p = 1/2$ buys that protection.
#
# The averages hide the failure. The right panel splits the gap by hour for the voucher that doubles
# demand, and it is concentrated around the edges of the rushes: 11:00, 13:00 to 15:00, and the end of
# dinner. At 15:00 the slope understates the full effect by more than four orders per interval, while
# the hours with a positive gap are mostly within their Monte Carlo error. We think those are the hours
# in which half a voucher and a full voucher leave the city on different sides of its capacity. For a
# strong intervention, a local slope is a poor guide to any single hour near that edge, and a city that
# spent its whole day there would feel it in the total.
#
# ### A voucher that borrows from tonight
#
# The second miss is more dangerous. Short windows are justified by the queue's short memory. Customers
# may have a longer one. Suppose 60% of the orders the voucher brings in are not new: someone who would
# have ordered later today orders now, because the voucher is there. In `simulate`, `borrow = 0.6`
# removes those orders from the visits of the next few hours, at a rate that halves about every two
# hours. We rerun the flips, three switchbacks and the PyMC model in 200 such cities (40 for PyMC).

# %%
BORROW, RB = 0.6, 200
on2, off2 = np.ones((RB, T)), np.zeros((RB, T))
tau_b = (simulate(40, on2, borrow=BORROW)[0] - simulate(40, off2, borrow=BORROW)[0]).mean()
est = {}
Wq = W[:RB]
Yb, Pb, Qb = simulate(41, Wq, borrow=BORROW)
est["5-minute difference in means"] = diff_in_means(Yb, Wq)
f_b = baselines(Yb, Pb, Qb)[1]
est["augmented gradient, k = 4"] = (Z[:RB] * (window_sum(Yb, K, L) - f_b)).mean(1)
for b in (24, 96, 288):
    Ws = np.repeat((coin.random((RB, T // b)) < 0.5) * 1.0, b, axis=1)
    est[f"{b // 12}-hour switchback, adjusted"] = diff_in_means(simulate(42 + b, Ws, borrow=BORROW)[0] - level[:RB], Ws)
est["PyMC, first 40 cities"] = np.array([quick_fit(Yb[i], Wq[i], level[i], i)[0][:, 0].mean() for i in range(40)])
print(f"true effect when {BORROW:.0%} of voucher orders are borrowed from the next few hours: {tau_b:.2f}")
print(pd.DataFrame({k: {"mean": e.mean(), "MC s.e.": e.std() / len(e) ** 0.5, "sd": e.std(), "bias": e.mean() - tau_b}
                    for k, e in est.items()}).T.round(2).to_string())
del on2, off2, Yb, Pb, Qb, f_b

# %% [markdown]
# The true effect falls to **0.69** orders per interval. The five-minute comparison says 8.4, as if
# nothing had happened. The augmented gradient says 2.9 and the PyMC model 3.0, each about as tight as
# before and each four times too large. Widening $k$ to 36 would find most of the missing orders and,
# going by part C, cost several times the noise. The two-hour switchback is no better, at 3.1. Only
# longer blocks start to see it, 1.9 with eight hours and 1.3 with whole days, and with whole days the
# spread is 1.5.
#
# No analysis of short windows can detect this from the inside, because the evidence lies outside the
# window. The paper states the requirement as mixing: the marketplace must forget a flip quickly. That
# is a claim about couriers and about customers, and the queue only testifies for the couriers. The
# remedy is a second, slower experiment, or a look at whether the customers who used a voucher order
# less later on.
#
# ## H · Launch, or not?
#
# We put the lead's city into dollars. A gain of $\Delta$ orders per interval earns \$6 each, and the
# voucher costs \$0.45 on every completed order in the hours it is on. The level without vouchers is
# read from the experiment itself: its average sits halfway between never on and always on, so $J(0)
# \approx \bar Y - \hat\tau / 2$, the paper's level reference. We do this for the proposal on the table,
# all day, and for quiet hours only.

# %%
on_hours = {"all day": np.ones(T, bool), "quiet hours only": ~meal}
draws = {"all day": idata.posterior["tau"].values.ravel(),
         "quiet hours only": idata.posterior["tau_part"].sel(part="quiet").values.ravel()}
grad = {"all day": psi["history"][[ME]], "quiet hours only": psi["history"][[ME]] * ~meal}


def daily_profit(gain, on):
    """Dollars a day: margin on the orders gained, less the voucher on every order in the switched-on hours.
    The experiment's average sits halfway between never on and always on, hence plus half the gain."""
    return DAY * (MARGIN * gain - VOUCHER * ((Y[ME] * on).mean() + gain / 2))


g_rng = np.random.default_rng(RANDOM_SEED)
rows, money = {}, {}
for name, on in on_hours.items():
    key = {"all day": "always on"}.get(name, name)
    v = grad[name]
    pg = v.mean() + newey_west_se(v, H_NW)[0] * g_rng.normal(size=4000)
    for lab, d in (("PyMC", draws[name]), ("policy gradient, normal approx.", pg)):
        m_ = daily_profit(d, on)
        rows[name, lab] = {"gain": d.mean(), "sd": d.std(), "profit, $ per day": m_.mean(),
                           "5%": np.quantile(m_, 0.05), "95%": np.quantile(m_, 0.95), "P(pays)": (m_ > 0).mean(),
                           "true profit": truth.loc[key, "profit, $ per day"]}
        if lab == "PyMC":
            money[name] = m_
print(f"on minus off, taken at face value: ${daily_profit(naive[ME], on_hours['all day']):,.0f} a day")
print(pd.DataFrame(rows).T.round(2).to_string())
print(f"across the first {N_FIT} cities, P(pays) from the model: all day median {np.median(p_pay[:, 0]):.2f}"
      f" (above one half in {(p_pay[:, 0] > 0.5).mean():.0%}); quiet hours median {np.median(p_pay[:, 1]):.2f}"
      f" (above one half in {(p_pay[:, 1] > 0.5).mean():.0%})")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), width_ratios=[1.55, 1])
ax = axes[0]
board = [("on minus off, 5-minute flips", naive, ORANGE), ("policy gradient, no baseline", psi["no baseline"].mean(1), MUTED),
         ("policy gradient, time-of-week baseline", psi["time of week"].mean(1), BLUE),
         ("2-hour switchback, time-of-week adjusted", sw2h, PURPLE),
         ("policy gradient, history baseline", psi["history"].mean(1), BLUE),
         ("PyMC displacement model (100 cities)", fit_mean[:, 0], AQUA)]
for i, (name, e, c) in enumerate(board[::-1]):
    lo_, hi_ = np.quantile(e, [0.025, 0.975])
    ax.plot([lo_, hi_], [i, i], color=c, lw=9, alpha=0.4, solid_capstyle="butt")
    ax.plot(e.mean(), i, "o", color=c, ms=8)
ax.axvline(TAU, color=RED, lw=2, label=f"truth, {TAU:.1f}")
ax.axvline(NEED, color=INK, lw=1.3, ls="--", label=f"needed to pay, {NEED:.1f}")
ax.set_yticks(range(len(board)), [b_[0] for b_ in board[::-1]])
ax.set_xlim(-6, 14)
ax.set_xticks(range(-6, 15, 2))
ax.set_xlabel("extra orders per interval (dot: mean, bar: middle 95% of cities)")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.62))
ax.set_title("Two weeks of data, six ways to read them")
ax = axes[1]
bins = np.arange(-9000, 6001, 300)
for (name, m_), c in zip(money.items(), (RED, BLUE)):
    ax.hist(m_, bins=bins, density=True, color=c, alpha=0.5, label=name)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks([])
ax.set_xlabel("profit, dollars per day")
ax.legend(fontsize=8)
ax.set_title("Posterior profit, the lead's city");

# %% [markdown]
# Taken at face value the dashboard books \$6,900 a day. Both honest readings say that the all-day
# launch loses about \$3,000 a day, with a probability of 2% that it pays (truth: a loss of \$2,950).
# For quiet hours only, the model expects a profit of about \$700 a day with a 90% interval from a loss
# of \$2,100 to a gain of \$2,800, and a 70% chance that it pays; the policy gradient expects \$1,200
# with 82%. The truth is \$970.
#
# The left panel gathers the notebook. Six readings of two weeks of data, five of them centred near the
# truth and three of those tight enough to act on. Over the first hundred cities the model never gives
# the all-day launch better than even odds. It favours the quiet-hours version in 82 of them, correctly,
# and gets it wrong in the other 18.
#
# ## What goes to the operations lead
#
# **Do not launch the voucher all day.** It brings in about three extra completed orders per five
# minutes, and needs almost five to pay for itself. The nine on the dashboard are real orders, and about
# two thirds of them were taken from customers who ordered a few minutes earlier or later. At lunch and
# dinner the couriers are full, and nine in ten voucher orders displace another.
#
# **Outside meal hours it probably pays**, by something like \$700 to \$1,200 a day, with odds of
# roughly three to one. That is a reason to run it in quiet hours next, with the coin still flipping
# there, and not yet a reason to stop measuring. Two more weeks of flips confined to those hours would
# sharpen the number that decision rests on. The split into meal and quiet hours was fixed before the
# experiment; hunting for the best hours afterwards would need its own allowance for luck.
#
# **One question the flips cannot answer.** If voucher users are simply ordering earlier than they would
# have, all of these numbers are too high, and in our example four times too high. Before a permanent
# launch, hold the voucher on and off for whole days in a few cities, or compare what voucher users
# order over the following day with what others do.
#
# ## Summary
#
# - **The five-minute comparison is precise and wrong.** On minus off averaged 8.2 orders per interval
#   for a true global effect of 3.1, because a voucher order at meal hours takes a courier from another
#   order, up to three intervals **earlier** as well as later. *Limit:* the marketplace is ours; Uber's
#   data are not public and we found no simulation in the paper to replicate.
# - **A switchback trades bias for noise.** With 15-minute blocks it said 6.5; with four hours the bias
#   was 0.17 and the raw standard deviation 7.0. Adjusted for time of week, two-hour blocks reached an
#   RMSE of 1.00. *Limit:* the right block length depends on a memory nobody knows in advance.
# - **The truncated policy gradient has the right mean and hopeless noise.** With $(k, l) = (4, 3)$ it
#   averaged 3.1 with a standard deviation of 18.5. With $l = 0$ it stayed about 1.1 too high however
#   long $k$ was. *Limit:* on meal-hour flips alone the short window left a bias of $-0.4$ and 86%
#   coverage.
# - **A prediction made before the flip removes the noise and keeps the mean.** Intervals became 9.9
#   times narrower with a time-of-week baseline and another 1.94 times with a ridge on the queue and
#   recent orders (the paper: 5.3 and 2.2 on Uber's data), and covered the truth in 95% of 400 cities.
#   *Limit:* the RMSE of 0.95 was only level with the best adjusted switchback.
# - **Peeking is silent.** Adding the current interval's orders gave $-4.4$; adding the final counts of
#   the last three intervals gave 5.2, with standard deviations as small as the honest version's.
#   *Limit:* no diagnostic in the output shows it.
# - **The best prediction is not the best baseline**, as the paper shows: the variance-optimal one
#   predicted worse and was 2% tighter for our voucher and 11% tighter for one that lifts orders by 50%.
#   *Limit:* it was fitted on 200 randomised pilot cities.
# - **A bounded displacement model in PyMC cut the RMSE from 0.88 to 0.54** over 100 cities and drew the
#   kernel, with 90% of meal-hour voucher orders displaced. *Limit:* it leans on the bound, its
#   intervals were too wide (99 to 100% coverage), and it reproduced the spread of orders in only two
#   thirds of clock hours.
# - **The slope at one half was a good stand-in for the full effect**, within about 4% even when the
#   voucher tripled demand, though far off in single hours at the edge of capacity. Slow effects were
#   the real danger: when 60% of voucher orders were borrowed from the next few hours, both the
#   augmented gradient and the PyMC model said 3 for a truth of 0.7.
# - **The decision:** all day loses about \$3,000 a day; quiet hours only has a 70 to 80% chance of
#   paying.
#
# ## Try it yourself
#
# 1. **Find the queue's memory from the data.** Plot the augmented estimate against $k$ from 0 to 24
#    with its Newey-West band for the lead's city, and write down a rule for choosing $k$. Apply it to
#    the 400 cities. How much bias does choosing $k$ on the same data add, and does coverage survive?
# 2. **Let the bound bend.** Replace the displacement kernel with the sum of the bounded one and a small
#    free deviation at each lag, $N(0, 0.005)$. Does the posterior find the rebound after meal-hour
#    flips, and how much of the gain over the policy gradient is left? Then give the city a positive
#    tail (friends who order twenty minutes later) and compare both versions.
# 3. **Catch the borrower.** Combine two weeks of five-minute flips with a week of whole-day switches in
#    the same city, with `borrow = 0.6`. Extend the PyMC kernel with a slow component whose decay time
#    is unknown, and ask how many whole days it takes before the posterior stops believing in 3 orders
#    per interval.

# %%
print(f"total run time: {time.time() - T_START:.0f} s")
