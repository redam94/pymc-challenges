# Authoring guide

How notebooks in this repository are written, built and verified. Read this before adding
or changing one.

## Layout

```
notebook_src/examples/E0x_*.py        jupytext (py:percent) sources - the ONLY files you edit
notebook_src/challenges/C0x_*.py
src/pymc_challenges/hints/C0x.yaml    tiered hints + numeric checks for a challenge
src/pymc_challenges/data.py           dataset registry (real data only, cached in data/)
notebooks/                            BUILD OUTPUT - never edit by hand
tools/build.py                        source -> notebooks (executes examples and solutions)
tools/inspect_nb.py                   print outputs / dump figures of an executed notebook
src/pymc_challenges/scoreboard.py     time, peak memory, ESS/s, error and coverage per method
tests/                                unittest for the helpers: `.venv/bin/python -m unittest discover -s tests`
```

Exemplars to imitate: `notebook_src/challenges/C01_golf_putting.py` with
`src/pymc_challenges/hints/C01.yaml`, and `notebook_src/examples/E01_bayesian_workflow.py`.

## Build and verify

```bash
uv run python tools/build.py C03            # builds challenge + executed solution for C03*
uv run python tools/inspect_nb.py notebooks/solutions/C03_x_solution.ipynb /some/dir/for/figs
```

A notebook is **not done** until: the build succeeds; every `assert h.check(...)` passes;
you have read the text outputs (r_hat, ESS, divergences) and *looked at the figures*; and
every sentence of commentary agrees with what the outputs actually show. Never describe a
result you have not seen.

### Comparing methods: the scoreboard

A notebook that compares methods on speed or honesty measures every one of them the same way,
with `pymc_challenges.scoreboard.Scoreboard` (the module docstring has the full example):
`with sb.track("NUTS"): ...` records wall time and the memory of the kernel and its children,
`sb.score("NUTS", idata)` adds the smallest bulk ESS, ESS per second, and RMSE, coverage and
interval width against the known answer passed as `truth=`, `sb.add(...)` records numbers
measured elsewhere, and `sb.table()` / `sb.plot()` give the table and the figure. Draws without
chains (VI, Laplace, Pathfinder) get no ESS unless you pass one: do not present independent draws
from an approximation as an ESS comparable to MCMC's. A method that loses is reported as losing.

## Memory, CPU and GPU: this machine has 15 cores online, 64 GB and an RTX 3090 Ti

The notebook budget stays small because readers have laptops, whatever this machine can do.
Running several samplers at once has crashed the whole session before. Rules, with the one GPU exception below:

- Run EVERY Python job (prototype scripts and builds) through the guard, which kills the whole
  process tree if it crosses the cap and prints the peak otherwise:
  `.venv/bin/python tools/memguard.py --max-gb 3 -- .venv/bin/python tools/build.py E13`
  Use `--max-gb 3` for notebook builds (GPU builds: see below); prototype scripts may go up to
  `--max-gb 12`.
- At most 4 Python jobs at a time (with 4 chains each, that is one more chain than the 15 cores, which the 30 threads absorb). Background
  jobs are fine as long as each one runs through the guard.
- The GPU (NVIDIA RTX 3090 Ti, 24 GB) needs `uv sync --extra gpu` (CUDA 13 JAX, Linux x86_64
  only). A sync without that extra removes it, so list every extra you need. JAX then uses
  the GPU by default: set `JAX_PLATFORMS=cpu` to force CPU, which is how to time a CPU run or
  reproduce a reader's. JAX grabs 75% of GPU memory per process, so run one GPU job at a time,
  or set `XLA_PYTHON_CLIENT_PREALLOCATE=false`. The guard counts system memory, not GPU
  memory, and CUDA adds system memory of its own: about 1.5 GB at startup, 2 GB after the first
  compile.
  Time GPU code with `.block_until_ready()`, or you only measure the dispatch. Notebooks must
  still run within budget on a reader's CPU-only laptop.
- **GPU builds are the one exception to the 3 GB cap.** CUDA's 2 GB is not returned by clearing
  caches. E86's GPU path builds under `--max-gb 5` (peak ~4.9 GB) and its CPU path under the usual
  `--max-gb 3`. Run any CPU baseline BEFORE CUDA starts. `jax.default_backend()` starts it and so
  does `import blackjax` (a `jnp` default argument), so import blackjax after the baseline; detect
  a GPU with `importlib.util.find_spec("jax_cuda13_plugin")` plus `/dev/nvidia0`, `/dev/nvidiactl`
  or `/dev/dxg`. `find_spec("jax_plugins.xla_cuda13")` raises when the extra is not installed.
- Test a CPU path in a plain `uv sync` environment (`UV_PROJECT_ENVIRONMENT=/some/dir uv sync
  --frozen`) under `taskset -c 0-7`: `JAX_PLATFORMS=cpu` in a GPU environment is not the same test.
- nutpie runs its chains as threads in one process (memory is shared) - prefer it. The
  multiprocess samplers (`nuts_sampler="pymc"`, PGBART for BART, `pm.sample_smc`, Pathfinder
  with `parallel=True`) copy the model into one worker PER CHAIN: in notebook sources, pass
  `cores=2` to them to stay within the reader budget.
- Keep what you store small: `pm.sample(var_names=[...])` to drop big deterministics,
  `compute_p=False`, thin before `pm.compute_log_likelihood` on large data, `del` big
  idata objects you no longer need (a notebook kernel keeps everything alive to the end).
- **Where notebook memory actually goes** (measured with `tools/memprofile_nb.py`, which
  reports the kernel's memory cell by cell):
  - `az.loo(idata, pointwise=True)` keeps the full importance-weight matrix on its result
    (`log_weights`, draws x observations: 96 MB for 4000 x 3000) and `az.compare` copies it.
    After LOO: `loo.log_weights = None` and `del idata["log_likelihood"]`. `az.compare`,
    `az.plot_khat` and the printed summary still work. This alone took E03 from 3.2 to 1.2 GB.
  - Do not keep a dict of full fits when you only need their LOO results or a few summaries.
  - `some_pytensor_expression.eval()` on big arrays compiles a function whose intermediate
    storage is never released (2 GB for a 4000 x 4000 kernel): use NumPy for one-off numerics.
  - `pcolormesh` holds every quad: slice to the visible window before plotting.
  - Multiprocess samplers (`pm.sample_smc`, PGBART, PyMC NUTS): `cores=2`. nutpie with
    `adaptation="flow"` trains one JAX flow per chain: `cores=1` (2.4 GB vs over 3.4 GB).
    For timing, use nutpie's per-chain `runtime_ms` from the progress callback, which stays
    meaningful when chains run in turn. `jax.clear_caches()` once the JAX part is over.
- If the guard kills a job (exit 137), make the job smaller - do not raise the cap (a GPU build
  aside).
- A notebook whose CPU path peaks above ~3 GB is a bug for a reader with a laptop; say the
  measured peak in your report.

## One source, two notebooks

Cell tags in the challenge source decide where a cell goes:

| tag | challenge notebook | solution notebook |
|---|---|---|
| *(none)* | yes | yes |
| `task` | yes | no |
| `solution` | no | yes |

```python
# %% tags=["task"]
# YOUR CODE HERE

# %% tags=["task"]
# h.hint("task2")
# h.check("task2", slope=...)

# %% [markdown] tags=["solution"]
# ### Solution
# Why this model...

# %% tags=["solution"]
with pm.Model() as m: ...

# %% tags=["solution"]
assert h.check("task2", slope=idata.posterior["slope"].mean())
```

Consequences: untagged code cells run in the solution too, so they may only depend on
untagged cells before them. Solution cells may define helpers that later solution cells
use. Nothing in an untagged cell may depend on a solution cell.

## What a challenge must be

- **Real data and a real decision.** Open with a brief from a stakeholder; end with a task
  that turns the posterior into an answer to their question (a decision, forecast, ranking,
  what-if), not just a parameter table.
- **Tasks say what to deliver, not how.** 5-7 tasks that escalate. No model code in task
  text. Formulas only when deriving them is not the point.
- **At least one thing goes wrong** that the user must diagnose: divergences, a misleading
  PPC, non-identifiability, label switching, a prior that dominates, a confounder,
  overdispersion... The naive first model should be visibly inadequate.
- **Challenging.** Assume the reader has done E01-E06. Do not spoon-feed; that is what
  hints are for.
- Header table with Difficulty (★ out of 5), Time, Data, Skills - same format as C01.
- End with "Going further" (2-4 open extensions) and `h.progress()`.
- Solution commentary explains *why* (prior choices, why the fix works, what the result
  means for the stakeholder), in short markdown cells.

## What an example must be

Two series live in `notebook_src/examples/`: **E** (modelling techniques, E01-E06 foundations,
E07+ advanced) and **D** (data work: preparation, data problems, exploratory analysis and
reporting). Both follow the same rules.

Fully worked and narrated, same header table as E01 (plus a Time row when above the 6-minute
budget), no tags. Teaches one family of
techniques on a real dataset with the complete workflow (prior predictive -> fit ->
diagnostics -> PPC -> interpretation). Shows a failure and its fix where that is the
lesson (e.g. centred vs non-centred). Ends with "Try it yourself" (3 modifications).

### Prose style (E01-E85 set it; the large-model notebooks follow it too)

Models: E58, E62, E80, E83, E84. A notebook reads as a narrated lesson, not an audit report.

- **Opening.** After the header table, a section such as "The setting" or "The question":
  a few paragraphs on the real problem, why it matters, the statistical idea and its literature
  (Author year), and what the notebook will do. Then a part table (part | question | tool) or
  "The plan" as a numbered list. A decision-maker can be part of the story ("The marketing lead
  asks: ..."), told in the narrator's voice; no memo from a fictional persona, no disclaimer
  paragraph, no "answer before the working" section.
- **Body.** Parts "## A. ..." or "## 1 · ..." with "###" subsections. Explain the idea (with
  maths) before the code; after the output, interpret the printed numbers in a few plain
  sentences. Paragraphs, not bullet lists. "We", present tense, declarative. A failure is part
  of the lesson ("Failure 1: forgetting the telescope"), told once, with its fix or meaning.
- **Caveats** are stated once, in a sentence, where they matter. If a check was chosen after
  seeing the data, say so in words where it is used. No tags such as [post-hoc], and no
  vocabulary of gates, ledgers, rungs, written outcomes, verifiers or who decided what. No
  sections like "What this notebook cannot claim", "Lapses", "The main numbers, checked".
- **End.** "## Summary": one bold-led bullet per finding, with its key numbers and its main
  limit. Then "## Try it yourself": three numbered, concrete extensions.
- **Length.** Long notebooks run 4,000-7,000 words of prose. Round numbers; do not stack hedges.
- A notebook that must not be rerun on a laptop keeps a short blockquote warning after the
  header table: what the heavy run needed and what a normal run does instead.

## Hints YAML

Three levels per task, always in this order: **nudge** (a question or concept), **approach**
(modelling idea + the relevant PyMC/ArviZ API), **skeleton** (code with `___` blanks - never
the complete answer). Task 0 style EDA tasks may have fewer.

```yaml
title: "..."
tasks:
  task1:
    title: Short title
    hints:
      - |
        nudge...
      - |
        approach...
      - |
        ```python
        skeleton with ___ blanks
        ```
    checks:                      # optional; only for well-defined numbers
      slope:
        what: posterior mean of the slope, about -0.26 per foot
        range: [-0.28, -0.23]
```

Ranges must be generous enough to pass with any reasonable priors and a different seed,
yet tight enough to catch a wrong model or wrong units. Set them from the executed
solution. Every check must be exercised by an `assert h.check(...)` in a solution cell.

## Registering a notebook on the website

`tools/build_site.py` picks up every notebook in `notebooks/`, but four things are written by hand.
Do them in the same commit as the notebook, then run `uv run python tools/build_site.py` and look
at the home page and the notebook's own page.

- **README curriculum table.** Add the `| **E134** | topic | data | techniques |` row: the site
  reads each card's title, data and techniques from it.
- **Cluster.** Add the id to exactly one of the fifteen clusters in `SERIES` in
  `tools/site_content.py`, the one a reader with that problem would open. Add a cluster only when
  several notebooks need it, never for a single notebook (it then needs
  `tools/site_assets/img/icon-<key>.webp`, see the README; a missing icon is a blank tile).
- **Guide.** If the notebook answers a kind of question the guide does not list yet, add a row to
  the matching table in `guide_page` (what the data or question looks like, what to consider, the
  id). The model finder at the top of the guide is built from those rows; a row whose first cell
  matches none of `GLYPH_RULES` gets its table's default drawing.
- **Card figure.** Add the id to `CARD_FIGURE` if the automatic pick (the largest landscape
  figure) is not the one that explains the notebook.
- **Recently added: every new example goes first.** Put the new id at the front of `RECENT` in
  `tools/site_content.py`, newest first. This is the only edit that section needs: the sentence
  above the cards is generated from the series of the first entries, so never write that copy by
  hand. If the build prints `note: E134 not in site_content.RECENT`, it has shown the example
  first anyway; add it to the list so the order is the one you mean.

## Conventions

- Standard first code cell: imports, `RANDOM_SEED`, `rng`, `az.style.use("arviz-variat")`,
  and for challenges `h = Hints("C0x"); h.tasks()`.
- Load data only through `data.load(name)`, preceded by `data.describe(name)`.
- Pass `random_seed=RANDOM_SEED` to every sampling call.
- Use `coords`/`dims` for anything with a meaningful axis. Use `pm.Data` when you will predict.
- Default `pm.sample()` settings (4 chains, 1000 draws) unless there is a stated reason. The
  default warm-up is **400 steps under nutpie**, 1000 under `nuts_sampler="pymc"` (verified);
  report `idata.posterior.attrs["tuning_steps"]` rather than assuming.
  Note that `pm.sample()` **uses nutpie by default** here because nutpie is installed; pass
  `nuts_sampler="pymc"` for PyMC's own NUTS. Divergence counts differ between the two, so
  say which sampler a claim refers to.
- **Runtime budget: a solution or example should execute in under ~6 minutes** on a reader's
  8-core laptop, not just on this machine: E86's GPU path, E89 (three fits, about 15 minutes on 2
  cores) and E87 (about 13 minutes on 2 cores) are the stated exceptions. Subsample
  large data (and say so) rather than blow the budget.
- matplotlib for custom figures; ArviZ for diagnostics. End plotting cells with `;`.
- Plain ASCII hyphens in prose are fine; keep lines under ~100 characters.
- Write amounts of money as `\$481M` in markdown and hints: a bare `$` opens maths, and `$481M against $434M` unescaped
  renders as run-together italics. `tools/escape_dollars.py` finds unescaped ones.

## PyMC 6 / ArviZ 1 cheat-sheet (verified in this environment)

Installed: pymc 6.3.2, arviz 1.3.0, pytensor 3.3, nutpie, pymc-extras 0.15, preliz, patsy,
scipy, pandas 3, seaborn, h5py, and the JAX stack (jax 0.11, numpyro 0.22, diffrax 0.7,
equinox 0.13, flowjax 19, optax), pymc-bart 0.13, plotly 7 (added for E16), and blackjax 1.7
(added for E86).
`pytensor.wrap_jax` exists for bringing JAX functions into a graph. **Do not add
dependencies** without asking. HDF5 datasets (LIGO strain) are opened with
`h5py.File(data.path(name))` and the county GeoJSON with `json.load(open(data.path(name)))`;
`data.load` is for tables only.

Things that changed relative to older tutorials - trust this list over memory, and when in
doubt run `uv run python -c "..."` to check:

- `pm.sample`, `pm.sample_prior_predictive`, `pm.sample_posterior_predictive` return an
  xarray **`DataTree`**, not `InferenceData`. `idata.posterior["x"]`, `idata.sample_stats`,
  `list(idata.children)` work. There is **no `idata.extend`**: use `idata.update(other)` or
  `pm.sample_posterior_predictive(idata, extend_inferencedata=True)`.
  `pm.compute_log_likelihood(idata)` adds the `log_likelihood` group in place.
- `pm.MutableData` / `pm.ConstantData` are gone: `pm.Data`. For out-of-sample prediction
  give the likelihood `shape=mu.shape`, then `pm.set_data({...}, coords={...})` and
  `pm.sample_posterior_predictive(idata, predictions=True)` -> `pred.predictions["y"]`.
- `az.summary(idata, var_names=[...], ci_kind="hdi", ci_prob=0.94, round_to=2)`; the default
  is an 89% equal-tailed interval (columns `eti89_lb`, `eti89_ub`) with 2 significant figures.
- `az.extract(idata, var_names=[...], group="posterior", num_samples=...)` -> stacked
  `sample` dimension. `az.hdi(dataarray, prob=0.94)` -> last dim `ci_bound` = `lower`/`upper`.
- `az.loo(idata)`, `az.compare({"a": idata_a, "b": idata_b})` (columns include `elpd`,
  `elpd_diff`, `dse`, `weight`, `p`). Also `az.loo_pit`, `az.reloo`, `az.loo_kfold`, `az.psense`.
- Plot names: `plot_dist` (was plot_posterior), `plot_trace`, `plot_trace_dist`,
  `plot_rank`, `plot_forest`, `plot_pair`, `plot_energy`, `plot_ess`, `plot_prior_posterior`,
  `plot_ppc_dist` (was plot_ppc; `group="prior_predictive"` for prior), `plot_ppc_pit`,
  `plot_ppc_tstat(idata, t_stat="max")`, `plot_ppc_rootogram` (counts), `plot_ppc_pava`
  (binary calibration), `plot_ppc_censored`, `plot_ppc_interval`, `plot_loo_pit`, `plot_khat`,
  `plot_compare`, `plot_lm`. There is **no** `plot_posterior`, `plot_ppc`, `plot_hdi`,
  `plot_kde`. Plots return a `PlotCollection` (not axes); for custom figures use matplotlib
  directly with `np.quantile` / `az.hdi` bands.
- **Gotchas found while building these notebooks** (each one cost somebody an hour):
  - nutpie 0.16.11: `compiled.with_data(...)` swaps the data in the log density, and the start keeps the
    compile-time values, while `init_mean` is ignored for a PyMC model. A prior located on a `pm.Data`
    therefore starts at its placeholder. Write it non-centred (`x = cx + 2 * rx`) so that the start follows
    the data. Most of the 87 stuck spots of 200 in E88's audit came from this. Results of a stuck or multimodal model can also
    change with the PyTensor compile cache at the same seed, so do not quote them to three figures.
  - HSGP (or any basis expansion) on a `pm.Data` input is recomputed at every gradient
    evaluation: ~30x slower. Sample inside `with freeze_dims_and_data(model):`
    (`from pymc.model.transform.optimization import freeze_dims_and_data`) and keep the
    original model for `pm.set_data` prediction. See E05 and C08.
  - Ordered cutpoints/means need starting values, but `initval=` on the variable makes
    `pm.compute_log_likelihood` raise `NotImplementedError`. Use `pm.sample(initvals={...})`.
  - `pm.sample_prior_predictive` ignores the `ordered` transform - sort prior draws yourself.
  - `pm.OrderedLogistic(..., compute_p=False)` or it stores an (obs x categories) array per draw.
  - After `pm.do(...)`, `pm.set_data` fails with a shape error: rebuild the model on the new
    rows instead (see C09). `pm.sample(var_names=[...])` avoids storing huge deterministics.
  - `pm.Censored` around `pm.HurdleGamma` evaluates but nutpie cannot initialise it.
  - `pymc_extras.marginalize` + `recover` work on PyMC 6.3.2 (`recover_marginals` is a
    deprecated alias). See E04.
  - `az.plot_ppc_rootogram` is slow and unreadable when counts are in the thousands; use
    interval coverage / `az.plot_ppc_pit`. `az.plot_ppc_pit(method="envelope")` raises TypeError.
  - `az.kaplan_meier` only accepts a DataTree; for a quick KM curve compute it in NumPy.
  - `az.compare` rounds to 2 significant figures by default: pass `round_to=1` or close
    models all print the same elpd.
  - **`pm.Uniform("x", 40, 100)` with INTEGER bounds gives a NaN initial point** and sampling
    dies with "All initialization points failed" ((40, 100) and (50, 90) fail; (0, 100)
    works). Always write bounds as floats: `pm.Uniform("x", 40.0, 100.0)`.
  - `nuts_sampler_kwargs=` is deprecated: pass `pm.sample(nuts={...})`. nutpie low-rank mass
    matrix is `nuts={"adaptation": "low_rank"}`. Whole-model JAX: `pm.sample(backend="jax")`.
  - nutpie jitters start points by U(-1, 1) on the unconstrained scale - enough to throw a
    multimodal model (ODEs, oscillators, chirps) into a wrong mode. `initvals=` is honoured.
    nutpie is not always bit-reproducible at a fixed seed: quote round numbers in prose.
  - `nuts_sampler="pymc"` with a JAX-backed Op can deadlock under fork on macOS ARM (0% CPU
    forever): use `mp_ctx="spawn"` or `cores=1`.
  - `pt.switch` leaks NaN gradients from the branch it does not take (sqrt, division at the
    switch point). Use a series expansion or another smooth form. See E08's `sinn`.
  - A wrapped phase prior such as `Uniform(-pi, pi)` gives r_hat ~ 2 with ZERO divergences:
    parameterise by quadratures (A cos phi, A sin phi). See E10.
  - `az.plot_rank`'s envelope assumes independent draws, so autocorrelated but healthy chains
    (r_hat 1.00) get flagged: thin to roughly the ESS first. `method="envelope"` works there.
  - `idata.posterior[["a", "b"]]` raises `NotImplementedError` on a DataTree: select one
    variable at a time or use `az.extract`. `idata.isel(draw=slice(None, None, 10))` thins
    every group at once.
  - `pm.sample_smc` works; `sample_stats["log_marginal_likelihood"]` is an object array
    (chain, stage) padded with NaN - the last finite entry per chain is the estimate.
  - PyTensor 3.3 Ops implement `pullback` (`L_op`/`grad` still work but warn). `wrap_jax` on
    an input declared with `dims=` loses static shape: `pt.specify_shape` at the boundary.
  - `pm.gp.hsgp_approx.approx_hsgp_hyperparams` is unusable for 2-D fields with a wide
    lengthscale range (asks for m > 50 per axis): tabulate approximation error instead (E07).
  - **Fork after JAX = deadlocks.** Once JAX is imported in a process, anything that forks
    can hang at 0% CPU or die oddly on macOS: `pmx.fit_pathfinder` (use `parallel=False`;
    `cores=1` does not help), `nuts_sampler="pymc"` (use `mp_ctx="spawn"`), and one report of
    `pm.sample_smc` raising `EOFError` (it works fine in a JAX-free process - verified).
  - nutpie normalizing-flow adaptation needs BOTH backends on JAX:
    `pm.sample(nuts={"adaptation": "flow"}, compile_kwargs={"backend": "jax",
    "gradient_backend": "jax"})`, or `nutpie.compile_pymc_model(m, backend="jax",
    gradient_backend="jax").with_transform_adapt(num_layers=..., max_epochs=...)`. Anything
    else fails with "All initialization points failed". Defaults take minutes on 100-200
    dimensions and warm-up dominates. See E12.
  - A per-chain LIST in `pm.sample(initvals=[...])` silently switches from nutpie to PyMC's
    NUTS. Pass one dict. nutpie jitter is switched off with `compile_kwargs={"jitter_rvs": set()}`.
  - PSIS in ArviZ 1: `xr.DataArray(...).azstats.psislw(dim=...)` expects NEGATIVE log-ratios
    (pass `-(logp - logq)`). `az.wasserstein(joint=True)` (the default) is an n x n linear
    program - minutes at 2000 draws; use `joint=False`.
  - `pmx.fit_laplace`: `chains=` raises; in a non-centred hierarchy the mode sits at an absurd
    scale with `success=False` - the mode depends on the parameterisation.
    `pmx.fit_pathfinder` reports `pareto_k` only with `importance_sampling="psis"`.
  - ADVI on an ODE model goes NaN within a few iterations from the default start sd of 1: use
    `pm.ADVI(start=..., start_sigma={...: 0.05})` plus `total_grad_norm_constraint`.
  - `verify_grad` can fail from finite-difference error alone on badly scaled inputs: check
    on the unconstrained scale and compare `jax.jacfwd` with `jax.jacrev` instead.
  - A Bayesian neural network's weight r_hat is meaningless (permutation/sign symmetries):
    diagnose in function space - r_hat/ESS of predictions on a grid and of the log-likelihood.
  - **A discrete free variable makes `pm.sample` silently drop nutpie** for a multiprocess
    `CompoundStep` (NUTS + Metropolis/Gibbs) - one model copy per chain, which counts against
    the 3 GB notebook budget. Marginalise it instead (E04, D02), or pass `cores=2`.
  - Automatic imputation (NaN / masked array / pandas Series in `observed`): creates
    `y_unobserved` (free), `y_observed`, and a Deterministic `y` in the original row order;
    only `y` keeps your `dims`; the log-likelihood (so LOO) covers `y_observed` only; nutpie
    handles it. `pm.Data` containing NaN raises `NotImplementedError`. `az.rhat`/`az.ess` on
    the stitched `y` give NaN warnings (mostly constants) - exclude it. See D02.
  - `pymc_extras.marginalize` raises `NotImplementedError` if a dependent variable uses
    automatic NaN imputation: split the rows and write the missing values as an explicit RV.
  - `pm.CustomDist(dist=lambda mu, sigma, size: pt.round(pm.Normal.dist(mu, sigma, size=size)))`
    gets a correct automatically derived interval log-probability (rounding / heaping).
  - `az.psense_summary` needs `log_likelihood` AND `log_prior` groups: `pm.compute_log_likelihood`
    plus `pm.stats.compute_log_prior` (the top-level `pm.compute_log_prior` is deprecated).
    `az.ci_in_rope(ci_prob=1.0)` raises "Too few elements". `az.plot_loo_pit(method="envelope")`
    raises TypeError like `plot_ppc_pit`. `az.compare` accepts a dict of stored `az.loo`
    results, so fitted trees can be deleted first.
  - PreliZ 0.28: `pz.maxent(..., ax=ax)` silently ignores `ax` (use `plot_kwargs={"ax": ax}`);
    `pz.maxent`/`pz.quartile` return `(dist, ax)`, or just `dist` with `plot=False`.
  - pandas 3: string columns are Arrow-backed - `.values` gives an `ArrowStringArray` that
    xarray coords reject (use `.to_numpy(dtype=object)`); `.str.split().str[0]` returns
    `object`; `pd.Categorical(values, categories=...)` with unseen values warns and will
    raise - use `pd.Index(levels).get_indexer(values)` (-1 for unseen; and remember -1
    silently indexes the LAST level if you forget to check).
  - A dict in `idata.attrs` makes `to_netcdf` fail (`Object dtype has no native HDF5
    equivalent`): JSON-encode it. `sample_stats` tree depth is `depth` under nutpie,
    `tree_depth` under PyMC's sampler.
  - `pm.Simulator`: parameters arrive as shape-(1,) arrays and `size` is the observed shape;
    `ndim_supp=1` with scalar parameters raises `NotImplementedError`; the documented
    `distance="kullback_leibler"` raises `NotImplementedError`. `pm.sample_smc` `sample_stats`
    (`beta`, `accept_rate`, `log_marginal_likelihood`) are RAGGED when chains take different
    numbers of stages (1-D object array of lists) - do not `np.array(..., float)` them.
    Final-stage SMC-ABC acceptance below ~2% means a degenerate population: check
    `accept_rate` per stage, not only r_hat. See E14.
  - `pymc_extras.statespace` (E13): give parameters as `pm.Deterministic`, NOT `pm.Data`, or
    post-estimation fails with "Cannot sample from flat variable". Put the prior variances of
    the initial level / seasonal / regression states in `P0` so the filter integrates them out
    (NUTS then samples only the innovation sds: ~3x faster). `mvn_method="cholesky"` fails
    with constant states - keep the default `"svd"`. Thin the posterior and name the outputs
    (`filter_output_names=[...]`) before any post-estimation step: smoothed covariances alone
    were 346 MB per 1000 draws. The per-period log-likelihood terms are one-step-ahead
    densities, so `az.loo` on them is NOT leave-one-out. A Kalman gradient costs ~2 ms and
    recompiles per model: budget 40-50 s a fit. The data must have a `DatetimeIndex` with a freq.
  - **Many small fits in one notebook (E17).** `pm.Model(name="x")` prefixes every variable as
    `"x::mu"` in the posterior - handy to tell 50 fits apart, but remember the prefix in
    `az.summary(var_names=...)`. `logging.getLogger("pymc").setLevel(logging.WARNING)` silences
    the per-fit `NUTS[nutpie]: [...]` banner. `pm.Censored(pm.Binomial.dist(...), lower=L,
    observed=L)` gives the discrete left-censored likelihood P(X <= L) for a "fewer than L+1"
    cell; pass `lower=-1` (not `None`) elementwise for the uncensored entries.
  - **Plots beyond matplotlib (E16).** Set `pio.renderers.default = "plotly_mimetype+notebook_connected"`
    in the first cell: the headless build defaults to `"browser"` (nothing stored), the
    `"notebook"` renderer embeds 4.8 MB of plotly.js *per figure*, and `notebook_connected`
    stores ~10 KB plus the data (JupyterLab/VS Code render the mimetype; GitHub shows nothing).
    A plotly choropleth ignores `fitbounds="locations"` when `scope="usa"` is also set - drop
    the scope. Maps need no GIS library: a `matplotlib.collections.PolyCollection` of the
    GeoJSON polygons with `ax.set_aspect(1 / cos(latitude))` is a choropleth. A matplotlib
    `FuncAnimation(...).to_jshtml()` is ~50 KB per frame at dpi 72 - keep frames near 40 and
    `plt.close(fig)` before displaying or the static figure appears too. `az.style` uses a
    constrained layout: `fig.tight_layout()` only warns. Verify interactive output with
    headless Chrome (`--headless --screenshot=... file://page.html`) since `inspect_nb.py`
    only dumps PNGs.
  - **Graphs and areal models (E18).** `pm.ICAR` cannot be forward-sampled
    (`sample_prior_predictive` raises `NotImplementedError`): draw prior samples from the
    eigendecomposition of `pinv(Q)`. It applies one global soft sum-to-zero, so on a
    disconnected graph isolated nodes silently get a flat prior; the BYM2 scaling factor
    (geometric mean of `diag(pinv(Q))`) is NaN with an isolated node, giving logp = -inf.
    Connect the graph or scale per component. `pm.CAR` with `alpha ~ Uniform(0, 1)` piles alpha
    near 1 and the intercept mixes badly. The pymc-examples `scotland_lips_cancer.csv`
    neighbour lists for Tweeddale and Annandale are swapped. Areal random effects give
    Pareto k > 0.7 for a third or more of the areas: use exact K-fold via an `obs_idx` subset.
  - **Precision matrices and covariance structure (E19, E22, E23).** `pm.MvNormal(tau=...)` with a
    non-positive-definite matrix is a silent -inf. nutpie's `sample_stats["divergence_message"]`
    says *why* each divergence happened ("Logp function returned error code" = left the
    support). LKJ(eta=2) in 11 dimensions gives partial correlations a prior sd of 0.40 - a
    dense-graph prior. Inside a model **`pm.LKJCorr`'s value is the Cholesky factor**, not the
    correlation matrix (form `L @ L.T`); using it as a matrix gives "All initialization points
    failed". `pytensor.function` on model RVs draws them at random rather than substituting
    values - use `model.replace_rvs_by_values` when debugging a logp. `pt.ndtri_exp(log_u)` is a
    stable inverse normal CDF with gradients (copulas). `StudentT.logcdf` with free nu costs ~4x
    (incomplete-beta gradients). In factor models the continuous rotation symmetry barely moves
    r_hat (1.03) while loadings are meaningless: check r_hat of the implied covariance or align
    draws. **`pm.compute_log_likelihood` on an `MvNormal` gives ONE value per draw**, so `az.loo`
    sees one observation: compute conditional (leave-one-out) densities from the precision
    matrix yourself. Dense `MvNormal` fits are not bit-reproducible under nutpie (threaded BLAS).
  - **Hand-built log-likelihoods for LOO (E20, E21, E23).** For a `pm.Potential` likelihood or a
    NumPy-computed one: `idata["log_likelihood"] = xr.Dataset({"y": (("chain", "draw", "obs"), ll)})`
    or `xr.DataTree.from_dict({"posterior": ..., "log_likelihood": ...})`, then `az.loo(...,
    var_name=...)`. Sum per-node terms into one variable for a joint per-cell LOO.
    `az.loo(..., pointwise=True)` is needed for `pareto_k`.
  - **Causal / intervention API (E20).** `pytensor.tensor.slinalg.expm` is deprecated: use
    `pytensor.tensor.linalg.expm` (exact gradient). `pm.do(model, {"x": v})` on an observed
    variable needs a replacement of exactly its shape (`np.full(n, v)`).
  - **Discrete latents, mixtures and label switching (E21, E24, E26, E27, E28).** nutpie's default
    400 tuning steps were too few for Dirichlet-membership mixtures (chains still climbing:
    check `sample_stats["logp"]` per chain; `tune=1000`). For label-free r_hat, evaluate the
    density at grid points as an `xr.Dataset` and pass it to `az.rhat`. Latent-space positions:
    r_hat on distances or Procrustes-aligned draws. `transform=ordered` on a positive variable
    chains with log, so the value variable is `x_chain__`. `pmx.marginalize` refuses variables
    with `initval=` (pass `pm.sample(initvals=...)`) and cannot marginalise through advanced
    indexing (`z[site_idx]`) - keep a site x visit matrix. `recover` lives in
    `pymc_extras.marginal`. A marginalised spike-and-slab gives zero divergences yet r_hat
    1.15-1.5: divergences do not detect poor spike/slab mixing; Rao-Blackwellise inclusion
    probabilities in NumPy. `pm.StickBreakingWeights(alpha, K)` returns K+1 weights. A sparse
    Dirichlet (e0 = 0.01) defeats NUTS - log-gamma reparametrised chains can freeze with step
    size ~1e-5 and *zero* divergences; e0 = 0.05 works. The textbook horseshoe with tau ~
    HalfCauchy(1) implies ~61 of 64 active coefficients: simulate m_eff first.
  - **Custom likelihoods (E24, E28).** `pm.CustomDist(..., signature="(),(v),(v)->(v)")` gives a
    per-row log-likelihood (LOO works); its draws come back as float. `pytensor.scan(...,
    return_updates=False)` returns outputs only. `pt.i0` exists (with gradient), `pt.i0e` does
    not. `pm.logsumexp` squeezes its result - use `pt.logsumexp(..., axis=...)`. In an HMM a
    log-emission of 0 marginalises a missing observation, so ragged tracks can be padded.
    `sample_prior_predictive` ignores `pm.Potential` terms (warns); simulate in NumPy.
  - **Mixed models (E25).** With plenty of data per group, zero-mean centred random effects give
    ESS ~250 for the population means (a ridge); putting the means *inside* the MvNormal
    (hierarchical centring) gave ~20x the ESS, and non-centred was worst.
  - **DataTree and misc (E23-E28).** `idata.sample_stats.depth` is DataTree's own `.depth`
    attribute: use `idata.sample_stats["depth"]`. A DataTree node has no `.stack`
    (`.to_dataset().stack(...)`). `az.extract(var_names=...)` needs a list, not a tuple.
    `pm.Model(name=None)` raises; omit it. `pm.sample_posterior_predictive(idata.isel(...),
    extend_inferencedata=True)` extends the thinned copy - use the return value.
    `LKJCholeskyCov(compute_corr=True)` summaries warn (NaN r_hat on the constant diagonal).
    R data without R: `.rda`/`.RData` may be gzip or xz (`\xfd7zXZ`); E23/E24 carry a small
    XDR reader, and R's integer NA reads as -2147483648.
  - **Neural networks and approximate inference (E29).** `pmx.fit_pathfinder(initvals=...)` wants
    untransformed names (a `find_MAP` dict with `x_log__` raises `KeyError`). On a small BNN,
    mean-field / full-rank ADVI and Pathfinder all collapse to the prior predictive with inflated
    noise. Diagnose in function space (predictions on a grid), never weights. A NumPy forward
    pass over prior draws x grid x width explodes (20000 x 200 x 512 = 16 GB): evaluate only
    where you need it.
  - **Random partitions and features (E30, E31).** `gammaln(a + n) - gammaln(a + 1)` cancels
    catastrophically for a >> n: a fake high-logp region (log a ~ 50) with zero divergences and
    only r_hat to show it - sum `log(a + arange(1, n))` instead. A whole-partition `pm.Potential`
    has no per-observation terms, so no LOO: use the held-out predictive `logEPPF(full) -
    logEPPF(train)`, log-mean-exp over draws. An integer parameter (a species-pool size) can be
    marginalised on a grid with `pt.logsumexp` inside the Potential. `pm.sample(initvals=...)`
    needs the model-name prefix (`"name::var"`). A stick-breaking IBP with features summed out
    can collapse to "all features off" from nutpie's default start (no divergences): start at
    data rows, `compile_kwargs={"jitter_rvs": set()}`. A `CustomDist` with signature
    `"(k),(k),(k,d)->(d)"` on a 2-D observed failed in logp; a Potential worked. Seed each
    section's own `default_rng` when the prose quotes numbers.
  - **Covariate-dependent mixtures (C11).** Logistic stick-breaking gates mix differently from run
    to run (per-unit CATE max r_hat 1.01-1.09 with the same seed; worse with many gating
    covariates). A label-invariant quantity can still be poorly identified: report per-chain
    summaries of the decision quantity. `pm.StudentT` wants `nu`, `mu`, `sigma` as keywords.
    pandas 4 warns on `.sum(1)`: write `.sum(axis=1)`. Running a solution as a plain script
    writes `.progress/` unless `PYMC_CHALLENGES_NO_PROGRESS=1`.
  - **Hand-derived likelihoods for discrete outcomes (E32).** PyMC's NB `logcdf` is `log(betainc)`:
    in the upper tail it rounds to 0, `pt.ndtri_exp(0)` is +inf and a copula logp returns NaN on
    a Black-Friday-sized count. Use `F = I_p(alpha, y+1)` AND `1 - F = I_{1-p}(y+1, alpha)` via
    `pt.betainc` and invert whichever is below 1/2; `pt.log1mexp` for log-differences.
    `betainc` parameter gradients dominate the cost: get `F(y-1)` from `F(y) - pmf(y)` (two
    evaluations per row instead of four, 1/3 faster). Unit-test a new logp before sampling:
    reduces to a known case, sums to one on a grid, matches a simulator of the same story
    (total-variation distance), finite-difference gradients, finite in the tails. A
    `CustomDist(random=...)` using scipy makes numba fall back to object mode for posterior
    predictive (a warning, it works). A generalised control that recovered the truth in
    simulation split the real-data chains into two modes (ESS 7, zero divergences): print
    per-chain means.
  - **MMM and media data (E32-E35).** Conjura: NaN spend is documented as "channel not used",
    but feeds also stop (a brand's Meta columns all go NaN mid-series; its Google PMax column
    alternates NaN / spend day to day; UK click columns end early) - check before treating NaN
    as 0. Some organisations carry near-identical UK and US series (corr > 0.999): de-duplicate
    donors. In an MMM the baseline level and the media maximum trade off along a ridge (ESS ~100
    at r_hat 1.03, no divergences). Centred and non-centred hierarchies diverge at opposite ends
    (small vs large between-market sd); plot divergences against log sd, `target_accept=0.95`.
    `pm.sample` mutates a `nuts={...}` dict you pass - do not reuse it with `target_accept=`.
    `az.summary` over several variables sharing a dim can mislabel rows: one variable at a time.
    `az.extract(var_names=[one])` returns a DataArray (no `["name"]`). `az.rhat(...)` returns a
    DataTree without `.to_array()`. `nutpie.compile_pymc_model(m).with_data(name=arr)` swaps
    `pm.Data` without recompiling (69 placebo refits, 5 compilations; mask the likelihood to
    keep shapes). A random-walk level integrated out as MvNormal (cov `s0^2 + s^2 min(s,t)`)
    beat the latent version (142 -> 2 divergences, ESS 180 -> 1300).
  - **Custom JAX transforms in an MMM (E45).** Under nutpie's default Numba backend a
    `wrap_jax` node runs in Numba *object mode* (a UserWarning per compile; 115 us vs 35 us per
    logp+grad when the whole model is JAX, `pm.sample(backend="jax")`) - filter the warning and
    say so. `jnp.where` differentiates both branches: `where(x > 0, exp(k*log(x)), 0)` has a NaN
    gradient at x = 0 - replace the bad input first (double `where`). `jnp.power` is safe for
    d/dk at 0 but d/dx is inf for k < 1. `(1 - exp(-c z)) / (1 - exp(-c))` is 0/0 at c = 0 and
    loses 2% in float32 at c = 1e-6: `expm1` plus a Taylor switch. `pm.sample(idata_kwargs=
    {"log_likelihood": True})` is deprecated (FutureWarning): call `pm.compute_log_likelihood`.
    The arviz-variat style uses constrained layout: `fig.tight_layout()` warns, and raises
    RuntimeError once a colorbar exists. Conjura brand `6b89cf94` (UK apparel) has the same
    mid-October 2023 Meta cut-off as E34/E35 - one partial week (£549, 2% of normal) moved
    Meta's average CAC from £56 to £85: curves are learned from spend extremes, check them.
  - **Chaotic dynamics (E46).** Trajectory matching on the chaotic Ricker map (log r = 3.8, 100
    steps) under nutpie: every chain frozen in its own likelihood spike (r_hat 15, ESS 4, ~1100
    divergences) - more tuning cannot help. The **non-centred** state-space model (innovations
    pushed through `scan`) is just as bad (r_hat inf, 2000 divergences): for chaotic maps sample
    the states themselves - `pm.Flat` states + the process density as a `pm.Potential`, start at
    the log-counts, `nuts={"adaptation": "low_rank"}` (2 s, 0 divergences). A `Potential`
    likelihood has no prior predictive: simulate in NumPy. Marginalising an integer delay with
    `pt.logsumexp` over per-delay log-likelihoods + a `p_tau` Deterministic works cleanly.
    Tangent-map Lyapunov exponents: floor the renormalisation norm (`np.maximum(norm, 1e-300)`)
    or stable grid cells give NaN. A lumped multiplicative noise on the whole population sets a
    control noise floor at sigma and made the blowfly cycles too long (25 vs 19 steps).
  - **Chaotic ODEs and regime models (E47, E48).** Lorenz-63 multiple shooting (100 latent
    states, 5 RK4 steps per interval unrolled in PyTensor): the model-error scale q sits in a
    funnel (HalfNormal prior: 136 divergences; LogNormal(log 0.05, 0.7): 0, but q ESS ~17,
    r_hat 1.17 even with tune=2000) while sigma/rho/beta sample well. The exact-Jacobian
    instantaneous LLE of Lorenz-63 is > 0 at 87% of the attractor (a threshold-0 trigger fires
    almost always). NHMM on Lorenz-84: emissions on (x, y, z) left chains in different modes
    (r_hat 1.7) - use jet + log eddy amplitude; order regimes with the `ordered` transform, not a
    `-inf` Potential (K=4: 1,736 -> 36 divergences); start chains at the best of 10 `find_MAP`
    runs (`model.compile_logp()` needs only value-var keys). `idata.posterior.stack` fails on a
    DataTree node: `.to_dataset().stack(...)`.
  - **Jump diffusions (E49).** Sum the daily jump count out with `logsumexp` (Poisson 0..4, or a
    Bernoulli for SVJ). SV latent log-vol: centred gave r_hat 1.10 / ESS < 80 for s_h; non-centred
    via `scan` (stable AR(1), unlike chaotic maps) + `target_accept=0.9`: r_hat <= 1.011. Compare
    latent-state time-series models with one-step scores from a particle filter, not PSIS-LOO.
    Vectorised systematic resampling: `searchsorted` on row-offset cumsums - a broadcast
    comparison (D x N x N per step) turned a 2-minute cell into > 10 minutes.
  - **Reaction-diffusion PDEs (E50).** Method of lines in `scan`: 480 explicit Euler steps on 38
    finite volumes sample in ~25 s under nutpie; check D dt/dx^2 <= 1/2 over the prior. Scale the
    initial profile by the ESTIMATED capacity (count0 / K) inside the model: using the nominal 122
    moved D by 18% and beta by 15%. Linear PDEs (SDD morphogen, FRAP): diagonalise the fixed discrete
    Laplacian once with `np.linalg.eigh`, then steady states and c(t) are matrix products in PyTensor
    (exact, no time stepping, 4-5 s fits). A no-flux far wall gives a cosh, not exponential, profile.
    Positional error with only upstream (ligand) noise is independent of the receptor Kd - add
    receptor counting noise for Kd to matter. Data transcribed from Julia arrays: keep the CSV in data/.
  - **PDE-based design (E51).** A 288-cell 2-D heat equation inside PyMC via dense
    `pt.linalg.solve` samples in ~20 s. Calibration with temperature rises identifies k, h, eta
    only as ratios (correlations ~0.9); a weakly identified edge coefficient's 89% interval missed
    the truth (prior median 10 vs true 15). Unconstrained greedy heater placement put point
    heaters inside the working area (10 C hot spots): restrict candidates. Use common random numbers
    (fixed sensor noise and scenarios) when comparing sensor layouts, or greedy picks noise. A
    design that runs a heater at its limit leaves the controller nothing to correct with: cap the
    nominal powers below the rating. `boxplot(vert=False)` is deprecated in Matplotlib 3.11:
    `orientation="horizontal"`.
  - **Bulk-surface PDEs (E52).** A 2-D cytosol coupled to a 1-D membrane on a polar
    finite-volume disk (1,025 unknowns): rotational symmetry makes the operator block-diagonal in
    angular cosine modes (put sector centres at multiples of the sector angle, or the Nyquist
    cosine mode vanishes), 33 blocks of 17. Binding/unbinding makes K non-symmetric; scaling the
    membrane rows by koff/kon symmetrises it, then batched `pt.linalg.eigh` gives exact time
    courses with gradients (~60 s per NUTS fit; mode vs dense expm error 1e-13). A "membrane
    only" limit via tiny kon/koff keeps the weighting finite. Membrane-only data still identified
    D_c here. Arrival-at-the-back metrics depend on the arc chosen: check the prose against the
    printed numbers (membrane-only diffusion reached 10% of the back half in 165 s, not the
    30-minute equilibration time). Polar subplots overlap titles under the arviz constrained
    layout: use `fig.subfigures`.
  - **Luria-Delbrück likelihood (E53).** The compound-Poisson pmf is a triangular solve
    `(I - m A) x = p0 e0`; it overflows when p0 is tiny - solve with `exp(shift - a) e0`,
    `shift = max(a - 600, 0)`. Cost grows as N^2: cap the pmf (200) and treat the rest as a
    censored "> cap" class. `log1mexp(logsumexp(lp[lo:]))` with `lo` beyond the vector sums
    nothing, so censored rows silently contribute 0: build the mask over 0..N. Concatenating
    integer edges with a `logspace` that starts at the last edge makes a zero-width bin.
  - **Conductance-based neurons (E54).** Trace matching of spikes with NUTS: r_hat 1.55, and
    the best mode had no spikes (a misplaced spike costs twice a missing one) - fit features. An
    AR(1) noise likelihood conditioned on the first residual drove rho to 1 (tau 6 vs 17 ms, 28
    divergences); a stationary AR(1) + a fast second exponential fixed it. Sentinel values in a
    feature extractor (1e9 for a trough past the record) make likelihood notches and fake modes:
    simulate past the step. `pm.Simulator(distance="gaussian", epsilon=1)` on standardised
    features is exactly a Gaussian feature likelihood; Numba works in SMC's forked workers if
    nothing imported JAX. Numba compiles a second specialisation when a defaulted argument is
    omitted - it skews timings.
  - **Chemical master equation (E55).** `pt.linalg.solve(assume_a="tridiagonal")` still takes a
    dense matrix and has a dense gradient (2.2 ms for 288 systems vs 0.55 ms for
    `jax.lax.linalg.tridiagonal_solve` via `wrap_jax`); PyTensor's JAX backend cannot convert
    `LUFactorTridiagonal`. `LKJCholeskyCov(compute_corr=True)` under nutpie's JAX backend panics
    ("expected chol_stds but found chol_corr"): `compute_corr=False` + `expand_packed_triangular`.
    Time `pytensor.function(mode="JAX")` with `np.asarray` on outputs (async dispatch looks 50x
    faster). A three-term recurrence for a minimal (decaying) solution explodes forwards: solve it
    as a boundary-value problem. Binomial capture thinning in the telegraph model is exactly a
    rescaled synthesis rate - absolute capture efficiency is never identified from counts.
  - **Lineage models (E56).** A `scan` Kalman filter over 279 lineages x 68 generations: ~4 ms
    per gradient, 160 s per fit, no faster under JAX; fixed 8-generation windows as one `MvNormal`
    with closed-form covariance: ~20 s. `az.loo` with several observed `MvNormal`s raises "several
    log likelihood arrays": concatenate into one variable in a hand-built DataTree. HalfNormal
    priors hugging 0 on noise scales froze a chain (1,002 divergences, then PSIS "All tail values
    are the same"): Gamma(2, 50). Parameters near 1e-3 (growth per minute) gave r_hat 1.6: rescale
    units (per hour). Dropping outlier cycles (> 4 MAD) selects on the outcome and moves slopes.
  - **Particle tracks (E57).** The MA(1) displacement covariance (localisation error) is tridiagonal
    Toeplitz, whose eigenvectors are a fixed discrete sine basis: rotate each track once in NumPy
    and the likelihood is a plain `Normal` (200 tracks, 400 parameters, 2 s). Model variables used
    inside a `scan` step must be passed as `non_sequences`, or gradients fail with
    "'RandomGeneratorVariable' object has no attribute 'shape'". scan/batched-Cholesky models ran
    2x faster with `compile_kwargs={"backend": "jax", "gradient_backend": "jax"}`. `0**a` has a
    NaN gradient in a: `exp(a * log(max(x, 1e-300)))`. Hierarchical fBM with free per-track
    amplitudes biased alpha upward on 30-step Brownian tracks: pool the amplitudes. An HMM with
    independent emissions cannot separate a bound state's D from localisation error.
  - **Localisation microscopy (E58).** Batched Fisher matrices via `np.einsum("bpd,bpe,bp->bde")`
    build a (B, pixels, D, D) temporary (~800 MB for 4,000 patches): use
    `np.matmul(np.swapaxes(J * w[..., None], 1, 2), J)`. They can be exactly singular: `pinv`, and
    treat non-positive variance as infinite sd. A Laplace evidence with an emitter whose position no
    data constrain (masked pixels + flat prior) is +inf: use a proper Gaussian position prior.
    `pm.sample_smc(cores=2)` peaked at 2.3 GB here - `cores=1` gave 1.3 GB;
    `compute_convergence_checks=False` silences per-run ESS warnings. On real tissue frames the
    emitter-count model added faint companions in 51% of detections (13% in simulation): forward
    model misfit, not molecules - report it.
  - **Step-detection HMMs (E59).** Scaling the forward pass by the max emission over ALL states
    overflows when an unreachable state has a large emission (0 * inf = NaN energy): take the max
    over reachable predecessors and clip. `pm.CustomDist(signature="(n),()->()")` passes batched
    params to `logp`: `lk.reshape((-1,))[-n:]`. In `xr.Dataset`, a variable named like its own dim
    becomes a coordinate and `az.loo` fails ("list index out of range"). nutpie's start jitter split
    lattice-HMM chains into a noise-absorbs-steps mode: `compile_kwargs={"jitter_rvs": set()}` +
    common `initvals`. Hypoexponential rates without an `ordered` transform: r_hat 1.53, ESS 7.
  - **Inverse problems / TFM (E60).** `pm.HalfCauchy(..., shape=np.int64(n))` raises "shape must be
    tuple/int": cast with `int()` or use dims. A stationary Gaussian prior with white noise gives a
    flat posterior-sd map - it cannot show where the fit is wrong (the error sat at the
    adhesions). On PIV displacement fields a white-prior marginal likelihood drove the noise to
    2e-7 nm (PIV already smoothed the field): compare the data's power spectrum with each model's.
    Dense sufficient statistics (Cholesky of A^T A) let a 1,969-parameter horseshoe sample in ~60 s
    without touching 8k observations. The L-curve may have no corner; max-curvature then depends
    on the lambda range scanned. Nonlinear summaries (strain energy, total |t|) can be biased far
    beyond their posterior width.
  - **Pattern formation / proofreading (E61).** A batched 4x4 `pt.linalg.cholesky`/`solve_triangular`
    over ~1,600 wavenumbers was too slow to finish; a rank-2 Woodbury rewrite (2x2 algebra) ran at
    0.1 ms per gradient. nutpie `adaptation="low_rank"` gave ~150 divergences on a curved posterior;
    default diagonal + `target_accept=0.95`, `tune=1500` gave 0. Summing out a discrete N while
    sampling a rate whose meaning depends on N split chains (r_hat 1.44): parameterise by a quantity
    identified for every N (the local slope). A shell `alarm` that kills memguard orphans its child.
  - **Failure and pivots (E62).** Prior-to-posterior contraction against a vague prior was > 90% for
    an MMM's Google - Meta ROI difference, which three priors then moved from P = 0.65 to 1.00: test
    identification by swapping priors (or `az.psense`), not by contraction. Conjura brand `f7493de0`
    (US apparel) has weekly Google/Meta spend correlated 0.89 - a ready-made collinear example. A
    4-weekly random-walk baseline instead of a linear trend moved total media ROI from 31 to 25 with
    non-overlapping intervals; LOO preferred it by 44 +- 6 (some k-hat > 0.7) - fit, not
    attribution. Exact `pm.gp.Marginal` gradients grow as n^2.7 (168 ms at n = 2000; timing up to
    n = 3000 peaked at 2 GB); an HSGP NegBin on all 17,379 bike hours costs 1.25 ms per gradient but
    took ~8 minutes to sample. `az.extract(pp, var_names=[...])` on a posterior-predictive DataTree
    raises "Can not extract posterior": pass `group="posterior_predictive"`.
  - **Quasi-experiments (E63).** In a triangular IV likelihood (outcome conditioned on the observed
    endogenous regressor) posterior-predictive outcomes are built around the *observed* regressor, so
    the replicated schooling-wage correlation came out near 0 against 0.31: add
    `beta * (e_rep - e_obs)`. The LKJ IV posterior is a beta-rho ridge: nutpie
    `nuts={"adaptation": "low_rank"}` took bulk ESS from ~250 to ~1800; with a weak instrument the
    tails of beta are set by the LKJ eta, not the prior on beta. N(0, 1) on a standardised jump that
    is ~2 sd shrank it by 20%: compare posterior against the raw estimate.
  - **Population PK (E64).** A lag time as `pt.maximum(t - tlag, 0)` has no gradient for samples before
    the lag; nutpie's start jitter left one chain in a spurious lag mode (r_hat 1.13, no divergences):
    `initvals={"tlag": 0.6}` plus `compile_kwargs={"jitter_rvs": {...all free RVs but tlag}}`. The oral
    one-compartment flip-flop (ka <-> ke) is an exact second mode with unit Jacobian: only multi-start
    chains (PyMC NUTS with a list of per-chain `initvals`, `cores=2`) reveal it. Write the solution with
    `expm1` so it stays finite at ka = ke. Many held-out refits: one compiled nutpie model with a 0/1
    likelihood mask in `pm.Data` and `compiled.with_data(...)`.
  - **Hawkes / ETAS (E65).** An exact O(n^2) Omori pair sum cost 3.6 ms per gradient at n = 790 (fit
    ~2 min); writing (t + c)^-p as a trapezoid mixture of 79 exponentials driven by a `pytensor.scan`
    recursion cost 0.4 ms and matched logp to 1e-5. PyTensor 3.3 has no `pt.logcumsumexp`.
    `model.compile_logp()(point)` wants value variables only: a `find_MAP` result (with deterministics)
    raises "Too many parameter passed". Cap forecast cascades (near-critical draws explode) and report
    how many hit the cap. A constant magnitude of completeness after a mainshock biased c, p, b and
    alpha; a time-varying Mc(t) in the likelihood fixed it.
  - **A/B tests at scale (E66).** `pm.sample(var_names=[...])` under nutpie still stored every free
    variable. Student-t effects written non-centred (`tau * StudentT(nu, 0, 1)`) gave tau/nu ESS ~130
    with no divergences; centred `StudentT(nu, 0, tau)` tripled it (≈45 clicks per arm is not weak
    data). A test intercept plus arm effects is a ridge: subtract each test's mean arm effect. A pandas
    `Styler` shows as `<Styler at 0x...>` in `inspect_nb.py`, so print a rounded DataFrame.
    `plt.hist(density=True)` on log-spaced bins misleads: use `weights=1/n`.
  - **Rankings (E67).** Bradley-Terry / Plackett-Luce skills under a flat prior sampled with 0
    divergences and r_hat ~1.9 (ESS 6) while every skill *difference* had r_hat 1.00: check r_hat on
    identified contrasts and use `pm.ZeroSumNormal`; anchoring one player instead inflates everyone
    else's sd. `pm.ZeroSumNormal(dims=(..., "team"), n_zerosum_axes=1)` constrains only the LAST axis.
    Plackett-Luce as a `pm.Potential`: reverse cumulative denominators via
    `pt.cumsum(e[:, ::-1], axis=1)[:, ::-1]` and mask padding with `pt.log(pt.where(valid, tail, 1.0))`
    (0 * log 0 gives NaN). A PPC on a sufficient statistic (wins per player) cannot fail.
  - **Discrete choice (E68).** Leave-one-*person*-out for a random-coefficient panel: summing task
    log-likelihoods per person gave Pareto k > 0.7 for 359 of 361 people. Integrate the person effects
    out instead; plain Monte Carlo from N(mu, Sigma) was biased low by ~100 nats at R = 200 (still ~12 at
    R = 2000), importance sampling from a t fitted to each person's posterior draws converged at R = 200.
    `az.loo` on a hand-built log-likelihood DataTree needs some `posterior` group (a dummy
    `(chain, draw)` variable works). CRAN `.rda` files from the GitHub mirror may be bzip2, not gzip.
  - **Latent class models (E69).** `pm.sample(nuts_sampler="pymc", initvals=[4 dicts], cores=2)`
    fails because `chains` defaults to `cores`: pass `chains=4`. Under label switching the prevalence
    (near 0.5) showed r_hat 1.16 while sensitivities showed 1.7: check every parameter. A random-effects
    latent class model won LOO by ~21 nats but its random effect absorbed the class (a slide nobody
    called positive got P(disease) = 0.27): check what the latent class still means, not only the fit.
  - **Compositional data (E70).** A structural zero in `pm.DirichletMultinomial`:
    `a = pt.where(present, phi * p, 1e-8)` (a zero count then adds exactly 0 to the logp); in
    `pm.Multinomial` set the absent part's logit to `-inf` before the softmax. `pm.MvNormal` takes a
    batched Cholesky `(n, k, k)` for a per-row covariance and still gives one log-likelihood per row.
    LOO between a Dirichlet and a logistic-normal needs the Jacobian: add `-sum(log x)` per row to the
    ALR log-likelihood, or the comparison is off by ~170 nats and picks the wrong model. A coords dim
    named `sample` triggers an ArviZ UserWarning on every fit (and breaks `az.extract`).
  - **Drift diffusion / Wiener likelihood (E71).** Navarro-Fuss with fixed terms (small-time k = -2..2
    below u = 0.5, two large-time terms above), each branch fed a clipped u, is accurate to 1e-8 with
    finite gradients. 3-node Gauss-Legendre over the start range is fine for sz <= 0.4 but 31% off at
    sz = 0.9: check the log-likelihood at posterior draws against 40 nodes rather than trusting a
    unit test. In a wrapper that adds a quadrature axis, EVERY per-trial argument needs `[..., None]`
    (a per-trial `sv` without it gave "Vectorized input has an incompatible shape"). Speed: one
    gradient on 7.8k trials took 1.1 ms under JAX (2-3 cores per call) vs 5 ms under Numba; nutpie
    runs JAX chains serially (GIL), Numba chains in parallel; numpyro with 4 host devices was slower
    than both. Unrolling the series by hand sped JAX up and slowed Numba down. A uniform contaminant
    with a random key over the whole RT window (i) made phantom slow errors wherever errors are rare
    and (ii) left t0 mixing at r_hat 1.14 with zero divergences; a fast-guess contaminant (uniform
    below 0.5 s, per-instruction rate) fixed both. With the contaminant rate FIXED, trials faster than
    every plausible t0 have a constant log-likelihood and `az.loo` raises "All tail values are the
    same"; estimating the rate removes it. A signed response time (+ upper / - lower) in one
    `pm.CustomDist` gives per-trial LOO for choice and time together.
  - **Topic models (E72).** LDA with token topics summed out (`pm.Multinomial(p=theta @ phi)`) samples
    fine on a small simulated corpus, but raw r_hat of `phi` is ~1.75 with zero divergences from label
    switching across chains: align chains with `linear_sum_assignment` first. On 800 headline documents
    x 652 words (sparse Dirichlet 0.1) NUTS took 6 minutes, 517 divergences, depth-10 transitions, four
    different topic sets: use a Numba collapsed Gibbs sampler (~1 ms per sweep over 50k tokens) and
    report stability across restarts. Even on a 32-colour vocabulary, jointly sampling palettes and
    mixtures hit tree depth 9-10 (~4 min; the Theta-Phi trade-off); with Phi fixed the era model took
    ~50 s. Zero-sum or centred mixture parameterisations and low-rank adaptation did not help (low-rank
    was slower). `pm.Dirichlet` rows with alpha < 1: ~295 s at max depth; the normalised-Gamma construction
    (`u = log g`, `pm.Flat` + Potential `a*u - exp(u) - gammaln(a)`, `theta = softmax(u)`) gave the same
    answers in ~145 s at depth 8, and a mixture over covariate levels for unlabelled documents is exact on
    that scale. A logistic-normal (STM-style) prior dated held-out documents OVERCONFIDENTLY (log score
    worse than chance) - its quadratic penalty on near-absent topics; the Dirichlet was better. Pooling a
    downstream regression over posterior draws of theta ATTENUATED effects by ~25% (verified by simulation);
    the posterior-mean plug-in was unbiased. Held-out document completion kept improving to K = 80 when
    documents repeat their own words. LoC's www.loc.gov answers a browser-like User-Agent with a
    Cloudflare challenge (403); a plain one works. Pixel-to-codebook assignment over 2.3M pixels needs
    chunking (a pixels x codes x 3 temporary hit the memory cap). Pixels are not independent tokens: top
    vs bottom halves gave chi-square/df ~20, i.e. ~120 effective tokens per poster.
    Topic displays: word-by-word highlighted text in matplotlib needs `fig.canvas.get_renderer()` and
    `text.get_window_extent(renderer)` converted with `ax.transData.inverted()` to place the next word
    (also for a legend row of long labels); 2-D MDS of the 24 chain topics kept only 37% of the JS-distance
    variation - say so on the map.
    Web/retail corpora (E72 part H): the UCI Online Retail spreadsheet needs openpyxl - convert once
    with `uv run --no-project --with openpyxl` (tools/build_e72_extras.py) instead of adding a
    dependency. On msnbc.com sessions (17 categories) LDA did NOT beat "more of the same" (the session's
    own counts smoothed to popularity) at predicting the rest of a visit, and lost to popularity on
    unseen categories; on retail baskets it matched item-to-item cosine only at K = 80. Always include
    a strong simple baseline. Binarise per-customer product counts, or wholesalers' repeat orders
    dominate their documents.
  - **Newer topic models (E73).** Measure topic stability with top-word Jaccard after Hungarian matching,
    not cosine of word distributions: ProdLDA's near-uniform softmax(B) rows gave cosine 0.99 between runs
    whose top words barely overlapped. `from module import *` skips `_private` Numba kernels - import them
    by name. GSDMM on headline sets made one catch-all cluster of half the documents (also with 40
    clusters); anchor words on 4.5k short docs were poor (diversity 0.33) and anchor-started Gibbs did not
    make topics agree; learned asymmetric alpha and a weak-limit HDP did not switch topics off (HDP ~40 topics
    > 1% at truncation 40 or 100). ProdLDA in plain JAX: batch-normalise decoder logits, Adam b1 = 0.99,
    300 epochs x 4 seeds ~25 s. Supervised LDA must be scored on held-out documents via fold-in. HPF CAVI
    with a (nonzeros x K) responsibility array peaked at 1.5 GB for 250k nonzeros x 80.
  - **Colour science and fading (E74).** Spectra to CIELAB is `R @ W` (CMF x illuminant, columns
    normalised so white = 1) plus a cube root: write it once for NumPy and once with `pt.switch` for the
    model, and check it against published Lab values (0.02 units on the xenon data). Kubelka-Munk K/S
    `(1-R)^2/2R` is additive, so fading is linear in K/S: a rank-one SVD of the K/S *changes* tells
    you before fitting whether "one chromophore gets weaker" can work. Dye spectra from a sample minus
    the paper go slightly negative at some wavelengths: clip K/S at 1e-6 before inverting or a grid
    produces NaN. Fit to CIELAB (3 numbers per spectrum) rather than 36 correlated reflectances. A
    degradation-product term shared across light sources was captured by the smooth, precise
    microfading curves and missed the xenon hue shifts: give each light source its own product term.
    Rates from two instruments need a per-colourant transfer factor (pooled); expect it to vary ~50x.
    Photographs of two impressions: register by FFT cross-correlation of edge maps over a scale grid;
    an affine Lab map between photos distorts saturated colours, so calibrate each photo against
    inert anchors (bare paper, carbon ink) inside the model. Recipes: sum out a handful in PyMC
    (`pt.logsumexp` over per-recipe log-likelihoods in a `pm.Potential`, recover probabilities from
    a Deterministic); for many tiny multimodal problems use an exact grid per posterior draw. Use a
    lab posterior as a prior (MvNormal on per-dye parameters) - "cut" - so a weak photograph cannot
    drag lab rates. `pm.sample(idata_kwargs={"log_likelihood": True})` warns FutureWarning: call
    `pm.compute_log_likelihood`. `plt.figure()` under the arviz style + manual `add_axes` warns about
    layoutgrids: `plt.subplots(..., layout="none")`. Builds in ~190 s at 1.2 GB.
  - **Partition posteriors and segmentation (E75).** A Potts x CRP collapsed Gibbs chain started with everything
    in one segment stayed there (K = 2, 1,259 nats below the posterior at beta = 2) with no warning; start from
    random labels, anneal beta over burn-in and add parallel tempering (inverse temperatures 1-0.7, swaps
    40-65%; below ~0.6 the tempered copies sit in a many-cluster phase and never swap). Even so, 2 of 8
    photographs kept two chains 19-26 nats apart: compare chain log posteriors. Starting at singletons overflows
    a `kmax`-sized cluster table and Numba segfaults silently (exit 245): allocate n + 2 slots. The partition
    prior alone collapses (largest segment 97% at beta = 0.01), so a prior predictive cannot choose beta; tune
    it on held-out images. NUTS on a truncated stick-breaking mixture of superpixel features: 0 divergences,
    r_hat 2.8, chain log densities 150+ apart, all 12 components used. A sliding-window texture feature makes
    a halo class along every edge: compute it inside each superpixel. Tabulating the size-only terms of the NIW
    log marginal likelihood halved sampler time. A Numba loop over a tuple of arrays with different ndim fails
    to compile: write a `_swap(arr, r)` helper. Posterior boundary probabilities came out nearly binary and
    uncalibrated against people (0.99 -> 59% of people). Builds in ~2-2.5 min at 1.1 GB.
  - **Metamers and spectral inversion (E76).** Build 10 nm tristimulus weights by integrating the 1 nm
    light x CMF against linear-interpolation "hats" per node: point-sampling FL11 at 10 nm is off by 1 ΔE00
    (3 at worst) because its lines fall between nodes. Batch independent inversions as one model with a `chip`
    dim. Expect tree depth 8-9; nutpie `adaptation="low_rank"` was 7-25x slower with divergences, so keep the
    diagonal default. Metamer-mismatch bodies are exact and cheap with `scipy.optimize.linprog(method="highs")`
    (900 LPs in 0.5 s). A 3-component linear model looks as good as a full learned prior at the posterior
    median but covers 66-74% at nominal 90%: validate the colour under *unmeasured* lights, not the fit. A
    calibrated global-Gaussian posterior lost a decision to a nearest-neighbour rule that uses local
    structure; check decisions against simple rules. Builds in ~3 min at ~1.1-1.4 GB.
  - **Colour naming (E77).** A Gaussian-category softmax written as centre + width per term is a ridge (a far
    centre with a huge width is a linear logit: 56-94 divergences, r_hat 1.06). Write it as multinomial
    regression on standardised quadratic CIELAB features with `pm.ZeroSumNormal(dims=("feat", "term"))`:
    pooled fits 3 s, speaker-level models 15-60 s. Put the likelihood in a `pm.Potential` with one-hot counts
    (`pt.einsum("ck,skt->sct")`). A pooled model matches every per-chip share yet fails a per-speaker check
    completely: check at the level of the real unit. WCS `foci-exp.txt` has CR line endings and lists A1-A40 /
    J1-J40 for one white/black choice: map to A0/J0 and deduplicate, or 70% of focus rows are dropped. One
    random scoring split per speaker was too noisy to compare question strategies: average several and report
    paired per-speaker differences. Importance sampling of one new speaker's 16 effects stayed usable to 40
    answers (ESS median 161-578 of 8,000, worst 8). A display colour per term from the argmax chip picks ties
    badly; use a P^8-weighted CIELAB mean. Builds in ~250 s at under 1.4 GB.
  - **Transits and orbits (E78).** `pt.interp` builds a data x grid comparison matrix: 175k points x 265 nodes
    used 2.9 GB and 230 ms per gradient; index a piecewise-uniform grid by hand (a few ms). Tabulate the
    transit's blocked fraction in z per (k, u1, u2) instead of evaluating the quadrature at every supersampled
    time. Integrate per-window polynomial baselines out analytically (projection with an orthonormal Q, window
    sums as cumsum differences): 5,000 nuisance parameters for free. For Kepler-10b, 5 long-cadence sub-steps
    were 2.5 ppm rms off (it matters with 1,500 transits); 11 were within 0.7 ppm. A single planet in
    (log rho*, b) failed (12 divergences, r_hat 1.18); (log duration, b) plus target_accept 0.95 sampled
    cleanly. Switch off start jitter for period/epoch offsets: one prior unit of jitter shifts the end transits
    by 25-45 minutes. Short-arc orbit ranging on a rectangular (log rho, rho-dot) grid zoomed onto the wrong
    nodes and reported e ~ 13 from a 10-day arc (truth 3.36): trace the ridge with a 5-parameter LM per
    distance, then use a sheared grid of +-6 conditional sd. Pass the arc as a mask argument so JAX compiles
    once. MPC's NEOSSat (C53) positions carry geocentric pos1-pos3 and it has no parallax constants. uv-run
    Python fails TLS to ssd.jpl.nasa.gov here: `--with truststore`. Builds in ~340 s at ~2 GB.
  - **CMB field-level inference (E79).** Planck's 2 GB HEALPix FITS are NESTED tables: fetch only a patch's
    rows with HTTP range requests (IRSA supports them; the big file sometimes answers 504 - retry). Use a
    Hartley basis (Re - Im of the FFT) so every field coefficient is real and independent. At Planck noise,
    non-centred coefficients froze (r_hat 3.6, zero divergences) and centred ones froze at 30x the noise;
    partial non-centring with w = 1/(1+S/N) per mode works in both. A large mask hole or unobserved border
    sends nutpie to tree depth 10 on every draw (a Hartley-diagonal mass matrix cannot precondition
    prior-only directions): use Gibbs with preconditioned CG plus an exact dense block for modes below
    l ~ 300; CG stopped at 1e-4 without that block biased large-scale bandpowers 30-40% low. A periodic model
    on a non-periodic patch fakes small-scale power (pad ~1 degree), and the prior must include power aliased
    from beyond Nyquist or the top bins come out high. `np.matmul` was 6x faster than `einsum` in the
    preconditioner. Builds in ~150 s at ~1.3 GB.
  - **Pixel-level lensing (E80).** Drizzled HST images correlate neighbouring pixels (lag-1 ~0.23, sum of
    correlations 2.1): an independent-pixel likelihood shrinks every posterior sd by ~1.4 with nothing visible
    in the residuals - whiten with FFT(r/sigma)/sqrt(P(k)) from a blank-sky patch. All six optimisations from
    random prior draws landed in wrong modes; a staged start (masked lens-light fit, ring radius from the
    azimuthal profile, a few source positions) worked 4 times in 5. `jax.hessian` of a 900-pixel evidence
    blew the 3 GB cap: central differences of the exact JAX gradient use one gradient's memory.
    `arctan2(e2, e1)` has a NaN gradient at e = 0: write the elliptical radius as a quadratic form in
    (e1, e2). Setting det A = 1 at the singular centre makes a fake critical curve: drop contours near the
    centre instead. nutpie `adaptation="low_rank"` gave depth 3-4 on 24 correlated lens parameters.
    Builds in ~225 s at ~1.1-1.6 GB.
  - **Circular data (E81).** `pm.VonMises` returns -inf for observations outside [-pi, pi]: wrap the data
    first. `mu ~ Uniform(-pi, pi)` near +-pi pinned a chain to the wall (r_hat 2.4, zero divergences), and the
    same broke a von Mises activity mixture: sample natural parameters eta = kappa (cos mu, sin mu) with a
    normal prior (the log-likelihood is concave in eta). A free point (c, s) used only for its angle funnels
    near the origin. The tan-half link mu0 + 2 atan(beta x) has a real second mode at large |beta| (a step
    function); the canonical link eta = XB avoids it (+242 LOO). With label switching check r_hat of the
    density on a grid. A log-Fourier density can be fitted from its trigonometric moments (6 species in ~6 s).
    ASOS reports winds under 3 kt as calm with direction 0: drop calms. Use local standard time for diurnal
    effects. Circular PIT needs a chosen origin; jitter directions rounded to 10 degrees. ~200 s at ~2 GB.
  - **Bayesian optimisation (E82).** Thousands of surrogate refits are cheap with one compiled
    `model.logp_dlogp_function(ravel_inputs=True)` + `pm.set_data` (arrays may change length, no recompile)
    + scipy L-BFGS: ~3 ms per MAP refit (`DictToArrayBijection` / `RaveledVars` map vectors to parameters).
    `nutpie.compile_pymc_model(m).with_data(...)` refits NUTS in 0.2-0.3 s (target_accept 0.95 removed 37
    divergences at n = 30). A categorical grid kernel is per-factor level matrices indexed by `idx` (equals
    ExpQuad on one-hot with ls = 1/sqrt(-log rho)); on a full grid it is Kronecker, so exact joint draws need
    five tiny Choleskys + Matheron's rule. A category coded as a number made BO worse than random search for
    ~15 reactions. MAP plug-in sd was ~24% too small yet campaigns did as well as NUTS ones. Max-EI < threshold
    is not a safe stopping rule. Pair campaigns by seed; compute random search exactly. ~200 s at 0.9 GB.
  - **Quantile regression (E83).** `pm.AsymmetricLaplace(mu, b, q=tau)`'s `b` is a RATE in a symmetric
    parameterisation: the check-loss ALD with scale sigma is `b = sqrt(tau (1 - tau)) / sigma`; it has no
    logcdf. It is a working likelihood: the mode is the LP estimate but posterior sds were 0.35-0.9 of
    bootstrap sds and nominal 90% intervals covered 65% (slope, tau = 0.9) in simulation, as the sandwich
    predicts; with sigma fixed at 1, grams vs kilograms changed posterior sds 20-35x. Fix with the
    Yang-Wang-He sandwich or a `pm.Potential` Gibbs posterior with a bootstrap-calibrated learning rate (one
    scalar cannot fix every coefficient). A NumPy Frisch-Newton solver: 13 ms vs 680 ms for HiGHS `linprog`.
    Monotone increments across tau never cross but need nutpie `adaptation="low_rank"`. Sinh-arcsinh
    regression with mu, epsilon, log delta all linear: every draw divergent, r_hat 8 - parameterise by the
    median and switch off jitter. Natality `cig_3` is "unknown" for 76% of births before 28 weeks. ~245 s.
  - **Market structure (E84).** A nested logit's normalised log-probabilities can go straight into
    `pm.Categorical(logit_p=...)`; scoring it in NumPy over (draws, rows, products, nests) peaked at 2.6 GB -
    chunk over draws. A factor-structured random-intercept logit (loadings centred over products) samples
    cleanly under nutpie in ~20 s, yet its loadings show r_hat 1.8 and ESS 6: rotation non-identifiability,
    not a sampling failure. Check `Lambda @ Lambda.T` (r_hat 1.03) and Procrustes-align draws for display.
    Delete fitted map idata you only need summaries of (each holds hh x product draws). ~180 s at 1.9 GB.
  - **Incidence tables (E85).** A Bernoulli-logit factor model on a household x product 0/1 table spends its
    first dimension on volume unless activity (log trips) and a household propensity are in the model and
    the loadings are centred. Report rotation-free summaries (normalised `Lambda @ Lambda.T`, and
    `Lambda @ Gamma.T` for covariate effects); generalised Procrustes for any map. Demographics for a third of
    households went into the prior means with a missing indicator (households without them shop 3x less:
    not MAR). Predicting a 2,340 x 14 next wave from 2,000 draws x 3 temporaries is ~1.5 GB: cap draws at
    500 and `del` side fits after scoring. completejourney's rds/rda read with `rdata` via
    `uv run --no-project --with rdata`. Eight fits; ~330 s at 2.5 GB.
  - **MRP (E36).** Group effects as plain `Normal` z plus a separate intercept (and a main
    effect plus its interaction) gave 28 divergences, 271 with r_hat 1.10 without state
    predictors; `pm.ZeroSumNormal` (`n_zerosum_axes=2` for interactions) gave 0. Non-centred
    effects with 4-6 levels and 55k respondents: r_hat up to 1.03 on sd and z, no divergences -
    judge by r_hat of the poststratified estimates (`az.rhat(xr.Dataset({"x": (("chain",
    "draw", ...), arr)}))` works on NumPy draws). PSIS-LOO on binomial cells scores cells, not
    states, and barely penalised dropping state predictors: validate MRP against a held-out
    benchmark. Diverging map colours: `TwoSlopeNorm(vcenter=0.5)`, not `Normalize(lo, hi)`.
  - **Extreme values (E37).** `pymc_extras` `GenExtreme` uses Coles' sign (scipy `c = -xi`);
    its `logcdf` returns -inf ABOVE the upper bound when xi < 0 (should be 0) - `logp` is fine.
    The GEV support wall causes hundreds of "Logp function returned error code" divergences:
    sample `sigma = L(mu, xi) + exp(u)` with the prior + Jacobian as a `pm.Potential` (339 -> 0-1).
    nutpie's `divergence_draw` is an index, not the failing position: read `divergence_message`.
    `az.loo(pointwise=True)` has `.elpd_i` / `.pareto_k`, so exact refits for flagged points can
    be spliced in. `fig.add_axes` under the arviz style warns: `plt.figure(layout="none")`.
  - **Renewal equation / nowcasting (E38).** Given R_t the renewal equation is linear in the
    infections: `pt.linalg.solve_triangular` replaces `scan` (checked against a loop). A
    non-centred weekly random walk on log R with strong count data hit tree depth 10; centred
    `pm.GaussianRandomWalk` + `pm.sample(nuts={"adaptation": "low_rank"}, target_accept=0.9)`
    gave depth 4 (~40 s). macOS has no `timeout`: `perl -e 'alarm N; exec @ARGV' cmd`.
  - **Radiocarbon calibration (E39).** NUTS on a continuous calendar date through the
    interpolated curve gets trapped in its wiggles (r_hat 2.85, ESS 5, zero divergences): sum
    the date out on a 1-year grid with `pt.logsumexp`. In a sequence model integrate each date
    over its phase via its precomputed cumulative calibrated likelihood interpolated at the
    boundaries (23 smooth parameters). Dirichlet-spaced boundaries: tree depth 10 and r_hat 1.25
    with 0 divergences; `nuts={"adaptation": "low_rank"}` fixed it. A likelihood floored with
    `log(max(mass, 1e-300))` leaves flat plateaus that strand chains; an outlier mixture removes
    them. `az.extract` fails if the model has a coordinate named `sample`.
  - **Poll aggregation (E40).** Two latent terms identified only as a sum (true opinion + shared
    polling bias, fixed prior scales): rotate the non-centred z's by the angle of the two scales
    so the data see one and the other is exactly its prior (r_hat 1.05 -> 1.006). Sparse early
    polls: ~60 divergences at `target_accept` 0.8, 0 at 0.95 at no time cost. A predictive check
    in poll space cannot see an error shared by all polls - validate against results. Plotly
    `USA-states` choropleths render blank in headless Chrome from the CDN; inline
    `plotly.min.js` to check them. The Economist `all_polls.csv` is the 2016 cycle; some of its
    CSVs use CR-only line endings (`lineterminator="\r"`).
  - **Distributional regression (E41).** `az.summary(round_to=None)` still rounds to 2
    significant figures (r_hat 1.010 prints as 1.0): use `round_to=4`. `dist_math.normal_lcdf`
    evaluates both switch branches; the `erfcx` branch overflows above ~37 and leaks NaN
    gradients (divergences) - for positive arguments use `log1p(-0.5*erfc(b/sqrt(2)))`.
    P-splines with thousands of observations: centred RW2 + `nuts={"adaptation": "low_rank"}`
    gave 0 divergences, non-centred ~100. A t CDF with free df (`betainc` gradients) cost
    190-450 s per fit; the untruncated Box-Cox t lost < 0.2% mass and fits in 19 s. Timing
    `nutpie.sample` right after compiling includes numba JIT: time a compiled `dlogp` instead.
  - **xarray on posteriors (E42-E44; xarray 2026.7).** `DataArray.rank` needs `bottleneck` (not
    installed): `xr.apply_ufunc(scipy.stats.rankdata, da, input_core_dims=[[d]],
    output_core_dims=[[d]], kwargs={"axis": -1})`. Two `az.extract` results carry different
    `(chain, draw)` MultiIndexes on `sample`, so arithmetic/concat between them outer-joins into
    NaN-padded samples: `.drop_vars(["sample", "chain", "draw"])` first (also before `xr.concat`
    over draws). An index-less new dim aligns by position with a `sample` MultiIndex of the same
    length (handy for fresh noise). Grouping keys must be COORDS: `groupby(name=Grouper)` on a
    data variable raises `KeyError` - `assign_coords` first. `groupby` sorts string labels
    alphabetically (Fri, Mon...; DJF, JJA, MAM, SON): reorder with `.sel`. `UniqueGrouper(labels=)`
    fails on object coords containing NaN. A `BinGrouper(labels=...)` dim is named `<coord>_bins`.
    xarray 2-D `.plot`/FacetGrid refuse string coords: plot integer positions, set tick labels.
    FacetGrid warns "layout has changed to tight" under the arviz style (harmless); calling
    `invert_yaxis()` per shared-y panel inverts twice. `coarsen` averages extra coords
    (string coords raise TypeError; pass `coord_func` or drop them) and labels blocks by their
    centre, `resample(date="W")` by the closing Sunday. ISO week numbers duplicate across a
    year boundary and `unstack` refuses them: use `(dayofyear - 1 + jan1.dayofweek) // 7` for a
    calendar grid. `xr.Coordinates.from_pandas_multiindex(idx, "obs")` + `unstack` puts
    `sample_posterior_predictive` rows back on a grid. `.polyfit` on a datetime dim gives
    per-nanosecond slopes: convert to years. pandas 3 string `pd.Index` as a concat dim later
    clashes with NumPy string labels (`Cannot interpret '<StringDtype...>'`): `dtype=object`.
    scipy.stats functions on DataArrays return bare ndarrays (wrap in `apply_ufunc`) and are slow
    inside `apply_ufunc(vectorize=True)` root-finding (`skewnorm.logcdf` 150 s vs 4 s via
    `special.ndtr - 2*special.owens_t`). `az.rhat(idata.posterior)` is a DataTree:
    `.to_dataset().to_dataarray().max()`. `model.to_graphviz()` raises ImportError (no graphviz).
    Quantiles over masked or rolling-edge draws warn "All-NaN slice": filter it.
  - **Plotting from labelled arrays (E44).** `with plt.rc_context({...}):` around a plot made every
    LATER figure vanish from the executed notebook: set/restore `plt.rcParams` by hand. `.values`
    is where names end - `.transpose(<names>)` right before handing an array to plotly/matplotlib
    (a `go.Heatmap(z=...)` rendered transposed with no error). Drop non-dimension coords along a
    dim (e.g. `units` on `measurement`) before `rename(measurement="m2")` or
    `to_dataset(dim=...)`. Vectorised `.sel(species=obs.species)` carries the indexer's other
    coords (e.g. `sex`) and can clash with the target's dims: drop them. `stack(group=(...))`
    MultiIndexes are awkward to relabel: drop the index and assign plain labels plus non-index
    coords. `np.linalg.solve` under `apply_ufunc` with a batched vector RHS (NumPy 2):
    `lambda A, b: np.linalg.solve(A, b[..., None])[..., 0]`.
  - **Models from E42/E43.** `pm.SkewNormal` with varying alpha in the direct parameterisation:
    r_hat 2.4, 0 divergences; parameterise by mean/sd (`delta = a/sqrt(1+a^2)`, `omega =
    sd/sqrt(1-2 delta^2/pi)`, `xi = mean - omega delta sqrt(2/pi)`): r_hat 1.006. 731 per-day
    effects next to intercept + trend: ESS ~170 whatever the zero-sum choice (low-rank: 225
    divergences); centring the day level on intercept + trend fixed it. Daily models with
    independent days overstate P(any extreme day) and return levels because hot days cluster.
  - **Checking animations.** Headless Chrome `--screenshot` can hang on a `to_jshtml()` page;
    decode the base64 frames from the output HTML and look at a few instead; strip every
    non-base64 character (escaped backslash-newlines) before decoding.
  - **Challenges C12-C15.** Hints YAML: PyYAML reads `-1.0e9` as a string (write `-1.0e+9`) and
    an unquoted colon in a `what:` text breaks parsing. Fitting on counts per covariate cell
    gives the same posterior as per-row data when features depend only on the cell (C12: 60 s
    -> 10 s). 10-degree-rounded directions as a 36-bin categorical with Fourier log-probabilities
    is an exact likelihood with no Bessel functions. Censored models: code the truth the same
    way before checking coverage, and take "P(best)" argmax on the latent scale (draws tie at
    the bound and argmax picks the first). With ~1 observation per interaction cell there is a
    noise-vs-interaction ridge that non-centring does not fix: judge r_hat/ESS on predictions.
    A centred MvNormal hierarchy (516 x 10, C15) under nutpie: 0 divergences but r_hat 1.08,
    ESS 33 - no warning from divergences; non-centring 94 s -> 21 s. IIA's exactly proportional
    substitution holds only at one common price vector. `rq_fn` goes singular with one dummy
    per sparse cell. Pairing draws from two independent posteriors inflates "switch" counts
    (net is unaffected). A held-out flag-rate check has little power against too-narrow bands.
  - **GPU ensembles: ChEES and MEADS with blackjax (E86).** Consumer GPUs: float32 was ~17x faster than
    float64 at 128 chains (3090 Ti), and float32 logp error was ~0.04 sd at logp ~ -37,000, fine for ChEES.
    **Baselines:** NumPy's OpenBLAS pool ate nutpie: set `OPENBLAS_NUM_THREADS=1` before importing NumPy (2-3x)
    and use more chains; these two changes cut a headline 200x to 60x. `nutpie.compile_pymc_model(var_names=)`
    only filters derived variables, free ones are always stored: use `store_mass_matrix=False` and
    `zarr_store=nutpie.zarr_store.LocalStore(dir)`, which opens lazily. `get_jaxified_logp(model)`: the default
    `negative_logp=True` returns +logp and False flips it. It needs `model.replace_rvs_by_values` for other
    outputs (shared RNG error otherwise). **`import pymc` turns JAX x64 on**: set `jax_enable_x64` yourself
    (float32/float64 carry error in `while_loop` otherwise). `chees_adaptation` default (identity metric): r_hat
    1.07-1.24 at healthy acceptance; `mass_matrix_estimation="diagonal"` adds a length floor with a d x d
    accumulator (4.6 GiB float64 at d = 24,810). **One stuck chain can inflate that floor for all chains** (L up
    to 980, hundreds of divergences, wrong totals, seed-dependent): warm up in two stages and restart chains
    > 6 robust sds from the ensemble in logp or hyperparameters from healthy copies - check they are stuck, not a
    mode. A second `warmup.run` is a fresh warmup and lowers L even with nothing culled. Printed L is a maximum;
    the jittered mean is L/2. `meads_adaptation` from dispersed starts: step size 0, healthy acceptance, ZERO
    divergences, r_hat 10 to 10^15 - frozen chains accept. It needs a start in the typical set (Adam overshoots
    to the mode), `step_size_multiplier=0.25` here, at least 16 chains per fold (8 collapsed on 1 seed of 3) and
    results vary between identical runs. Half-normal or Gamma priors on field sds let a log sd run to -4e7 under
    MEADS (float64 too): their tail is linear in log sd; LogNormal's is quadratic. Timing only
    `num_integration_steps` lets XLA delete the whole ChEES sampler (fixed sequence, 0 ms): return a function
    of the positions. NUTS trees were nearly all 127 under `vmap` here, so no lock-step waste; it still cost 4x
    per gradient in bookkeeping. Each chain count is a new XLA program: `jax.clear_caches()` between timings.
    spatstat's `bei` has 3,604 trees (docs say 3,605). An HSGP on a grid is `Phi_y (sqrt(S) * z) Phi_x^T`; check
    the boundary against the fitted lengthscale (c = 1.25 left 40% of the variance at the edges). A predictive
    check that keeps a fitted fine field is in-sample: redraw its z. A fine-scale Matern 1/2 needs many modes:
    Matern 3/2 at 64 x 128 pushed its lengthscale below the resolution. ~10 min at 4.9 GB on the GPU path; ~5.5
    min at 1.7 GB on 8 CPU cores, plain install.
  - **Air quality data and value of information (E89).** AQS writes Event Type as the string `None`: read
    with `keep_default_na=False`, or a filter keeps 4% of the rows. Daily PM2.5 holds the original T640 series
    (methods 236, 238) beside the corrected one under other POCs, about 1.1 ug/m3 high: drop them, never take a
    maximum over POCs, and rebuild annual means from daily files, because the 2023 annual rows say `Multiple
    Methods Used` and keep the old data. Assigning a frame through `df.loc[idx, cols] = other[cols2]` aligns on
    column names and wrote all NaN with no error: use `.to_numpy()`. **`import arviz` leaves a lazy stub in
    `sys.modules["jax"]`, and Matplotlib's first plot tests that entry, which imports all of JAX** (291 modules)
    in a notebook that never uses it: `sys.modules.pop("jax", None)` after the imports. `"jax" in sys.modules`
    proves nothing; look for `jax.` submodules. An exact county covariance is `K - H'H`: store `H`, the prior
    part is a formula (0.5 against 1.9 GB here). Reading all of `H` per candidate is bandwidth-bound, so build
    the candidate-by-undecided block once and keep picks as a low-rank factor: a run no longer consumes the
    covariance, and draw subsets are views. Greedy gains after round one hold each draw's mean fixed, so their
    sum overstated the simulated joint value of a set by 1.7-2.4x: simulate readings jointly, nested through the
    lower Cholesky factor, or size-to-size steps drown in independent noise. Fixed means also bend the picks: a
    county near 0.5 keeps drawing them. Let each county's mean move by a variance that adds per pick, and the same
    data gave a list worth a fifth more. A method term learned across sites can be confounded with siting: check it
    against same-site, same-day pairs. On a GP with a
    nugget a monitored county keeps a real P(above): 89% of the people at risk were in monitored counties, so
    check where a value lands before saying what a shortlist buys. State borders need no GIS:
    an edge used by two groups of counties, or by one county only, is a border.
  - **Election forecasts and spending nowcasts (E94).** `az.rhat(idata.posterior).to_dataset().to_dataarray().max()`
    broadcasts every variable to the union of all dims (chain x draw x office x x x cycle x state x week x pollster x
    polled) and a pilot was killed at 9 GB: take the max one variable at a time. The E40 rotation of the national
    margin and the shared polling error was needed with nothing to warn: sampled directly, 0 divergences and r_hat
    1.018, but ESS 350 against 5,000 rotated (1.05 at another seed). Six group intercepts with hundreds of rows each:
    non-centred gave 13-87 divergences, centred with `target_accept=0.95` gave 0-4 (E25 again). Student-t log errors
    on per-candidate spending had good per-candidate coverage, yet sums of draws reached $10^{11}$: check the sum of
    heavy-tailed predictions, not only the marginals. Leakage: filter FiveThirtyEight polls by `created_at`, not end
    date, and FEC filings by receipt date. The FEC report bulk file holds current versions only (an amendment after
    the eve drops a report from "known by the eve"); the IE files hold prank filers with $10^{10}$ items.
  - **Queues, big tables and chained models (E120).** `az.extract(idata, num_samples=...)` returns a
    Dataset when the posterior has several variables and a bare DataArray when it has one, so
    `az.extract(idata)["x"]` raises `KeyError` on a one-variable model: pass `var_names="x"`. For
    hundreds of thousands of rows with few distinct values, count identical rows and put
    `pm.Potential("loglik", (n * logp).sum())` in the model (317,000 calls became 12,000 rows and a
    7 s fit); there is then no `observed`, so no `pm.sample_posterior_predictive` and no LOO: do
    predictive checks in NumPy. A day effect on every row of a (day, hour) table mixes badly when
    non-centred (the data pin each day): write it centred, with `pm.ZeroSumNormal` for the fixed
    profiles. Numba is installed (a dependency of the stack, not declared): `@njit` without
    `cache=True` in a notebook, since a kernel has no file to cache next to. A percent-format source
    with only `print` outputs runs as a plain script (`MPLBACKEND=Agg python notebook_src/...py`),
    which is the quick way to read numbers before a real build. Validating a chain of models: replay
    real days through the assembled simulator and look at the error by month and by hour, because a
    component can pass every check of its own and still be the reason the whole fails (the service
    model here was blind to the calendar and the clock).
  - **Many latent paths, scores and base rates (E121).** A variable named like a coordinate raises
    `ValueError: Variable name 'phase' conflicts with an existing dimension name`: give the coord
    another name. A random walk with 33,000 latent strengths and a stored `Deterministic` path ran
    over six minutes and past 3 GB under nutpie: fit the hyperparameters on a subset (250 units),
    then smooth every unit with batched Newton steps (`np.linalg.solve` on an (A, P, P) stack, steps
    clipped; unclipped Newton diverged). Random-walk steps with a shared scale and many empty
    unit-periods: centred steps gave ESS 31 and r_hat 1.13 for the scale,
    `start + tau * cumsum(Normal(0, 1))` gave ESS 320 to 500. An overdispersion repair can match the
    overall sd of z-scores and still have the wrong shape: plot the sd against the amount of
    information per unit before keeping it. With a case-control sample, carry a `weight` column and
    put the population base rate in the model, not the sample's share. Lichess dumps: `[%eval]` is
    on 0.4% of games in 2013-01 and about 15% from mid-2014; `Termination "Rules infraction"` is not
    a cheat label in 2014; the API hides `tosViolation` on closed accounts. `tools/inspect_nb.py`
    cuts long stream lines: read the notebook JSON for wide tables. pandas 3: `df.sum(1)` puts a
    `Pandas4Warning` in the output, write `sum(axis=1)`.
  - **Interacting trajectories and remote archives (E122).** MBTA "Arrival Departure Times" stamps
    (`1900-01-01T10:06:00Z`) are local time plus five hours all year and run past 24 h: check
    against a known timetable time. The file holds one clock reading per timepoint, so dwell is not
    observed. A remote zip that accepts HTTP Range can be read member by member: a small
    `io.RawIOBase` reader under `zipfile.ZipFile(io.BufferedReader(..., 4 << 20))` kept a 315 MB
    archive to a 10 MB cache. A likelihood conditional on another row's residual works under
    nutpie: index the residual expression with a constant integer array, `(log_run - log_med)[lead]`,
    and mask rows without a leader. A phase portrait of mean movement in (gap ahead, gap behind) is
    dominated by the boundary at zero: subtract a noise-only simulation to see the drift;
    `quiver(angles="xy", scale_units="xy", scale=1)` draws movements to scale. A simulator started
    from an idealised initial condition (departures on schedule) can hide half of the effect: start
    the replay from the recorded one.
  - **Mixing models and simplexes (E123).** `az.summary` with a low-dimensional variable listed
    before a higher-dimensional one that shares a dim mislabels rows (ArviZ 1.3.0): one call per
    variable. A three-source mixing model with normal nuisance parameters has an exact posterior on
    a grid over the simplex, which is the check for NUTS; `matplotlib.tri.Triangulation` with
    `tricontourf` draws the ternary density. `Dirichlet(1, ..., 1)` on K sources is `Beta(1, K-1)`
    on each share, not flat on the question: two `pm.Uniform` variables give a prior flat on the
    main share. `pm.MvNormal(...).reshape((3, 2))` works under nutpie; a batch sd estimated from
    nine batches needed `target_accept=0.99`. An `.xlsx` can be read without openpyxl through
    `zipfile` and `xml.etree` (Excel day numbers count from 1899-12-30; test missing cells with
    `pd.isna`). The MixSIAR wolves consumer table is reconstructed and its lake example is
    simulated: neither is real data.
  - **Linkage, matchings and many small fits (E124).** `az.rhat(trace.posterior)` on a nutpie
    DataTree returns a DataTree with no `.to_array()`: use
    `az.rhat(trace.posterior["b"].to_numpy())`. For hundreds of small fits of one model, call
    `nutpie.compile_pymc_model` once and refill it with `compiled.with_data(...)` on `pm.Data`
    padded to a fixed size (a padded row that adds log-probability 0 changes nothing): 100
    regressions took about 7 s, where recompiling costs seconds each. A latent-class mixture on
    pattern counts (`pm.Potential` with counts as weights) over a million pairs has a ridge:
    `Dirichlet(1, ...)` priors gave 14 to 36 divergences and ESS near 100 to 250,
    `Dirichlet(2, ...)` with `tune=1000` and `target_accept=0.95` gave ESS 1,340; class order
    needs `initvals`, which nutpie honours. A single-site Gibbs sampler over matchings can show
    r_hat 1.00 on the number of links while chains disagree completely on individual links:
    compare link frequencies between chains and add exchange and move proposals. Under the
    `arviz-variat` style (constrained layout) `gridspec_kw` top/bottom are ignored and anchored
    figure legends overlap panels: `fig.legend(loc="outside lower center")` works.
    `@njit(cache=True)` fails when a source is run through `exec` outside a kernel ("no locator
    available"); plain `@njit` works in both. A two-class Fellegi-Sunter mixture on all pairs of
    a product catalogue finds brands, not matches: check the implied number of matches against
    the size of the smaller file.
  - **A million rows: VI, Laplace and Pathfinder (E125).** `pm.Minibatch` output used as
    `observed` must already have the likelihood's integer dtype: an int8 array raises "Variables
    that depend on other nodes cannot be used for observed data" (cast to int32 first), and the
    minibatches must be random draws, not consecutive blocks of a sorted file. A missing
    `total_size` gives intervals about ten times too wide with no warning. ADVI's default
    optimiser with 10,000 steps left mean-field sds about 12 times too wide on 1M rows; Adam with
    a rate decaying from 0.02 to 0.0002 over 30,000 steps of 5,000 rows reached the mean-field
    optimum, and full-rank ADVI did not converge beyond a few dozen parameters.
    `pymc_extras.fit_laplace` with BFGS or L-BFGS-B returns the optimiser's quasi-Newton
    inverse-Hessian estimate as the covariance (17 times too wide with L-BFGS-B):
    `optimize_method="trust-exact", use_hess=True` gives the exact Hessian, and its success flag
    can be False at a true mode, so check the gradient. `pmx.fit_pathfinder` on large data needs
    `vectorize_logp=False, parallel=False` and returned Pareto k 1.8 on a 1M-row hierarchical
    logistic model. For a GLM with many rows per parameter, a `pm.Potential` holding the
    likelihood's quadratic expansion at the Newton MLE, sampled over the hierarchical prior,
    matched row-level NUTS in under 2 s; it cannot be built when a group has no events.
  - **Compressed likelihoods and timing (E126).** A model variable may not share its name with a
    coordinate dimension: `pm.ZeroSumNormal("carrier", dims="carrier")` raises "Variable name
    conflicts with an existing dimension name". `model.logp_dlogp_function(ravel_inputs=True)`
    times one gradient cleanly; take the minimum of several evaluations, not the mean, because
    another job doubles single timings. Word timing sentences loosely: the same fit took 35 to
    60 s across builds. `e87_month_rows` is in the published file's order (its first 30,000 rows
    hold 2 of 15 carriers): draw subsamples at random. Do not wait for a build with
    `pgrep -f "tools/build.py E126"` inside the waiting command: the shell's own command line
    matches the pattern.
  - **Shards and combined sub-posteriors (E127).** `nutpie.sample` keeps warm-up statistics in
    `warmup_sample_stats`: summing `n_steps` from `sample_stats` alone undercounts the gradients
    of a fit. One compiled model refilled with `with_data` fits a small cell-level shard in 40
    to 80 ms with four chains of 1,000 draws (about 1,500 shard fits in 80 s). Tempering a prior
    on its natural scale and combining draws on the unconstrained scale counts the Jacobian K
    times: put the prior on the scale of combination (a Normal on `log_tau`). Consensus weights
    estimated from draws are good to a per cent or two, which is about one posterior sd of error
    when sub-posteriors disagree by 20 standard errors. A Wasserstein barycentre needs no
    optimal-transport library: quantile averaging in one dimension, and
    `scipy.optimize.linear_sum_assignment` in a fixed-point iteration for pictures in two. The
    scoreboard's polled memory is unreliable for evaluations of a few milliseconds.
  - **Large spatial GPs in JAX (E128).** `pymc.sampling.jax.get_jaxified_logp(model,
    negative_logp=False)` returns MINUS the log density (the flag is inverted in 6.3.2);
    `get_jaxified_graph(inputs=model.value_vars, outputs=[model.logp()])` gives the plain one.
    `pm.gp.HSGP.prior_linearized` orders a 2-D basis with the first axis running fastest and
    centres X on the midrange of the points passed in: pass the domain corners with the points
    to reproduce the basis in NumPy. With a Gaussian likelihood an HSGP reduces exactly to
    `Phi.T @ Phi`, `Phi.T @ y` and `Phi.T @ 1`, so a gradient on 100,000 points costs 0.1 to 90
    ms for 64 to 1,600 basis functions; `pm.gp.MarginalApprox` at 100,000 points is killed at
    3 GB with 576 inducing points. A JAX log-likelihood that is a sum over blocks needs
    `jax.custom_vjp` with value and gradient accumulated per block by `jax.lax.map` to keep
    reverse-mode memory at one block; the rule survives `pytensor.wrap_jax`. Circulant embedding
    fails silently when the torus is too small for the length-scale: check the largest
    difference between the inverse FFT of the clipped eigenvalues and the target covariance.
    The published HSGP rule for the number of basis functions is about the kernel, not about
    dense data: at 100,000 readings the rank has to follow the resolution cells.
  - **Latents integrated out (E129).** nutpie stores every free random variable, and
    `pm.sample(var_names=...)` only drops deterministics: 4,000 draws of 20,160 latent states
    cost 645 MB and a 2.3 GB peak. `pymc_extras.marginalize(model, laplace_approx={x: Q})`
    works but uses dense algebra (5 ms a gradient at 100 steps, over 3 GB at 800) and cannot
    return the field. One Kalman gradient at 20,160 steps costs about 34 ms in
    `pymc_extras.statespace`, 9.5 ms in `pytensor.scan` and 0.7 ms as a `jax.lax.scan` through
    `pytensor.wrap_jax` with nutpie's JAX backend. `CategoricalGibbsMetropolis` evaluates the
    whole model for every proposed label: about 2 s per sweep at 20,000 labels. A multiprocess
    compound step forks, so run it before JAX is imported. The Pareto k of an importance sampler
    built on a Laplace approximation stayed below 0.7 while the answer was 10 sd wrong.
  - **Modules, cuts and refits from a chosen start (E130, E133).** A joint two-module model can
    have a spurious mode that default `pm.sample` enters from a Beta(1,1) start: four chains
    agreed on a mode with negligible mass at r_hat 1.03 and no divergences. With
    `nutpie.compile_pymc_model(m).with_data(...)` the start is fixed at compile time, so write a
    parameter as `loc + scale * raw` with `loc` and `scale` as `pm.Data` (or
    `start + unit * pm.Flat(...)` with the prior as a `pm.Potential`) to choose where each refit
    begins. `with_data` accepts arrays of a different length than at compile time.
    `nutpie.sample(..., low_rank_modified_mass_matrix=True)` raised the smallest ESS of a
    15-parameter joint posterior fourfold. `arviz_stats.base.array_stats.psislw(log_lik, axis=-1)`
    takes the log-likelihood itself for LOO weights; `az.loo` on a hand-built DataTree costs
    about 0.12 s a call, too slow for thousands of calls (a vectorised WAIC matched it within
    0.1). Quantiles read from `np.cumsum` of a density on a grid are biased by half a step: use
    the trapezoid rule.
  - **Tempering, bagging and repeated datasets (E131, E132).** `compiled.with_data(x=..., y=...)`
    refits a small regression on 200 points in 0.03 to 0.07 s, also when the likelihood is a
    `pm.Potential` on `pm.Data`. A bootstrap copy is the original data with integer weights:
    one `pm.Data("w")` vector multiplying a `pm.Potential` log-likelihood, refilled per copy.
    Draw bootstrap counts with `rng.integers` plus one offset `np.bincount`;
    `rng.multinomial` costs one binomial draw per category. `Scoreboard.score` accepts draws of
    shape (draws, datasets) against a truth vector, which gives coverage over repeated datasets
    (pass `ess=` by hand). `fit_laplace` takes 3.5 s cold against 0.1 to 0.3 s warm: do not
    quote its first call as a fixed cost. Complementary halves of one dataset are negatively
    dependent: use half-split checks only to compare methods.
- Available and worth using where they fit: `pm.ZeroSumNormal`, `pm.Censored`,
  `pm.Truncated`, `pm.CustomDist`, `pm.Mixture`, `pm.NormalMixture`, `pm.OrderedLogistic`,
  `pm.LKJCholeskyCov`, `pm.GaussianRandomWalk`, `pm.AR`, `pm.gp.HSGP`, `pm.gp.HSGPPeriodic`,
  `pm.ICAR`, `pm.CAR`, `pm.StickBreakingWeights`, `pm.MvStudentT`, `pm.do`, `pm.observe`, `pm.Potential`, `pm.fit` (ADVI), `pm.math.invprobit`,
  `pymc_extras.marginalize`, `pymc_extras.fit_laplace`.
