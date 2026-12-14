# CausalSim

![CausalSim: data condensing into a causal graph that unrolls into simulated futures](docs/images/causalsim-hero.jpg)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

**CausalSim** is a Python framework for causal discovery and inference through simulation. It answers two kinds of question with the same machinery.

> CausalSim is a fork of [PyCausalSim](https://pypi.org/project/pycausalsim/) 0.7.0 by Brian Curry / Vector1 Research, with the correctness fixes listed in [CHANGELOG.md](CHANGELOG.md). It is imported as `causalsim`.

**Backward:** what caused the outcome already in your data? Discover the graph, estimate interventions, validate against unmeasured confounding.

**Forward:** what happens under a policy nobody has tried yet? Specify a graph, unroll it over a horizon, and simulate scenarios far outside observed support, with the extrapolation declared rather than silent.

Most causal libraries do only the first. The second needs time, declared mechanism, interventions on structure rather than value, and a way to score predictions after the fact. That is `causalsim.futures`.

## Why CausalSim?

Traditional analytics tell you *what* happened. CausalSim tells you *why* it happened and *what would happen if* you changed something.

```python
from causalsim import CausalSimulator

# Your conversion rate increased after reducing load time
# But did load time CAUSE the increase? Or was it just correlation?

simulator = CausalSimulator(data, target='conversion_rate')
simulator.discover_graph()  # Learn causal structure

# Simulate: What if we reduce load time to 2 seconds?
effect = simulator.simulate_intervention('page_load_time', 2.0)
print(f"Expected conversion lift: {effect.point_estimate:.2%}")
print(f"95% CI: [{effect.ci_lower:.2%}, {effect.ci_upper:.2%}]")

# Rank all causal drivers
drivers = simulator.rank_drivers()
# Returns: [(page_load_time, 0.15), (price, 0.12), (design, 0.03), ...]
```

## Key Features

### 1. Simulation-Based Causal Discovery

- Generate synthetic "what-if" scenarios
- Test interventions before deploying them
- Understand non-linear and interaction effects

### 2. Multiple Discovery Methods

- **Constraint-based**: PC (PC-stable, Fisher-z tests)
- **Score-based**: GES with the BIC score (`"fges"` is accepted as an alias for the same search)
- **Functional**: DirectLiNGAM, for linear models with non-Gaussian noise
- **Continuous optimization**: linear NOTEARS
- **Hybrid**: the GES graph without the edges PC's independence tests reject

PC, GES and hybrid return an equivalence class: an edge whose direction the data
cannot determine is listed in both directions instead of being guessed. What you
know about ordering settles more of them:

```python
from causalsim.discovery import CausalDiscovery, undirected_edges

graph = CausalDiscovery().discover(
    data, method="ges",
    tiers={"age": 0, "dose": 1, "recovery": 2},   # nothing causes an earlier tier
)
undirected_edges(graph)   # the edges still undetermined
```

`CausalSimulator.discover_graph()` passes the declared confounders and target as
this ordering, and warns about any edge it then has to orient by assumption.

FCI, which allows for latent confounders, is not implemented yet.

#### Graded against known answers

[`benchmarks/known_answers.py`](benchmarks/known_answers.py) simulates data from graphs
and channel effects that are known in advance and grades every method against them. It
uses only the public API, so any release can be run through it. On 12 random five-node
graphs, 0.7.0 recovers the exact equivalence class 10 times with PC, 11 with GES and 11
with hybrid, against 1, 2 and 0 for 0.6.0. Full results, including attribution, are in
[`benchmarks/results/known_answers.md`](benchmarks/results/known_answers.md).

### 3. Structural Causal Models (SCM)

```python
from causalsim.models import StructuralCausalModel

# The graph is required: without it every variable is a root and nothing responds
scm = StructuralCausalModel(graph={'price': ['segment'], 'conversion': ['price', 'segment'], 'segment': []})
scm.fit(data)              # each mechanism linear or gradient boosting, chosen by cross-validation
scm.mechanism_kinds        # {'price': 'linear', 'conversion': 'gbm'}, for example

# What each row would have been with a 10% lower price
cf = scm.counterfactual(intervention={'price': 0.9 * data['price'].mean()}, data=data)
```

Counterfactuals keep each unit's own noise (abduction), so a row's counterfactual
differs from its observed value only through the intervention. `evidence=` filters
rows before computing; it is not Bayesian conditioning. `mechanism='linear'` or
`'gbm'` fixes the form for every variable; `noise_type` controls sampling (`'empirical'`
by default, which resamples observed values and residuals).

### 4. Marketing Attribution

```python
from causalsim import MarketingAttribution

attr = MarketingAttribution(
    data,
    conversion_col='converted',
    touchpoint_cols=['email', 'display', 'search', 'social'],
    covariate_cols=['prior_purchases'],   # what drives both exposure and conversion
)
attr.fit(method='shapley')

attr.get_attribution()            # shares of the conversions marketing added
attr.get_contributions()          # signed, in conversion-rate points
attr.get_baseline()               # conversion rate with no marketing
attr.incremental_effects_table()  # effect of an exposure, with confidence intervals
```

The incremental methods (`shapley`, `logistic`, `linear`, `uplift`) model
conversion and ask what would have happened without each channel. Conversions
that would have happened anyway are credited to no one, a channel with no effect
earns nothing, and a channel that lowers conversion shows a negative
contribution. They assume the drivers of both exposure and conversion are
measured and passed as `covariate_cols`; only an experiment removes that
assumption.

`markov`, `first_touch` and `last_touch` describe where converting journeys went
and are not causal. They use the order in `path_col` (for example
`"search > email"`).

`optimize_budget(total_budget)` splits a budget in proportion to attribution per
unit cost, within any limits you set. It is a rule of thumb: exposure flags say
nothing about diminishing returns.

### 5. A/B Test Analysis

```python
from causalsim import ExperimentAnalysis

exp = ExperimentAnalysis(data, treatment='new_feature', outcome='engagement',
                         covariates=['user_tenure', 'activity_level'])

exp.estimate_effect()                              # difference in means (randomized tests)
exp.estimate_effect(method='ols')                  # covariate-adjusted
effect = exp.estimate_effect(method='dr')          # doubly robust (AIPW)
exp.estimate_effect(method='ipw')
exp.estimate_effect(method='matching')             # ATE; estimand='att' for the effect on the treated
effect.diagnostics                                 # overlap: share of extreme propensities, effective sample size

# Does the effect vary? Numeric or text covariates
het = exp.analyze_heterogeneity(covariates=['user_tenure', 'region'])
exp.power_analysis(effect_size=0.3)                # users per arm for 80% power
```

`ipw`, `dr` and `matching` need `covariates`; without them they fall back to the
difference in means. They warn when overlap is poor: units whose estimated
propensity is below 0.01 or above 0.99, or weights that leave an effective sample
under 10% of a group. Take that warning seriously: in a known-truth check with poor
overlap, IPW returned 1.79 and matching 1.50 for a true effect of 1.0. Matching
standard errors use the Abadie-Imbens estimator.

### 6. Uplift Modeling

```python
from causalsim.uplift import UpliftModeler

train, holdout = data.iloc[:split], data.iloc[split:]      # hold out data for evaluation

uplift = UpliftModeler(train, treatment='campaign', outcome='conversion')
uplift.fit(method='x_learner')       # or 'two_model', 'transformed', 'causal_forest' (EconML)

uplift.predict_uplift(holdout)       # predicted effect per user
uplift.evaluate(test_data=holdout)   # Qini (0 = random targeting), AUUC with auuc_random as baseline
segments = uplift.segment_by_effect()   # quantiles of predicted uplift with the observed gap in each
```

Uplift scores are causal only when treatment was randomized, or when the features
include everything that drove who was treated. Evaluate on held-out data: scores
on the training data look better than they are, and the library warns when you do.
Segments are named by rank; the classic Persuadables / Sure Things / Lost Causes /
Sleeping Dogs cannot be identified from uplift scores (Sure Things and Lost Causes
both have zero uplift).

### 7. Built-in Validation

```python
# Sensitivity analysis
sensitivity = simulator.validate('price')
print(sensitivity.summary())
sensitivity.robustness_value     # confounding needed to explain the effect away (0 fragile, 1 robust)
sensitivity.confounding_bounds   # range of the effect under a hidden confounder of given strength
sensitivity.placebo_results      # a shuffled treatment should show no significant effect
sensitivity.refutation_results   # random common cause, placebo treatment, data subsets

# The full suite, with pass/fail per check and an overall assessment
from causalsim.validation import CausalValidator
validator = CausalValidator(simulator, random_state=0)
validator.run_all_tests('price')
print(validator.summary())
```

The suite re-runs the real estimator: a permutation test with the treatment
shuffled, a placebo outcome, half-sample stability, a random common cause, and
Cinelli-Hazlett sensitivity to a hidden confounder. In known-truth checks a zero
effect failed it in every run and a real effect passed in every run.

**No check can detect a confounder that is not in the data.** The robustness
value says how strong one would have to be (the share of leftover variation it
would need to explain in both the treatment and the outcome); whether one that
strong is plausible is a judgement about your domain.

### 8. Futures and Scenario Simulation

Causal discovery is retrodictive. It learns a graph from existing data and estimates interventions within that data's support. Forecasting inverts both halves, and `causalsim.futures` supplies what the inversion needs.

```python
from causalsim.futures import TemporalSCM, Scenario, SI, compare, rank_drivers

scm = TemporalSCM(horizon=range(2026, 2042), draws=4000, seed=7)

scm.parameter("attrition", "normal", loc=0.045, scale=0.008)
scm.lever("apprenticeship", default=0.05)

# lags make the unrolled graph acyclic, so identification carries over
scm.state("senior_stock",
          lambda c: (c.lag("senior_stock", 1) * (1 - c.p.attrition)
                     + c.p.conversion * c.lag("junior", 10)),
          parents=["junior:lag(10)", "senior_stock:lag(1)"],
          init=lambda p: p.conversion / p.attrition * 100.0)

# extrapolation is declared, never silent
scm.mechanism("automation ~ token_price", form="logistic",
              valid_range=(0.0005, 100.0), outside="flag")

# interventions on structure, not only on value
scm.structural_rule(when="automation > 0.55",
                    apply=SI.remove_edge("junior", "senior_stock"),
                    note="training stops being a free byproduct")

funded = Scenario("Funded apprenticeship")
funded.at(2027).set("apprenticeship", ramp_to=0.72, over=4)

cmp = compare(scm, [Scenario("Drift"), funded], target="wellbeing")
print(cmp.table())
rank_drivers(scm, Scenario("Drift"), target="wellbeing")
```

**What it adds**

- **`TemporalSCM`** unrolls a graph over a horizon. Parents are written `"name"` or `"name:lag(k)"`. State variables carry memory. A cycle at lag zero is an error, because feedback in a dynamic system is feedback across time.
- **`MechanismPrior`** requires a declared functional form and validity range on any edge that will be driven outside observed data. Every excursion is recorded, so results report which conclusions rest on data and which rest on assumed mechanism.
- **`StructuralIntervention`** adds, removes and rewires edges, and rules fire per draw. `do()` sets a value; it does not delete an edge, and the most consequential futures questions are structural.
- **`Scenario`** is a declarative bundle of timed interventions, readable and editable by people who do not write Python.
- **`ClaimSet`** emits dated, checkable claims with probabilities and a named source, exports them to JSON, and scores them later with a Brier score.
- **`backtest`** scores the model against observed anchors and reports whether the stated intervals are calibrated. **`rolling_backtest`** does the same from many forecast origins and pools the result.
- **`empirical_path`** resamples whole episodes from history, such as past winters, so the correlation across steps survives. Optional weights let outside probabilities, a seasonal outlook for example, steer the draws.
- **`RunResult.window`** aggregates a node over a span per draw, and claims can test it: "the November to March average settles below the strip."
- Steps need not be years. Any sortable integer label works, such as `202611` for November 2026, and `c.step` and `scm.steps` name them that way.

One habit matters more than any feature: take every quantity for one analysis from **one run**. Each `scm.run()` draws fresh parameters, so mixing months from separate runs breaks the correlation inside a draw and makes ranges too narrow. `compare` and `RunResult.window` keep you on the right side of this.

Full documentation: [`causalsim/futures/README.md`](causalsim/futures/README.md). Worked examples:

- [`examples/henry_hub_winter.py`](examples/henry_hub_winter.py): Henry Hub natural gas for winter 2026-27, monthly, anchored on the NYMEX futures curve, with storage surprises as the causal channel, whole-winter weather resampling, LNG and freeze-off scenarios, a hedge-to-budget decision and a leave-one-winter-out backtest on bundled EIA data.
- [`examples/postlabor_futures.py`](examples/postlabor_futures.py): a fifteen-year post-labor transition model with four policy levers and a ten-year apprenticeship lag.

### 9. Grading marketing mix models (0.5)

```python
from causalsim.futures import marketing_worlds, worlds_from_graph, lift_test, leaderboard
from causalsim.futures import papilon_estimator, ols_estimator

worlds = marketing_worlds(60, hard=True, seed=7)             # 60 brands, each with an answer key
worlds = marketing_worlds(60, response="s_curve", competitor=True)   # harder: S-curves, competitor shocks
worlds = worlds_from_graph(graph, 60, hide=["launch"])       # your own structure, a driver withheld

test = lift_test(worlds, 0, "paid_search", weeks=8)          # measured return, standard error, truth
leaderboard({"papilon": papilon_estimator(), "ols": ols_estimator()}, worlds, ids=range(12))
```

An estimator is any function `(df, info) -> {"roas": {channel: (estimate, p05, p95)},
"plan": spend}`, so a model from any library can be scored on the same brands:
interval coverage, error and bias on return, share of the best possible budget gain
captured, and share of brands where its plan lost money. `worlds_from_graph` takes a
`papilon.MarketingGraph`, so the worlds a model is graded on share the structure the
analyst declared for the real brand.

### 10. Chat with the model, and let an agent work through tasks

Ask a causal model questions in plain English. The built-in offline agent needs no API
key and no network. It picks the tools, chains several when a task needs it, and writes
the answer from the results. Every reply comes with a grounding check that traces each
number in the answer to a tool result.

```python
from causalsim.ai import ToolBox
from causalsim.chat import Chat

chat = Chat(ToolBox(simulator))                  # simulator has a discovered or set graph
reply = chat.ask("What if we cut page load time by 1 second?")
print(reply.text)        # causal effect with its 95% interval, next to the naive correlation
reply.steps              # simulate_intervention, naive_effect: inputs and results
reply.grounding["ok"]    # True: every number traced to a tool result

chat.run_task("effect_audit")   # estimate, compare with correlation, stress-test against confounding
chat.run_task("act_first")      # rank drivers, stress-test the top one, find the best settings
```

The offline agent answers a fixed range of questions: what causes the outcome, what if a
variable is set, cut or raised, is an effect real, what drives the outcome, the best
settings, and changes to the graph ("assume device type causes page load time"). Changing
the graph waits for approval: the reply's `pending` field names the change, and
`chat.approve()` or `chat.decline()` answers it.

To let a language model drive the same tools, pass `llm="anthropic"` (Claude, with
`ANTHROPIC_API_KEY`), `"openai:<model>"` or `"ollama:<model>"` for a local model. Requests
use the standard library. `causalsim.ai.ToolBox` gives the tools as JSON schemas for any
chat model API, and `python -m causalsim.mcp_server --data ... --target ...` serves them
over the Model Context Protocol (`pip install -e ".[mcp]"` from your clone). In a terminal:

```bash
python -m causalsim.chat --data visitors.csv --target conversion_rate \
    --treatments page_load_time,price --confounders traffic_source,device_type
```

The chat module is shared with Papilon, so the same
code drives conversations with a marketing mix model.

## Installation

Install from this repository; CausalSim is not published on PyPI. (The
`pycausalsim` package on PyPI is the original release without the fixes in
[CHANGELOG.md](CHANGELOG.md).)

```bash
git clone https://github.com/calvinnguyen8k/causalsim.git
cd causalsim
pip install -e .              # core
pip install -e ".[dev]"       # with test tools
pip install -e ".[all]"       # with plotting, DoWhy and EconML
```

Check the install with
`python -c "import causalsim, os; print(causalsim.__version__, os.path.dirname(causalsim.__file__))"`,
which should print a path inside your clone. Code written for the original library
needs `import pycausalsim` changed to `import causalsim`; the API is otherwise the
same, apart from the behaviour changes listed in the changelog.

## Quick Start

```python
import pandas as pd
from causalsim import CausalSimulator

# Load your data
data = pd.read_csv('conversion_data.csv')

# Initialize simulator
simulator = CausalSimulator(
    data=data,
    target='conversion_rate',
    treatment_vars=['page_load_time', 'price', 'design_variant'],
    confounders=['traffic_source', 'device_type', 'time_of_day']
)

# Step 1: Discover causal structure
simulator.discover_graph(method='ges')
simulator.plot_graph()  # Visualize learned causal relationships

# Step 2: Simulate interventions
load_time_effect = simulator.simulate_intervention(
    variable='page_load_time',
    value=2.0,  # seconds
    n_simulations=1000
)
print(load_time_effect.summary())

# Step 3: Rank all causal drivers
drivers = simulator.rank_drivers()
for var, effect in drivers:
    print(f"{var}: {effect:.3f}")

# Step 4: Find optimal policy
optimal = simulator.optimize_policy(
    objective='maximize',
    constraints={'price': (10, 50)}
)
```

## Use Cases

1. **Conversion Rate Optimization**: Identify true drivers of conversion vs. correlated factors
2. **Marketing Attribution**: Move beyond last-touch to understand true incremental value
3. **Product Feature Impact**: Understand which features actually drive engagement
4. **Pricing Optimization**: Understand causal price elasticity (not just correlation)
5. **Retention Analysis**: Identify causal drivers of churn
6. **Policy Scenario Analysis**: Compare interventions over a horizon, rank levers by causal effect, and publish claims that can be scored later
7. **Strategic Forecasting**: Simulate futures outside observed support with the extrapolation declared rather than hidden

## Why Simulation for Causality?

### The Problem with Correlation

```python
# Traditional approach - WRONG!
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor()
rf.fit(X, y)
feature_importance = rf.feature_importances_

# Feature importance != causal importance
# Tells you what predicts, not what causes
# Fails with confounding, selection bias, reverse causation
```

### The CausalSim Approach

```python
from causalsim import CausalSimulator

sim = CausalSimulator(data, target='conversion', confounders=['traffic_source'])
sim.discover_graph()  # learn the structure, then review it, or state it with set_graph()

# Adjusts for the confounders the graph names
# Propagates an intervention through mediators
# Reports how strong a hidden confounder would have to be to change the answer

drivers = sim.rank_drivers()  # effect of a one-SD change in each variable, given the graph
```

## Before you trust a result

The estimators are checked against simulated data with known answers (see
`tests/test_audit_regressions.py` and [CHANGELOG.md](CHANGELOG.md)): in those checks
their bias is near zero and their 95% intervals hold the truth about 95% of the
time. That holds only when these assumptions do, and the library cannot check all
of them for you:

1. **The graph is right.** Every effect depends on it. Discovery on real data gets
   edges and directions wrong; review the graph with someone who knows the domain,
   or state it with `set_graph()`. Edges oriented by assumption are reported.
   Discovery also misses an edge whose effect is cancelled by another path (a
   direct effect of -0.5 offset by +0.5 through a confounder leaves no correlation
   to find); no algorithm can recover that from data alone.
2. **Every common cause of treatment and outcome is a column.** If one is missing,
   every method is biased and every data-driven check can still pass.
3. **Treated and untreated units overlap.** Watch for the overlap warning; restrict
   to common support or estimate the effect on the treated when it appears.
4. **Interventions stay inside the observed range.** Outside it the answer comes from
   the assumed functional form, not the data; a warning is raised.
5. **Models are judged on held-out data.** Especially uplift models.

When you have a randomized experiment, use it to check the observational estimate.

## Project Structure

```
causalsim/
├── causalsim/
│   ├── __init__.py         # Package exports
│   ├── simulator.py        # Main CausalSimulator class
│   ├── attribution.py      # Marketing Attribution
│   ├── experiment.py       # A/B Test Analysis
│   ├── results.py          # Result classes
│   ├── ai.py               # Grounded tools for language models (ToolBox)
│   ├── chat.py             # Chat, offline agent, grounding check
│   ├── mcp_server.py       # Model Context Protocol server
│   ├── models/             # Structural Causal Models
│   ├── discovery/          # Causal discovery algorithms
│   ├── uplift/             # Uplift modeling
│   ├── agents/             # Agent-based simulation
│   ├── validation/         # Sensitivity analysis
│   ├── adapters/           # DoWhy/EconML integration
│   ├── futures/            # Temporal SCMs and scenario forecasting
│   │   ├── temporal.py     #   TemporalSCM, Context, RunResult
│   │   ├── mechanism.py    #   MechanismPrior, SupportReport
│   │   ├── structural.py   #   StructuralIntervention, StructuralRule
│   │   ├── scenario.py     #   Scenario language
│   │   ├── results.py      #   Comparison, rank_drivers, ClaimSet
│   │   └── backtest.py     #   Retrodiction scoring
│   ├── utils/              # Utilities
│   └── visualization/      # Plotting
├── tests/                  # Test suite
├── examples/               # Example scripts
├── pyproject.toml          # Package configuration
└── README.md
```

## Roadmap

**Shipped in 0.3**

- `empirical_path` for resampling whole historical episodes, with optional weights
- `choice` priors, `Scenario.path` for step-by-step lever values, `RunResult.window` and window claims
- `rolling_backtest` for pooled multi-origin backtests
- Monthly and other non-annual horizons, named with `c.step` and `scm.steps`
- A Henry Hub natural gas example with bundled EIA data and a regression test
- NumPy 2 compatibility for uplift metrics, Python 3.10+, a single version source

**Shipped in 0.2**

- Temporal SCMs with lags, state variables and per-draw structural rules
- Declared mechanism priors with out-of-support reporting
- Scenario language, paired comparison, driver ranking
- Falsifiable claim sets with Brier scoring
- Backtesting against observed anchors

**Next**

- **Agent layer for futures.** `agents/` exists but does not yet plug into `TemporalSCM`. Aggregate models report population means, which cannot distinguish two people with identical material conditions and non-comparable lives. Heterogeneous institution access, geography and cohort would recover that.
- **Geography.** No spatial dimension today, which is the largest omission in the post-labor example. Regional bottleneck prices and migration between regions are the first two edges to add.
- **Structural uncertainty.** The Monte Carlo covers coefficients, not structure. Sampling over a distribution of graphs is the honest version and is considerably harder.
- **Scenario DSL in YAML**, so scenarios can be authored and reviewed without touching Python at all.
- **A public claim ledger.** Exported claim sets are only useful if someone scores them. A registry of dated predictions with resolution sources would give forecasting the accountability mechanism it has never had.

## Dependencies

**Core:**

- numpy >= 1.20.0
- pandas >= 1.3.0
- scipy >= 1.7.0
- scikit-learn >= 1.0.0

**Optional:**

- matplotlib, networkx, seaborn (visualization)
- dowhy, econml (integrations)

`causalsim.futures` needs numpy only. The Henry Hub example also uses pandas. Python 3.10 or later.

## Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

```bash
git clone https://github.com/calvinnguyen8k/causalsim.git
cd causalsim
pip install -e ".[dev]"
pytest tests/
```

## License


Apache License 2.0, free for commercial use. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
Versions 0.4.0 and earlier were released under the MIT License and remain available
under it.

PyCausalSim, Papilon and Vector1 are trademarks of Brian Curry. The license covers the
code, not the names: see [TRADEMARKS.md](TRADEMARKS.md).

## Acknowledgments

CausalSim is derived from PyCausalSim by Brian Curry / Vector1 Research, and builds
on research from:

- Pearl, J. (2009). *Causality: Models, Reasoning and Inference*
- Peters, J., Janzing, D., & Schölkopf, B. (2017). *Elements of Causal Inference*
- Imbens, G. W., & Rubin, D. B. (2015). *Causal Inference for Statistics, Social, and Biomedical Sciences*

And integrates with:

- [DoWhy](https://github.com/py-why/dowhy) - Microsoft's causal inference library
- [EconML](https://github.com/py-why/EconML) - Heterogeneous treatment effects
- [CausalML](https://github.com/uber/causalml) - Uber's uplift modeling library

## Citation

```bibtex
@software{causalsim2025,
  title = {CausalSim: Causal Discovery Through Simulation},
  author = {Brian Curry},
  year = {2025},
}
```

## Contact

- Email: brian@vector1.ai
- Website: [Vector1](https://vector1.ai), an agentic research lab with one human and many AI agents
