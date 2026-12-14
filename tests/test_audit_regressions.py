#   Copyright 2025 - 2026 Brian Curry / Vector1 Research
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Regression tests for the December 2026 correctness audit.

Each test reproduces a defect found in the audit with data whose true answer is
known, and checks the fixed behaviour.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from pycausalsim import CausalSimulator, ExperimentAnalysis
from pycausalsim.discovery import CausalDiscovery, _PDAG
from pycausalsim.models import StructuralCausalModel
from pycausalsim.uplift import UpliftModeler
from pycausalsim.validation import CausalValidator
from pycausalsim.adapters import to_econml
from pycausalsim.futures import TemporalSCM, SI


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _sim(df, graph, **kw):
    s = CausalSimulator(df, target="y", random_state=0, **kw)
    s.set_graph(graph)
    return s


# --- simulator -------------------------------------------------------------

def test_two_way_edges_are_oriented_without_inventing_a_collider():
    rng = np.random.default_rng(0)
    n = 3000
    a = rng.normal(size=n); b = a + rng.normal(size=n)          # noqa: E702
    c = b + rng.normal(size=n); y = c + rng.normal(size=n)      # noqa: E702
    df = pd.DataFrame({"a": a, "c": c, "b": b, "y": y})          # column order a, c, b
    sim = CausalSimulator(df, target="y", random_state=0)
    sim.discover_graph("pc")
    g = sim.graph
    assert not ("a" in g["b"] and "c" in g["b"]), "a -> b <- c is not in the equivalence class"
    e = sim.simulate_intervention("a", 1.0, n_bootstrap=20)
    assert e.point_estimate == pytest.approx(1.0 - df.a.mean(), abs=0.15)


def test_declared_confounders_add_to_graph_parents_in_backdoor():
    rng = np.random.default_rng(1)
    n = 3000
    z = rng.normal(size=n); w = rng.normal(size=n); x = z + rng.normal(size=n)   # noqa: E702
    y = x + 2 * z + rng.normal(size=n)
    df = pd.DataFrame({"z": z, "w": w, "x": x, "y": y})
    sim = _sim(df, {"x": ["z"], "y": ["x", "z"]}, confounders=["w"])
    assert set(sim._get_adjustment_set("x")) == {"z", "w"}
    e = sim.simulate_intervention("x", df.x.mean() + 1, method="backdoor", n_bootstrap=20)
    assert e.point_estimate == pytest.approx(1.0, abs=0.08)


def test_rank_drivers_switches_binary_variables_on_instead_of_leaving_range():
    rng = np.random.default_rng(2)
    n = 2000
    t = rng.integers(0, 2, n).astype(float)
    y = 0.5 * t + rng.normal(size=n)
    sim = _sim(pd.DataFrame({"t": t, "y": y}), {"y": ["t"]})
    ranking = sim.rank_drivers(n_bootstrap=5)
    assert ranking.effects["t"].intervention_value == 1.0
    assert ranking.effects["t"].point_estimate == pytest.approx(0.5 * (1 - t.mean()), abs=0.08)


# --- structural causal model ----------------------------------------------

def test_small_shifts_are_exact_when_the_mechanism_is_linear():
    rng = np.random.default_rng(3)
    x = rng.normal(size=3000)
    df = pd.DataFrame({"x": x, "y": 2 * x + rng.normal(size=3000)})
    sim = _sim(df, {"y": ["x"]})
    assert sim.scm.mechanism_kinds["y"] == "linear"
    e = sim.simulate_intervention("x", df.x.mean() + 0.1, n_bootstrap=20)
    assert e.point_estimate == pytest.approx(0.2, abs=0.02)


def test_auto_mechanism_picks_boosting_for_clear_non_linearity():
    rng = np.random.default_rng(4)
    x = rng.uniform(-2, 2, 3000)
    df = pd.DataFrame({"x": x, "y": np.sin(3 * x) * 2 + 0.2 * rng.normal(size=3000)})
    assert _sim(df, {"y": ["x"]}).scm.mechanism_kinds["y"] == "gbm"


def test_effects_through_a_nonlinear_mediator_keep_the_mediator_noise():
    """x -> m -> y with y = m**2: E[y | do(x=1)] = 1 + Var(noise of m) = 2."""
    rng = np.random.default_rng(5)
    n = 4000
    x = rng.normal(size=n); m = x + rng.normal(size=n)                     # noqa: E702
    y = m ** 2 + 0.1 * rng.normal(size=n)
    df = pd.DataFrame({"x": x, "m": m, "y": y})
    e = _sim(df, {"m": ["x"], "y": ["m"]}).simulate_intervention("x", 1.0, n_bootstrap=10)
    assert e.point_estimate == pytest.approx(2.0 - df.y.mean(), abs=0.3)


def test_counterfactuals_keep_each_units_noise():
    rng = np.random.default_rng(6)
    x = rng.normal(size=1000)
    df = pd.DataFrame({"x": x, "y": 2 * x + rng.normal(size=1000)})
    scm = StructuralCausalModel({"y": ["x"], "x": []}, mechanism="linear").fit(df)
    cf = scm.counterfactual({"x": 1.0}, data=df)
    np.testing.assert_allclose(cf.y, df.y + scm._mechanisms["y"]["model"].coef_[0] * (1 - df.x), atol=1e-8)


def test_empirical_noise_resamples_observed_values():
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"t": rng.integers(0, 2, 2000).astype(float)})
    scm = StructuralCausalModel({"t": []}).fit(df)
    assert scm.noise_type == "empirical"
    assert set(np.unique(scm.sample(500)["t"])) <= {0.0, 1.0}


# --- validation -----------------------------------------------------------

def _validator_case(effect, seed):
    rng = np.random.default_rng(seed)
    n = 1500
    z = rng.normal(size=n); x = z + rng.normal(size=n)                     # noqa: E702
    y = effect * x + z + rng.normal(size=n)
    sim = _sim(pd.DataFrame({"z": z, "x": x, "y": y}), {"x": ["z"], "y": ["x", "z"]})
    v = CausalValidator(sim, random_state=seed)
    return v, v.run_all_tests("x", n_simulations=200)


def test_validator_does_not_call_a_zero_effect_robust():
    v, res = _validator_case(0.0, 8)
    assert v.compute_robustness_value() < 0.1
    assert not res["placebo_tests"]["random_treatment"].passed
    assert "do not treat the effect as established" in v.summary()


def test_validator_passes_a_real_effect():
    v, res = _validator_case(0.5, 9)
    assert res["placebo_tests"]["random_treatment"].passed
    assert res["refutations"]["unobserved_confounder"].passed
    assert v.compute_robustness_value() > 0.2


# --- experiments ----------------------------------------------------------

def _heterogeneous(seed=10, n=6000):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-2 * z))).astype(int)
    tau = 1 + 2 * z
    y = z + tau * t + rng.normal(size=n)
    return pd.DataFrame({"t": t, "z": z, "y": y}), tau.mean(), tau[t == 1].mean()


def test_matching_estimates_the_estimand_it_names():
    df, ate, att = _heterogeneous()
    ex = ExperimentAnalysis(df, "t", "y", covariates=["z"], random_state=0)
    r_ate = ex.estimate_effect("matching")
    r_att = ex.estimate_effect("matching", estimand="att")
    assert r_ate.method == "matching_ate" and r_att.method == "matching_att"
    assert r_ate.ci_lower - 0.1 <= ate <= r_ate.ci_upper + 0.1
    assert r_att.ci_lower - 0.1 <= att <= r_att.ci_upper + 0.1


def test_longterm_projection_shares_one_error_across_periods():
    df, _, _ = _heterogeneous(n=2000)
    out = ExperimentAnalysis(df, "t", "y").simulate_longterm(periods=10, decay_rate=0.2)
    assert np.allclose(out.effect.values, out.effect.iloc[0] * np.exp(-0.2 * np.arange(10)))
    assert (out.cumulative_upper >= out.cumulative_effect).all()


# --- uplift ---------------------------------------------------------------

def _uplift_data(seed=11, n=4000):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    t = rng.integers(0, 2, n)
    p = 0.1 + 0.15 * t * (X[:, 0] > 0)
    y = (rng.uniform(size=n) < p).astype(int)
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "t": t, "y": y})


def test_qini_is_zero_for_random_scores_and_positive_for_good_ones():
    df = _uplift_data()
    um = UpliftModeler(df, "t", "y", random_state=0).fit()
    rng = np.random.default_rng(0)
    rand = [um._compute_qini(df.assign(_uplift=rng.normal(size=len(df)))) for _ in range(20)]
    assert abs(np.mean(rand)) < 0.003
    # oracle ranking: half the users have uplift 0.15, half none -> 0.15 / 8
    assert um._compute_qini(df.assign(_uplift=df.x1)) == pytest.approx(0.15 / 8, abs=0.006)


def test_t_learner_alias_predicts_on_new_data():
    df = _uplift_data()
    um = UpliftModeler(df, "t", "y", features=["x1", "x2"], random_state=0).fit("t_learner")
    assert um.predict_uplift(df.head(5)).shape == (5,)


def test_segments_are_named_by_rank_not_by_unidentifiable_type():
    df = _uplift_data()
    segs = UpliftModeler(df, "t", "y", random_state=0).fit().segment_by_effect()
    assert all("Sleeping" not in s.name and "Persuad" not in s.name for s in segs)


# --- adapters -------------------------------------------------------------

def test_econml_arrays_exclude_variables_downstream_of_the_treatment():
    rng = np.random.default_rng(12)
    n = 500
    z = rng.normal(size=n); x = z + rng.normal(size=n); m = x + rng.normal(size=n)   # noqa: E702
    df = pd.DataFrame({"z": z, "x": x, "m": m, "y": m + z + rng.normal(size=n)})
    sim = CausalSimulator(df, target="y", treatment_vars=["x"], random_state=0)
    sim.set_graph({"x": ["z"], "m": ["x"], "y": ["m", "z"]})
    arrays = to_econml(sim)
    assert "m" not in arrays["feature_names"] and "m" not in arrays["confounder_names"]
    assert arrays["confounder_names"] == ["z"]


# --- discovery ------------------------------------------------------------

def test_meek_rule_4():
    g = _PDAG(["a", "b", "c", "d"])
    for u, v in [("a", "b"), ("a", "c"), ("a", "d"), ("c", "b"), ("d", "c")]:
        g.add_edge(u, v)
    g.arrows |= {("d", "c"), ("c", "b")}
    g.apply_meek_rules()
    assert g.directed("a", "b")


def test_lingam_and_notears_respect_tiers_during_estimation():
    rng = np.random.default_rng(13)
    n = 3000
    x = rng.uniform(-1.7, 1.7, n)
    y = x + rng.uniform(-1.7, 1.7, n)
    df = pd.DataFrame({"y": y, "x": x})
    tiers = {"y": 0, "x": 1}            # deliberately wrong: y declared earlier
    for method in ("lingam", "notears"):
        g = CausalDiscovery().discover(df, method, tiers=tiers)
        assert "x" not in g["y"], method   # no edge against the declared order


# --- futures --------------------------------------------------------------

def _rule_run(rules, flag=1.0):
    s = TemporalSCM(horizon=range(3), draws=4, seed=0)
    s.exogenous("u", lambda c: np.full(4, 5.0))
    s.exogenous("w", lambda c: np.full(4, 7.0))
    s.exogenous("flag", lambda c: np.full(4, flag))
    s.add_equation("y", lambda c: c["u"], parents=["u", "w", "flag"])
    for when, ap in rules:
        s.structural_rule(when=when, apply=ap)
    return s.run().series["y"][:, 0]


def test_add_edge_restores_and_never_severs():
    assert (_rule_run([("flag > 0.5", SI.add_edge("u", "y"))]) == 5).all()
    assert (_rule_run([("flag > 0.5", SI.add_edge("u", "y"))], flag=0.0) == 5).all()
    both = [("u > 1", SI.remove_edge("u", "y")), ("flag > 0.5", SI.add_edge("u", "y"))]
    assert (_rule_run(both) == 5).all()
    assert (_rule_run([("flag > 0.5", SI.remove_edge("u", "y"))]) == 0).all()


def test_rewire_routes_the_new_parent():
    assert (_rule_run([("flag > 0.5", SI.rewire("u", "y", "w"))]) == 7).all()
