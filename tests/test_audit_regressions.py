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

from causalsim import CausalSimulator, ExperimentAnalysis
from causalsim.discovery import CausalDiscovery, _PDAG
from causalsim.models import StructuralCausalModel
from causalsim.uplift import UpliftModeler
from causalsim.validation import CausalValidator
from causalsim.adapters import to_econml
from causalsim.futures import TemporalSCM, SI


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


# ===================== second audit pass: remaining modules =====================

from causalsim.utils import simulate_data, evaluate_graph, bootstrap_effect, CausalEffectEstimator
from causalsim.results import CausalEffect, SensitivityResult
from causalsim.agents import AgentBasedSimulator
from causalsim.futures.mechanism import MechanismPrior, SupportReport
from causalsim.futures.scenario import Scenario, resolve_lever
from causalsim.futures.backtest import BacktestResult, AnchorScore


def test_simulate_data_returns_every_variable_in_its_graph():
    data, graph = simulate_data(300, n_features=3, random_state=0)
    assert set(graph) <= set(data.columns)


def test_evaluate_graph_counts_a_reversed_edge_once():
    assert evaluate_graph({"a": ["b"], "b": []}, {"b": ["a"], "a": []})["shd"] == 1
    assert evaluate_graph({"a": ["b"], "b": ["a"]}, {"b": ["a"], "a": []})["shd"] == 1
    assert evaluate_graph({"b": ["a"]}, {"b": ["a"]})["shd"] == 0


def test_bootstrap_effect_point_estimate_is_the_full_sample_fit():
    rng = np.random.default_rng(0)
    t = rng.normal(size=400)
    df = pd.DataFrame({"t": t, "y": 0.5 * t + rng.normal(size=400)})
    est, _, _ = bootstrap_effect(df, "t", "y", n_bootstrap=20)
    assert est == pytest.approx(np.polyfit(df.t, df.y, 1)[0], abs=1e-10)


def test_estimator_interval_comes_from_the_method_used():
    rng = np.random.default_rng(1)
    n = 1500
    z = rng.normal(size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-2 * z))).astype(int)
    df = pd.DataFrame({"t": t, "z": z, "y": z + 1.0 * t + rng.normal(size=n)})
    ce = CausalEffectEstimator(df, "t", "y", ["z"])
    np.random.seed(0)
    est = ce.estimate("ipw")
    lo, hi = ce.confidence_interval(n_bootstrap=100)
    assert lo < est < hi and ce._estimate == est
    with pytest.raises(ValueError):
        ce.estimate("matching")


def test_placebo_summary_reads_stability_as_a_share():
    eff = CausalEffect("x", 1, 0, "y", 1.0, 0.5, 1.5, 0.01, 10)
    text = SensitivityResult(eff, placebo_results={"placebo_treatment": 0.5, "subset_stability": 0.6}).summary()
    assert "subset_stability: same sign in 60% of half-samples [FAIL]" in text


def test_agent_networks_are_undirected():
    for net in ("random", "small_world", "scale_free", "grid"):
        s = AgentBasedSimulator(n_agents=150, network_type=net, network_density=0.05, random_state=0)
        assert all(a.id in s.agents[j].connections for a in s.agents for j in a.connections), net


def test_assigned_treatment_is_held_during_simulation():
    s = AgentBasedSimulator(n_agents=200, network_type="small_world", random_state=1)
    s.initialize_agents(y=1.0)
    s.set_treatment("t", 1.0, fraction=0.3)
    s.simulate(15)
    assert set(np.round([a.state["t"] for a in s.agents], 9)) == {0.0, 1.0}


def test_network_effects_recover_direct_and_spillover():
    s = AgentBasedSimulator(n_agents=3000, network_type="small_world", random_state=2)
    s.initialize_agents(y=0.0, random_init=False)
    s.set_treatment("t", 1.0, fraction=0.5)
    T = {a.id: a.state["t"] for a in s.agents}
    rng = np.random.default_rng(0)
    for a in s.agents:
        a.state["y"] = 2 * T[a.id] + 3 * np.mean([T[j] for j in a.connections]) + rng.normal()
    out = s.analyze_network_effects("t", "y")
    assert out["direct_effect"] == pytest.approx(2, abs=4 * out["direct_se"])
    assert out["spillover_effect"] == pytest.approx(3, abs=4 * out["spillover_se"])


def test_saturation_applies_without_a_declared_range():
    m = MechanismPrior("x", "y", saturates_at=5.0)
    assert m.enforce(np.array([3.0, 9.0]), 2026, SupportReport()).tolist() == [3.0, 5.0]


def test_lever_step_between_horizon_labels_takes_effect_at_the_next_step():
    s = Scenario("s").path("lever", {202650: 1.0})    # between 202612 and 202701
    assert resolve_lever(s, "lever", 0.0, [202612, 202701, 202702]).tolist() == [0.0, 1.0, 1.0]
    late = Scenario("late").path("lever", {202799: 1.0})   # after the horizon: no effect
    assert resolve_lever(late, "lever", 0.0, [202612, 202701, 202702]).tolist() == [0.0, 0.0, 0.0]
    s2 = Scenario("s2").path("lever", {202613: 1.0})
    assert resolve_lever(s2, "lever", 0.0, [202612, 202701, 202702]).tolist() == [0.0, 1.0, 1.0]


def test_backtest_mape_ignores_zero_observations_and_calibration_uses_sample_size():
    scores = [AnchorScore("a", 2000 + k, 0.0 if k == 0 else 1.0, 1.1, 0.1,
                          float("nan") if k == 0 else 0.1, True, 0.0) for k in range(5)]
    r = BacktestResult(scores, (2000, 2004))
    assert r.mape == pytest.approx(0.1)
    assert "consistent with the nominal" in r.calibration_note()      # 5 of 5 is not evidence of too wide


def test_comparison_probability_is_paired_on_draws():
    s = TemporalSCM(horizon=range(2), draws=2000, seed=0)
    s.parameter("u", "normal", loc=0.0, scale=1.0)
    s.lever("k", default=0.0)
    s.add_equation("y", lambda c: c.p.u + c.lever("k"))
    from causalsim.futures import compare
    cmp = compare(s, [Scenario("base"), Scenario("up").set("k", 0.01)], target="y")
    line = [l for l in cmp.table().splitlines() if l.strip().startswith("up")][0]
    assert line.split()[-1] == "1.00"        # higher in every draw


def test_conditional_effect_chooses_mechanisms_within_the_subgroup():
    rng = np.random.default_rng(3)
    n = 3000
    s = rng.integers(0, 2, n); x = rng.normal(size=n)                       # noqa: E702
    sim = _sim(pd.DataFrame({"s": s, "x": x, "y": (1 + 2 * s) * x + rng.normal(size=n)}), {"y": ["x", "s"]})
    sub = sim.data[sim.data.s == 1]
    e = sim.simulate_intervention("x", sub.x.mean() + 1, condition={"s": 1}, n_bootstrap=10)
    assert e.point_estimate == pytest.approx(3.0, abs=0.1)


def test_heterogeneity_accepts_a_text_covariate():
    rng = np.random.default_rng(4)
    n = 2000
    seg = rng.choice(["north", "south"], n); t = rng.integers(0, 2, n)      # noqa: E702
    y = t * np.where(seg == "north", 2.0, 0.5) + rng.normal(size=n)
    h = ExperimentAnalysis(pd.DataFrame({"seg": seg, "t": t, "y": y}), "t", "y").analyze_heterogeneity(["seg"])[0]
    assert h.interaction_pvalue < 1e-6
    assert h.segments["north"] == pytest.approx(2.0, abs=0.2)


def test_from_dowhy_reads_the_current_graph_object():
    pytest.importorskip("dowhy")
    from causalsim.adapters import to_dowhy, from_dowhy
    rng = np.random.default_rng(5)
    z = rng.normal(size=300); x = z + rng.normal(size=300)                  # noqa: E702
    sim = CausalSimulator(pd.DataFrame({"z": z, "x": x, "y": x + z + rng.normal(size=300)}), "y",
                          treatment_vars=["x"], random_state=0)
    sim.set_graph({"x": ["z"], "y": ["x", "z"]})
    g = from_dowhy(to_dowhy(sim)).graph
    assert set(g["y"]) == {"x", "z"} and g["x"] == ["z"]


def test_causal_forest_explains_why_it_needs_effect_modifiers():
    pytest.importorskip("econml")
    from causalsim.adapters import EconMLAdapter
    rng = np.random.default_rng(6)
    z = rng.normal(size=300); x = z + rng.normal(size=300)                  # noqa: E702
    sim = CausalSimulator(pd.DataFrame({"z": z, "x": x, "y": x + z + rng.normal(size=300)}), "y",
                          treatment_vars=["x"], random_state=0)
    sim.set_graph({"x": ["z"], "y": ["x", "z"]})
    with pytest.raises(ValueError, match="no pre-treatment variables"):
        EconMLAdapter(sim).fit_causal_forest()


# ===================== overlap (positivity) warnings =====================

def _overlap_data(strength, seed=0, n=3000):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-strength * z))).astype(int)
    return pd.DataFrame({"z": z, "t": t, "y": z + t + rng.normal(size=n)})


@pytest.mark.parametrize("method", ["ipw", "dr", "matching"])
def test_poor_overlap_is_reported(method):
    ex = ExperimentAnalysis(_overlap_data(6.0), "t", "y", covariates=["z"], random_state=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = ex.estimate_effect(method)
    assert any("poor overlap" in str(w.message) for w in caught)
    assert r.diagnostics["share_outside"] > 0.3


@pytest.mark.parametrize("method", ["ipw", "dr", "matching"])
def test_good_overlap_is_quiet(method):
    ex = ExperimentAnalysis(_overlap_data(1.0), "t", "y", covariates=["z"], random_state=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = ex.estimate_effect(method)
    assert not any("poor overlap" in str(w.message) for w in caught)
    assert r.diagnostics["share_outside"] == 0


def test_bootstrap_does_not_repeat_the_overlap_warning():
    ce = CausalEffectEstimator(_overlap_data(6.0), "t", "y", ["z"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ce.estimate("dr")
        np.random.seed(0)
        ce.confidence_interval(n_bootstrap=20)
    assert sum("poor overlap" in str(w.message) for w in caught) == 1
    assert ce.overlap_["share_outside"] > 0.3


def test_uplift_propensity_learners_report_overlap():
    d = _overlap_data(6.0).rename(columns={"z": "x"})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        um = UpliftModeler(d, "t", "y", random_state=0).fit("transformed")
    assert any("poor overlap" in str(w.message) for w in caught)
    assert um.overlap_["share_outside"] > 0.3
