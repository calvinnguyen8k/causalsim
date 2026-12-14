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
"""
Validation and sensitivity analysis for causal claims.

Every check here re-runs the estimator whose result is being validated, or a
linear model with the same adjustment set, and compares like with like:

- **Sensitivity to unobserved confounding** (Cinelli and Hazlett, 2020): how far
  a hidden confounder of a given strength could move the effect, and the
  robustness value, the strength needed to explain it away entirely.
- **Placebo tests**: the effect of a permuted treatment (a permutation test of
  the real estimate), the effect on a permuted outcome, and stability across
  half-samples.
- **Refutations**: adding a random common cause, and a hidden confounder of a
  stated strength.
- **Robustness checks**: sign consistency across bootstrap refits, agreement
  between the structural-model estimate and a linear backdoor estimate, and
  stability as the sample shrinks.

No data-driven check can prove that there is no hidden confounder. The
sensitivity analysis says how strong one would have to be; whether one that
strong is plausible is a judgement about the domain.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass, field
import warnings


@dataclass
class RefutationResult:
    """Result from a refutation test."""
    method: str
    original_estimate: float
    refuted_estimate: float
    p_value: float
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        return (f"{self.method}: {status}\n"
                f"  Original: {self.original_estimate:.4f}\n"
                f"  Refuted: {self.refuted_estimate:.4f}\n"
                f"  P-value: {self.p_value:.4f}")


STRENGTHS = (0.05, 0.1, 0.2, 0.3, 0.5)


class CausalValidator:
    """
    Validation suite for the effect of one variable on the simulator's target.

    The effect validated is that of raising ``variable`` by one standard
    deviation, estimated with the simulator's structural model, as in
    :meth:`CausalSimulator.validate`.

    Parameters
    ----------
    simulator : CausalSimulator
        Simulator with a discovered or set graph
    random_state : int, optional
        Seed for permutations and resampling

    Examples
    --------
    >>> validator = CausalValidator(simulator, random_state=0)
    >>> results = validator.run_all_tests('price')
    >>> print(validator.summary())
    """

    def __init__(self, simulator, random_state: Optional[int] = None):
        self.simulator = simulator
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)
        self._results: Dict[str, Any] = {}
        self._cache: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Shared pieces
    # ------------------------------------------------------------------

    def _check(self, variable: str) -> None:
        sim = self.simulator
        if sim.scm is None:
            raise RuntimeError("The simulator needs a graph: call discover_graph() or set_graph()")
        if variable not in sim.data.columns:
            raise ValueError(f"Variable '{variable}' not in data")
        if variable == sim.target:
            raise ValueError("Cannot validate the target against itself")

    def _shift(self, variable: str) -> Tuple[float, float]:
        col = self.simulator.data[variable]
        shift = float(col.std())
        return shift, float(col.mean()) + shift

    def _point(self, frame: pd.DataFrame, variable: str, value: float) -> float:
        """The structural-model estimate on ``frame``, without a bootstrap."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return float(self.simulator._scm_effect(frame, variable, value))

    def _original(self, variable: str, n_simulations: int):
        key = ('original', variable)
        if key not in self._cache:
            shift, value = self._shift(variable)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                self._cache[key] = self.simulator.simulate_intervention(
                    variable, value, n_bootstrap=max(20, min(n_simulations, 100)))
        return self._cache[key]

    def _linear(self, variable: str, data: Optional[pd.DataFrame] = None, extra=None):
        sim = self.simulator
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            adj = sim._get_adjustment_set(variable)
        return sim._linear_fit(sim.data if data is None else data, variable, adj, extra=extra)

    @staticmethod
    def _bias(fit: Dict[str, float], r2_d: float, r2_y: float) -> float:
        """Largest bias in the coefficient from a confounder with partial R^2
        ``r2_d`` with the treatment and ``r2_y`` with the outcome."""
        return fit['se'] * np.sqrt(fit['df']) * np.sqrt(r2_y * r2_d / (1 - r2_d))

    def _n_perm(self, n_simulations: int) -> int:
        return int(max(39, min(199, n_simulations // 5)))

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run_all_tests(
        self,
        variable: Optional[str] = None,
        n_simulations: int = 500
    ) -> Dict[str, Any]:
        """
        Run all validation tests.

        Parameters
        ----------
        variable : str, optional
            Variable to validate (defaults to the top-ranked driver)
        n_simulations : int
            Controls the number of bootstrap refits and permutations

        Returns
        -------
        dict
            ``variable``, ``original_effect``, ``confounding_bounds``,
            ``robustness_value``, ``placebo_tests``, ``refutations`` and
            ``robustness``
        """
        if variable is None:
            drivers = self.simulator.rank_drivers(n_bootstrap=10)
            if not len(drivers):
                raise ValueError("No variable with an estimable effect to validate")
            variable = drivers[0][0]
        self._check(variable)

        self._results = {
            'variable': variable,
            'original_effect': self._original(variable, n_simulations),
            'confounding_bounds': self.sensitivity_analysis(variable, n_simulations),
            'robustness_value': self._robustness_value(variable),
            'placebo_tests': self.placebo_tests(variable, n_simulations),
            'refutations': self.refutation_tests(variable, n_simulations),
            'robustness': self.robustness_checks(variable, n_simulations),
        }
        return self._results

    # ------------------------------------------------------------------
    # Sensitivity to unobserved confounding
    # ------------------------------------------------------------------

    def sensitivity_analysis(
        self,
        variable: str,
        n_simulations: int = 500
    ) -> Dict[float, Tuple[float, float]]:
        """
        Range of the effect of a one-SD increase under a hidden confounder.

        For a confounder that explains a share ``s`` of the residual variance
        of both ``variable`` and the target (partial R-squared, after the
        adjustment set), the linear estimate can move by at most
        ``se * sqrt(df) * sqrt(s * s / (1 - s))`` (Cinelli and Hazlett, 2020).
        Returns ``{s: (lower, upper)}`` in units of the target, for a one-SD
        increase.
        """
        self._check(variable)
        fit = self._linear(variable)
        shift, _ = self._shift(variable)
        out = {}
        for s in STRENGTHS:
            b = self._bias(fit, s, s)
            out[s] = (float((fit['coef'] - b) * shift), float((fit['coef'] + b) * shift))
        return out

    def _robustness_value(self, variable: str) -> float:
        fit = self._linear(variable)
        if not np.isfinite(fit['t']):
            return 1.0
        f2 = fit['t'] ** 2 / fit['df']
        return float(0.5 * (np.sqrt(f2 * f2 + 4 * f2) - f2))

    # ------------------------------------------------------------------
    # Placebo tests
    # ------------------------------------------------------------------

    def placebo_tests(
        self,
        variable: str,
        n_simulations: int = 500
    ) -> Dict[str, RefutationResult]:
        """
        Placebo tests with the same estimator as the original effect.

        - ``random_treatment``: permutation test. ``variable`` is shuffled many
          times and the effect re-estimated; the p-value is the share of
          placebo effects at least as large as the real one. Passes if p <= 0.05.
        - ``placebo_outcome``: the target is shuffled, so no variable can cause
          it; the estimated effect should be indistinguishable from zero.
        - ``subset_stability``: share of random half-samples whose estimate has
          the sign of the full-sample estimate. Passes at 90% or more.
        """
        self._check(variable)
        sim = self.simulator
        original = self._original(variable, n_simulations)
        est = original.point_estimate
        _, value = self._shift(variable)
        data = sim.data
        n = len(data)
        results = {}

        # Permutation test
        k = self._n_perm(n_simulations)
        placebo = []
        for _ in range(k):
            frame = data.copy()
            frame[variable] = self._rng.permutation(frame[variable].to_numpy())
            placebo.append(self._point(frame, variable, value))
        placebo = np.asarray(placebo)
        p_perm = float((1 + np.sum(np.abs(placebo) >= abs(est))) / (k + 1))
        results['random_treatment'] = RefutationResult(
            method='Random Treatment (permutation test)',
            original_estimate=est,
            refuted_estimate=float(np.mean(placebo)),
            p_value=p_perm,
            passed=p_perm <= 0.05,
            details={'n_permutations': k, 'placebo_sd': float(np.std(placebo))}
        )

        # Placebo outcome
        frame = data.copy()
        frame[sim.target] = self._rng.permutation(frame[sim.target].to_numpy())
        placebo_est = self._point(frame, variable, value)
        boots = []
        for _ in range(max(10, min(n_simulations // 10, 30))):
            idx = self._rng.integers(0, n, n)
            boots.append(self._point(frame.iloc[idx], variable, value))
        se = float(np.std(boots, ddof=1))
        p_out = float(2 * stats.norm.sf(abs(placebo_est) / se)) if se > 0 else float(placebo_est == 0)
        results['placebo_outcome'] = RefutationResult(
            method='Placebo Outcome',
            original_estimate=est,
            refuted_estimate=placebo_est,
            p_value=p_out,
            passed=p_out > 0.05,
            details={'se': se}
        )

        # Half-sample stability
        signs = []
        for _ in range(20):
            idx = self._rng.choice(n, size=n // 2, replace=False)
            signs.append(np.sign(self._point(data.iloc[idx], variable, value)) == np.sign(est))
        share = float(np.mean(signs))
        results['subset_stability'] = RefutationResult(
            method='Subset Stability',
            original_estimate=est,
            refuted_estimate=share,
            p_value=float('nan'),
            passed=share >= 0.9,
            details={'same_sign_share': share, 'n_subsets': len(signs)}
        )
        return results

    # ------------------------------------------------------------------
    # Refutations
    # ------------------------------------------------------------------

    def refutation_tests(
        self,
        variable: str,
        n_simulations: int = 500,
        confounder_strength: float = 0.1
    ) -> Dict[str, RefutationResult]:
        """
        - ``random_common_cause``: an independent random variable added to the
          adjustment set should move the linear estimate by less than two of
          its standard errors.
        - ``unobserved_confounder``: the effect is recomputed at the worst case
          for a hidden confounder with partial R-squared
          ``confounder_strength`` with both the variable and the target.
          Passes if that worst case keeps the sign of the estimate.
        """
        self._check(variable)
        results = {}
        fit = self._linear(variable)
        shift, _ = self._shift(variable)

        noise = self._rng.standard_normal(len(self.simulator.data))
        with_noise = self._linear(variable, extra=noise)
        change = abs(with_noise['coef'] - fit['coef'])
        results['random_common_cause'] = RefutationResult(
            method='Random Common Cause',
            original_estimate=fit['coef'] * shift,
            refuted_estimate=with_noise['coef'] * shift,
            p_value=float(2 * stats.norm.sf(change / fit['se'])) if fit['se'] > 0 else 1.0,
            passed=bool(change < 2 * fit['se']),
            details={'coefficient_change': float(change)}
        )

        b = self._bias(fit, confounder_strength, confounder_strength)
        worst = (abs(fit['coef']) - b) * np.sign(fit['coef'])
        results['unobserved_confounder'] = RefutationResult(
            method='Unobserved Confounder',
            original_estimate=fit['coef'] * shift,
            refuted_estimate=float(worst * shift),
            p_value=float('nan'),
            passed=bool(abs(fit['coef']) > b),
            details={'partial_r2': confounder_strength,
                     'robustness_value': self._robustness_value(variable)}
        )
        return results

    # ------------------------------------------------------------------
    # Robustness checks
    # ------------------------------------------------------------------

    def robustness_checks(
        self,
        variable: str,
        n_simulations: int = 500
    ) -> Dict[str, Any]:
        """
        - ``sign_consistency``: share of bootstrap refits of the structural
          model with the sign of the point estimate (passes at 90%).
        - ``model_agreement``: the structural-model estimate and the linear
          backdoor estimate should agree within their combined uncertainty.
          A disagreement points at non-linearity or at the adjustment set.
        - ``sample_sensitivity``: estimates on 50% and 75% subsamples should
          fall inside the full-sample interval widened for the smaller sample.
        """
        self._check(variable)
        original = self._original(variable, n_simulations)
        est = original.point_estimate
        shift, value = self._shift(variable)
        results = {}

        samples = np.asarray(original.samples)
        consistency = float(np.mean(np.sign(samples) == np.sign(est))) if len(samples) else float('nan')
        results['sign_consistency'] = {
            'consistency': consistency,
            'passed': bool(consistency >= 0.9),
        }

        fit = self._linear(variable)
        lin = fit['coef'] * shift
        se_scm = float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0
        tol = 2 * np.sqrt((fit['se'] * shift) ** 2 + se_scm ** 2)
        results['model_agreement'] = {
            'scm_effect': est,
            'linear_effect': float(lin),
            'difference': float(est - lin),
            'tolerance': float(tol),
            'passed': bool(abs(est - lin) <= tol),
        }

        data = self.simulator.data
        n = len(data)
        by_size = {}
        ok = True
        for frac in (0.5, 0.75):
            ests = []
            for _ in range(5):
                idx = self._rng.choice(n, size=int(frac * n), replace=False)
                ests.append(self._point(data.iloc[idx], variable, value))
            m = float(np.mean(ests))
            by_size[frac] = m
            ok &= abs(m - est) <= 2 * se_scm / np.sqrt(frac) + 1e-12
        by_size[1.0] = est
        results['sample_sensitivity'] = {
            'effects_by_sample_size': by_size,
            'passed': bool(ok),
        }
        return results

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def compute_robustness_value(self) -> float:
        """
        Robustness value of the validated effect (Cinelli and Hazlett, 2020):
        the partial R-squared a hidden confounder would need with both the
        variable and the target to bring the linear estimate to zero.
        """
        if 'robustness_value' not in self._results:
            raise RuntimeError("Must run validation tests first")
        return self._results['robustness_value']

    def summary(self) -> str:
        """Return a validation summary."""
        if not self._results:
            return "No validation tests run. Call run_all_tests() first."
        r = self._results
        e = r['original_effect']
        lines = [
            "Causal Validation Summary",
            "=" * 60,
            f"Variable: {r['variable']}  (effect of +1 SD on {self.simulator.target})",
            f"Estimate: {e.point_estimate:.4f}  95% CI [{e.ci_lower:.4f}, {e.ci_upper:.4f}]",
            "",
            "Sensitivity to Unobserved Confounding (partial R^2 with both sides):",
        ]
        for s, (lo, hi) in r['confounding_bounds'].items():
            flag = "includes 0" if lo <= 0 <= hi else "excludes 0"
            lines.append(f"  R2={s:.2f}: [{lo:.4f}, {hi:.4f}] {flag}")
        lines.append(f"  Robustness value: {r['robustness_value']:.3f}")
        lines.append("")
        for section, title in (('placebo_tests', 'Placebo Tests'), ('refutations', 'Refutation Tests')):
            lines.append(f"{title}:")
            for name, res in r[section].items():
                lines.append(f"  {name}: {'PASS' if res.passed else 'FAIL'}"
                             + ("" if np.isnan(res.p_value) else f" (p={res.p_value:.4f})"))
            lines.append("")
        lines.append("Robustness Checks:")
        for name, res in r['robustness'].items():
            lines.append(f"  {name}: {'PASS' if res.get('passed') else 'FAIL'}")
        lines.append("")

        failed = [n for sec in ('placebo_tests', 'refutations') for n, x in r[sec].items() if not x.passed]
        failed += [n for n, x in r['robustness'].items() if not x.get('passed')]
        rv = r['robustness_value']
        if failed:
            lines.append(f"Assessment: checks failed ({', '.join(failed)}); do not treat the effect as established.")
        else:
            lines.append(
                f"Assessment: all checks passed. A hidden confounder would need to explain "
                f"{rv:.0%} of the residual variance of both the variable and the target to "
                "remove the effect; judge whether one that strong is plausible.")
        return "\n".join(lines)

    def plot_sensitivity(self, ax=None):
        """Plot the effect range against confounder strength."""
        import matplotlib.pyplot as plt

        if 'confounding_bounds' not in self._results:
            raise RuntimeError("Must run sensitivity analysis first")
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        bounds = self._results['confounding_bounds']
        xs = sorted(bounds)
        lowers = [bounds[x][0] for x in xs]
        uppers = [bounds[x][1] for x in xs]
        ax.fill_between(xs, lowers, uppers, alpha=0.3, label='Effect range')
        ax.axhline(0, color='red', linestyle='--', label='No effect')
        ax.plot(xs, [(l + u) / 2 for l, u in zip(lowers, uppers)], 'b-', linewidth=2,
                label='Linear estimate')
        ax.set_xlabel('Confounder partial R² with treatment and outcome')
        ax.set_ylabel('Effect of +1 SD')
        ax.set_title('Sensitivity to Unobserved Confounding')
        ax.legend()
        ax.grid(True, alpha=0.3)
        return ax
