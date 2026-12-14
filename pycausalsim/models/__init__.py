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
Structural Causal Models (SCM) for PyCausalSim.

Implements SCMs that can:
- Fit causal mechanisms from data
- Generate counterfactuals
- Simulate interventions
- Sample from observational and interventional distributions
"""

from typing import Dict, List, Optional, Union, Any, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from collections import defaultdict
import warnings


class StructuralCausalModel:
    """
    Structural Causal Model for representing and simulating causal systems.

    Each variable is a function of its parents plus additive noise,
    ``v = f_v(parents) + u_v``. The functions are learned from data.

    Parameters
    ----------
    graph : dict, optional
        Causal graph as adjacency list: {child: [parents]}
    noise_type : str
        How noise is drawn when sampling: 'empirical' (resample the observed
        root values and fitted residuals; the default, which keeps binary and
        skewed variables as they are), 'gaussian' or 'uniform'.
    mechanism : str
        How each ``f_v`` is fitted: 'auto' (default) picks, per variable, the
        better of a linear model and gradient boosting by cross-validated
        error, preferring linear unless boosting is clearly better; 'linear';
        or 'gbm'. Linear mechanisms give exact effects for small shifts and can
        extrapolate; boosted trees capture non-linearity but are step functions
        and cannot extrapolate.
    random_state : int
        Seed for the cross-validation split and the boosted trees.

    Examples
    --------
    >>> scm = StructuralCausalModel(graph={'y': ['x'], 'x': []})
    >>> scm.fit(data)
    >>> cf = scm.counterfactual(intervention={'x': 1.0}, data=data)
    """

    MECHANISMS = ('auto', 'linear', 'gbm')
    NOISE_TYPES = ('empirical', 'gaussian', 'uniform')

    def __init__(
        self,
        graph: Optional[Dict[str, List[str]]] = None,
        noise_type: str = 'empirical',
        mechanism: str = 'auto',
        random_state: int = 42,
    ):
        if noise_type not in self.NOISE_TYPES:
            raise ValueError(f"noise_type must be one of {self.NOISE_TYPES}")
        if mechanism not in self.MECHANISMS:
            raise ValueError(f"mechanism must be one of {self.MECHANISMS}")
        self.graph = {v: list(p) for v, p in (graph or {}).items()}
        self.noise_type = noise_type
        self.mechanism = mechanism
        self.random_state = random_state

        # Fitted components
        self._mechanisms = {}  # var -> fitted mechanism
        self._noise_params = {}  # var -> noise parameters
        self._variable_order = []  # Topological order
        self._is_fitted = False
        self._data_stats = {}  # Variable statistics

    @property
    def variables(self) -> List[str]:
        """Return all variables in the model."""
        return list(self.graph.keys())

    @property
    def is_fitted(self) -> bool:
        """Check if model has been fitted."""
        return self._is_fitted

    @property
    def mechanism_kinds(self) -> Dict[str, str]:
        """The fitted form of each non-root mechanism: 'linear' or 'gbm'."""
        return {v: m['kind'] for v, m in self._mechanisms.items() if m['type'] == 'regression'}

    def fit(self, data: pd.DataFrame, kinds: Optional[Dict[str, str]] = None) -> 'StructuralCausalModel':
        """
        Fit structural equations from data.

        Parameters
        ----------
        data : pd.DataFrame
            Observational data
        kinds : dict, optional
            ``{variable: 'linear' | 'gbm'}`` to fix the form of some mechanisms
            instead of choosing it again (used when refitting on bootstrap
            resamples, so that every resample uses the same model).

        Returns
        -------
        self
        """
        kinds = kinds or {}
        for col in data.columns:
            self._data_stats[col] = {
                'mean': data[col].mean(),
                'std': data[col].std(),
                'min': data[col].min(),
                'max': data[col].max()
            }

        for col in data.columns:
            if col not in self.graph:
                self.graph[col] = []

        self._variable_order = self._topological_sort()

        for var in self._variable_order:
            parents = self.graph.get(var, [])
            mechanism, noise = self._fit_mechanism(data, var, parents, kinds.get(var))
            self._mechanisms[var] = mechanism
            self._noise_params[var] = noise

        self._is_fitted = True
        return self

    def _topological_sort(self) -> List[str]:
        """Return variables in topological order (raises on a cycle)."""
        state: Dict[str, int] = {}
        order = []

        def dfs(node):
            if state.get(node) == 2:
                return
            if state.get(node) == 1:
                raise ValueError(f"Graph has a cycle through '{node}'")
            state[node] = 1
            for parent in self.graph.get(node, []):
                dfs(parent)
            state[node] = 2
            order.append(node)

        for var in list(self.graph):
            dfs(var)
        return order

    def _make_model(self, kind: str):
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.linear_model import LinearRegression
        if kind == 'linear':
            return LinearRegression()
        return GradientBoostingRegressor(
            n_estimators=150, max_depth=3, learning_rate=0.1,
            random_state=self.random_state
        )

    def _choose_kind(self, X: np.ndarray, y: np.ndarray) -> str:
        """Pick linear or boosted trees by cross-validated squared error.

        Boosting is chosen only if it lowers the error by at least 2%: a linear
        mechanism is exact for small interventions and extrapolates, so it is
        preferred when the data give no clear sign of non-linearity.
        """
        if self.mechanism != 'auto':
            return self.mechanism
        n = len(y)
        if n < 60:
            return 'linear'
        from sklearn.model_selection import KFold
        folds = KFold(n_splits=3, shuffle=True, random_state=self.random_state)
        err = {'linear': 0.0, 'gbm': 0.0}
        for train, test in folds.split(X):
            for kind in err:
                m = self._make_model(kind).fit(X[train], y[train])
                err[kind] += float(np.mean((y[test] - m.predict(X[test])) ** 2))
        return 'gbm' if err['gbm'] < 0.98 * err['linear'] else 'linear'

    def _fit_mechanism(
        self,
        data: pd.DataFrame,
        var: str,
        parents: List[str],
        kind: Optional[str] = None
    ) -> Tuple[Any, Dict]:
        """Fit causal mechanism for a variable."""
        if not parents:
            values = data[var].to_numpy()
            mechanism = {
                'type': 'root',
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'values': values.copy(),
            }
            noise = {'type': self.noise_type, 'std': float(np.std(values))}
            return mechanism, noise

        X = data[parents].to_numpy(dtype=float)
        y = data[var].to_numpy(dtype=float)
        kind = kind or self._choose_kind(X, y)
        model = self._make_model(kind).fit(X, y)
        residuals = y - model.predict(X)

        mechanism = {
            'type': 'regression',
            'kind': kind,
            'model': model,
            'parents': list(parents)
        }
        noise = {
            'type': self.noise_type,
            'mean': float(np.mean(residuals)),
            'std': float(np.std(residuals)),
            'residuals': residuals - np.mean(residuals),
        }
        return mechanism, noise

    def _f(self, var: str, frame) -> np.ndarray:
        """Mechanism of ``var`` evaluated on parent values from ``frame``."""
        mech = self._mechanisms[var]
        X = np.column_stack([np.asarray(frame[p], dtype=float) for p in mech['parents']])
        return mech['model'].predict(X)

    def predict(
        self,
        data: pd.DataFrame,
        target: str
    ) -> np.ndarray:
        """Predict a variable from its parents (the mechanism without noise)."""
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted first")
        mechanism = self._mechanisms.get(target)
        if mechanism is None:
            raise ValueError(f"Unknown variable: {target}")
        if mechanism['type'] == 'root':
            return np.full(len(data), mechanism['mean'])
        return self._f(target, data)

    def _draw_noise(self, var: str, n: int) -> np.ndarray:
        noise = self._noise_params[var]
        if self.noise_type == 'empirical':
            return np.random.choice(noise['residuals'], size=n, replace=True)
        if self.noise_type == 'gaussian':
            return np.random.normal(0, noise['std'], n)
        return np.random.uniform(-noise['std'] * np.sqrt(3), noise['std'] * np.sqrt(3), n)

    def _draw_root(self, var: str, n: int) -> np.ndarray:
        mech = self._mechanisms[var]
        if 'values' not in mech or mech['std'] == 0 and len(mech.get('values', [])) == 0:
            return np.full(n, mech['mean'])
        if self.noise_type == 'empirical':
            return np.random.choice(mech['values'], size=n, replace=True)
        if self.noise_type == 'gaussian':
            return np.random.normal(mech['mean'], mech['std'], n)
        half = mech['std'] * np.sqrt(3)
        return np.random.uniform(mech['mean'] - half, mech['mean'] + half, n)

    def sample(
        self,
        n_samples: int = 1000,
        interventions: Optional[Dict[str, float]] = None
    ) -> pd.DataFrame:
        """
        Sample from the observational or interventional distribution.

        Parameters
        ----------
        n_samples : int
            Number of samples
        interventions : dict, optional
            Variables to intervene on: {var: value}

        Returns
        -------
        pd.DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted first")

        interventions = interventions or {}
        samples = {}
        for var in self._variable_order:
            if var in interventions:
                samples[var] = np.full(n_samples, float(interventions[var]))
            elif self._mechanisms[var]['type'] == 'root':
                samples[var] = self._draw_root(var, n_samples)
            else:
                samples[var] = self._f(var, samples) + self._draw_noise(var, n_samples)
        return pd.DataFrame(samples)

    def _descendants_of(self, sources) -> set:
        children: Dict[str, List[str]] = defaultdict(list)
        for child, parents in self.graph.items():
            for p in parents:
                children[p].append(child)
        seen: set = set()
        stack = [c for s in sources for c in children.get(s, [])]
        while stack:
            v = stack.pop()
            if v not in seen:
                seen.add(v)
                stack.extend(children.get(v, []))
        return seen

    def counterfactual(
        self,
        intervention: Dict[str, float],
        evidence: Optional[Dict[str, Any]] = None,
        data: Optional[pd.DataFrame] = None,
        noise_scale: float = 0.0,
        abduction: bool = True
    ) -> pd.DataFrame:
        """
        Unit-level counterfactuals: what each row would have been under ``do()``.

        Pearl's three steps, for additive-noise mechanisms:

        1. Abduction: each row's noise is recovered as ``u_v = v - f_v(parents)``.
        2. Action: the intervened variables are set to their values.
        3. Prediction: every descendant is recomputed as ``f_v(new parents) + u_v``.

        Non-descendants keep their observed values. With ``abduction=False`` the
        noise is dropped and descendants are set to ``f_v(new parents)``; that is
        a prediction, not a counterfactual, and is biased for non-linear
        mechanisms downstream of a noisy variable.

        Parameters
        ----------
        intervention : dict
            Interventions to apply: {var: value}
        evidence : dict, optional
            Keep only rows matching these values before computing
        data : pd.DataFrame, optional
            Rows to compute counterfactuals for. If None, rows are sampled
            from the model.
        noise_scale : float
            Extra Gaussian noise, as a multiple of each mechanism's residual
            standard deviation (0 = none)
        abduction : bool
            Keep each unit's own noise (default True)

        Returns
        -------
        pd.DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted first")

        if data is None:
            data = self.sample(1000)

        if evidence:
            mask = np.ones(len(data), dtype=bool)
            for var, val in evidence.items():
                mask &= (data[var] == val).to_numpy()
            data = data[mask]
        data = data.copy()

        cf_data = data.copy()
        for var, value in intervention.items():
            cf_data[var] = value

        intervened = set(intervention)
        affected = self._descendants_of(intervened) - intervened

        for var in self._variable_order:
            if var not in affected or self._mechanisms[var]['type'] == 'root':
                continue
            new = self._f(var, cf_data)
            if abduction and var in data.columns and all(p in data.columns for p in self._mechanisms[var]['parents']):
                new = new + (data[var].to_numpy(dtype=float) - self._f(var, data))
            if noise_scale > 0:
                new = new + np.random.normal(0, self._noise_params[var]['std'] * noise_scale, len(new))
            cf_data[var] = new

        return cf_data

    def _is_descendant(self, var: str, ancestors: set) -> bool:
        """Check if var is a descendant of any variable in ancestors."""
        return var in self._descendants_of(ancestors)

    def intervene(
        self,
        variable: str,
        value: float
    ) -> 'StructuralCausalModel':
        """
        Return a new SCM with do(variable = value) applied: its incoming edges
        are removed and it is held at ``value``.
        """
        new_graph = {v: list(p) for v, p in self.graph.items()}
        new_graph[variable] = []

        new_scm = StructuralCausalModel(graph=new_graph, noise_type=self.noise_type,
                                        mechanism=self.mechanism, random_state=self.random_state)
        new_scm._mechanisms = dict(self._mechanisms)
        new_scm._noise_params = dict(self._noise_params)
        new_scm._data_stats = dict(self._data_stats)
        new_scm._mechanisms[variable] = {
            'type': 'root', 'mean': float(value), 'std': 0.0,
            'values': np.array([float(value)])
        }
        new_scm._noise_params[variable] = {'type': 'constant', 'std': 0}
        new_scm._variable_order = new_scm._topological_sort()
        new_scm._is_fitted = True
        return new_scm

    def ate(
        self,
        treatment: str,
        outcome: str,
        treatment_value: float,
        control_value: float,
        n_samples: int = 10000
    ) -> float:
        """
        Average treatment effect, ``E[Y | do(T=t1)] - E[Y | do(T=t0)]``, by
        sampling the interventional distributions.
        """
        treated = self.sample(n_samples, interventions={treatment: treatment_value})
        control = self.sample(n_samples, interventions={treatment: control_value})
        return treated[outcome].mean() - control[outcome].mean()

    def get_mechanism(self, variable: str) -> Dict:
        """Get the fitted mechanism for a variable."""
        return self._mechanisms.get(variable)

    def summary(self) -> str:
        """Return model summary."""
        lines = [
            "Structural Causal Model",
            "=" * 50,
            f"Variables: {len(self.variables)}",
            f"Fitted: {self._is_fitted}",
            "",
            "Causal Structure:",
        ]
        for var in self._variable_order:
            parents = self.graph.get(var, [])
            if parents:
                kind = self._mechanisms.get(var, {}).get('kind', '')
                lines.append(f"  {var} <- {', '.join(parents)}" + (f"  [{kind}]" if kind else ""))
            else:
                lines.append(f"  {var} (root)")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"StructuralCausalModel(variables={len(self.variables)}, fitted={self._is_fitted})"


class Variable:
    """
    Represents a variable in an SCM with explicit distribution.
    
    Examples
    --------
    >>> X = Variable("X", stats.norm(loc=0, scale=1))
    >>> Y = Variable("Y", lambda x: 2*x + stats.norm(0, 0.1).rvs())
    """
    
    def __init__(
        self,
        name: str,
        distribution: Any = None,
        parents: Optional[List['Variable']] = None,
        mechanism: Optional[callable] = None
    ):
        self.name = name
        self.distribution = distribution
        self.parents = parents or []
        self.mechanism = mechanism
    
    def sample(self, parent_values: Optional[Dict[str, np.ndarray]] = None, n: int = 1) -> np.ndarray:
        """Sample from the variable."""
        if self.mechanism and parent_values:
            # Apply mechanism with parent values
            return self.mechanism(parent_values)
        elif self.distribution:
            if hasattr(self.distribution, 'rvs'):
                return self.distribution.rvs(size=n)
            elif callable(self.distribution):
                return np.array([self.distribution() for _ in range(n)])
        
        return np.zeros(n)
    
    def __repr__(self) -> str:
        return f"Variable('{self.name}')"


# Alias for compatibility
SCM = StructuralCausalModel
