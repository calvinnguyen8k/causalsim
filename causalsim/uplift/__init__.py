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
Uplift Modeling for Treatment Effect Heterogeneity.

Identify WHO will respond to treatments by estimating
conditional average treatment effects (CATE).
"""

from typing import Dict, List, Optional, Union, Tuple, Any
import numpy as np

# NumPy 2.0 renamed trapz to trapezoid and later releases removed trapz.
_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")
import pandas as pd
from scipy import stats
from dataclasses import dataclass
import warnings

from .._overlap import check_overlap


@dataclass
class UpliftSegment:
    """A segment of users based on predicted uplift."""
    name: str
    size: int
    predicted_uplift: float
    actual_uplift: float
    conversion_treated: float
    conversion_control: float


class UpliftModeler:
    """
    Uplift modeling to identify treatment-responsive individuals.
    
    Estimates each user's conditional average treatment effect (CATE) and
    ranks users by it. The scores are causal only if treatment was randomized
    or the features include everything that drove both treatment and outcome.

    Note on the classic four groups (Persuadables, Sure Things, Lost Causes,
    Sleeping Dogs): they are defined by a user's pair of potential outcomes,
    which is never observed. Sure Things and Lost Causes both have zero uplift,
    so no uplift score can separate them, and segments here are named by their
    rank instead.
    
    Parameters
    ----------
    data : pd.DataFrame
        Historical data with treatment and outcome
    treatment : str
        Treatment assignment column
    outcome : str
        Outcome column
    features : list of str, optional
        Features for modeling
        
    Examples
    --------
    >>> uplift = UpliftModeler(data, treatment='campaign', outcome='conversion')
    >>> uplift.fit()
    >>> segments = uplift.segment_by_effect()
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        treatment: str,
        outcome: str,
        features: Optional[List[str]] = None,
        random_state: Optional[int] = None
    ):
        self.data = data.copy()
        self.treatment = treatment
        self.outcome = outcome
        self.features = features or self._detect_features()
        self.random_state = random_state
        
        if random_state is not None:
            np.random.seed(random_state)
        
        self._validate_inputs()
        
        # Fitted components
        self._model = None
        self._method = None
        self._uplift_scores = None
        self._is_fitted = False
    
    def _detect_features(self) -> List[str]:
        """Auto-detect feature columns."""
        exclude = {self.treatment, self.outcome}
        return [c for c in self.data.columns if c not in exclude]
    
    def _validate_inputs(self):
        """Validate inputs."""
        if self.treatment not in self.data.columns:
            raise ValueError(f"Treatment '{self.treatment}' not found")
        
        if self.outcome not in self.data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found")
    
    def fit(
        self,
        method: str = 'two_model',
        **kwargs
    ) -> 'UpliftModeler':
        """
        Fit uplift model.
        
        Parameters
        ----------
        method : str
            Uplift method:
            - 'two_model': Separate models for treated/control
            - 'transformed': Transformed outcome approach
            - 'x_learner': X-learner meta-algorithm
            - 'causal_forest': Causal forest (requires econml)
            
        Returns
        -------
        self
        """
        methods = {
            'two_model': self._fit_two_model,
            't_learner': self._fit_two_model,  # Alias
            'transformed': self._fit_transformed,
            'x_learner': self._fit_x_learner,
            'causal_forest': self._fit_causal_forest,
        }
        
        if method.lower() not in methods:
            raise ValueError(f"Unknown method: {method}")
        
        self._method = {'t_learner': 'two_model'}.get(method.lower(), method.lower())
        methods[self._method](**kwargs)
        
        self._is_fitted = True
        return self
    
    def _fit_two_model(self, **kwargs):
        """
        Two-model (T-learner) approach.
        
        Fits separate models for treatment and control groups.
        CATE = E[Y|X, T=1] - E[Y|X, T=0]
        """
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
        
        X = self.data[self.features].values
        T = self.data[self.treatment].values
        Y = self.data[self.outcome].values
        
        treated_idx = T == 1
        control_idx = T == 0
        
        # Determine if classification or regression
        unique_y = np.unique(Y)
        is_classification = len(unique_y) == 2 and set(unique_y.tolist()) <= {0, 1}
        
        if is_classification:
            model_class = GradientBoostingClassifier
        else:
            model_class = GradientBoostingRegressor
        
        # Fit treatment model
        model_t = model_class(n_estimators=100, random_state=self.random_state)
        model_t.fit(X[treated_idx], Y[treated_idx])
        
        # Fit control model  
        model_c = model_class(n_estimators=100, random_state=self.random_state)
        model_c.fit(X[control_idx], Y[control_idx])
        
        self._model = {'treated': model_t, 'control': model_c}
        
        # Predict uplift
        if is_classification:
            pred_t = model_t.predict_proba(X)[:, 1]
            pred_c = model_c.predict_proba(X)[:, 1]
        else:
            pred_t = model_t.predict(X)
            pred_c = model_c.predict(X)
        
        self._uplift_scores = pred_t - pred_c
    
    def _fit_transformed(self, **kwargs):
        """
        Transformed outcome approach.
        
        Creates a transformed outcome that, when predicted, gives CATE.
        """
        from sklearn.ensemble import GradientBoostingRegressor
        
        X = self.data[self.features].values
        T = self.data[self.treatment].values
        Y = self.data[self.outcome].values
        
        # Estimate propensity score
        from sklearn.linear_model import LogisticRegression
        ps_model = LogisticRegression(random_state=self.random_state)
        ps_model.fit(X, T)
        raw_ps = ps_model.predict_proba(X)[:, 1]
        self.overlap_ = check_overlap(raw_ps, T, "Uplift (transformed outcome)")
        propensity = np.clip(raw_ps, 0.01, 0.99)
        
        # Transform outcome
        # Z = Y * (T - e(X)) / (e(X) * (1 - e(X)))
        transformed_y = Y * (T - propensity) / (propensity * (1 - propensity))
        
        # Fit model on transformed outcome
        model = GradientBoostingRegressor(n_estimators=100, random_state=self.random_state)
        model.fit(X, transformed_y)
        
        self._model = model
        self._uplift_scores = model.predict(X)
    
    def _fit_x_learner(self, **kwargs):
        """
        X-learner meta-algorithm.
        
        More efficient when treatment/control groups are imbalanced.
        """
        from sklearn.ensemble import GradientBoostingRegressor
        
        X = self.data[self.features].values
        T = self.data[self.treatment].values
        Y = self.data[self.outcome].values
        
        treated_idx = T == 1
        control_idx = T == 0
        
        # Stage 1: Fit response functions
        model_t1 = GradientBoostingRegressor(n_estimators=100, random_state=self.random_state)
        model_t1.fit(X[treated_idx], Y[treated_idx])
        
        model_c1 = GradientBoostingRegressor(n_estimators=100, random_state=self.random_state)
        model_c1.fit(X[control_idx], Y[control_idx])
        
        # Stage 2: Impute counterfactuals
        # For treated: tau_1 = Y - mu_0(X)
        tau_t = Y[treated_idx] - model_c1.predict(X[treated_idx])
        
        # For control: tau_0 = mu_1(X) - Y
        tau_c = model_t1.predict(X[control_idx]) - Y[control_idx]
        
        # Stage 3: Fit CATE models
        model_tau_t = GradientBoostingRegressor(n_estimators=100, random_state=self.random_state)
        model_tau_t.fit(X[treated_idx], tau_t)
        
        model_tau_c = GradientBoostingRegressor(n_estimators=100, random_state=self.random_state)
        model_tau_c.fit(X[control_idx], tau_c)
        
        # Propensity-weighted combination
        from sklearn.linear_model import LogisticRegression
        ps_model = LogisticRegression(random_state=self.random_state)
        ps_model.fit(X, T)
        raw_ps = ps_model.predict_proba(X)[:, 1]
        self.overlap_ = check_overlap(raw_ps, T, "Uplift (X-learner)")
        propensity = np.clip(raw_ps, 0.01, 0.99)
        
        tau_x_t = model_tau_t.predict(X)
        tau_x_c = model_tau_c.predict(X)
        
        self._uplift_scores = propensity * tau_x_c + (1 - propensity) * tau_x_t
        self._model = {
            'mu_t': model_t1, 'mu_c': model_c1,
            'tau_t': model_tau_t, 'tau_c': model_tau_c,
            'propensity': ps_model
        }
    
    def _fit_causal_forest(self, **kwargs):
        """
        Causal forest using econml.
        """
        try:
            from econml.dml import CausalForestDML
        except ImportError:
            warnings.warn("econml not installed, falling back to two_model")
            return self._fit_two_model(**kwargs)
        
        X = self.data[self.features].values
        T = self.data[self.treatment].values.reshape(-1, 1)
        Y = self.data[self.outcome].values
        
        # The treatment is passed as numeric even when it is 0/1: with EconML's
        # default nuisance models this gave lower bias and variance in our
        # known-truth checks than discrete_treatment=True.
        model = CausalForestDML(random_state=self.random_state)
        model.fit(Y, T, X=X)
        
        self._model = model
        self._uplift_scores = model.effect(X).flatten()
    
    def predict_uplift(
        self,
        X: Optional[pd.DataFrame] = None
    ) -> np.ndarray:
        """
        Predict uplift scores.
        
        Parameters
        ----------
        X : pd.DataFrame, optional
            Features to predict on. If None, uses training data.
            
        Returns
        -------
        np.ndarray
            Predicted uplift scores
        """
        if not self._is_fitted:
            raise RuntimeError("Must call fit() first")
        
        if X is None:
            return self._uplift_scores
        
        X_vals = X[self.features].values
        
        if self._method == 'two_model':
            model_t = self._model['treated']
            model_c = self._model['control']
            
            if hasattr(model_t, 'predict_proba'):
                pred_t = model_t.predict_proba(X_vals)[:, 1]
                pred_c = model_c.predict_proba(X_vals)[:, 1]
            else:
                pred_t = model_t.predict(X_vals)
                pred_c = model_c.predict(X_vals)
            
            return pred_t - pred_c
        
        elif self._method == 'transformed':
            return self._model.predict(X_vals)
        
        elif self._method == 'x_learner':
            ps = self._model['propensity'].predict_proba(X_vals)[:, 1]
            tau_t = self._model['tau_t'].predict(X_vals)
            tau_c = self._model['tau_c'].predict(X_vals)
            return ps * tau_c + (1 - ps) * tau_t
        
        elif self._method == 'causal_forest':
            return self._model.effect(X_vals).flatten()
    
    def segment_by_effect(
        self,
        n_segments: int = 4
    ) -> List[UpliftSegment]:
        """
        Segment users into quantiles of predicted treatment effect.

        Each segment reports its mean predicted uplift and the observed
        difference in outcome between its treated and control users. Segments
        are named by rank; see the class docstring on why the four classic
        groups cannot be identified from uplift scores.
        
        Parameters
        ----------
        n_segments : int
            Number of segments (default 4 for classic segmentation)
            
        Returns
        -------
        list of UpliftSegment
            User segments with statistics
        """
        if not self._is_fitted:
            raise RuntimeError("Must call fit() first")
        
        # Add uplift scores to data
        data = self.data.copy()
        data['_uplift'] = self._uplift_scores
        
        # Create quantile-based segments
        data['_segment'] = pd.qcut(
            data['_uplift'], 
            q=n_segments, 
            labels=False, 
            duplicates='drop'
        )
        
        segments = []
        k = int(data['_segment'].nunique())
        segment_names = [f'Uplift quantile {i + 1} of {k}' for i in range(k)]
        segment_names[0] += ' (lowest)'
        segment_names[-1] += ' (highest)'
        if self._in_sample_scores():
            warnings.warn(
                "Segments use in-sample uplift scores, so 'actual_uplift' is optimistic "
                "for the top segment and pessimistic for the bottom one. Score held-out "
                "data with predict_uplift() to judge the model.",
                UserWarning, stacklevel=2
            )
        
        for seg_id in sorted(data['_segment'].unique()):
            seg_data = data[data['_segment'] == seg_id]
            
            treated = seg_data[seg_data[self.treatment] == 1]
            control = seg_data[seg_data[self.treatment] == 0]
            
            conv_t = treated[self.outcome].mean() if len(treated) > 0 else 0
            conv_c = control[self.outcome].mean() if len(control) > 0 else 0
            
            name = segment_names[int(seg_id)]
            
            segments.append(UpliftSegment(
                name=name,
                size=len(seg_data),
                predicted_uplift=seg_data['_uplift'].mean(),
                actual_uplift=conv_t - conv_c,
                conversion_treated=conv_t,
                conversion_control=conv_c
            ))
        
        return segments
    
    def _in_sample_scores(self) -> bool:
        return self._uplift_scores is not None

    def get_top_k(
        self,
        k: int,
        X: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Get top k individuals by predicted uplift.
        
        Parameters
        ----------
        k : int
            Number of individuals to return
        X : pd.DataFrame, optional
            Data to score (default: training data)
            
        Returns
        -------
        pd.DataFrame
            Top k individuals with uplift scores
        """
        if X is None:
            data = self.data.copy()
            data['_uplift'] = self._uplift_scores
        else:
            data = X.copy()
            data['_uplift'] = self.predict_uplift(X)
        
        return data.nlargest(k, '_uplift')
    
    def evaluate(
        self,
        test_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, float]:
        """
        Evaluate uplift model performance.
        
        Parameters
        ----------
        test_data : pd.DataFrame, optional
            Test data for evaluation
            
        Returns
        -------
        dict
            ``qini_coefficient``: area between the Qini curve and the line of
            random targeting, per user (0 for a model no better than random,
            positive when it ranks responders first). ``auuc``: area under the
            uplift-gain curve, with ``auuc_random`` (= ATE / 2) as the value for
            random targeting. ``ate``: observed treated minus control mean.
        """
        if test_data is None:
            warnings.warn(
                "Evaluating on the training data: models that fit noise score well "
                "here. Pass held-out data as test_data for an honest estimate.",
                UserWarning, stacklevel=2
            )
            data = self.data.copy()
            data['_uplift'] = self._uplift_scores
        else:
            data = test_data.copy()
            data['_uplift'] = self.predict_uplift(test_data)
        
        # Qini coefficient
        qini = self._compute_qini(data)
        
        # AUUC (Area Under Uplift Curve)
        auuc = self._compute_auuc(data)
        
        # Actual ATE
        treated = data[data[self.treatment] == 1][self.outcome].mean()
        control = data[data[self.treatment] == 0][self.outcome].mean()
        ate = treated - control
        
        return {
            'qini_coefficient': qini,
            'auuc': auuc,
            'auuc_random': ate / 2,
            'ate': ate,
            'mean_predicted_uplift': data['_uplift'].mean()
        }
    
    def _cumulative(self, data: pd.DataFrame):
        """Cumulative counts and outcome sums of treated and control users,
        taking users in order of decreasing predicted uplift."""
        order = np.argsort(-data['_uplift'].to_numpy(), kind='stable')
        t = (data[self.treatment].to_numpy()[order] == 1).astype(float)
        y = data[self.outcome].to_numpy(dtype=float)[order]
        return np.cumsum(t), np.cumsum(1 - t), np.cumsum(y * t), np.cumsum(y * (1 - t))

    def _compute_qini(self, data: pd.DataFrame) -> float:
        """Qini coefficient (Radcliffe, 2007), per user.

        The Qini curve at the top ``k`` users is the incremental number of
        outcomes there, ``Y_t(k) - Y_c(k) * N_t(k) / N_c(k)``. The coefficient
        is the area between that curve and the straight line from the origin to
        its end point (random targeting), over the fraction of users targeted,
        divided by the number of treated users so that it is in units of the
        outcome rate (the curve ends at about the ATE). Random scores give about
        zero; a perfect ranking of a population where half the users have
        uplift ``u`` and half none gives ``u / 8``.
        """
        n_t, n_c, y_t, y_c = self._cumulative(data)
        n = len(data)
        if n == 0 or n_t[-1] == 0 or n_c[-1] == 0:
            return 0.0
        with np.errstate(divide='ignore', invalid='ignore'):
            q = np.where(n_c > 0, y_t - y_c * n_t / n_c, y_t)
        frac = np.arange(1, n + 1) / n
        q = np.concatenate([[0.0], q])
        frac = np.concatenate([[0.0], frac])
        random_line = frac * q[-1]
        return float(_trapezoid(q - random_line, frac) / n_t[-1])

    def _compute_auuc(self, data: pd.DataFrame) -> float:
        """Area under the uplift-gain curve.

        The gain at fraction ``phi`` targeted is ``phi * (mean outcome of treated
        - mean outcome of control)`` among the top ``phi`` of users. Random
        targeting gives ``ATE / 2``.
        """
        n_t, n_c, y_t, y_c = self._cumulative(data)
        n = len(data)
        if n == 0:
            return 0.0
        with np.errstate(divide='ignore', invalid='ignore'):
            diff = np.where((n_t > 0) & (n_c > 0), y_t / np.maximum(n_t, 1) - y_c / np.maximum(n_c, 1), 0.0)
        frac = np.arange(1, n + 1) / n
        gain = np.concatenate([[0.0], diff * frac])
        return float(_trapezoid(gain, np.concatenate([[0.0], frac])))

    def plot_segments(self, ax=None):
        """Plot segment analysis."""
        import matplotlib.pyplot as plt
        
        segments = self.segment_by_effect()
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        
        names = [s.name for s in segments]
        predicted = [s.predicted_uplift for s in segments]
        actual = [s.actual_uplift for s in segments]
        
        x = np.arange(len(names))
        width = 0.35
        
        ax.bar(x - width/2, predicted, width, label='Predicted Uplift', alpha=0.7)
        ax.bar(x + width/2, actual, width, label='Actual Uplift', alpha=0.7)
        
        ax.set_xlabel('Segment')
        ax.set_ylabel('Uplift')
        ax.set_title('Uplift by Segment')
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.axhline(0, color='gray', linestyle='--')
        ax.legend()
        
        return ax
    
    def plot_uplift_curve(self, ax=None):
        """Plot uplift curve."""
        import matplotlib.pyplot as plt
        
        if not self._is_fitted:
            raise RuntimeError("Must call fit() first")
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        
        data = self.data.copy()
        data['_uplift'] = self._uplift_scores
        sorted_data = data.sort_values('_uplift', ascending=False)
        
        n = len(sorted_data)
        fractions = np.linspace(0.01, 1.0, 100)
        
        uplift_curve = []
        for frac in fractions:
            top_n = max(1, int(frac * n))
            top_data = sorted_data.head(top_n)
            
            treated = top_data[top_data[self.treatment] == 1][self.outcome]
            control = top_data[top_data[self.treatment] == 0][self.outcome]
            
            if len(treated) > 0 and len(control) > 0:
                uplift = treated.mean() - control.mean()
            else:
                uplift = 0
            
            uplift_curve.append(uplift)
        
        ax.plot(fractions * 100, uplift_curve, 'b-', linewidth=2)
        ax.axhline(0, color='gray', linestyle='--')
        ax.set_xlabel('% of Population (sorted by predicted uplift)')
        ax.set_ylabel('Observed Uplift')
        ax.set_title('Uplift Curve')
        ax.grid(True, alpha=0.3)
        
        return ax
    
    def summary(self) -> str:
        """Return model summary."""
        if not self._is_fitted:
            return "Model not fitted. Call fit() first."
        
        metrics = self.evaluate()
        segments = self.segment_by_effect()
        
        lines = [
            "Uplift Model Summary",
            "=" * 50,
            f"Method: {self._method}",
            f"Features: {len(self.features)}",
            f"Observations: {len(self.data)}",
            "",
            "Performance Metrics:",
            f"  Qini Coefficient: {metrics['qini_coefficient']:.4f}",
            f"  AUUC: {metrics['auuc']:.4f}",
            f"  ATE: {metrics['ate']:.4f}",
            "",
            "Segments:",
        ]
        
        for seg in segments:
            lines.append(
                f"  {seg.name}: n={seg.size}, "
                f"predicted={seg.predicted_uplift:.4f}, "
                f"actual={seg.actual_uplift:.4f}"
            )
        
        return "\n".join(lines)
    
    def __repr__(self) -> str:
        status = "fitted" if self._is_fitted else "unfitted"
        return f"UpliftModeler(features={len(self.features)}, {status})"
