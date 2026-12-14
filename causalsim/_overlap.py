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
"""Overlap (positivity) diagnostics for propensity-score methods.

Weighting and doubly robust estimators need every kind of unit to have some
chance of being treated and some chance of not being treated. Where the
estimated propensity is close to 0 or 1, the weights explode; clipping them
keeps the estimate finite but changes what it estimates. These checks make
that visible instead of silent.
"""

import warnings
from typing import Dict, Optional

import numpy as np

LOW, HIGH = 0.01, 0.99


def _ess(weights: np.ndarray) -> float:
    """Kish effective sample size of a set of weights."""
    s2 = float(np.sum(weights ** 2))
    return float(np.sum(weights) ** 2 / s2) if s2 > 0 else 0.0


def check_overlap(
    propensity,
    treatment,
    method: str,
    clipped: bool = True,
    low: float = LOW,
    high: float = HIGH,
    warn: bool = True,
    stacklevel: int = 3,
) -> Dict[str, float]:
    """
    Diagnose overlap from estimated propensity scores (before any clipping).

    Returns the share of units outside ``[low, high]``, the propensity range
    in each arm, and the effective sample size of inverse-probability weights
    in each arm as a share of the arm's size. Warns when any unit is outside
    the bounds or when either arm's effective sample size falls below 10% of
    its size, since the estimate then rests on few units or on extrapolation.
    """
    ps = np.asarray(propensity, dtype=float).ravel()
    t = np.asarray(treatment).ravel().astype(float)
    treated, control = t == 1, t == 0
    outside = (ps < low) | (ps > high)
    psc = np.clip(ps, low, high)
    ess_t = _ess(1 / psc[treated]) / max(treated.sum(), 1)
    ess_c = _ess(1 / (1 - psc[control])) / max(control.sum(), 1)
    diag = {
        'share_outside': float(outside.mean()),
        'n_outside': int(outside.sum()),
        'propensity_min': float(ps.min()),
        'propensity_max': float(ps.max()),
        'treated_propensity_range': (float(ps[treated].min()), float(ps[treated].max()))
        if treated.any() else (float('nan'), float('nan')),
        'control_propensity_range': (float(ps[control].min()), float(ps[control].max()))
        if control.any() else (float('nan'), float('nan')),
        'ess_share_treated': float(ess_t),
        'ess_share_control': float(ess_c),
        'bounds': (low, high),
    }
    if not warn:
        return diag
    problems = []
    if outside.any():
        what = ("are clipped to these bounds, which changes the population the estimate "
                "describes and leans on the outcome model for them" if clipped else
                "can only be matched to units with quite different propensities")
        problems.append(
            f"{diag['share_outside']:.1%} of units ({diag['n_outside']}) have an estimated "
            f"propensity outside [{low}, {high}] (range {diag['propensity_min']:.3g} to "
            f"{diag['propensity_max']:.3g}); they {what}")
    low_ess = [arm for arm, v in (('treated', ess_t), ('control', ess_c)) if v < 0.1]
    if low_ess:
        problems.append(
            "the weights leave an effective sample under 10% of the "
            + " and ".join(low_ess) + " group, so a few units drive the estimate")
    if problems:
        warnings.warn(
            f"{method}: poor overlap between treated and control units: "
            + "; ".join(problems) + ". Consider restricting to units with propensity "
            "inside the bounds (common support), estimating the effect on the treated "
            "instead, or checking whether the covariates nearly determine treatment.",
            UserWarning, stacklevel=stacklevel)
    return diag
