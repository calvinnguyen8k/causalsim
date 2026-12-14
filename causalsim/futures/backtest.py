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
Backtesting.

A futures engine unable to retrodict the preceding years has no standing to
forecast the next fifteen, and its backtest score belongs next to every
forecast it produces.

Backtesting a specified model is not the same as backtesting a fitted one.
There are no coefficients to refit, so what is being scored is whether the
declared mechanism reproduces observed anchors, and whether the stated
intervals are calibrated rather than merely wide.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np


@dataclass
class AnchorScore:
    anchor: str
    year: int
    observed: float
    predicted: float
    error: float
    pct_error: float
    inside_90: bool
    z: float

    def __repr__(self):
        flag = "in " if self.inside_90 else "OUT"
        return (f"  {self.anchor:22s} {self.year}  obs {self.observed:9.3f}  "
                f"pred {self.predicted:9.3f}  {self.pct_error:+7.1%}  [{flag}]")


class BacktestResult:
    def __init__(self, scores, window, cases=None):
        self.scores = scores
        self.window = window
        self.cases = cases or {}

    @property
    def coverage(self):
        """Share of anchors inside the stated 90 percent interval."""
        if not self.scores:
            return float("nan")
        return float(np.mean([s.inside_90 for s in self.scores]))

    @property
    def mape(self):
        """Mean absolute percentage error over anchors with a non-zero observation."""
        errs = [abs(s.pct_error) for s in self.scores if not np.isnan(s.pct_error)]
        return float(np.mean(errs)) if errs else float("nan")

    def coverage_p_value(self):
        """Two-sided exact binomial p-value of the observed coverage against
        the nominal 90 percent. Anchors on one path are correlated, so this is
        a guide rather than an exact test."""
        n = len(self.scores)
        if n == 0:
            return float("nan")
        k = sum(s.inside_90 for s in self.scores)
        pmf = [comb(n, j) * 0.9 ** j * 0.1 ** (n - j) for j in range(n + 1)]
        return float(min(1.0, sum(p for p in pmf if p <= pmf[k] * (1 + 1e-9))))

    def calibration_note(self):
        c = self.coverage
        if np.isnan(c):
            return "no anchors scored"
        n = len(self.scores)
        if n < 5:
            return (f"Only {n} anchors scored. Too few to say "
                    f"anything about calibration; add more observations.")
        p = self.coverage_p_value()
        if p >= 0.05:
            return (f"Coverage {c:.0%} of {n} anchors is consistent with the nominal "
                    f"90 percent (binomial p = {p:.2f}).")
        if c > 0.9:
            return (f"Intervals are too wide: {c:.0%} coverage of {n} anchors is above "
                    f"the nominal 90 percent (binomial p = {p:.3f}), so the priors are "
                    "not doing enough work.")
        return (f"Intervals are too narrow: {c:.0%} coverage of {n} anchors is below "
                f"the nominal 90 percent (binomial p = {p:.3f}); the model is more "
                "confident than its record justifies.")

    def summary(self):
        lines = [f"Backtest {self.window[0]} to {self.window[1]}",
                 f"  {'anchor':22s} {'year':>4s}  {'observed':>13s}  "
                 f"{'predicted':>14s}  {'error':>7s}"]
        lines += [repr(s) for s in self.scores]
        lines += ["",
                  f"  MAPE:     {self.mape:.1%}",
                  f"  Coverage: {self.coverage:.0%} of anchors inside the 90% interval",
                  f"  {self.calibration_note()}"]
        return "\n".join(lines)

    def to_dict(self):
        return dict(window=list(self.window), mape=self.mape,
                    coverage=self.coverage, coverage_p_value=self.coverage_p_value(),
                    anchors=[s.__dict__ for s in self.scores])


def backtest(scm, observations: dict, scenario=None, draws=None,
             params=None):
    """
    observations: {anchor_name: {year: observed_value}}

    Every anchor must be a node in the graph. Years outside the horizon are
    skipped rather than silently dropped from the denominator, and the count
    of skipped anchors is reported.
    """
    run = scm.run(scenario, draws=draws, params=params)
    scores, skipped = [], 0
    for anchor, series in observations.items():
        if anchor not in run.series:
            raise KeyError(f"{anchor!r} is not a node in this model")
        for year, obs in series.items():
            year = int(year)
            if year not in scm.years:
                skipped += 1
                continue
            v = run.at(anchor, year)
            pred = float(v.mean())
            lo, hi = np.percentile(v, 5), np.percentile(v, 95)
            sd = float(v.std()) or 1e-9
            scores.append(AnchorScore(
                anchor=anchor, year=year, observed=float(obs),
                predicted=pred, error=pred - obs,
                pct_error=(pred - obs) / obs if obs else float("nan"),
                inside_90=bool(lo <= obs <= hi),
                z=(obs - pred) / sd))
    if skipped:
        print(f"backtest: {skipped} observation(s) outside the horizon, skipped")
    window = (scm.years[0], scm.years[-1])
    return BacktestResult(scores, window)


def rolling_backtest(cases, scenario=None, draws=None):
    """
    Score a model from several forecast origins and pool the results.

    cases: iterable of (label, scm, observations) or
           (label, scm, observations, scenario). Build each `scm` with only
           the information available at its origin, for example with the
           season being tested left out of the calibration. That discipline
           belongs to the caller; this function pools and reports.

    Returns a BacktestResult whose scores cover every case, with
    `.cases[label]` holding each origin's own result.
    """
    pooled, per_case, labels = [], {}, []
    for case in cases:
        label, scm, obs = case[0], case[1], case[2]
        scen = case[3] if len(case) > 3 else scenario
        res = backtest(scm, obs, scenario=scen, draws=draws)
        per_case[label] = res
        pooled.extend(res.scores)
        labels.append(label)
    if not labels:
        raise ValueError("rolling_backtest needs at least one case")
    return BacktestResult(pooled, (labels[0], labels[-1]), cases=per_case)
