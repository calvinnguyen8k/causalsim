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
Structural interventions.

Pearl's do() sets a variable to a value. It does not delete an edge. The most
consequential futures questions are structural: automation does not lower the
value of apprenticeship, it severs the mechanism by which apprenticeship used
to happen as a free byproduct of junior production.

A StructuralRule makes a graph change conditional on a value, which is what
lets the model represent structure change as itself caused.

Rules fire per draw. If the condition holds in 40 percent of draws at a given
step, the edge is severed in exactly those draws, so the population splits
into worlds with different graphs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

_COND = re.compile(r"^\s*([A-Za-z_]\w*)\s*(>=|<=|>|<|==)\s*(-?[\d.eE+]+)\s*$")


class _Rewire:
    """Marker: where an edge is rewired, read this node instead of the old parent."""
    def __init__(self, node):
        self.node = node


class StructuralIntervention:
    """Factory for edge-level interventions."""

    def __init__(self, kind, u, v, on_removed=0.0, new_parent=None):
        self.kind = kind
        self.u = u
        self.v = v
        self.on_removed = on_removed
        self.new_parent = new_parent

    @classmethod
    def remove_edge(cls, u, v, on_removed=0.0):
        """Sever u -> v. Inside v's equation, u reads as `on_removed`."""
        return cls("remove", u, v, on_removed=on_removed)

    @classmethod
    def add_edge(cls, u, v):
        """Restore a previously severed u -> v."""
        return cls("add", u, v)

    @classmethod
    def rewire(cls, u, v, to):
        """Sever u -> v and route `to` into v's slot for u instead."""
        return cls("rewire", u, v, new_parent=to)

    def __repr__(self):
        arrow = f"{self.u} -> {self.v}"
        if self.kind == "rewire":
            return f"<rewire {arrow} to {self.new_parent}>"
        return f"<{self.kind}_edge {arrow}>"


@dataclass
class StructuralRule:
    when: str | Callable
    apply: StructuralIntervention
    note: str = ""
    armed: bool = False
    _tested: bool = field(default=False, repr=False)

    def __post_init__(self):
        if isinstance(self.when, str):
            m = _COND.match(self.when)
            if not m:
                raise ValueError(
                    f"cannot parse condition {self.when!r}. Use "
                    f"'node > 0.55' or pass a callable taking the context.")
            self._var, self._op, self._thr = m.group(1), m.group(2), float(m.group(3))
        else:
            self._var = None

    def depends_on(self, just_computed, cur):
        """Fire only once the tested node exists for this step."""
        if self._tested:
            return False
        if self._var is None:
            return True
        return just_computed == self._var

    def evaluate(self, ctx, cur, levers, t):
        """Return a boolean array: True where the edge stays intact."""
        self._tested = True
        if self._var is None:
            cond = np.asarray(self.when(ctx), dtype=bool)
        else:
            val = cur.get(self._var)
            if val is None:
                val = levers.get(self._var, [None] * (t + 1))[t]
            if val is None:
                return None
            ops = {">": np.greater, "<": np.less, ">=": np.greater_equal,
                   "<=": np.less_equal, "==": np.equal}
            cond = ops[self._op](np.asarray(val, dtype=float), self._thr)
        cond = np.atleast_1d(cond)
        if self.apply.kind == "add":
            return cond           # True where the condition restores the edge
        return ~cond              # True where the edge stays intact

    def fired_fraction(self, active) -> float:
        """Share of draws in which the rule changed the graph."""
        active = np.asarray(active, dtype=bool)
        return float(np.mean(active if self.apply.kind == "add" else ~active))

    def install(self, masks, active):
        """Record the rule's effect for this step.

        remove/rewire: the edge is severed where ``active`` is False.
        add: the edge is restored where ``active`` is True, undoing any removal
        in the same step whichever rule fired first; where no removal applies
        it does nothing, so a false condition never severs an edge.
        """
        si = self.apply
        key = (si.u, si.v)
        if si.kind in ("remove", "rewire"):
            replacement = (_Rewire(si.new_parent) if si.kind == "rewire" else si.on_removed)
            if key in masks:
                prev_active, _ = masks[key]
                active = np.asarray(prev_active, dtype=bool) & np.asarray(active, dtype=bool)
            masks[key] = (active, replacement)
        elif si.kind == "add":
            # Kept apart from removals and combined when the edge is read, so
            # the result does not depend on which rule fired first in the step.
            rkey = ("+restore",) + key
            prev = masks.get(rkey)
            restored = np.asarray(active, dtype=bool)
            masks[rkey] = restored if prev is None else (np.asarray(prev, dtype=bool) | restored)

    def reset_step(self):
        self._tested = False
