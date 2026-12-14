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
Adapters for interoperability with other causal inference libraries.

Integrates with:
- DoWhy (Microsoft)
- EconML (Microsoft)  
- CausalML (Uber)
- Papilon (Complex systems)
"""

from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
import warnings


def to_dowhy(simulator):
    """
    Convert CausalSim simulator to DoWhy CausalModel.
    
    Parameters
    ----------
    simulator : CausalSimulator
        CausalSim simulator instance
        
    Returns
    -------
    dowhy.CausalModel
        DoWhy causal model
        
    Examples
    --------
    >>> from causalsim.adapters import to_dowhy
    >>> dowhy_model = to_dowhy(simulator)
    >>> effect = dowhy_model.identify_effect()
    """
    try:
        import dowhy
        from dowhy import CausalModel
    except ImportError:
        raise ImportError("DoWhy not installed. Run: pip install dowhy")
    
    # Build GML graph string from our graph
    gml = _graph_to_gml(simulator._graph)
    
    # Determine treatment and outcome
    treatment = simulator.treatment_vars[0] if simulator.treatment_vars else simulator._feature_vars[0]
    outcome = simulator.target
    
    model = CausalModel(
        data=simulator.data,
        treatment=treatment,
        outcome=outcome,
        graph=gml
    )
    
    return model


def from_dowhy(dowhy_model, data: Optional[pd.DataFrame] = None):
    """
    Create CausalSim simulator from DoWhy CausalModel.
    
    Parameters
    ----------
    dowhy_model : dowhy.CausalModel
        DoWhy model
    data : pd.DataFrame, optional
        Data to use (defaults to DoWhy model's data)
        
    Returns
    -------
    CausalSimulator
        CausalSim simulator
    """
    from ..simulator import CausalSimulator
    
    data = data if data is not None else dowhy_model._data
    target = dowhy_model._outcome[0] if isinstance(dowhy_model._outcome, list) else dowhy_model._outcome
    treatment = dowhy_model._treatment[0] if isinstance(dowhy_model._treatment, list) else dowhy_model._treatment
    
    simulator = CausalSimulator(
        data=data,
        target=target,
        treatment_vars=[treatment]
    )
    
    # Extract graph from DoWhy if available. Recent DoWhy versions keep a
    # CausalGraph object (wrapping a networkx DiGraph), older ones a GML string.
    if getattr(dowhy_model, '_graph', None) is not None:
        graph = _dowhy_graph_to_dict(dowhy_model._graph)
        columns = set(data.columns)
        graph = {v: [p for p in ps if p in columns] for v, ps in graph.items() if v in columns}
        simulator.set_graph(graph)
    
    return simulator



def _pre_treatment_columns(simulator, treatment):
    """Split the non-treatment features into controls (W: the backdoor
    adjustment set) and other pre-treatment features (X), leaving out every
    variable downstream of the treatment. Adjusting for a mediator or for a
    collider the treatment causes biases the effect."""
    import warnings
    downstream = simulator._descendants(treatment) if simulator.graph is not None else set()
    if simulator.graph is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            W = simulator._get_adjustment_set(treatment)
    else:
        W = [c for c in simulator.confounders if c != treatment]
    X = [c for c in simulator._feature_vars
         if c != treatment and c not in downstream and c not in W]
    excluded = sorted(c for c in simulator._feature_vars if c in downstream)
    if excluded:
        warnings.warn(
            f"Left out of X and W because they are downstream of '{treatment}': {excluded}",
            UserWarning, stacklevel=3
        )
    return X, W


def to_econml(simulator):
    """
    Convert to EconML-compatible format.
    
    Parameters
    ----------
    simulator : CausalSimulator
        CausalSim simulator
        
    Returns
    -------
    dict
        Dictionary with Y, T, X, W arrays for EconML
        
    Examples
    --------
    >>> from causalsim.adapters import to_econml
    >>> arrays = to_econml(simulator)
    >>> from econml.dml import LinearDML
    >>> est = LinearDML()
    >>> est.fit(arrays['Y'], arrays['T'], X=arrays['X'], W=arrays['W'])
    """
    treatment = simulator.treatment_vars[0] if simulator.treatment_vars else simulator._feature_vars[0]
    
    Y = simulator.data[simulator.target].values
    T = simulator.data[treatment].values
    
    # X: pre-treatment effect modifiers; W: the backdoor adjustment set.
    # Variables downstream of the treatment are excluded from both.
    feature_cols, controls = _pre_treatment_columns(simulator, treatment)
    X = simulator.data[feature_cols].values if feature_cols else None
    W = simulator.data[controls].values if controls else None
    
    return {
        'Y': Y,
        'T': T,
        'X': X,
        'W': W,
        'feature_names': feature_cols,
        'confounder_names': controls
    }


def from_econml(econml_model, data: pd.DataFrame, target: str, treatment: str):
    """
    Create simulator from fitted EconML model.
    
    Parameters
    ----------
    econml_model : econml estimator
        Fitted EconML model
    data : pd.DataFrame
        Data used for fitting
    target : str
        Outcome variable name
    treatment : str
        Treatment variable name
        
    Returns
    -------
    CausalSimulator
    """
    from ..simulator import CausalSimulator
    
    simulator = CausalSimulator(
        data=data,
        target=target,
        treatment_vars=[treatment]
    )
    
    # Store EconML model for CATE predictions
    simulator._econml_model = econml_model
    
    return simulator


def to_causalml(simulator):
    """
    Convert to CausalML-compatible format.
    
    Parameters
    ----------
    simulator : CausalSimulator
        CausalSim simulator
        
    Returns
    -------
    dict
        Dictionary with arrays for CausalML uplift models
    """
    treatment = simulator.treatment_vars[0] if simulator.treatment_vars else simulator._feature_vars[0]
    
    X_cols, W_cols = _pre_treatment_columns(simulator, treatment)
    feature_cols = W_cols + X_cols
    
    return {
        'X': simulator.data[feature_cols],
        'treatment': simulator.data[treatment],
        'y': simulator.data[simulator.target],
        'feature_names': feature_cols
    }


def from_papilon(papilon_results, data: Optional[pd.DataFrame] = None):
    """
    Create simulator from Papilon complex system results.
    
    Parameters
    ----------
    papilon_results : dict or PapilonResult
        Results from Papilon simulation
    data : pd.DataFrame, optional
        Observational data
        
    Returns
    -------
    CausalSimulator
    """
    from ..simulator import CausalSimulator
    
    # Extract data from Papilon results
    if hasattr(papilon_results, 'to_dataframe'):
        data = papilon_results.to_dataframe()
    elif isinstance(papilon_results, dict) and 'data' in papilon_results:
        data = papilon_results['data']
    
    if data is None:
        raise ValueError("No data found in Papilon results")
    
    # Detect target (usually last column or specified)
    if hasattr(papilon_results, 'target'):
        target = papilon_results.target
    else:
        target = data.columns[-1]
    
    simulator = CausalSimulator(
        data=data,
        target=target
    )
    
    # Extract causal structure if available
    if hasattr(papilon_results, 'causal_graph'):
        simulator.set_graph(papilon_results.causal_graph)
    
    return simulator


def _graph_to_gml(graph: Dict[str, List[str]]) -> str:
    """Convert adjacency list to GML format."""
    lines = ["graph [", "  directed 1"]
    
    # Collect all nodes
    nodes = set(graph.keys())
    for parents in graph.values():
        nodes.update(parents)
    
    # Add nodes
    for i, node in enumerate(sorted(nodes)):
        lines.append(f'  node [ id {i} label "{node}" ]')
    
    # Create node index mapping
    node_idx = {node: i for i, node in enumerate(sorted(nodes))}
    
    # Add edges
    for child, parents in graph.items():
        for parent in parents:
            lines.append(f"  edge [ source {node_idx[parent]} target {node_idx[child]} ]")
    
    lines.append("]")
    return "\n".join(lines)


def _dowhy_graph_to_dict(g) -> Dict[str, List[str]]:
    """{child: [parents]} from a DoWhy graph: GML text, a CausalGraph, or a
    networkx DiGraph. Unobserved nodes are dropped by the caller."""
    if isinstance(g, str):
        return _gml_to_graph(g)
    nx_graph = getattr(g, '_graph', g)
    if not hasattr(nx_graph, 'edges') or not hasattr(nx_graph, 'nodes'):
        raise TypeError(f"Cannot read a graph from {type(g).__name__}")
    out: Dict[str, List[str]] = {str(v): [] for v in nx_graph.nodes}
    for a, b in nx_graph.edges:
        out[str(b)].append(str(a))
    return out


def _gml_to_graph(gml_string: str) -> Dict[str, List[str]]:
    """Convert GML format to adjacency list."""
    graph = {}
    
    # Simple GML parser
    import re
    
    # Extract nodes
    node_pattern = r'node\s*\[\s*id\s+(\d+)\s+label\s+"([^"]+)"\s*\]'
    nodes = {}
    for match in re.finditer(node_pattern, gml_string, re.IGNORECASE):
        node_id, label = match.groups()
        nodes[int(node_id)] = label
        graph[label] = []
    
    # Extract edges
    edge_pattern = r'edge\s*\[\s*source\s+(\d+)\s+target\s+(\d+)\s*\]'
    for match in re.finditer(edge_pattern, gml_string, re.IGNORECASE):
        source, target = match.groups()
        source_node = nodes.get(int(source))
        target_node = nodes.get(int(target))
        if source_node and target_node:
            if target_node not in graph:
                graph[target_node] = []
            graph[target_node].append(source_node)
    
    return graph


class DoWhyAdapter:
    """
    Adapter class for DoWhy integration.
    
    Provides bidirectional conversion between CausalSim and DoWhy.
    """
    
    def __init__(self, simulator=None, dowhy_model=None):
        self.simulator = simulator
        self.dowhy_model = dowhy_model
    
    def to_dowhy(self):
        """Convert simulator to DoWhy model."""
        if self.simulator is None:
            raise ValueError("No simulator set")
        return to_dowhy(self.simulator)
    
    def from_dowhy(self):
        """Convert DoWhy model to simulator."""
        if self.dowhy_model is None:
            raise ValueError("No DoWhy model set")
        return from_dowhy(self.dowhy_model)
    
    def identify_effect(self):
        """Use DoWhy for effect identification."""
        model = self.to_dowhy()
        return model.identify_effect()
    
    def estimate_effect(self, method_name: str = "backdoor.linear_regression"):
        """Use DoWhy for effect estimation."""
        model = self.to_dowhy()
        identified = model.identify_effect()
        return model.estimate_effect(identified, method_name=method_name)
    
    def refute_estimate(self, estimate, method_name: str = "random_common_cause"):
        """Use DoWhy refutation methods."""
        model = self.to_dowhy()
        return model.refute_estimate(
            model.identify_effect(),
            estimate,
            method_name=method_name
        )


class EconMLAdapter:
    """
    Adapter class for EconML integration.
    
    Provides access to EconML's heterogeneous treatment effect estimators.
    """
    
    def __init__(self, simulator=None):
        self.simulator = simulator
        self._fitted_model = None
    
    def fit_dml(self, **kwargs):
        """Fit Double Machine Learning estimator."""
        try:
            from econml.dml import LinearDML
        except ImportError:
            raise ImportError("EconML not installed. Run: pip install econml")
        
        arrays = to_econml(self.simulator)
        model = LinearDML(**kwargs)
        model.fit(
            arrays['Y'], 
            arrays['T'],
            X=arrays['X'],
            W=arrays['W']
        )
        
        self._fitted_model = model
        return model
    
    def fit_causal_forest(self, **kwargs):
        """Fit Causal Forest estimator."""
        try:
            from econml.dml import CausalForestDML
        except ImportError:
            raise ImportError("EconML not installed. Run: pip install econml")
        
        arrays = to_econml(self.simulator)
        if arrays['X'] is None:
            raise ValueError(
                "A causal forest estimates effects that vary with X, and there are no "
                "pre-treatment variables outside the adjustment set to use as X. Use "
                "fit_dml() for an average effect."
            )
        model = CausalForestDML(**kwargs)
        model.fit(
            arrays['Y'],
            arrays['T'],
            X=arrays['X'],
            W=arrays['W']
        )
        
        self._fitted_model = model
        return model
    
    def effect(self, X=None):
        """Get treatment effects."""
        if self._fitted_model is None:
            raise RuntimeError("Must fit model first")
        
        if X is None:
            arrays = to_econml(self.simulator)
            X = arrays['X']
        
        return self._fitted_model.effect(X)
    
    def effect_interval(self, X=None, alpha: float = 0.05):
        """Get treatment effect confidence intervals."""
        if self._fitted_model is None:
            raise RuntimeError("Must fit model first")
        
        if X is None:
            arrays = to_econml(self.simulator)
            X = arrays['X']
        
        return self._fitted_model.effect_interval(X, alpha=alpha)
