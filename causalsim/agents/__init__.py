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
Agent-Based Simulation for Causal Systems.

Model complex systems with interacting agents to understand
emergent causal effects and network/contagion dynamics.
"""

from typing import Dict, List, Optional, Tuple, Any, Callable
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
import warnings


@dataclass
class Agent:
    """
    An agent in the simulation.
    
    Attributes:
        id: Unique identifier
        state: Current state variables
        connections: IDs of connected agents
        history: History of state changes
    """
    id: int
    state: Dict[str, float] = field(default_factory=dict)
    connections: List[int] = field(default_factory=list)
    history: List[Dict[str, float]] = field(default_factory=list)
    
    def update(self, new_state: Dict[str, float]):
        """Update agent state and record history."""
        self.history.append(dict(self.state))
        self.state.update(new_state)


@dataclass
class SimulationStep:
    """Record of a single simulation step."""
    step: int
    aggregate_state: Dict[str, float]
    agent_states: Optional[pd.DataFrame] = None


class AgentBasedSimulator:
    """
    Agent-based simulator for complex causal systems.
    
    Useful for modeling:
    - Network effects (viral spread, social influence)
    - Market dynamics
    - Ecosystem behavior
    - Emergent phenomena
    
    Parameters
    ----------
    n_agents : int
        Number of agents
    causal_model : StructuralCausalModel, optional
        Causal model governing agent behavior
    network_type : str
        Network structure: 'random', 'small_world', 'scale_free', 'grid'
    random_state : int, optional
        Random seed
        
    Examples
    --------
    >>> from causalsim.agents import AgentBasedSimulator
    >>> sim = AgentBasedSimulator(n_agents=1000, network_type='small_world')
    >>> sim.initialize_agents(adoption_prob=0.1)
    >>> results = sim.simulate(steps=100)
    >>> contagion = sim.analyze_contagion()
    """
    
    def __init__(
        self,
        n_agents: int = 1000,
        causal_model=None,
        network_type: str = 'random',
        network_density: float = 0.05,
        random_state: Optional[int] = None
    ):
        self.n_agents = n_agents
        self.causal_model = causal_model
        self.network_type = network_type
        self.network_density = network_density
        self.random_state = random_state
        
        if random_state is not None:
            np.random.seed(random_state)
        
        # Initialize agents
        self.agents: List[Agent] = []
        self._network = None
        # Variables set by set_treatment() or intervene(): do() holds them fixed
        self._held: set = set()
        self._history: List[SimulationStep] = []
        
        # Build network
        self._build_network()
    
    def _build_network(self):
        """Build agent connection network."""
        self.agents = [Agent(id=i) for i in range(self.n_agents)]
        
        if self.network_type == 'random':
            self._build_random_network()
        elif self.network_type == 'small_world':
            self._build_small_world_network()
        elif self.network_type == 'scale_free':
            self._build_scale_free_network()
        elif self.network_type == 'grid':
            self._build_grid_network()
        else:
            raise ValueError(f"Unknown network type: {self.network_type}")
    
    def _link(self, i: int, j: int) -> None:
        """Add the undirected edge i - j (each agent lists the other)."""
        if i != j and j not in self.agents[i].connections:
            self.agents[i].connections.append(j)
            self.agents[j].connections.append(i)

    def _unlink(self, i: int, j: int) -> None:
        self.agents[i].connections.remove(j)
        self.agents[j].connections.remove(i)

    def _build_random_network(self):
        """Erdos-Renyi G(n, p): each pair is linked with probability ``network_density``."""
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                if np.random.random() < self.network_density:
                    self._link(i, j)

    def _build_small_world_network(self, k: int = 4, p: float = 0.1):
        """Watts-Strogatz: a ring where each agent links to its k nearest
        neighbours, then each edge's far end is rewired with probability p."""
        n = self.n_agents
        for i in range(n):
            for j in range(1, k // 2 + 1):
                self._link(i, (i + j) % n)
        for i in range(n):
            for j in range(1, k // 2 + 1):
                old = (i + j) % n
                if old in self.agents[i].connections and np.random.random() < p:
                    choices = [c for c in range(n) if c != i and c not in self.agents[i].connections]
                    if choices:
                        self._unlink(i, old)
                        self._link(i, int(np.random.choice(choices)))

    def _build_scale_free_network(self, m: int = 2):
        """Barabasi-Albert preferential attachment, starting from a clique of m + 1."""
        for i in range(m + 1):
            for j in range(i + 1, m + 1):
                self._link(i, j)
        for i in range(m + 1, self.n_agents):
            degrees = np.array([len(self.agents[j].connections) for j in range(i)], dtype=float)
            probs = degrees / degrees.sum() if degrees.sum() > 0 else np.full(i, 1 / i)
            for target in np.random.choice(i, size=m, replace=False, p=probs):
                self._link(i, int(target))

    def _build_grid_network(self):
        """2D grid, row by row; works when n is not a perfect square."""
        side = int(np.ceil(np.sqrt(self.n_agents)))
        for i in range(self.n_agents):
            row, col = divmod(i, side)
            right, down = i + 1, i + side
            if col < side - 1 and right < self.n_agents:
                self._link(i, right)
            if down < self.n_agents:
                self._link(i, down)

    def initialize_agents(
        self,
        initial_state: Optional[Dict[str, float]] = None,
        random_init: bool = True,
        **kwargs
    ):
        """
        Initialize agent states.
        
        Parameters
        ----------
        initial_state : dict, optional
            Base state for all agents
        random_init : bool
            Whether to add random variation
        **kwargs
            Additional state variables
        """
        base_state = initial_state or {}
        base_state.update(kwargs)
        
        for agent in self.agents:
            state = dict(base_state)
            
            if random_init:
                # Add noise to continuous variables
                for key, value in state.items():
                    if isinstance(value, (int, float)) and value != 0:
                        state[key] = value + np.random.normal(0, abs(value) * 0.1)
            
            agent.state = state
    
    def set_treatment(
        self,
        treatment_var: str,
        value: float,
        fraction: float = 0.5,
        selection: str = 'random'
    ):
        """
        Assign treatment to agents.
        
        Parameters
        ----------
        treatment_var : str
            Treatment variable name
        value : float
            Treatment value
        fraction : float
            Fraction of agents to treat
        selection : str
            Selection method: 'random', 'high_degree', 'low_degree'
        """
        n_treated = int(self.n_agents * fraction)
        
        if selection == 'random':
            treated_ids = np.random.choice(self.n_agents, size=n_treated, replace=False)
        elif selection == 'high_degree':
            degrees = [len(a.connections) for a in self.agents]
            treated_ids = np.argsort(degrees)[-n_treated:]
        elif selection == 'low_degree':
            degrees = [len(a.connections) for a in self.agents]
            treated_ids = np.argsort(degrees)[:n_treated]
        else:
            raise ValueError(f"Unknown selection: {selection}")
        
        treated = set(int(t) for t in treated_ids)
        for agent in self.agents:
            agent.state[treatment_var] = value if agent.id in treated else 0
        # Assigned treatment is an intervention: it stays fixed while the
        # simulation runs instead of drifting toward neighbours' values.
        self._held.add(treatment_var)
    
    def simulate(
        self,
        steps: int = 100,
        update_rule: Optional[Callable] = None,
        record_all: bool = False
    ) -> List[SimulationStep]:
        """
        Run agent-based simulation.
        
        Parameters
        ----------
        steps : int
            Number of simulation steps
        update_rule : callable, optional
            Custom update function f(agent, neighbors, step) -> new_state.
            Variables set with :meth:`set_treatment` or :meth:`intervene` are
            held at their assigned values whatever the rule returns.
        record_all : bool
            Whether to record all agent states (memory intensive)
            
        Returns
        -------
        list of SimulationStep
            Simulation history
        """
        self._history = []
        
        for step in range(steps):
            # Update all agents
            new_states = []
            
            for agent in self.agents:
                neighbors = [self.agents[i] for i in agent.connections]
                
                if update_rule:
                    new_state = update_rule(agent, neighbors, step)
                elif self.causal_model:
                    new_state = self._causal_update(agent, neighbors)
                else:
                    new_state = self._default_update(agent, neighbors)
                
                new_states.append(new_state)
            
            # Apply updates
            for agent, new_state in zip(self.agents, new_states):
                new_state = dict(new_state)
                for var in self._held:          # interventions are not updated
                    if var in agent.state:
                        new_state[var] = agent.state[var]
                agent.update(new_state)
            
            # Record step
            aggregate = self._compute_aggregate()
            agent_states = self._get_all_states() if record_all else None
            
            self._history.append(SimulationStep(
                step=step,
                aggregate_state=aggregate,
                agent_states=agent_states
            ))
        
        return self._history
    
    def _causal_update(
        self,
        agent: Agent,
        neighbors: List[Agent]
    ) -> Dict[str, float]:
        """Update agent using causal model."""
        if not self.causal_model:
            return agent.state
        
        # Prepare input
        input_data = pd.DataFrame([agent.state])
        
        # Add neighborhood influence
        if neighbors:
            neighbor_states = pd.DataFrame([n.state for n in neighbors])
            for col in neighbor_states.columns:
                input_data[f'{col}_neighbor_mean'] = neighbor_states[col].mean()
        
        # Predict new state using causal model
        new_state = dict(agent.state)
        
        for var in self.causal_model.variables:
            try:
                prediction = self.causal_model.predict(input_data, var)
                new_state[var] = prediction[0]
            except Exception:
                pass
        
        return new_state
    
    def _default_update(
        self,
        agent: Agent,
        neighbors: List[Agent]
    ) -> Dict[str, float]:
        """Default update rule with social influence."""
        new_state = dict(agent.state)
        
        if not neighbors:
            return new_state
        
        # Average influence from neighbors
        neighbor_states = [n.state for n in neighbors]
        
        for key in new_state:
            if key in neighbor_states[0]:
                neighbor_values = [ns.get(key, 0) for ns in neighbor_states]
                influence = np.mean(neighbor_values)
                
                # Partial update toward neighbor average
                new_state[key] = 0.9 * new_state[key] + 0.1 * influence
                
                # Add small noise
                new_state[key] += np.random.normal(0, 0.01)
        
        return new_state
    
    def _compute_aggregate(self) -> Dict[str, float]:
        """Compute aggregate statistics across all agents."""
        all_states = [agent.state for agent in self.agents]
        
        aggregate = {}
        if all_states:
            df = pd.DataFrame(all_states)
            for col in df.columns:
                aggregate[f'{col}_mean'] = df[col].mean()
                aggregate[f'{col}_std'] = df[col].std()
                aggregate[f'{col}_sum'] = df[col].sum()
        
        return aggregate
    
    def _get_all_states(self) -> pd.DataFrame:
        """Get all agent states as DataFrame."""
        return pd.DataFrame([agent.state for agent in self.agents])
    
    def analyze_contagion(self) -> Dict[str, Any]:
        """
        Analyze contagion/diffusion dynamics.
        
        Returns
        -------
        dict
            Contagion analysis results
        """
        if not self._history:
            raise RuntimeError("Must run simulation first")
        
        # Track spread over time
        time_series = []
        for step in self._history:
            time_series.append(step.aggregate_state)
        
        df = pd.DataFrame(time_series)
        
        # Find adoption metrics
        results = {
            'time_series': df,
        }
        
        # Identify variables that spread
        for col in df.columns:
            if '_mean' in col:
                var = col.replace('_mean', '')
                
                start_val = df[col].iloc[0]
                end_val = df[col].iloc[-1]
                
                results[f'{var}_adoption_rate'] = (end_val - start_val) / (abs(start_val) + 1e-10)
                results[f'{var}_final_level'] = end_val
        
        return results
    
    def analyze_network_effects(
        self,
        treatment_var: str,
        outcome_var: str
    ) -> Dict[str, float]:
        """
        Direct and spillover effects of a randomly assigned treatment.

        Fits ``outcome = a + direct * own_treatment + spillover * share_of_treated_neighbours``
        by least squares across agents. With treatment assigned at random (as
        :meth:`set_treatment` does with ``selection='random'``) both
        coefficients are unbiased under this linear exposure model:

        - ``direct_effect``: treating an agent, its neighbours unchanged
        - ``spillover_effect``: going from no treated neighbours to all treated
        - ``total_effect``: treating everyone versus no one (their sum)

        Standard errors are heteroskedasticity-robust (HC1). Outcomes of
        neighbouring agents are correlated, so treat them as approximate.
        With ``selection`` other than 'random' the treatment is chosen by
        degree and the coefficients are not causal. Returns NaN for an effect
        the design cannot estimate (for example when every agent is treated).
        """
        T = np.array([float(a.state.get(treatment_var, 0) != 0) for a in self.agents])
        Y = np.array([float(a.state.get(outcome_var, np.nan)) for a in self.agents])
        S = np.array([np.mean([T[j] for j in a.connections]) if a.connections else 0.0
                      for a in self.agents])
        ok = ~np.isnan(Y)
        X = np.column_stack([np.ones(ok.sum()), T[ok], S[ok]])
        y = Y[ok]
        n, k = X.shape
        out = {
            'direct_effect': float('nan'), 'spillover_effect': float('nan'),
            'total_effect': float('nan'), 'direct_se': float('nan'), 'spillover_se': float('nan'),
            'n_treated': int(T[ok].sum()), 'n_control': int((1 - T[ok]).sum()),
            'n_exposed_control': int(((T[ok] == 0) & (S[ok] > 0)).sum()),
        }
        if n <= k or np.linalg.matrix_rank(X) < k:
            warnings.warn("Own treatment and neighbours' treatment are not both varying; "
                          "the effects cannot be separated.", UserWarning, stacklevel=2)
            return out
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        bread = np.linalg.inv(X.T @ X)
        meat = (X * resid[:, None] ** 2).T @ X
        cov = bread @ meat @ bread * n / (n - k)
        out.update({
            'direct_effect': float(beta[1]), 'spillover_effect': float(beta[2]),
            'total_effect': float(beta[1] + beta[2]),
            'direct_se': float(np.sqrt(cov[1, 1])), 'spillover_se': float(np.sqrt(cov[2, 2])),
        })
        return out

    def intervene(
        self,
        variable: str,
        value: float,
        agent_ids: Optional[List[int]] = None
    ):
        """
        Apply intervention to agents.
        
        Parameters
        ----------
        variable : str
            Variable to intervene on
        value : float
            Intervention value
        agent_ids : list of int, optional
            Specific agents to intervene on (default: all)
        """
        if agent_ids is None:
            agent_ids = range(self.n_agents)
        
        for i in agent_ids:
            self.agents[i].state[variable] = value
        self._held.add(variable)
    
    def get_results(self) -> pd.DataFrame:
        """Get simulation results as DataFrame."""
        records = []
        for step in self._history:
            record = {'step': step.step}
            record.update(step.aggregate_state)
            records.append(record)
        
        return pd.DataFrame(records)
    
    def plot_dynamics(self, variables: Optional[List[str]] = None, ax=None):
        """Plot simulation dynamics over time."""
        import matplotlib.pyplot as plt
        
        if not self._history:
            raise RuntimeError("Must run simulation first")
        
        results = self.get_results()
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 6))
        
        if variables is None:
            # Plot all mean variables
            variables = [c for c in results.columns if '_mean' in c]
        
        for var in variables:
            if var in results.columns:
                ax.plot(results['step'], results[var], label=var)
        
        ax.set_xlabel('Step')
        ax.set_ylabel('Value')
        ax.set_title('Agent-Based Simulation Dynamics')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return ax
    
    def plot_network(self, ax=None, show_state: Optional[str] = None):
        """Plot agent network."""
        import matplotlib.pyplot as plt
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 12))
        
        # Simple circular layout
        angles = np.linspace(0, 2 * np.pi, self.n_agents, endpoint=False)
        positions = np.column_stack([np.cos(angles), np.sin(angles)])
        
        # Draw edges
        for agent in self.agents:
            for neighbor_id in agent.connections[:5]:  # Limit for clarity
                ax.plot(
                    [positions[agent.id, 0], positions[neighbor_id, 0]],
                    [positions[agent.id, 1], positions[neighbor_id, 1]],
                    'gray', alpha=0.1, linewidth=0.5
                )
        
        # Draw nodes
        if show_state and self.agents[0].state.get(show_state) is not None:
            colors = [agent.state.get(show_state, 0) for agent in self.agents]
            scatter = ax.scatter(
                positions[:, 0], positions[:, 1],
                c=colors, cmap='viridis', s=20, alpha=0.7
            )
            plt.colorbar(scatter, ax=ax, label=show_state)
        else:
            ax.scatter(positions[:, 0], positions[:, 1], s=20, alpha=0.7)
        
        ax.set_title(f'Agent Network ({self.network_type})')
        ax.axis('equal')
        ax.axis('off')
        
        return ax
    
    def summary(self) -> str:
        """Return simulation summary."""
        lines = [
            "Agent-Based Simulator Summary",
            "=" * 50,
            f"Agents: {self.n_agents}",
            f"Network type: {self.network_type}",
            f"Average connections: {np.mean([len(a.connections) for a in self.agents]):.1f}",
            "",
        ]
        
        if self._history:
            lines.append(f"Simulation steps: {len(self._history)}")
            
            final_state = self._history[-1].aggregate_state
            lines.append("\nFinal aggregate state:")
            for key, value in list(final_state.items())[:10]:
                lines.append(f"  {key}: {value:.4f}")
        else:
            lines.append("No simulation run yet")
        
        return "\n".join(lines)
