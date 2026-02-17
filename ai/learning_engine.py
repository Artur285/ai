"""Learning Engine — experience memory and adaptive parameter tuning.

Tracks past production runs (plan vs. actual), computes rewards, and
adjusts planning parameters over time to improve profitability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Experience:
    """One episode of production: what was planned vs. what actually happened."""
    period: int
    planned: Dict[str, int]
    actual_demand: Dict[str, int]
    actual_produced: Dict[str, int]
    revenue: float
    cost: float
    profit: float
    waste: float = 0.0  # overproduction cost
    stockout: float = 0.0  # missed demand cost


@dataclass
class LearningState:
    """Adaptive parameters tuned by the learning engine."""
    # Safety stock multiplier (higher = more buffer production)
    safety_factor: float = 1.0
    # Demand trust factor (0-1): blend of forecast vs. recent actual
    demand_trust: float = 0.7
    # Resource utilization target (0-1): how aggressively to use resources
    utilization_target: float = 0.85
    # Per-product bias corrections
    product_bias: Dict[str, float] = field(default_factory=dict)

    def adjusted_demand(self, product: str, forecast: float, recent_actual: Optional[float] = None) -> float:
        """Blend forecast with recent actual demand, apply bias correction."""
        bias = self.product_bias.get(product, 0.0)
        if recent_actual is not None:
            blended = self.demand_trust * forecast + (1 - self.demand_trust) * recent_actual
        else:
            blended = forecast
        return max(0, (blended + bias) * self.safety_factor)


class LearningEngine:
    """Tracks experiences and adapts planning parameters via reward signals."""

    def __init__(self, learning_rate: float = 0.05, memory_limit: int = 200) -> None:
        self.learning_rate = learning_rate
        self.memory_limit = memory_limit
        self.memory: List[Experience] = []
        self.state = LearningState()
        self._cumulative_reward: float = 0.0
        self._episode_count: int = 0

    def record(self, experience: Experience) -> float:
        """Record an experience and return the computed reward signal."""
        self.memory.append(experience)
        if len(self.memory) > self.memory_limit:
            self.memory = self.memory[-self.memory_limit:]

        reward = self._compute_reward(experience)
        self._cumulative_reward += reward
        self._episode_count += 1

        self._adapt(experience, reward)
        return reward

    def _compute_reward(self, exp: Experience) -> float:
        """Reward = profit - waste_penalty - stockout_penalty."""
        profit_norm = exp.profit / max(exp.revenue, 1.0)
        waste_penalty = exp.waste / max(exp.revenue, 1.0) * 2.0
        stockout_penalty = exp.stockout / max(exp.revenue, 1.0) * 3.0
        return profit_norm - waste_penalty - stockout_penalty

    def _adapt(self, exp: Experience, reward: float) -> None:
        """Adjust planning parameters based on reward signal."""
        lr = self.learning_rate

        # Adapt safety factor
        total_overproduction = 0
        total_underproduction = 0
        for product in exp.planned:
            planned_qty = exp.planned.get(product, 0)
            actual_qty = exp.actual_demand.get(product, 0)
            if planned_qty > actual_qty:
                total_overproduction += planned_qty - actual_qty
            else:
                total_underproduction += actual_qty - planned_qty

        if total_overproduction > total_underproduction:
            self.state.safety_factor = max(0.5, self.state.safety_factor - lr * 0.1)
        elif total_underproduction > total_overproduction:
            self.state.safety_factor = min(2.0, self.state.safety_factor + lr * 0.1)

        # Adapt demand trust: if forecast was far off, trust actuals more
        for product in exp.planned:
            planned = exp.planned.get(product, 0)
            actual = exp.actual_demand.get(product, 0)
            if actual > 0:
                error_ratio = abs(planned - actual) / actual
                if error_ratio > 0.2:
                    self.state.demand_trust = max(0.3, self.state.demand_trust - lr * 0.05)
                else:
                    self.state.demand_trust = min(0.95, self.state.demand_trust + lr * 0.02)

        # Per-product bias correction
        for product in exp.planned:
            planned = exp.planned.get(product, 0)
            actual = exp.actual_demand.get(product, 0)
            bias_correction = (actual - planned) * lr * 0.5
            current_bias = self.state.product_bias.get(product, 0.0)
            self.state.product_bias[product] = current_bias + bias_correction

        # Adapt utilization target based on reward
        if reward > 0.1:
            self.state.utilization_target = min(0.95, self.state.utilization_target + lr * 0.01)
        elif reward < -0.1:
            self.state.utilization_target = max(0.6, self.state.utilization_target - lr * 0.02)

    @property
    def avg_reward(self) -> float:
        return self._cumulative_reward / max(self._episode_count, 1)

    def recent_trend(self, n: int = 5) -> str:
        """Describe the recent learning trend."""
        if len(self.memory) < 2:
            return "insufficient data"
        recent = self.memory[-n:]
        profits = [e.profit for e in recent]
        if len(profits) < 2:
            return "stable"
        slope = profits[-1] - profits[0]
        if slope > 0:
            return "improving"
        elif slope < 0:
            return "declining"
        return "stable"

    def state_dict(self) -> dict:
        return {
            "memory": [
                {
                    "period": e.period, "planned": e.planned,
                    "actual_demand": e.actual_demand, "actual_produced": e.actual_produced,
                    "revenue": e.revenue, "cost": e.cost, "profit": e.profit,
                    "waste": e.waste, "stockout": e.stockout,
                }
                for e in self.memory
            ],
            "state": {
                "safety_factor": self.state.safety_factor,
                "demand_trust": self.state.demand_trust,
                "utilization_target": self.state.utilization_target,
                "product_bias": self.state.product_bias,
            },
            "cumulative_reward": self._cumulative_reward,
            "episode_count": self._episode_count,
        }

    def load_state(self, data: dict) -> None:
        self.memory = [
            Experience(**e) for e in data.get("memory", [])
        ]
        st = data.get("state", {})
        self.state.safety_factor = st.get("safety_factor", 1.0)
        self.state.demand_trust = st.get("demand_trust", 0.7)
        self.state.utilization_target = st.get("utilization_target", 0.85)
        self.state.product_bias = st.get("product_bias", {})
        self._cumulative_reward = data.get("cumulative_reward", 0.0)
        self._episode_count = data.get("episode_count", 0)
