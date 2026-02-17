"""Self-improving production optimizer.

Wraps the greedy resource-constrained planner with learning-based adjustments:
- Uses LearningState to correct demand forecasts
- Applies learned utilization targets
- Explores alternative product orderings to find better plans
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ai.learning_engine import LearningEngine, LearningState


@dataclass
class ProductSpec:
    name: str
    unit_price: float
    unit_cost: float
    max_production: int
    labor_hours: float
    machine_hours: float
    material_units: float

    @property
    def unit_margin(self) -> float:
        return self.unit_price - self.unit_cost


def _greedy_plan(
    products: List[ProductSpec],
    demand: Dict[str, int],
    resources: Dict[str, float],
    order: List[str],
) -> Tuple[Dict[str, int], Dict[str, float]]:
    """Allocate production greedily in the given order."""
    remaining = dict(resources)
    plan: Dict[str, int] = {p.name: 0 for p in products}
    prod_map = {p.name: p for p in products}

    for name in order:
        p = prod_map.get(name)
        if not p or demand.get(name, 0) <= 0:
            continue

        cap = demand[name]
        max_l = int(remaining["labor_hours"] // p.labor_hours) if p.labor_hours > 0 else cap
        max_m = int(remaining["machine_hours"] // p.machine_hours) if p.machine_hours > 0 else cap
        max_mat = int(remaining["material_units"] // p.material_units) if p.material_units > 0 else cap

        qty = max(0, min(cap, p.max_production, max_l, max_m, max_mat))
        plan[name] = qty
        remaining["labor_hours"] -= qty * p.labor_hours
        remaining["machine_hours"] -= qty * p.machine_hours
        remaining["material_units"] -= qty * p.material_units

    return plan, remaining


class SmartOptimizer:
    """Optimizer that improves plans using learned parameters and exploration."""

    def __init__(self, learner: LearningEngine, explore_trials: int = 10) -> None:
        self.learner = learner
        self.explore_trials = explore_trials

    def optimize(
        self,
        products: List[ProductSpec],
        forecast: Dict[str, int],
        resources: Dict[str, float],
        recent_actuals: Optional[Dict[str, int]] = None,
    ) -> Dict:
        """Produce an optimized production plan."""
        state = self.learner.state

        # Apply learned demand corrections
        adjusted_demand: Dict[str, int] = {}
        for p in products:
            recent = float(recent_actuals[p.name]) if recent_actuals and p.name in recent_actuals else None
            adj = state.adjusted_demand(p.name, float(forecast.get(p.name, 0)), recent)
            adjusted_demand[p.name] = max(0, int(round(adj)))

        # Apply utilization target: scale resources
        effective_resources = {
            k: v * state.utilization_target for k, v in resources.items()
        }

        # Default order: by margin/resource-impact ratio
        default_order = sorted(
            [p.name for p in products],
            key=lambda n: next((p.unit_margin for p in products if p.name == n), 0),
            reverse=True,
        )

        best_plan, best_remaining = _greedy_plan(products, adjusted_demand, effective_resources, default_order)
        best_profit = self._calc_profit(products, best_plan)

        # Explore alternative orderings
        prod_map = {p.name: p for p in products}
        for _ in range(self.explore_trials):
            trial_order = list(default_order)
            random.shuffle(trial_order)
            trial_plan, trial_rem = _greedy_plan(products, adjusted_demand, effective_resources, trial_order)
            trial_profit = self._calc_profit(products, trial_plan)
            if trial_profit > best_profit:
                best_plan = trial_plan
                best_remaining = trial_rem
                best_profit = trial_profit

        # Build economics
        economics = []
        total_rev = 0.0
        total_cost = 0.0
        for p in products:
            qty = best_plan[p.name]
            rev = qty * p.unit_price
            cost = qty * p.unit_cost
            total_rev += rev
            total_cost += cost
            economics.append({
                "product": p.name,
                "quantity": qty,
                "revenue": round(rev, 2),
                "cost": round(cost, 2),
                "margin": round(rev - cost, 2),
            })

        return {
            "forecast": forecast,
            "adjusted_demand": adjusted_demand,
            "production_plan": best_plan,
            "economics": economics,
            "totals": {
                "revenue": round(total_rev, 2),
                "cost": round(total_cost, 2),
                "profit": round(total_rev - total_cost, 2),
            },
            "remaining_resources": {k: round(v, 3) for k, v in best_remaining.items()},
            "learning_state": {
                "safety_factor": round(state.safety_factor, 4),
                "demand_trust": round(state.demand_trust, 4),
                "utilization_target": round(state.utilization_target, 4),
                "avg_reward": round(self.learner.avg_reward, 4),
                "trend": self.learner.recent_trend(),
                "episodes": self.learner._episode_count,
            },
        }

    def _calc_profit(self, products: List[ProductSpec], plan: Dict[str, int]) -> float:
        prod_map = {p.name: p for p in products}
        return sum(plan[n] * prod_map[n].unit_margin for n in plan)
