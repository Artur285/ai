"""Adaptive forecasting engine with ensemble model selection.

Learns which forecasting model works best for each product by tracking
prediction errors over time and shifting weight toward better models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class ModelWeight:
    """Tracks a forecasting model's cumulative error and adaptive weight."""
    name: str
    weight: float = 1.0
    total_error: float = 0.0
    predictions: int = 0

    @property
    def avg_error(self) -> float:
        return self.total_error / max(self.predictions, 1)


def _linear_forecast(series: List[float], horizon: int) -> float:
    n = len(series)
    if n == 0:
        return 0.0
    if n == 1:
        return series[0]
    xs = list(range(1, n + 1))
    x_mean = sum(xs) / n
    y_mean = sum(series) / n
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, series))
    den = sum((x - x_mean) ** 2 for x in xs)
    slope = num / den if den else 0.0
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n + horizon)


def _exponential_smoothing(series: List[float], alpha: float = 0.3) -> float:
    if not series:
        return 0.0
    result = series[0]
    for val in series[1:]:
        result = alpha * val + (1 - alpha) * result
    # one-step-ahead: just the smoothed value
    return result


def _moving_average(series: List[float], window: int = 3) -> float:
    if not series:
        return 0.0
    w = min(window, len(series))
    return sum(series[-w:]) / w


def _seasonal_naive(series: List[float], season_length: int = 4) -> float:
    """Repeat the value from one season ago."""
    if not series:
        return 0.0
    if len(series) >= season_length:
        return series[-season_length]
    return series[-1]


def _double_exp_smoothing(series: List[float], alpha: float = 0.3, beta: float = 0.2) -> float:
    """Holt's double exponential smoothing for trend."""
    if not series:
        return 0.0
    if len(series) == 1:
        return series[0]
    level = series[0]
    trend = series[1] - series[0]
    for val in series[1:]:
        new_level = alpha * val + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        level = new_level
    return level + trend


MODELS = {
    "linear": lambda s, h: _linear_forecast(s, h),
    "exp_smooth": lambda s, h: _exponential_smoothing(s),
    "moving_avg": lambda s, h: _moving_average(s),
    "seasonal": lambda s, h: _seasonal_naive(s),
    "double_exp": lambda s, h: _double_exp_smoothing(s),
}


class AdaptiveForecaster:
    """Ensemble forecaster that learns which model to trust per product."""

    def __init__(self, learning_rate: float = 0.1):
        self.learning_rate = learning_rate
        # product_name -> {model_name -> ModelWeight}
        self._weights: Dict[str, Dict[str, ModelWeight]] = {}

    def _ensure_product(self, product: str) -> None:
        if product not in self._weights:
            self._weights[product] = {
                name: ModelWeight(name=name, weight=1.0 / len(MODELS))
                for name in MODELS
            }

    def predict(self, product: str, series: List[float], horizon: int = 1) -> Tuple[float, Dict[str, float]]:
        """Return weighted ensemble prediction and per-model predictions."""
        self._ensure_product(product)
        weights = self._weights[product]

        predictions: Dict[str, float] = {}
        total_weight = sum(w.weight for w in weights.values())

        ensemble = 0.0
        for name, model_fn in MODELS.items():
            pred = model_fn(series, horizon)
            predictions[name] = pred
            norm_w = weights[name].weight / max(total_weight, 1e-9)
            ensemble += norm_w * pred

        return max(0.0, ensemble), predictions

    def update(self, product: str, actual: float, series: List[float], horizon: int = 1) -> None:
        """After observing actual demand, update model weights."""
        self._ensure_product(product)
        weights = self._weights[product]

        errors: Dict[str, float] = {}
        for name, model_fn in MODELS.items():
            pred = model_fn(series, horizon)
            error = abs(pred - actual)
            errors[name] = error
            weights[name].total_error += error
            weights[name].predictions += 1

        # Softmax-style reweighting: lower error → higher weight
        max_err = max(errors.values()) if errors else 1.0
        inv_errors = {n: max(max_err - e, 0.01) for n, e in errors.items()}
        total = sum(inv_errors.values())
        for name in weights:
            new_w = inv_errors[name] / total
            weights[name].weight = (
                (1 - self.learning_rate) * weights[name].weight
                + self.learning_rate * new_w
            )

    def get_best_model(self, product: str) -> Optional[str]:
        """Return the currently highest-weighted model for a product."""
        self._ensure_product(product)
        weights = self._weights[product]
        return max(weights, key=lambda n: weights[n].weight)

    def get_weights(self, product: str) -> Dict[str, float]:
        self._ensure_product(product)
        return {n: round(w.weight, 4) for n, w in self._weights[product].items()}

    def state_dict(self) -> dict:
        return {
            prod: {
                name: {"weight": w.weight, "total_error": w.total_error, "predictions": w.predictions}
                for name, w in models.items()
            }
            for prod, models in self._weights.items()
        }

    def load_state(self, state: dict) -> None:
        for prod, models in state.items():
            self._weights[prod] = {}
            for name, info in models.items():
                self._weights[prod][name] = ModelWeight(
                    name=name,
                    weight=info["weight"],
                    total_error=info["total_error"],
                    predictions=info["predictions"],
                )
