import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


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


def load_input(path: Path) -> Tuple[List[ProductSpec], Dict[str, float], List[Dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))

    products = [
        ProductSpec(
            name=item["name"],
            unit_price=float(item["unit_price"]),
            unit_cost=float(item["unit_cost"]),
            max_production=int(item["max_production"]),
            labor_hours=float(item["labor_hours"]),
            machine_hours=float(item["machine_hours"]),
            material_units=float(item["material_units"]),
        )
        for item in payload.get("products", [])
    ]

    resources = {
        "labor_hours": float(payload.get("resources", {}).get("labor_hours", 0.0)),
        "machine_hours": float(payload.get("resources", {}).get("machine_hours", 0.0)),
        "material_units": float(payload.get("resources", {}).get("material_units", 0.0)),
    }
    history = payload.get("history", [])
    return products, resources, history


def fit_linear_trend(points: List[float]) -> Tuple[float, float]:
    if not points:
        return 0.0, 0.0
    if len(points) == 1:
        return float(points[0]), 0.0

    n = len(points)
    xs = list(range(1, n + 1))
    x_mean = sum(xs) / n
    y_mean = sum(points) / n

    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, points))
    denominator = sum((x - x_mean) ** 2 for x in xs)

    slope = numerator / denominator if denominator else 0.0
    intercept = y_mean - slope * x_mean
    return intercept, slope


def forecast_demand(products: List[ProductSpec], history: List[Dict], horizon: int = 1) -> Dict[str, int]:
    demand_by_product: Dict[str, List[float]] = {p.name: [] for p in products}

    for row in sorted(history, key=lambda item: item.get("period", 0)):
        demand = row.get("demand", {})
        for product in products:
            demand_by_product[product.name].append(float(demand.get(product.name, 0.0)))

    forecast: Dict[str, int] = {}
    for product in products:
        series = demand_by_product.get(product.name, [])
        intercept, slope = fit_linear_trend(series)
        next_x = len(series) + max(horizon, 1)
        predicted = intercept + slope * next_x
        bounded = max(0, min(product.max_production, int(round(predicted))))
        forecast[product.name] = bounded

    return forecast


def product_priority_score(product: ProductSpec, resources: Dict[str, float]) -> float:
    if product.unit_margin <= 0:
        return -1e9

    labor_term = product.labor_hours / max(resources["labor_hours"], 1e-9)
    machine_term = product.machine_hours / max(resources["machine_hours"], 1e-9)
    material_term = product.material_units / max(resources["material_units"], 1e-9)
    bottleneck_impact = labor_term + machine_term + material_term

    return product.unit_margin / max(bottleneck_impact, 1e-9)


def plan_production(
    products: List[ProductSpec],
    forecast: Dict[str, int],
    resources: Dict[str, float],
) -> Dict:
    remaining = dict(resources)
    plan: Dict[str, int] = {p.name: 0 for p in products}

    ordered_products = sorted(
        products,
        key=lambda product: product_priority_score(product, resources),
        reverse=True,
    )

    for product in ordered_products:
        demand_cap = max(0, forecast.get(product.name, 0))
        if demand_cap == 0:
            continue

        max_by_labor = int(remaining["labor_hours"] // product.labor_hours) if product.labor_hours > 0 else demand_cap
        max_by_machine = int(remaining["machine_hours"] // product.machine_hours) if product.machine_hours > 0 else demand_cap
        max_by_material = int(remaining["material_units"] // product.material_units) if product.material_units > 0 else demand_cap

        feasible_units = max(0, min(demand_cap, product.max_production, max_by_labor, max_by_machine, max_by_material))

        plan[product.name] = feasible_units
        remaining["labor_hours"] -= feasible_units * product.labor_hours
        remaining["machine_hours"] -= feasible_units * product.machine_hours
        remaining["material_units"] -= feasible_units * product.material_units

    economics = []
    total_revenue = 0.0
    total_cost = 0.0

    for product in products:
        qty = plan[product.name]
        revenue = qty * product.unit_price
        cost = qty * product.unit_cost
        margin = revenue - cost
        total_revenue += revenue
        total_cost += cost
        economics.append(
            {
                "product": product.name,
                "quantity": qty,
                "revenue": round(revenue, 2),
                "cost": round(cost, 2),
                "margin": round(margin, 2),
            }
        )

    return {
        "forecast": forecast,
        "production_plan": plan,
        "economics": economics,
        "totals": {
            "revenue": round(total_revenue, 2),
            "cost": round(total_cost, 2),
            "profit": round(total_revenue - total_cost, 2),
        },
        "remaining_resources": {k: round(v, 3) for k, v in remaining.items()},
    }


def print_result(result: Dict) -> None:
    print("\n=== Demand Forecast (next period) ===")
    for name, value in result["forecast"].items():
        print(f"- {name}: {value} units")

    print("\n=== Production Plan ===")
    for name, qty in result["production_plan"].items():
        print(f"- {name}: produce {qty} units")

    print("\n=== Economics ===")
    for row in result["economics"]:
        print(
            f"- {row['product']}: qty={row['quantity']} | "
            f"revenue={row['revenue']} | cost={row['cost']} | margin={row['margin']}"
        )

    totals = result["totals"]
    print(
        "\n=== Totals ===\n"
        f"Revenue: {totals['revenue']}\n"
        f"Cost: {totals['cost']}\n"
        f"Profit: {totals['profit']}"
    )

    print("\n=== Remaining Resources ===")
    for name, value in result["remaining_resources"].items():
        print(f"- {name}: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI manufacturing planner MVP")
    parser.add_argument("--input", required=True, help="Path to factory JSON")
    parser.add_argument("--output", required=False, help="Optional output JSON file")
    parser.add_argument("--horizon", type=int, default=1, help="Forecast horizon in periods")
    args = parser.parse_args()

    products, resources, history = load_input(Path(args.input))
    if not products:
        raise ValueError("No products found in input JSON.")

    forecast = forecast_demand(products, history, horizon=args.horizon)
    result = plan_production(products, forecast, resources)
    print_result(result)

    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved result to: {args.output}")


if __name__ == "__main__":
    main()