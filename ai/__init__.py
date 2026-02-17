"""Manufacturing AI — unified system that learns to manufacture everything.

Combines adaptive forecasting, knowledge graph, process discovery,
learning engine, and self-improving optimizer into a single AI agent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ai.forecasting import AdaptiveForecaster
from ai.knowledge_graph import (
    KnowledgeGraph,
    Material,
    Process,
    ProductKnowledge,
)
from ai.learning_engine import Experience, LearningEngine
from ai.optimizer import ProductSpec, SmartOptimizer
from ai.process_discovery import ProcessDiscovery


# ---- Built-in manufacturing knowledge ----

_BUILTIN_MATERIALS = [
    Material("steel", "metal", {"hardness": 7.5, "density": 7.8, "cost_per_kg": 1.2}),
    Material("aluminum", "metal", {"hardness": 3.0, "density": 2.7, "cost_per_kg": 2.5}),
    Material("copper", "metal", {"hardness": 3.5, "density": 8.9, "cost_per_kg": 8.0}),
    Material("plastic_abs", "plastic", {"hardness": 2.0, "density": 1.1, "cost_per_kg": 1.8}),
    Material("polycarbonate", "plastic", {"hardness": 2.5, "density": 1.2, "cost_per_kg": 3.0}),
    Material("oak_wood", "wood", {"hardness": 4.0, "density": 0.7, "cost_per_kg": 3.5}),
    Material("pine_wood", "wood", {"hardness": 2.5, "density": 0.5, "cost_per_kg": 1.5}),
    Material("plywood", "wood", {"hardness": 3.0, "density": 0.6, "cost_per_kg": 2.0}),
    Material("cotton_fabric", "textile", {"density": 0.5, "cost_per_kg": 4.0}),
    Material("polyester_fabric", "textile", {"density": 0.4, "cost_per_kg": 2.5}),
    Material("leather", "textile", {"density": 0.9, "cost_per_kg": 15.0}),
    Material("silicon_wafer", "electronic", {"density": 2.3, "cost_per_kg": 50.0}),
    Material("pcb_board", "electronic", {"density": 1.8, "cost_per_kg": 12.0}),
    Material("glass", "ceramic", {"hardness": 5.5, "density": 2.5, "cost_per_kg": 1.0}),
    Material("rubber", "polymer", {"hardness": 1.5, "density": 1.1, "cost_per_kg": 2.0}),
    Material("flour", "food", {"density": 0.6, "cost_per_kg": 0.5}),
    Material("sugar", "food", {"density": 1.55, "cost_per_kg": 0.8}),
    Material("cocoa", "food", {"density": 0.5, "cost_per_kg": 6.0}),
]

_BUILTIN_PROCESSES = [
    Process("cnc_milling", "CNC milling of metal or plastic parts",
            ["steel", "aluminum"], "machined_part", ["cnc_machine"], 6.0, 0.5, {"subtractive", "precision", "metal"}),
    Process("injection_molding", "Injection molding of plastic parts",
            ["plastic_abs", "polycarbonate"], "molded_part", ["injection_molder"], 4.0, 0.1, {"forming", "plastic", "mass_production"}),
    Process("smt_assembly", "Surface-mount PCB assembly",
            ["pcb_board", "silicon_wafer"], "assembled_pcb", ["pick_and_place", "reflow_oven"], 7.0, 0.3, {"electronic", "assembly", "precision"}),
    Process("woodworking", "Cutting, shaping, joining wood",
            ["oak_wood", "pine_wood", "plywood"], "wood_component", ["table_saw", "router", "drill_press"], 5.0, 1.5, {"subtractive", "wood", "furniture"}),
    Process("welding", "Metal welding and joining",
            ["steel", "aluminum"], "welded_assembly", ["welder"], 6.0, 0.8, {"joining", "metal", "structural"}),
    Process("sewing", "Textile cutting and sewing",
            ["cotton_fabric", "polyester_fabric", "leather"], "sewn_product", ["sewing_machine", "cutting_table"], 4.0, 0.6, {"textile", "assembly", "apparel"}),
    Process("painting", "Surface painting and coating",
            [], "painted_surface", ["spray_booth"], 3.0, 0.3, {"finishing", "surface"}),
    Process("baking", "Industrial baking process",
            ["flour", "sugar"], "baked_product", ["industrial_oven"], 3.0, 0.5, {"food", "thermal"}),
    Process("tempering", "Chocolate tempering",
            ["cocoa", "sugar"], "tempered_chocolate", ["tempering_machine"], 5.0, 0.4, {"food", "thermal", "precision"}),
    Process("die_casting", "Metal die casting",
            ["aluminum"], "cast_part", ["die_cast_machine"], 5.0, 0.2, {"forming", "metal", "mass_production"}),
    Process("laser_cutting", "Laser cutting of sheets",
            ["steel", "aluminum", "plywood"], "cut_part", ["laser_cutter"], 5.0, 0.15, {"subtractive", "precision", "sheet"}),
    Process("3d_printing", "Additive manufacturing",
            ["plastic_abs", "polycarbonate"], "printed_part", ["3d_printer"], 4.0, 2.0, {"additive", "prototyping", "plastic"}),
    Process("glass_forming", "Glass blowing and forming",
            ["glass"], "glass_product", ["glass_furnace"], 7.0, 1.0, {"forming", "thermal", "glass"}),
    Process("rubber_vulcanizing", "Rubber vulcanization",
            ["rubber"], "vulcanized_rubber", ["vulcanizer"], 5.0, 0.5, {"thermal", "polymer", "forming"}),
    Process("quality_inspection", "Automated quality inspection",
            [], "", ["vision_system"], 2.0, 0.05, {"quality", "inspection"}),
    Process("packaging", "Product packaging",
            [], "packaged_product", ["packaging_line"], 2.0, 0.1, {"finishing", "packaging"}),
]

_BUILTIN_PRODUCTS = [
    ProductKnowledge("smartphone_case", "electronics",
                     ["injection_molding", "painting", "quality_inspection", "packaging"],
                     ["polycarbonate"], 3.0, {"plastic", "consumer", "mass_production"}),
    ProductKnowledge("circuit_board", "electronics",
                     ["smt_assembly", "quality_inspection", "packaging"],
                     ["pcb_board", "silicon_wafer"], 7.0, {"electronic", "precision"}),
    ProductKnowledge("wooden_chair", "furniture",
                     ["woodworking", "painting", "quality_inspection", "packaging"],
                     ["oak_wood"], 4.0, {"wood", "furniture", "consumer"}),
    ProductKnowledge("wooden_table", "furniture",
                     ["woodworking", "painting", "quality_inspection", "packaging"],
                     ["oak_wood", "plywood"], 5.0, {"wood", "furniture", "consumer"}),
    ProductKnowledge("t_shirt", "apparel",
                     ["sewing", "quality_inspection", "packaging"],
                     ["cotton_fabric"], 2.0, {"textile", "apparel", "consumer", "mass_production"}),
    ProductKnowledge("leather_bag", "apparel",
                     ["sewing", "quality_inspection", "packaging"],
                     ["leather"], 5.0, {"textile", "apparel", "consumer"}),
    ProductKnowledge("auto_bracket", "automotive",
                     ["die_casting", "cnc_milling", "quality_inspection", "packaging"],
                     ["aluminum"], 6.0, {"metal", "automotive", "precision"}),
    ProductKnowledge("steel_frame", "construction",
                     ["laser_cutting", "welding", "painting", "quality_inspection"],
                     ["steel"], 5.0, {"metal", "structural", "construction"}),
    ProductKnowledge("chocolate_bar", "food",
                     ["tempering", "baking", "quality_inspection", "packaging"],
                     ["cocoa", "sugar"], 3.0, {"food", "consumer", "mass_production"}),
    ProductKnowledge("glass_bottle", "packaging",
                     ["glass_forming", "quality_inspection", "packaging"],
                     ["glass"], 4.0, {"glass", "consumer", "mass_production"}),
    ProductKnowledge("rubber_seal", "automotive",
                     ["rubber_vulcanizing", "quality_inspection", "packaging"],
                     ["rubber"], 3.0, {"polymer", "automotive", "precision"}),
    ProductKnowledge("prototype_part", "engineering",
                     ["3d_printing", "quality_inspection"],
                     ["plastic_abs"], 2.0, {"additive", "prototyping"}),
]


class ManufacturingAI:
    """AI that learns to manufacture everything.

    Combines:
    - Adaptive ensemble forecasting (learns best model per product)
    - Manufacturing knowledge graph (materials, processes, techniques)
    - Process discovery (infers how to make new products)
    - Self-improving optimizer (learns from production outcomes)
    """

    def __init__(self, knowledge_base_path: Optional[str] = None) -> None:
        self.forecaster = AdaptiveForecaster()
        self.knowledge = KnowledgeGraph()
        self.learner = LearningEngine()
        self.optimizer = SmartOptimizer(self.learner)
        self.discovery = ProcessDiscovery(self.knowledge)

        # Load built-in knowledge
        self._load_builtin_knowledge()

        # Load persisted state if available
        if knowledge_base_path:
            self._kb_path = Path(knowledge_base_path)
            if self._kb_path.exists():
                self._load_knowledge_base()
        else:
            self._kb_path = None

    def _load_builtin_knowledge(self) -> None:
        for m in _BUILTIN_MATERIALS:
            self.knowledge.add_material(m)
        for p in _BUILTIN_PROCESSES:
            self.knowledge.add_process(p)
        for pk in _BUILTIN_PRODUCTS:
            self.knowledge.add_product(pk)

    # ---- Core API ----

    def forecast(
        self,
        products: List[Dict],
        history: List[Dict],
        horizon: int = 1,
    ) -> Dict[str, int]:
        """Adaptive forecast: learns which model works best per product."""
        demand_by_product: Dict[str, List[float]] = {}
        product_names = [p["name"] for p in products]
        max_prod = {p["name"]: p.get("max_production", 9999) for p in products}

        for name in product_names:
            demand_by_product[name] = []

        for row in sorted(history, key=lambda r: r.get("period", 0)):
            demand = row.get("demand", {})
            for name in product_names:
                demand_by_product[name].append(float(demand.get(name, 0)))

        # Train the forecaster on historical data (leave-one-out style)
        for name in product_names:
            series = demand_by_product[name]
            for i in range(2, len(series)):
                train = series[:i]
                actual = series[i]
                self.forecaster.update(name, actual, train, horizon=1)

        # Produce final forecast
        forecast: Dict[str, int] = {}
        for name in product_names:
            series = demand_by_product[name]
            pred, _ = self.forecaster.predict(name, series, horizon)
            bounded = max(0, min(max_prod[name], int(round(pred))))
            forecast[name] = bounded

        return forecast

    def plan(
        self,
        products: List[Dict],
        forecast: Dict[str, int],
        resources: Dict[str, float],
        history: Optional[List[Dict]] = None,
    ) -> Dict:
        """Produce an optimized production plan with learning adjustments."""
        specs = [
            ProductSpec(
                name=p["name"],
                unit_price=float(p["unit_price"]),
                unit_cost=float(p["unit_cost"]),
                max_production=int(p["max_production"]),
                labor_hours=float(p["labor_hours"]),
                machine_hours=float(p["machine_hours"]),
                material_units=float(p["material_units"]),
            )
            for p in products
        ]

        # Get recent actuals if history available
        recent_actuals = None
        if history and len(history) >= 1:
            last = sorted(history, key=lambda r: r.get("period", 0))[-1]
            recent_actuals = {k: int(v) for k, v in last.get("demand", {}).items()}

        return self.optimizer.optimize(specs, forecast, resources, recent_actuals)

    def discover_process(
        self,
        product_name: str,
        materials: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        domain: Optional[str] = None,
    ) -> Dict:
        """Discover how to manufacture a new product."""
        # Register minimal product knowledge for similarity search
        tag_set = set(tags) if tags else set()
        self.knowledge.add_product(ProductKnowledge(
            name=product_name,
            domain=domain or "unknown",
            materials=materials or [],
            tags=tag_set,
        ))

        result = self.discovery.discover(product_name, materials, tag_set, domain)

        return {
            "product": result.product_name,
            "confidence": result.overall_confidence,
            "source_products": result.source_products,
            "steps": [
                {
                    "order": s.order,
                    "process": s.process_name,
                    "description": s.description,
                    "inputs": s.input_materials,
                    "output": s.output,
                    "hours": s.estimated_hours,
                    "confidence": round(s.confidence, 3),
                }
                for s in result.steps
            ],
            "notes": result.notes,
        }

    def learn_from_outcome(
        self,
        period: int,
        planned: Dict[str, int],
        actual_demand: Dict[str, int],
        actual_produced: Dict[str, int],
        revenue: float,
        cost: float,
    ) -> Dict:
        """Feed actual production results back to the AI to improve future plans."""
        profit = revenue - cost

        waste = sum(
            max(0, actual_produced.get(p, 0) - actual_demand.get(p, 0))
            for p in planned
        ) * (cost / max(sum(actual_produced.values()), 1))

        stockout = sum(
            max(0, actual_demand.get(p, 0) - actual_produced.get(p, 0))
            for p in planned
        ) * (revenue / max(sum(actual_demand.values()), 1))

        exp = Experience(
            period=period,
            planned=planned,
            actual_demand=actual_demand,
            actual_produced=actual_produced,
            revenue=revenue,
            cost=cost,
            profit=profit,
            waste=waste,
            stockout=stockout,
        )

        reward = self.learner.record(exp)

        return {
            "reward": round(reward, 4),
            "avg_reward": round(self.learner.avg_reward, 4),
            "trend": self.learner.recent_trend(),
            "adapted_params": {
                "safety_factor": round(self.learner.state.safety_factor, 4),
                "demand_trust": round(self.learner.state.demand_trust, 4),
                "utilization_target": round(self.learner.state.utilization_target, 4),
            },
        }

    def knowledge_summary(self) -> Dict:
        """Return a summary of what the AI currently knows."""
        return {
            "materials_known": len(self.knowledge.materials),
            "processes_known": len(self.knowledge.processes),
            "products_known": len(self.knowledge.products),
            "domains": list(set(p.domain for p in self.knowledge.products.values())),
            "forecasting_models": list(self.forecaster._weights.keys()) or ["(none yet — will learn on first run)"],
            "learning_episodes": self.learner._episode_count,
            "avg_reward": round(self.learner.avg_reward, 4),
            "trend": self.learner.recent_trend(),
        }

    # ---- Persistence ----

    def save(self, path: Optional[str] = None) -> None:
        target = Path(path) if path else self._kb_path
        if not target:
            return
        state = {
            "forecaster": self.forecaster.state_dict(),
            "knowledge": self.knowledge.state_dict(),
            "learner": self.learner.state_dict(),
        }
        target.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def _load_knowledge_base(self) -> None:
        if not self._kb_path or not self._kb_path.exists():
            return
        data = json.loads(self._kb_path.read_text(encoding="utf-8"))
        if "forecaster" in data:
            self.forecaster.load_state(data["forecaster"])
        if "knowledge" in data:
            self.knowledge.load_state(data["knowledge"])
        if "learner" in data:
            self.learner.load_state(data["learner"])
