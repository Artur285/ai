"""Manufacturing Knowledge Graph.

Stores relationships between materials, processes, techniques, and products.
Enables cross-domain knowledge transfer: if you know how to make a wooden chair,
you have partial knowledge of how to make a wooden table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class Material:
    name: str
    category: str  # e.g. "metal", "wood", "plastic", "textile", "electronic"
    properties: Dict[str, float] = field(default_factory=dict)
    # e.g. {"hardness": 7.0, "density": 2.7, "cost_per_kg": 5.0}


@dataclass
class Process:
    name: str
    description: str
    input_materials: List[str] = field(default_factory=list)
    output_material: str = ""
    required_equipment: List[str] = field(default_factory=list)
    labor_skill_level: float = 1.0  # 1-10
    cycle_time_hours: float = 1.0
    tags: Set[str] = field(default_factory=set)


@dataclass
class ProductKnowledge:
    name: str
    domain: str  # e.g. "electronics", "furniture", "food"
    processes: List[str] = field(default_factory=list)
    materials: List[str] = field(default_factory=list)
    complexity: float = 1.0  # 1-10
    tags: Set[str] = field(default_factory=set)


class KnowledgeGraph:
    """Graph of manufacturing knowledge that grows as the AI encounters new domains."""

    def __init__(self) -> None:
        self.materials: Dict[str, Material] = {}
        self.processes: Dict[str, Process] = {}
        self.products: Dict[str, ProductKnowledge] = {}
        # Edges: maps from one node to related nodes with similarity score
        self._material_links: Dict[str, Dict[str, float]] = {}
        self._process_links: Dict[str, Dict[str, float]] = {}

    # ---- Registration ----

    def add_material(self, material: Material) -> None:
        self.materials[material.name] = material
        self._recompute_material_links(material.name)

    def add_process(self, process: Process) -> None:
        self.processes[process.name] = process
        self._recompute_process_links(process.name)

    def add_product(self, product: ProductKnowledge) -> None:
        self.products[product.name] = product

    # ---- Similarity ----

    def _material_similarity(self, a: Material, b: Material) -> float:
        """Cosine-like similarity between two materials based on shared properties."""
        if a.category == b.category:
            base = 0.5
        else:
            base = 0.0

        shared_keys = set(a.properties) & set(b.properties)
        if not shared_keys:
            return base

        dot = sum(a.properties[k] * b.properties[k] for k in shared_keys)
        norm_a = math.sqrt(sum(v ** 2 for v in a.properties.values())) or 1e-9
        norm_b = math.sqrt(sum(v ** 2 for v in b.properties.values())) or 1e-9
        cos_sim = dot / (norm_a * norm_b)
        return min(1.0, base + 0.5 * max(0, cos_sim))

    def _process_similarity(self, a: Process, b: Process) -> float:
        """Similarity between processes based on shared tags and equipment."""
        if not a.tags and not b.tags:
            return 0.0
        tag_overlap = len(a.tags & b.tags) / max(len(a.tags | b.tags), 1)
        equip_a = set(a.required_equipment)
        equip_b = set(b.required_equipment)
        equip_overlap = len(equip_a & equip_b) / max(len(equip_a | equip_b), 1) if equip_a or equip_b else 0.0
        return 0.6 * tag_overlap + 0.4 * equip_overlap

    def _recompute_material_links(self, name: str) -> None:
        mat = self.materials[name]
        self._material_links.setdefault(name, {})
        for other_name, other_mat in self.materials.items():
            if other_name == name:
                continue
            sim = self._material_similarity(mat, other_mat)
            if sim > 0.1:
                self._material_links[name][other_name] = sim
                self._material_links.setdefault(other_name, {})[name] = sim

    def _recompute_process_links(self, name: str) -> None:
        proc = self.processes[name]
        self._process_links.setdefault(name, {})
        for other_name, other_proc in self.processes.items():
            if other_name == name:
                continue
            sim = self._process_similarity(proc, other_proc)
            if sim > 0.1:
                self._process_links[name][other_name] = sim
                self._process_links.setdefault(other_name, {})[name] = sim

    # ---- Queries ----

    def similar_materials(self, name: str, top_k: int = 5) -> List[Tuple[str, float]]:
        links = self._material_links.get(name, {})
        return sorted(links.items(), key=lambda x: x[1], reverse=True)[:top_k]

    def similar_processes(self, name: str, top_k: int = 5) -> List[Tuple[str, float]]:
        links = self._process_links.get(name, {})
        return sorted(links.items(), key=lambda x: x[1], reverse=True)[:top_k]

    def find_processes_for_material(self, material_name: str) -> List[str]:
        return [
            p.name for p in self.processes.values()
            if material_name in p.input_materials or material_name == p.output_material
        ]

    def product_similarity(self, a_name: str, b_name: str) -> float:
        """How similar are two products based on shared processes, materials, tags."""
        a = self.products.get(a_name)
        b = self.products.get(b_name)
        if not a or not b:
            return 0.0

        proc_a, proc_b = set(a.processes), set(b.processes)
        mat_a, mat_b = set(a.materials), set(b.materials)
        tag_a, tag_b = a.tags, b.tags

        proc_sim = len(proc_a & proc_b) / max(len(proc_a | proc_b), 1)
        mat_sim = len(mat_a & mat_b) / max(len(mat_a | mat_b), 1)
        tag_sim = len(tag_a & tag_b) / max(len(tag_a | tag_b), 1) if tag_a or tag_b else 0.0

        return 0.4 * proc_sim + 0.3 * mat_sim + 0.3 * tag_sim

    def transfer_knowledge(self, known_product: str, new_product_name: str) -> Optional[ProductKnowledge]:
        """Create a draft ProductKnowledge for a new product by transferring from a known one."""
        source = self.products.get(known_product)
        if not source:
            return None
        return ProductKnowledge(
            name=new_product_name,
            domain=source.domain,
            processes=list(source.processes),
            materials=list(source.materials),
            complexity=source.complexity,
            tags=set(source.tags),
        )

    def find_most_similar_product(self, product_name: str) -> Optional[Tuple[str, float]]:
        """Find the most similar known product to an unknown one."""
        if product_name not in self.products:
            return None
        best = None
        best_sim = -1.0
        for name in self.products:
            if name == product_name:
                continue
            sim = self.product_similarity(product_name, name)
            if sim > best_sim:
                best_sim = sim
                best = name
        return (best, best_sim) if best else None

    # ---- Serialization ----

    def state_dict(self) -> dict:
        return {
            "materials": {
                n: {"name": m.name, "category": m.category, "properties": m.properties}
                for n, m in self.materials.items()
            },
            "processes": {
                n: {
                    "name": p.name, "description": p.description,
                    "input_materials": p.input_materials, "output_material": p.output_material,
                    "required_equipment": p.required_equipment, "labor_skill_level": p.labor_skill_level,
                    "cycle_time_hours": p.cycle_time_hours, "tags": list(p.tags),
                }
                for n, p in self.processes.items()
            },
            "products": {
                n: {
                    "name": pk.name, "domain": pk.domain, "processes": pk.processes,
                    "materials": pk.materials, "complexity": pk.complexity, "tags": list(pk.tags),
                }
                for n, pk in self.products.items()
            },
        }

    def load_state(self, state: dict) -> None:
        for info in state.get("materials", {}).values():
            self.add_material(Material(name=info["name"], category=info["category"], properties=info.get("properties", {})))
        for info in state.get("processes", {}).values():
            self.add_process(Process(
                name=info["name"], description=info["description"],
                input_materials=info.get("input_materials", []),
                output_material=info.get("output_material", ""),
                required_equipment=info.get("required_equipment", []),
                labor_skill_level=info.get("labor_skill_level", 1.0),
                cycle_time_hours=info.get("cycle_time_hours", 1.0),
                tags=set(info.get("tags", [])),
            ))
        for info in state.get("products", {}).values():
            self.add_product(ProductKnowledge(
                name=info["name"], domain=info["domain"],
                processes=info.get("processes", []),
                materials=info.get("materials", []),
                complexity=info.get("complexity", 1.0),
                tags=set(info.get("tags", [])),
            ))
