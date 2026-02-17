"""Process Discovery Engine.

Given a new product specification, infers a plausible manufacturing process
by searching the knowledge graph for similar materials and known processes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ai.knowledge_graph import KnowledgeGraph, Process, ProductKnowledge


@dataclass
class ManufacturingStep:
    order: int
    process_name: str
    description: str
    input_materials: List[str]
    output: str
    estimated_hours: float
    confidence: float  # 0-1, how sure we are this step is correct


@dataclass
class DiscoveredProcess:
    product_name: str
    steps: List[ManufacturingStep]
    overall_confidence: float
    source_products: List[str]  # known products used as reference
    notes: List[str] = field(default_factory=list)


class ProcessDiscovery:
    """Discovers manufacturing processes for new/unknown products."""

    def __init__(self, knowledge: KnowledgeGraph) -> None:
        self.knowledge = knowledge

    def discover(
        self,
        product_name: str,
        materials: Optional[List[str]] = None,
        tags: Optional[set] = None,
        domain: Optional[str] = None,
    ) -> DiscoveredProcess:
        """Infer a manufacturing process for a product we haven't made before."""

        materials = materials or []
        tags = tags or set()

        # Step 1: Find similar known products
        similar = self._find_similar_products(product_name, materials, tags, domain)

        if not similar:
            return self._fallback_discovery(product_name, materials)

        # Step 2: Aggregate processes from similar products
        process_votes: Dict[str, float] = {}
        source_names = []
        for prod_name, similarity in similar:
            source_names.append(prod_name)
            prod = self.knowledge.products[prod_name]
            for proc_name in prod.processes:
                process_votes[proc_name] = process_votes.get(proc_name, 0) + similarity

        # Step 3: Rank and select processes
        ranked = sorted(process_votes.items(), key=lambda x: x[1], reverse=True)

        # Step 4: Build step sequence
        steps = []
        total_conf = 0.0
        for i, (proc_name, vote_score) in enumerate(ranked):
            proc = self.knowledge.processes.get(proc_name)
            if not proc:
                continue
            confidence = min(1.0, vote_score / max(len(similar), 1))
            step = ManufacturingStep(
                order=i + 1,
                process_name=proc_name,
                description=proc.description,
                input_materials=proc.input_materials,
                output=proc.output_material or product_name,
                estimated_hours=proc.cycle_time_hours,
                confidence=confidence,
            )
            steps.append(step)
            total_conf += confidence

        overall = total_conf / max(len(steps), 1)

        # Step 5: Add material-based process suggestions
        notes = []
        for mat_name in materials:
            if mat_name in self.knowledge.materials:
                related = self.knowledge.find_processes_for_material(mat_name)
                new_procs = [p for p in related if p not in process_votes]
                if new_procs:
                    notes.append(f"Material '{mat_name}' also used in: {', '.join(new_procs)}")

        return DiscoveredProcess(
            product_name=product_name,
            steps=steps,
            overall_confidence=round(overall, 3),
            source_products=source_names,
            notes=notes,
        )

    def _find_similar_products(
        self,
        product_name: str,
        materials: List[str],
        tags: set,
        domain: Optional[str],
    ) -> List[Tuple[str, float]]:
        """Find products similar to the query based on materials, tags, domain."""
        scores: Dict[str, float] = {}

        for name, prod in self.knowledge.products.items():
            if name == product_name:
                continue
            score = 0.0

            # Material overlap
            shared_mats = set(materials) & set(prod.materials)
            if materials:
                score += 0.4 * len(shared_mats) / len(materials)

            # Tag overlap
            if tags and prod.tags:
                score += 0.3 * len(tags & prod.tags) / max(len(tags | prod.tags), 1)

            # Domain match
            if domain and prod.domain == domain:
                score += 0.3

            if score > 0.05:
                scores[name] = score

        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:5]

    def _fallback_discovery(self, product_name: str, materials: List[str]) -> DiscoveredProcess:
        """When no similar products found, suggest generic process from materials."""
        steps = []
        for i, mat_name in enumerate(materials):
            procs = self.knowledge.find_processes_for_material(mat_name)
            if procs:
                proc = self.knowledge.processes.get(procs[0])
                if proc:
                    steps.append(ManufacturingStep(
                        order=i + 1,
                        process_name=proc.name,
                        description=proc.description,
                        input_materials=proc.input_materials,
                        output=product_name,
                        estimated_hours=proc.cycle_time_hours,
                        confidence=0.2,
                    ))

        if not steps:
            steps.append(ManufacturingStep(
                order=1,
                process_name="generic_assembly",
                description="Generic assembly process (no prior knowledge available)",
                input_materials=materials,
                output=product_name,
                estimated_hours=2.0,
                confidence=0.1,
            ))

        return DiscoveredProcess(
            product_name=product_name,
            steps=steps,
            overall_confidence=0.15,
            source_products=[],
            notes=["Low confidence: no similar products found in knowledge base."],
        )
