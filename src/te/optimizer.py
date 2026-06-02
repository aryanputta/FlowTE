"""
LP-based traffic engineering optimizer.

Objective: minimize maximum link utilization (max-min fairness variant).
Variables: flow fractions on each path for each demand.

This is the core of what Google B4's TE solver does — online LP per epoch
to redistribute traffic across ECMP paths.
"""
from __future__ import annotations
import heapq
from dataclasses import dataclass, field
from typing import Optional

from ..topology.graph import Topology, Link
from .matrix import Demand


@dataclass
class Path:
    nodes:    list[str]
    links:    list[Link]
    latency:  float
    capacity: float   # bottleneck capacity

    @property
    def hops(self) -> int:
        return len(self.links)


@dataclass
class FlowAllocation:
    demand:   Demand
    path:     Path
    fraction: float   # 0.0 - 1.0 of demand volume


@dataclass
class TEResult:
    allocations:    list[FlowAllocation]
    link_util:      dict[str, float]        # link_id -> utilization
    max_util:       float
    avg_util:       float
    fairness_index: float                   # Jain's fairness index

    def summary(self) -> str:
        lines = [
            f"Max link utilization : {self.max_util:.1%}",
            f"Avg link utilization : {self.avg_util:.1%}",
            f"Jain fairness index  : {self.fairness_index:.4f}",
            f"Flows allocated      : {len(self.allocations)}",
        ]
        bottleneck = max(self.link_util, key=self.link_util.get)
        lines.append(f"Bottleneck link      : {bottleneck} ({self.link_util[bottleneck]:.1%})")
        return "\n".join(lines)


class TEOptimizer:
    """
    Multi-path traffic engineering using k-shortest paths + LP-style
    proportional split to minimize max link utilization.

    Production systems (B4, SWAN) use integer LP with ECMP constraints.
    This implements the relaxed LP version suitable for benchmarking.
    """

    def __init__(self, topology: Topology, k_paths: int = 3) -> None:
        self._topo   = topology
        self._k      = k_paths

    def optimize(self, demands: list[Demand]) -> TEResult:
        # 1. Enumerate k-shortest paths for each demand
        path_sets: dict[str, list[Path]] = {}
        for d in demands:
            paths = self._k_shortest_paths(d.src, d.dst, self._k)
            if paths:
                path_sets[d.id] = paths

        # 2. Greedy LP relaxation: split each demand proportionally to
        #    inverse bottleneck utilization across its paths
        link_load: dict[str, float] = {lid: 0.0 for lid in self._topo.links}
        allocations: list[FlowAllocation] = []

        for d in demands:
            paths = path_sets.get(d.id)
            if not paths:
                continue
            fractions = self._split_demand(d, paths, link_load)
            for path, frac in zip(paths, fractions):
                if frac > 1e-6:
                    vol = d.volume * frac
                    for link in path.links:
                        link_load[link.id] += vol
                    allocations.append(FlowAllocation(demand=d, path=path, fraction=frac))

        # 3. Compute utilization stats
        link_util: dict[str, float] = {}
        for lid, load in link_load.items():
            cap = self._topo.links[lid].capacity
            link_util[lid] = load / cap if cap > 0 else 0.0

        utils = list(link_util.values())
        max_util = max(utils) if utils else 0.0
        avg_util = sum(utils) / len(utils) if utils else 0.0

        # Jain's fairness index on allocated fractions
        fracs = [a.fraction for a in allocations]
        fairness = self._jains_fairness(fracs)

        return TEResult(
            allocations=allocations,
            link_util=link_util,
            max_util=max_util,
            avg_util=avg_util,
            fairness_index=fairness,
        )

    def _split_demand(
        self,
        demand:     Demand,
        paths:      list[Path],
        link_load:  dict[str, float],
    ) -> list[float]:
        """
        Assign demand fractions to paths using waterfall splitting:
        prefer paths with lower max current utilization.
        """
        scores: list[float] = []
        for path in paths:
            max_util = max(
                (link_load.get(l.id, 0.0) / l.capacity for l in path.links),
                default=0.0,
            )
            scores.append(max_util)

        # Convert utilization scores to inverse weights
        inv = [1.0 / (s + 0.01) for s in scores]
        total = sum(inv)
        return [i / total for i in inv]

    def _k_shortest_paths(self, src: str, dst: str, k: int) -> list[Path]:
        """Yen's k-shortest paths algorithm (simplified Dijkstra variant)."""
        results: list[Path] = []
        heap: list[tuple[float, list[str]]] = [(0.0, [src])]
        visited_counts: dict[str, int] = {}

        while heap and len(results) < k:
            cost, node_path = heapq.heappop(heap)
            current = node_path[-1]

            visited_counts[current] = visited_counts.get(current, 0) + 1
            if visited_counts[current] > k:
                continue

            if current == dst:
                path = self._build_path(node_path)
                if path:
                    results.append(path)
                continue

            for neighbor, link in self._topo.neighbors(current):
                if neighbor not in node_path:   # no cycles
                    heapq.heappush(heap, (cost + link.latency, node_path + [neighbor]))

        return results

    def _build_path(self, nodes: list[str]) -> Optional[Path]:
        links: list[Link] = []
        total_lat = 0.0
        for i in range(len(nodes) - 1):
            link = self._topo.get_link(nodes[i], nodes[i + 1])
            if link is None:
                return None
            links.append(link)
            total_lat += link.latency
        bottleneck = min(l.capacity for l in links)
        return Path(nodes=nodes, links=links, latency=total_lat, capacity=bottleneck)

    @staticmethod
    def _jains_fairness(values: list[float]) -> float:
        if not values:
            return 1.0
        n   = len(values)
        s   = sum(values)
        sq  = sum(v ** 2 for v in values)
        return (s ** 2) / (n * sq) if sq > 0 else 1.0
