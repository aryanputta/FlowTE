"""Traffic matrix estimation via gravity model and flow-level sampling."""
from __future__ import annotations
import random
from dataclasses import dataclass


@dataclass
class Demand:
    src:      str
    dst:      str
    volume:   float   # Gbps

    @property
    def id(self) -> str:
        return f"{self.src}:{self.dst}"


def gravity_model(nodes: list[str], total_traffic: float, seed: int = 42) -> list[Demand]:
    """
    Estimate traffic matrix using gravity model.
    Each node gets a random 'weight' proportional to its traffic volume.
    Demand(i->j) = weight_i * weight_j / sum(all weights^2) * total_traffic
    """
    rng = random.Random(seed)
    weights = {n: rng.uniform(0.5, 2.0) for n in nodes}
    total_w2 = sum(w ** 2 for w in weights.values())

    demands: list[Demand] = []
    for src in nodes:
        for dst in nodes:
            if src == dst:
                continue
            vol = (weights[src] * weights[dst] / total_w2) * total_traffic
            demands.append(Demand(src=src, dst=dst, volume=round(vol, 3)))
    return demands


def perturb_matrix(demands: list[Demand], noise: float = 0.1, seed: int = 0) -> list[Demand]:
    """Add noise to simulate measurement uncertainty."""
    rng = random.Random(seed)
    return [
        Demand(src=d.src, dst=d.dst,
               volume=max(0.0, d.volume * (1 + rng.uniform(-noise, noise))))
        for d in demands
    ]
