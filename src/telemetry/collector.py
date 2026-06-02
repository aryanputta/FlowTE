"""
Simulated gNMI telemetry collector.
In production: streams interface counters from switches via gNMI/gRPC.
Here: generates synthetic counter increments for benchmarking.
"""
from __future__ import annotations
import time
import random
from dataclasses import dataclass
from ..topology.graph import Topology


@dataclass
class LinkCounter:
    link_id:    str
    bytes_in:   int
    bytes_out:  int
    errors:     int
    timestamp:  float


class TelemetryCollector:
    def __init__(self, topology: Topology, seed: int = 0) -> None:
        self._topo  = topology
        self._rng   = random.Random(seed)
        self._state: dict[str, int] = {lid: 0 for lid in topology.links}

    def poll(self, load_fractions: dict[str, float]) -> list[LinkCounter]:
        """
        Simulate one telemetry poll epoch.
        load_fractions: link_id -> current utilization (0-1)
        """
        now     = time.time()
        results = []
        for lid, link in self._topo.links.items():
            util  = load_fractions.get(lid, 0.0)
            rate  = util * link.capacity * 1e9 / 8   # bytes/sec
            delta = int(rate * 1.0 * (1 + self._rng.uniform(-0.02, 0.02)))
            self._state[lid] += delta
            errors = self._rng.randint(0, 2) if util > 0.9 else 0
            results.append(LinkCounter(
                link_id=lid,
                bytes_in=self._state[lid],
                bytes_out=self._state[lid],
                errors=errors,
                timestamp=now,
            ))
        return results

    def congested_links(
        self,
        counters:   list[LinkCounter],
        threshold:  float = 0.8,
    ) -> list[str]:
        """Return link IDs above utilization threshold."""
        congested = []
        for c in counters:
            link = self._topo.links.get(c.link_id)
            if not link:
                continue
            cap_bytes = link.capacity * 1e9 / 8
            # Approximate rate from cumulative counter — needs two polls in prod
            util = (c.bytes_in % int(cap_bytes + 1)) / cap_bytes
            if util > threshold:
                congested.append(c.link_id)
        return congested
