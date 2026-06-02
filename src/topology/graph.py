from __future__ import annotations
from dataclasses import dataclass, field
import json
from pathlib import Path


@dataclass
class Link:
    src:       str
    dst:       str
    capacity:  float   # Gbps
    latency:   float   # ms
    weight:    float = 1.0

    @property
    def id(self) -> str:
        return f"{self.src}->{self.dst}"


@dataclass
class Node:
    name:   str
    region: str = "default"


@dataclass
class Topology:
    nodes: dict[str, Node]         = field(default_factory=dict)
    links: dict[str, Link]         = field(default_factory=dict)

    def add_node(self, name: str, region: str = "default") -> None:
        self.nodes[name] = Node(name=name, region=region)

    def add_link(self, src: str, dst: str, capacity: float, latency: float) -> None:
        link = Link(src=src, dst=dst, capacity=capacity, latency=latency)
        self.links[link.id] = link
        # bidirectional
        rev = Link(src=dst, dst=src, capacity=capacity, latency=latency)
        self.links[rev.id] = rev

    def neighbors(self, node: str) -> list[tuple[str, Link]]:
        return [(l.dst, l) for l in self.links.values() if l.src == node]

    def get_link(self, src: str, dst: str) -> Link | None:
        return self.links.get(f"{src}->{dst}")

    @classmethod
    def from_json(cls, path: Path) -> "Topology":
        data = json.loads(path.read_text())
        topo = cls()
        for n in data["nodes"]:
            topo.add_node(n["name"], n.get("region", "default"))
        for l in data["links"]:
            topo.add_link(l["src"], l["dst"], l["capacity"], l["latency"])
        return topo


def google_wan_topology() -> Topology:
    """8-PoP WAN modeled after public B4 topology descriptions."""
    topo = Topology()
    pops = [
        ("us-west1",   "us-west"),
        ("us-central1","us-central"),
        ("us-east1",   "us-east"),
        ("europe-w1",  "europe"),
        ("europe-w4",  "europe"),
        ("asia-e1",    "asia"),
        ("asia-se1",   "asia"),
        ("southam-e1", "southam"),
    ]
    for name, region in pops:
        topo.add_node(name, region)

    links = [
        ("us-west1",    "us-central1", 400, 20),
        ("us-central1", "us-east1",    400, 30),
        ("us-west1",    "us-east1",    200, 60),
        ("us-east1",    "europe-w1",   200, 75),
        ("europe-w1",   "europe-w4",   400, 10),
        ("europe-w4",   "asia-e1",     100, 150),
        ("asia-e1",     "asia-se1",    400, 25),
        ("us-west1",    "asia-e1",     100, 140),
        ("us-east1",    "southam-e1",  100, 100),
        ("us-central1", "europe-w1",   100, 80),
    ]
    for src, dst, cap, lat in links:
        topo.add_link(src, dst, cap, lat)

    return topo
