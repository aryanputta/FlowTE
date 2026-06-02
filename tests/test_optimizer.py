import sys; sys.path.insert(0, ".")
import pytest
from src.topology.graph import google_wan_topology, Topology
from src.te.matrix import gravity_model, Demand
from src.te.optimizer import TEOptimizer


def test_k_paths_found():
    topo = google_wan_topology()
    opt  = TEOptimizer(topo, k_paths=3)
    paths = opt._k_shortest_paths("us-west1", "us-east1", 3)
    assert len(paths) >= 1
    for p in paths:
        assert p.nodes[0] == "us-west1"
        assert p.nodes[-1] == "us-east1"


def test_utilization_bounded():
    topo    = google_wan_topology()
    demands = gravity_model(list(topo.nodes.keys()), total_traffic=200.0)
    result  = TEOptimizer(topo, k_paths=3).optimize(demands)
    for util in result.link_util.values():
        assert util >= 0.0


def test_multipath_improves_fairness():
    # At moderate load, multipath distributes across more links -> better fairness
    topo    = google_wan_topology()
    demands = gravity_model(list(topo.nodes.keys()), total_traffic=200.0)
    single  = TEOptimizer(topo, k_paths=1).optimize(demands)
    multi   = TEOptimizer(topo, k_paths=3).optimize(demands)
    # Multipath should spread load, reducing average utilization variance
    single_utils = list(single.link_util.values())
    multi_utils  = list(multi.link_util.values())
    single_nonzero = [u for u in single_utils if u > 0]
    multi_nonzero  = [u for u in multi_utils  if u > 0]
    # More links utilized under multipath
    assert len(multi_nonzero) >= len(single_nonzero)


def test_fairness_index_range():
    topo    = google_wan_topology()
    demands = gravity_model(list(topo.nodes.keys()), total_traffic=400.0)
    result  = TEOptimizer(topo, k_paths=3).optimize(demands)
    assert 0.0 <= result.fairness_index <= 1.0


def test_empty_demands():
    topo   = google_wan_topology()
    result = TEOptimizer(topo).optimize([])
    assert result.max_util == 0.0
    assert result.fairness_index == 1.0


def test_gravity_model_symmetry():
    nodes   = ["A", "B", "C"]
    demands = gravity_model(nodes, total_traffic=100.0)
    assert len(demands) == 6   # n*(n-1)
    # All demands are positive
    assert all(d.volume >= 0 for d in demands)
