#!/usr/bin/env python3
"""
FlowTE benchmark: compare ECMP (equal-weight) vs LP-optimized TE.

Metric: max link utilization, avg utilization, Jain fairness index.
"""
import sys
sys.path.insert(0, ".")

from src.topology.graph import google_wan_topology
from src.te.matrix import gravity_model, perturb_matrix
from src.te.optimizer import TEOptimizer


def ecmp_baseline(topo, demands):
    """ECMP: send equal traffic over all available paths (weight=1)."""
    opt = TEOptimizer(topo, k_paths=1)
    return opt.optimize(demands)


def main():
    topo    = google_wan_topology()
    nodes   = list(topo.nodes.keys())
    demands = gravity_model(nodes, total_traffic=800.0)   # 800 Gbps total WAN load

    print("=" * 55)
    print("FlowTE — WAN Traffic Engineering Benchmark")
    print("=" * 55)
    print(f"Topology : {len(topo.nodes)} PoPs, {len(topo.links)//2} bidirectional links")
    print(f"Demands  : {len(demands)} src-dst pairs")
    print(f"Total    : {sum(d.volume for d in demands):.1f} Gbps\n")

    # Baseline: single shortest path (ECMP equivalent)
    baseline = TEOptimizer(topo, k_paths=1).optimize(demands)
    print("--- Baseline (single shortest path / ECMP) ---")
    print(baseline.summary())

    print()

    # FlowTE: 3-path LP split
    result = TEOptimizer(topo, k_paths=3).optimize(demands)
    print("--- FlowTE (3-path LP optimization) ---")
    print(result.summary())

    print()
    delta_max  = baseline.max_util - result.max_util
    delta_fair = result.fairness_index - baseline.fairness_index
    print(f"Max utilization reduction : {delta_max:.1%}")
    print(f"Fairness improvement      : +{delta_fair:.4f}")

    # Stress test: perturbed matrix
    print("\n--- Perturbed traffic matrix (10% noise) ---")
    noisy    = perturb_matrix(demands, noise=0.1)
    stressed = TEOptimizer(topo, k_paths=3).optimize(noisy)
    print(stressed.summary())


if __name__ == "__main__":
    main()
