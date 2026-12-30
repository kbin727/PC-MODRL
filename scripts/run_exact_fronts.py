"""Step 1: Compute exact Pareto fronts via Gurobi (eps-constraint & AWS)
and verify convexity / non-supported solution share on public EOS-Bench instances.

Outputs in results/:
  - instance_stats.csv         Full metadata for Orbits 1-7 and multi-scale subsets
  - exact_fronts_orbits.csv    Exact Pareto points for Orbits 4, 5, 6, 7 (and subsets)
  - exact_summary.csv          HV, supported count, non-supported %, linear HV loss, AWS time
  - satellite_elements.csv     NORAD orbital elements (for reproducibility Table)
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from moma_aeos.data import (
    build_instance,
    build_rich_subset,
    load_raw_scenario,
    load_satellite_elements,
)
from moma_aeos.exact_gurobi import compute_exact_front_aws, compute_exact_front_eps
from moma_aeos.metrics import hypervolume_2d, nondominated, supported_mask


def atc_supported_subset(front: np.ndarray, n_weights: int = 2001, rho: float = 1e-3) -> np.ndarray:
    P = nondominated(front)
    if len(P) == 0:
        return P
    z = np.array([1.0, 1.0], dtype=np.float64)
    hit = np.zeros(len(P), dtype=bool)
    for w in np.linspace(1e-4, 1.0 - 1e-4, n_weights):
        W = np.array([w, 1.0 - w], dtype=np.float64)
        d = W[None, :] * (z[None, :] - P)
        g = np.max(d, axis=1) + rho * np.sum(d, axis=1)
        hit[int(np.argmin(g))] = True
    return P[hit]


def main() -> None:
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml"), encoding="utf-8"))
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)

    scen_path = os.path.abspath(os.path.join(ROOT, cfg["scenario_path"]))
    elem_path = os.path.abspath(os.path.join(ROOT, cfg["sat_elements_path"]))
    raw = load_raw_scenario(scen_path)
    omega = tuple(cfg["platform"]["omega_deg_per_s"])
    t_set = float(cfg["platform"]["t_settle_s"])
    dr = float(cfg["platform"]["data_rate_gbs"])
    cap = float(cfg["platform"]["memory_capacity_gb"])

    # Export NORAD orbital elements
    elems = load_satellite_elements(elem_path)
    with open(os.path.join(out_dir, "satellite_elements.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(elems[0].keys()))
        wr.writeheader()
        wr.writerows(elems)

    # Build all benchmark instances
    all_orbits = sorted(set(cfg["train_orbits"] + [cfg["val_orbit"]] + cfg["test_orbits"]))
    instances = {}
    stats_rows = []
    for ob in all_orbits:
        inst = build_instance(raw, orbit=ob, omega=omega, t_settle=t_set, data_rate_gbs=dr, memory_capacity=cap)
        instances[f"orb{ob}"] = inst
        stats_rows.append(inst.metadata())

    # Multi-scale zero-shot test instances derived from Orbit 4
    for n_s in [5, 10, 15]:
        n_t = {5: 100, 10: 200, 15: 270}[n_s]
        inst = build_rich_subset(raw, orbit=4, n_sats=n_s, n_targets=n_t,
                                 omega=omega, t_settle=t_set, data_rate_gbs=dr, memory_capacity=cap)
        instances[f"scale_S{n_s}_G{n_t}"] = inst
        stats_rows.append(inst.metadata())

    with open(os.path.join(out_dir, "instance_stats.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(stats_rows[0].keys()))
        wr.writeheader()
        wr.writerows(stats_rows)
    print("=== Instance Statistics ===")
    for r in stats_rows:
        print(f"  {r['name']:<22} S={r['num_satellites']:2d} (act {r['active_satellites']:2d}) "
              f"G={r['num_targets']:3d} W={r['num_windows']:3d} multi={r['multi_sat_ratio']*100:4.1f}% "
              f"T={r['T_s']:6.0f}s cap_ratio={r['capacity_ratio']:.3f}")

    # Solve exact Pareto fronts on test orbits (4, 6, 7), val orbit (5), and multi-scale subsets
    targets_to_solve = ["orb4", "orb5", "orb6", "orb7", "scale_S5_G100", "scale_S10_G200", "scale_S15_G270"]
    gcfg = cfg["gurobi"]
    front_rows = []
    summary_rows = []

    print("\n=== Gurobi Exact Pareto Fronts (eps-constraint & AWS) ===")
    for key in targets_to_solve:
        inst = instances[key]
        res_eps = compute_exact_front_eps(
            inst, n_eps=int(gcfg["n_eps_points"]),
            threads=int(gcfg["threads"]), time_limit_s=float(gcfg["time_limit_s"]),
        )
        nd_eps = res_eps["front"]
        hv_eps = hypervolume_2d(nd_eps)
        sup = supported_mask(nd_eps)
        n_sup = int(sup.sum())
        hv_sup = hypervolume_2d(nd_eps[sup]) if n_sup else 0.0
        lin_loss = (1.0 - hv_sup / hv_eps) if hv_eps > 0 else 0.0

        atc_pts = atc_supported_subset(nd_eps, rho=float(cfg["drl"]["atc_rho"]))
        hv_atc = hypervolume_2d(atc_pts)
        atc_loss = (1.0 - hv_atc / hv_eps) if hv_eps > 0 else 0.0

        # Also run Adaptive Weighted Sum (AWS) explicitly requested by Reviewer 2 Q3
        res_aws = compute_exact_front_aws(
            inst, max_depth=int(gcfg["aws_max_depth"]), min_seg_dist=0.025,
            threads=int(gcfg["threads"]), time_limit_s=float(gcfg["time_limit_s"]),
        )
        hv_aws = hypervolume_2d(res_aws["front"])

        for p_idx, (f1, f2) in enumerate(nd_eps):
            front_rows.append({
                "instance": key,
                "method": "gurobi_eps",
                "f1": f"{f1:.6f}",
                "f2": f"{f2:.6f}",
                "supported": int(sup[p_idx]),
            })
        for f1, f2 in res_aws["front"]:
            front_rows.append({
                "instance": key,
                "method": "gurobi_aws",
                "f1": f"{f1:.6f}",
                "f2": f"{f2:.6f}",
                "supported": -1,
            })

        srow = {
            "instance": key,
            "n_sats": inst.num_satellites,
            "n_targets": inst.num_targets,
            "eps_n_points": len(nd_eps),
            "supported": n_sup,
            "non_supported": len(nd_eps) - n_sup,
            "non_supported_pct": round(100.0 * (1.0 - n_sup / max(1, len(nd_eps))), 2),
            "hv_exact_eps": round(hv_eps, 6),
            "hv_supported": round(hv_sup, 6),
            "linear_hv_loss_pct": round(100.0 * lin_loss, 2),
            "hv_atc_exact": round(hv_atc, 6),
            "atc_hv_loss_pct": round(100.0 * atc_loss, 2),
            "eps_time_s": round(res_eps["total_time_s"], 2),
            "eps_max_gap_pct": round(100.0 * res_eps["max_gap"], 4),
            "aws_n_points": len(res_aws["front"]),
            "hv_exact_aws": round(hv_aws, 6),
            "aws_time_s": round(res_aws["total_time_s"], 2),
            "f1_max": round(float(nd_eps[:, 0].max()), 6),
            "f2_min": round(float(nd_eps[:, 1].min()), 6),
            "f2_max": round(float(nd_eps[:, 1].max()), 6),
        }
        summary_rows.append(srow)
        print(
            f"  {key:<16} |F*|={len(nd_eps):2d} (supp={n_sup:2d}, nonsupp={srow['non_supported_pct']:4.1f}%) "
            f"HV_eps={hv_eps:.4f} (gap={srow['eps_max_gap_pct']:.2f}%, {srow['eps_time_s']:.1f}s) "
            f"lin_loss={srow['linear_hv_loss_pct']:.2f}% atc_loss={srow['atc_hv_loss_pct']:.2f}% "
            f"HV_aws={hv_aws:.4f} ({srow['aws_time_s']:.1f}s)",
            flush=True,
        )

    with open(os.path.join(out_dir, "exact_fronts.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["instance", "method", "f1", "f2", "supported"])
        wr.writeheader()
        wr.writerows(front_rows)

    with open(os.path.join(out_dir, "exact_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        wr.writeheader()
        wr.writerows(summary_rows)

    print(f"\nSaved exact fronts and summaries to {out_dir}")


if __name__ == "__main__":
    main()
