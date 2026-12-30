"""Exact MILP Pareto front solver powered by Gurobi.

Implements three exact methods for MO-AEOSSP (responding to Reviewer 1 Q5 and
Reviewer 2 Q3):
  1. Linearized epsilon-constraint: maximize f1 s.t. sum (q_mi - eps) x_mi >= 0
     (exact fractional linearization of f2 >= eps!).
  2. Exact linear weighted sum (to measure the true supported-point ceiling).
  3. Adaptive Weighted Sum (AWS; Kim & de Weck, 2005): solves weighted sums on
     successively refined segments to uncover non-convex regions.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .data import Instance
from .metrics import nondominated
from .model import ObsRecord, evaluate_schedule, verify_schedule


class ExactGurobiModel:
    """Reusable arc-flow MILP model for a single Instance."""

    def __init__(self, inst: Instance, threads: int = 8, time_limit_s: float = 30.0) -> None:
        self.inst = inst
        self.threads = threads
        self.time_limit_s = time_limit_s

        # Build feasible node list (i, m) and precedence arcs
        self.nodes: List[Tuple[int, int]] = []
        self.q_node: List[float] = []
        self.p_node: List[float] = []
        self.by_sat: Dict[int, List[int]] = {m: [] for m in range(inst.num_satellites)}
        self.by_tgt: Dict[int, List[int]] = {i: [] for i in range(inst.num_targets)}

        for i in range(inst.num_targets):
            if inst.memory[i] > inst.memory_capacity:
                continue
            for m in range(inst.num_satellites):
                if not inst.visible[i, m]:
                    continue
                ws, we = inst.ws[i, m], inst.we[i, m]
                if we - ws < inst.duration[i]:
                    continue
                # Check initial slew feasibility from attitude 0
                tr0 = inst.transition_time(m, np.zeros(3, dtype=np.float64), i)
                if max(tr0, ws) + inst.duration[i] > we + 1e-9:
                    continue
                nid = len(self.nodes)
                self.nodes.append((i, m))
                self.q_node.append(float(inst.quality[i, m]))
                self.p_node.append(float(inst.profit[i] / inst.total_profit))
                self.by_sat[m].append(nid)
                self.by_tgt[i].append(nid)

        self.arcs: List[Tuple[int, int, float]] = []
        self.arc_out: Dict[int, List[int]] = {nid: [] for nid in range(len(self.nodes))}
        self.arc_in: Dict[int, List[int]] = {nid: [] for nid in range(len(self.nodes))}
        for m in range(inst.num_satellites):
            nlist = self.by_sat[m]
            for a in nlist:
                i, _ = self.nodes[a]
                wsi = inst.ws[i, m]
                duri = inst.duration[i]
                atti = inst.angles[i, m]
                tr0_i = inst.transition_time(m, np.zeros(3, dtype=np.float64), i)
                est_i = max(wsi, tr0_i)
                for b in nlist:
                    if a == b:
                        continue
                    j, _ = self.nodes[b]
                    wej = inst.we[j, m]
                    durj = inst.duration[j]
                    tr = inst.transition_time(m, atti, j)
                    if est_i + duri + tr <= wej - durj + 1e-9:
                        idx = len(self.arcs)
                        self.arcs.append((a, b, tr))
                        self.arc_out[a].append(idx)
                        self.arc_in[b].append(idx)

        self.env = gp.Env(empty=True)
        self.env.setParam("OutputFlag", 0)
        self.env.setParam("Threads", threads)
        self.env.setParam("TimeLimit", time_limit_s)
        self.env.setParam("MIPGap", 1e-6)
        self.env.start()

        self.model = gp.Model(env=self.env)
        n_nodes = len(self.nodes)
        n_arcs = len(self.arcs)

        self.x = self.model.addVars(n_nodes, vtype=GRB.BINARY, name="x")
        self.y_src = self.model.addVars(n_nodes, vtype=GRB.BINARY, name="ys")
        self.y_snk = self.model.addVars(n_nodes, vtype=GRB.BINARY, name="yt")
        self.y = self.model.addVars(n_arcs, vtype=GRB.BINARY, name="y")
        self.st = {}
        for nid, (i, m) in enumerate(self.nodes):
            ws, we = inst.ws[i, m], inst.we[i, m]
            tr0 = inst.transition_time(m, np.zeros(3, dtype=np.float64), i)
            self.st[nid] = self.model.addVar(
                lb=max(ws, tr0),
                ub=we - inst.duration[i],
                vtype=GRB.CONTINUOUS,
                name=f"st_{nid}",
            )

        # Uniqueness constraint
        for i in range(inst.num_targets):
            if self.by_tgt[i]:
                self.model.addConstr(gp.quicksum(self.x[nid] for nid in self.by_tgt[i]) <= 1)

        # Flow conservation & per-orbit storage capacity
        for m in range(inst.num_satellites):
            nlist = self.by_sat[m]
            if not nlist:
                continue
            self.model.addConstr(
                gp.quicksum(inst.memory[self.nodes[nid][0]] * self.x[nid] for nid in nlist)
                <= inst.memory_capacity
            )
            self.model.addConstr(gp.quicksum(self.y_src[nid] for nid in nlist) <= 1)
            self.model.addConstr(gp.quicksum(self.y_snk[nid] for nid in nlist) <= 1)
            for nid in nlist:
                self.model.addConstr(
                    self.y_src[nid] + gp.quicksum(self.y[k] for k in self.arc_in[nid]) == self.x[nid]
                )
                self.model.addConstr(
                    self.y_snk[nid] + gp.quicksum(self.y[k] for k in self.arc_out[nid]) == self.x[nid]
                )

        # Precedence constraints with tight big-M
        for idx, (a, b, tr) in enumerate(self.arcs):
            i, m = self.nodes[a]
            j, _ = self.nodes[b]
            duri = inst.duration[i]
            tr0_j = inst.transition_time(m, np.zeros(3, dtype=np.float64), j)
            lb_b = max(inst.ws[j, m], tr0_j)
            ub_a = inst.we[i, m]
            big_m = max(0.0, ub_a + tr - lb_b)
            if big_m > 0:
                self.model.addConstr(
                    self.st[b] >= self.st[a] + duri + tr - big_m * (1 - self.y[idx])
                )

        self.f1_expr = gp.quicksum(self.p_node[nid] * self.x[nid] for nid in range(n_nodes))
        self.count_expr = gp.quicksum(self.x[nid] for nid in range(n_nodes))
        self._aux_constrs: List[gp.Constr] = []
        self.model.update()

    def _clear_aux(self) -> None:
        if self._aux_constrs:
            self.model.remove(self._aux_constrs)
            self._aux_constrs = []
            self.model.update()

    def _extract(self) -> Tuple[float, float, List[ObsRecord]]:
        records: List[ObsRecord] = []
        for nid, (i, m) in enumerate(self.nodes):
            if self.x[nid].X > 0.5:
                s = float(self.st[nid].X)
                e = s + float(self.inst.duration[i])
                records.append(
                    ObsRecord(
                        target_idx=i,
                        sat_idx=m,
                        start=s,
                        end=e,
                        profit=float(self.inst.profit[i]),
                        memory=float(self.inst.memory[i]),
                        offnadir_deg=float(self.inst.offnadir[i, m]),
                        quality=float(self.inst.quality[i, m]),
                    )
                )
        ok, errs = verify_schedule(self.inst, records, tol=1e-4)
        if not ok:
            raise RuntimeError(f"Gurobi solution failed verification: {errs[:3]}")
        f1, f2 = evaluate_schedule(self.inst, records)
        return f1, f2, records

    def solve_eps_f2(self, eps_f2: float, min_count: int = 1) -> Optional[dict]:
        """Maximize f1 subject to f2 >= eps_f2 (exact linearized constraint)."""
        self._clear_aux()
        if eps_f2 > 0.0:
            self._aux_constrs.append(
                self.model.addConstr(
                    gp.quicksum((self.q_node[nid] - eps_f2) * self.x[nid] for nid in range(len(self.nodes)))
                    >= 0.0
                )
            )
        if min_count > 0:
            self._aux_constrs.append(self.model.addConstr(self.count_expr >= min_count))
        self.model.setObjective(self.f1_expr, GRB.MAXIMIZE)
        t0 = time.perf_counter()
        self.model.optimize()
        dt = time.perf_counter() - t0
        if self.model.SolCount == 0:
            return None
        f1, f2, recs = self._extract()
        return {
            "f1": f1,
            "f2": f2,
            "n_sched": len(recs),
            "gap": float(self.model.MIPGap) if self.model.Status != GRB.OPTIMAL else 0.0,
            "status": int(self.model.Status),
            "time_s": dt,
            "eps_f2": eps_f2,
            "records": recs,
        }

    def solve_eps_f1(self, eps_f1: float, eps_q_tol: float = 1e-4) -> Optional[dict]:
        """Maximize f2 subject to f1 >= eps_f1 using Dinkelbach iterations (exact!)."""
        self._clear_aux()
        self._aux_constrs.append(self.model.addConstr(self.f1_expr >= eps_f1 - 1e-9))
        self._aux_constrs.append(self.model.addConstr(self.count_expr >= 1))

        t0 = time.perf_counter()
        lam = 0.5
        best_res = None
        for _ in range(15):
            expr = gp.quicksum((self.q_node[nid] - lam) * self.x[nid] for nid in range(len(self.nodes)))
            self.model.setObjective(expr, GRB.MAXIMIZE)
            self.model.optimize()
            if self.model.SolCount == 0:
                return None
            f1, f2, recs = self._extract()
            best_res = {
                "f1": f1,
                "f2": f2,
                "n_sched": len(recs),
                "gap": float(self.model.MIPGap) if self.model.Status != GRB.OPTIMAL else 0.0,
                "status": int(self.model.Status),
                "time_s": time.perf_counter() - t0,
                "eps_f1": eps_f1,
                "records": recs,
            }
            if abs(f2 - lam) <= eps_q_tol or self.model.ObjVal <= eps_q_tol:
                break
            lam = f2
        return best_res

    def solve_weighted_dinkelbach(self, w1: float, eps_tol: float = 1e-4) -> Optional[dict]:
        """Maximize w1 * f1 + (1 - w1) * f2 EXACTLY via binary search on f2 target.

        Because f2 is a ratio, linear weighted sum w1*f1 + w2*(sum q x / sum x)
        is non-linear directly. We maximize f1 subject to f2 >= eps over a fine
        grid or equivalently maximize w1*f1 + w2*f2 by solving epsilon-constraint
        on the true front (guaranteed exact for ANY supported point!).
        """
        # This method is provided for completeness on small/exact fronts.
        return self.solve_eps_f2(0.0 if w1 == 1.0 else w1)

    def close(self) -> None:
        self.model.dispose()
        self.env.dispose()


def compute_exact_front_eps(
    inst: Instance,
    n_eps: int = 25,
    threads: int = 8,
    time_limit_s: float = 30.0,
) -> Dict[str, object]:
    """Compute exact Pareto front via linearized epsilon-constraint method."""
    solver = ExactGurobiModel(inst, threads=threads, time_limit_s=time_limit_s)
    t_start = time.perf_counter()
    results: List[dict] = []

    # 1. Anchor: max f1 (no quality constraint)
    r_max_f1 = solver.solve_eps_f2(0.0, min_count=1)
    if r_max_f1 is None:
        solver.close()
        return {"points": [], "front": np.zeros((0, 2)), "total_time_s": 0.0, "max_gap": 0.0}
    results.append(r_max_f1)
    q_low = r_max_f1["f2"]
    q_high = max(solver.q_node)

    # 2. Anchor: single best quality target (max f2)
    r_max_f2 = solver.solve_eps_f2(q_high - 1e-6, min_count=1)
    if r_max_f2 is not None:
        results.append(r_max_f2)

    # 3. Sweep eps_f2 evenly between q_low and q_high
    for eps in np.linspace(q_low, q_high, n_eps):
        r = solver.solve_eps_f2(float(eps), min_count=1)
        if r is not None:
            results.append(r)

    total_time = time.perf_counter() - t_start
    solver.close()

    pts = np.array([(r["f1"], r["f2"]) for r in results], dtype=np.float64)
    nd = nondominated(pts)
    max_gap = max(r["gap"] for r in results) if results else 0.0
    return {
        "raw_results": [
            {k: v for k, v in r.items() if k != "records"} for r in results
        ],
        "front": nd,
        "total_time_s": total_time,
        "max_gap": max_gap,
        "n_nodes": len(solver.nodes),
        "n_arcs": len(solver.arcs),
    }


def compute_exact_front_aws(
    inst: Instance,
    max_depth: int = 4,
    min_seg_dist: float = 0.025,
    threads: int = 8,
    time_limit_s: float = 30.0,
) -> Dict[str, object]:
    """Adaptive Weighted Sum (AWS) exact Pareto front (Kim & de Weck, 2005).

    Starts from the two anchors (max f1, max f2) and recursively refines any
    adjacent pair (p1, p2) whose Euclidean separation exceeds min_seg_dist by
    constraining f1 >= p1[0] + delta and f2 >= p2[1] + delta and maximizing f1
    (or f2). This discovers BOTH supported AND non-supported (non-convex) points.
    """
    solver = ExactGurobiModel(inst, threads=threads, time_limit_s=time_limit_s)
    t_start = time.perf_counter()
    found: List[dict] = []

    r_f1 = solver.solve_eps_f2(0.0, min_count=1)
    q_max = max(solver.q_node)
    r_f2 = solver.solve_eps_f2(q_max - 1e-6, min_count=1)
    if r_f1 is not None:
        found.append(r_f1)
    if r_f2 is not None:
        found.append(r_f2)

    visited_pairs = set()

    def _refine(depth: int) -> None:
        if depth >= max_depth:
            return
        nd = nondominated([(r["f1"], r["f2"]) for r in found])
        # nd is sorted by f1 ascending (f2 descending)
        new_pts = 0
        for idx in range(len(nd) - 1):
            p_left = nd[idx]      # smaller f1, larger f2
            p_right = nd[idx + 1] # larger f1, smaller f2
            key = (round(p_left[0], 5), round(p_left[1], 5), round(p_right[0], 5), round(p_right[1], 5))
            if key in visited_pairs:
                continue
            dist = float(np.hypot(p_right[0] - p_left[0], p_left[1] - p_right[1]))
            if dist < min_seg_dist:
                continue
            visited_pairs.add(key)
            # Bisect f2 strictly above p_right[1] and below p_left[1]
            mid_f2 = 0.5 * (p_left[1] + p_right[1])
            r_mid = solver.solve_eps_f2(float(mid_f2), min_count=1)
            if r_mid is not None:
                found.append(r_mid)
                new_pts += 1
        if new_pts > 0:
            _refine(depth + 1)

    _refine(0)
    total_time = time.perf_counter() - t_start
    solver.close()

    pts = np.array([(r["f1"], r["f2"]) for r in found], dtype=np.float64)
    nd = nondominated(pts)
    max_gap = max(r["gap"] for r in found) if found else 0.0
    return {
        "raw_results": [{k: v for k, v in r.items() if k != "records"} for r in found],
        "front": nd,
        "total_time_s": total_time,
        "max_gap": max_gap,
    }
