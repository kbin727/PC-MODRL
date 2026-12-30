"""Run all 4 MOEAs (NSGA-II, SPEA2, SMS-EMOA, MOEA/D) across all 81 cached EOS-Bench instances
using monotone external-archive HV stagnation early stopping:
  - Stop when external-archive HV fails to improve by >= 1e-4 for 50 consecutive generations
    (or reach safety cap max_gen = 300).
  - Read res.algorithm.termination (because pymoo deepcopies termination inside minimize!).
  - Checkpoint every (instance, algo) immediately to results/weca_results/scale81_stag50_ckpt/.
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from moma_aeos.metrics import hypervolume_2d, nondominated
from moma_aeos.moea_baselines import InsertionDecoder, JointPermQProblem, build_moea
from pymoo.core.termination import Termination
from pymoo.optimize import minimize

CACHE_DIR = os.path.join(ROOT, "results", "eos_scale81")
CKPT_DIR = os.path.join(ROOT, "results", "weca_results", "scale81_stag50_ckpt")
OUT_PKL = os.path.join(ROOT, "results", "weca_results", "scale81_stag50_fronts.pkl")
os.makedirs(CKPT_DIR, exist_ok=True)

S_LIST = [3, 5, 10, 15, 20, 25, 30, 40, 50]
TPS_LIST = [20, 25, 30, 35, 40, 45, 50, 55, 60]
ALGOS = [("nsga2", "NSGA-II"), ("spea2", "SPEA2"), ("smsemoa", "SMS-EMOA"), ("moead", "MOEA/D")]

MAX_GEN = 300
STAG_GENS = 50
HV_TOL = 1e-4
POP_SIZE = 100
SEED = 42
N_WORKERS = 6


class ArchiveStagnationTermination(Termination):
    """Monotone external-archive HV stagnation termination (with max_gen safety cap)."""
    def __init__(self, max_gen: int = MAX_GEN, stag_gens: int = STAG_GENS, tol: float = HV_TOL) -> None:
        super().__init__()
        self.max_gen = max_gen
        self.stag_gens = stag_gens
        self.tol = tol
        self.archive_pts: List[Tuple[float, float]] = []
        self.best_hv: float = -1.0
        self.stag_count: int = 0
        self.n_gen: int = 0
        self.stop_reason: str = "running"

    def _update(self, algorithm) -> float:
        F = algorithm.pop.get("F")
        if F is not None and len(F):
            pts = np.column_stack([-F[:, 0], -F[:, 1]])
            merged = np.vstack([self.archive_pts, pts]) if len(self.archive_pts) else pts
            nd = nondominated(merged)
            self.archive_pts = nd.tolist()
            hv = float(hypervolume_2d(nd, ref=(0.0, 0.0)))
        else:
            hv = max(0.0, self.best_hv)

        self.n_gen += 1
        if hv >= self.best_hv + self.tol:
            self.best_hv = hv
            self.stag_count = 0
        else:
            self.stag_count += 1

        if self.stag_count >= self.stag_gens:
            self.stop_reason = f"stag_{self.stag_gens}"
            return 1.0
        if self.n_gen >= self.max_gen:
            self.stop_reason = f"max_gen_{self.max_gen}"
            return 1.0
        return float(self.n_gen) / float(self.max_gen)


def worker(args):
    nm, pkl_path, ak, disp, seed = args
    ckpt_p = os.path.join(CKPT_DIR, f"{nm}__{ak}.pkl")
    if os.path.exists(ckpt_p):
        with open(ckpt_p, "rb") as fh:
            d = pickle.load(fh)
        if d.get("n_gen", 0) > 0 and d.get("stop_reason", "running") != "running":
            return nm, disp, d, True

    with open(pkl_path, "rb") as fh:
        inst = pickle.load(fh)
    dec = InsertionDecoder(inst, mode="insert")
    prob = JointPermQProblem(dec)
    alg = build_moea(ak, prob.n_var, POP_SIZE, "rk_q_seed", inst)
    term = ArchiveStagnationTermination(max_gen=MAX_GEN, stag_gens=STAG_GENS, tol=HV_TOL)
    t0 = time.perf_counter()
    res = minimize(prob, alg, termination=term, seed=seed, verbose=False)
    dt = time.perf_counter() - t0
    used_term = res.algorithm.termination
    if used_term.archive_pts:
        nd = nondominated(used_term.archive_pts)
    else:
        F = res.pop.get("F")
        nd = nondominated(np.column_stack([-F[:, 0], -F[:, 1]]))
    hv = float(hypervolume_2d(nd, ref=(0.0, 0.0)))
    d = {
        "front": nd,
        "hv": hv,
        "time_s": float(dt),
        "n_gen": int(used_term.n_gen),
        "evals": int(prob.n_eval),
        "stop_reason": str(used_term.stop_reason),
    }
    tmp_p = ckpt_p + ".tmp"
    with open(tmp_p, "wb") as fh:
        pickle.dump(d, fh)
    os.replace(tmp_p, ckpt_p)
    return nm, disp, d, False


def main() -> None:
    t0_all = time.perf_counter()
    names = [f"S{s}-T{s*t}" for s in S_LIST for t in TPS_LIST]
    jobs = [(nm, os.path.join(CACHE_DIR, f"{nm}.pkl"), ak, disp, SEED)
            for nm in names for ak, disp in ALGOS]
    print(f"=== STAG-50 MOEA RUN (FIXED deepcopy): {len(jobs)} jobs (max_gen={MAX_GEN}, stag={STAG_GENS}, tol={HV_TOL}, workers={N_WORKERS}) ===", flush=True)
    out = {nm: {} for nm in names}
    done = 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(worker, j) for j in jobs]
        for f in as_completed(futs):
            nm, disp, d, cached = f.result()
            out[nm][disp] = d
            done += 1
            if done <= 6 or done % 12 == 0 or done == len(jobs) or d["time_s"] > 120:
                tag = "CACHED" if cached else "RUN"
                elapsed_m = (time.perf_counter() - t0_all) / 60.0
                print(
                    f"  [{done:3d}/{len(jobs)}] ({elapsed_m:5.1f}m) {tag:6s} {nm:10s} {disp:8s} "
                    f"HV={d['hv']:.4f} gen={d['n_gen']:3d} t={d['time_s']:6.1f}s ({d['stop_reason']})",
                    flush=True,
                )
    with open(OUT_PKL, "wb") as fh:
        pickle.dump(out, fh)
    print(f"\nDONE ALL {len(jobs)} JOBS in {(time.perf_counter()-t0_all)/60:.1f} min -> {OUT_PKL}", flush=True)


if __name__ == "__main__":
    main()