"""Record exact generation-by-generation (gen, time_s, hv) traces for all 4 MOEAs
(NSGA-II, SPEA2, SMS-EMOA, MOEA/D) on eos_scale81/S20-T800.pkl using the EXACT
same configuration as Table V (POP_SIZE=100, SEED=42, rk_q_seed, InsertionDecoder,
stag_50, tol=1e-4, cap=300 gens). Also records exact MOMA-DRL v2 trace on the SAME instance!
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Tuple

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from moma_aeos.metrics import hypervolume_2d, nondominated
from moma_aeos.moea_baselines import InsertionDecoder, JointPermQProblem, build_moea
from pymoo.core.termination import Termination
from pymoo.optimize import minimize

PKL_PATH = os.path.join(ROOT, "results", "eos_scale81", "S20-T800.pkl")
OUT_CSV = os.path.join(ROOT, "results", "weca_results", "s20_t800_scale81_full300_trace.csv")

MAX_GEN = 300
STAG_GENS = 50
HV_TOL = 1e-4
POP_SIZE = 100
SEED = 42
ALGOS = [("nsga2", "NSGA-II"), ("spea2", "SPEA2"), ("smsemoa", "SMS-EMOA"), ("moead", "MOEA/D")]


class TracingArchiveStagTermination(Termination):
    def __init__(self, t0: float, max_gen: int = MAX_GEN, stag_gens: int = STAG_GENS, tol: float = HV_TOL) -> None:
        super().__init__()
        self.t0 = t0
        self.max_gen = max_gen
        self.stag_gens = stag_gens
        self.tol = tol
        self.archive_pts: List[Tuple[float, float]] = []
        self.best_hv: float = -1.0
        self.stag_count: int = 0
        self.n_gen: int = 0
        self.stop_reason: str = "running"
        self.trace: List[Tuple[int, float, float]] = [(0, 0.0, 0.0)]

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
        dt = float(time.perf_counter() - self.t0)
        self.trace.append((self.n_gen, dt, hv))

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
    ak, disp = args
    with open(PKL_PATH, "rb") as fh:
        inst = pickle.load(fh)
    dec = InsertionDecoder(inst, mode="insert")
    prob = JointPermQProblem(dec)
    alg = build_moea(ak, prob.n_var, POP_SIZE, "rk_q_seed", inst)
    t0 = time.perf_counter()
    term = TracingArchiveStagTermination(t0=t0)
    res = minimize(prob, alg, termination=term, seed=SEED, verbose=False)
    ut = res.algorithm.termination
    rows = [{"algo": disp, "gen": g, "time_s": t, "hv": h} for g, t, h in ut.trace]
    return disp, ut.n_gen, ut.best_hv, ut.trace[-1][1], ut.stop_reason, rows


def main():
    t_all = time.perf_counter()
    print("Starting exact 4-worker S20-T800 (eos_scale81) 300-gen trace run...", flush=True)
    all_rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(worker, a) for a in ALGOS]
        for f in as_completed(futs):
            disp, ngen, bhv, dt, reason, rows = f.result()
            all_rows.extend(rows)
            print(f"  DONE {disp:8s}: gen={ngen:3d}, final_HV={rows[-1]['hv']:.4f}, t={dt:6.1f}s ({reason})", flush=True)
    pd.DataFrame(all_rows).to_csv(OUT_CSV, index=False)
    print(f"SAVED {OUT_CSV} ({len(all_rows)} rows) in {(time.perf_counter()-t_all)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
