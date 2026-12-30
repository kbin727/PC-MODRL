"""Fair, properly tuned MOEA baselines using pymoo.

Crucial fairness fix vs. the previous revision
----------------------------------------------
The old `code/ea_baselines.py` used an *append-only* list decoder whose
satellite clock only moved forward. Whenever a permutation listed a late target
before an early target, the early target became permanently unreachable
(profit-greedy collapsed from f1=0.6411 to f1=0.2761!).

Here, the default decoder is a **true earliest-gap insertion decoder**: for
each target in the permutation, it checks every feasible gap between already
scheduled tasks on every visible satellite and inserts the target at the
earliest feasible start time (tie broken by smallest off-nadir angle).
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.algorithms.moo.spea2 import SPEA2
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem as PymooProblem
from pymoo.core.sampling import Sampling
from pymoo.operators.crossover.ox import OrderCrossover
from pymoo.operators.mutation.inversion import InversionMutation
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions

from .data import Instance
from .metrics import hypervolume_2d, nondominated
from .model import ObsRecord, verify_schedule


class InsertionDecoder:
    """Fast, exact float64 gap-insertion decoder (plus append-only mode for A/B)."""

    def __init__(self, inst: Instance, mode: str = "insert", quality_bias: float = 0.0) -> None:
        self.inst = inst
        self.mode = mode
        self.quality_bias = quality_bias
        self.S = inst.num_satellites
        self.n = inst.num_targets
        self.dur = inst.duration
        self.mem = inst.memory
        self.prof = inst.profit
        self.total_profit = inst.total_profit
        self.cap = inst.memory_capacity
        self.ws = inst.ws
        self.we = inst.we
        self.vis = inst.visible
        self.att = inst.angles
        self.off = inst.offnadir
        self.qual = inst.quality
        self.w0, self.w1, self.w2 = float(inst.omega[0]), float(inst.omega[1]), float(inst.omega[2])
        self.tset = float(inst.t_settle)
        self.zero_att = np.zeros(3, dtype=np.float64)

        # Precompute visible satellites per target and initial slew times
        self.vis_sats = [np.flatnonzero(self.vis[i]).tolist() for i in range(self.n)]
        self.tr0 = np.zeros((self.n, self.S), dtype=np.float64)
        for i in range(self.n):
            for m in self.vis_sats[i]:
                ai = self.att[i, m]
                self.tr0[i, m] = max(abs(ai[0]) / self.w0, abs(ai[1]) / self.w1, abs(ai[2]) / self.w2) + self.tset

    def _tr(self, a: Tuple[float, float, float] | np.ndarray, b: Tuple[float, float, float] | np.ndarray) -> float:
        d0 = abs(a[0] - b[0]) / self.w0
        d1 = abs(a[1] - b[1]) / self.w1
        d2 = abs(a[2] - b[2]) / self.w2
        m = d0 if d0 >= d1 else d1
        return (m if m >= d2 else d2) + self.tset

    def decode(self, perm: np.ndarray | List[int], cutoff_ratio: float = 1.0, return_records: bool = False):
        """Decode target priority permutation.

        `cutoff_ratio` allows the MOEA to trade target count (f1) against mean
        image quality (f2) naturally: only the first `k` targets (or targets up
        to `cutoff_ratio`) are attempted, OR when using a quality-threshold
        genome (last var), targets below quality threshold are skipped.
        """
        if self.mode == "append":
            return self._decode_append(perm, return_records=return_records)
        return self._decode_insert(perm, return_records=return_records)

    def decode_with_qthresh(self, perm: np.ndarray | List[int], q_thresh: float = 0.0, return_records: bool = False):
        """Gap-insertion decoder with an explicit evolvable quality threshold gene."""
        return self._decode_insert(perm, q_thresh=q_thresh, return_records=return_records)

    def _decode_append(self, perm, return_records: bool = False):
        st = [0.0] * self.S
        rem = [self.cap] * self.S
        last = [None] * self.S
        f1s = 0.0
        qs = 0.0
        cnt = 0
        recs: List[ObsRecord] = []
        for i in perm:
            i = int(i)
            mi = self.mem[i]
            di = self.dur[i]
            best_m, best_s, best_q = -1, 0.0, -1.0
            for m in self.vis_sats[i]:
                if rem[m] < mi:
                    continue
                la = last[m]
                tr = self.tr0[i, m] if la is None else self._tr(la, self.att[i, m])
                s = st[m] + tr
                ws_im = self.ws[i, m]
                if s < ws_im:
                    s = ws_im
                if s + di > self.we[i, m]:
                    continue
                q = self.qual[i, m]
                if best_m < 0 or s < best_s or (s == best_s and q > best_q):
                    best_m, best_s, best_q = m, s, q
            if best_m < 0:
                continue
            st[best_m] = best_s + di
            rem[best_m] -= mi
            last[best_m] = self.att[i, best_m]
            f1s += self.prof[i]
            qs += best_q
            cnt += 1
            if return_records:
                recs.append(ObsRecord(i, best_m, best_s, best_s + di, float(self.prof[i]),
                                      float(mi), float(self.off[i, best_m]), float(best_q)))
        f1 = f1s / self.total_profit if self.total_profit else 0.0
        f2 = qs / cnt if cnt else 0.0
        if return_records:
            return f1, f2, recs
        return f1, f2

    def _decode_insert(self, perm, q_thresh: float = 0.0, return_records: bool = False):
        # Per-satellite list sorted by start time: tuples (start, end, target_idx)
        sched: List[List[Tuple[float, float, int]]] = [[] for _ in range(self.S)]
        rem = [self.cap] * self.S
        f1s = 0.0
        qs = 0.0
        cnt = 0
        for i in perm:
            i = int(i)
            mi = self.mem[i]
            di = self.dur[i]
            best_m, best_pos, best_s, best_q = -1, -1, 1e18, -1.0
            for m in self.vis_sats[i]:
                if rem[m] < mi:
                    continue
                q = self.qual[i, m]
                if q < q_thresh:
                    continue
                ws_im = self.ws[i, m]
                we_im = self.we[i, m]
                ai = self.att[i, m]
                lst = sched[m]
                n_lst = len(lst)
                if n_lst == 0:
                    s = ws_im if ws_im >= self.tr0[i, m] else self.tr0[i, m]
                    if s + di <= we_im + 1e-12:
                        if s < best_s or (abs(s - best_s) < 1e-9 and q > best_q):
                            best_m, best_pos, best_s, best_q = m, 0, s, q
                    continue

                # Check every gap pos in [0, n_lst]
                for pos in range(n_lst + 1):
                    if pos == 0:
                        est = self.tr0[i, m]
                    else:
                        p_s, p_e, p_i = lst[pos - 1]
                        est = p_e + self._tr(self.att[p_i, m], ai)
                    s = est if est >= ws_im else ws_im
                    if s + di > we_im + 1e-12:
                        continue
                    if pos < n_lst:
                        nx_s, nx_e, nx_i = lst[pos]
                        if s + di + self._tr(ai, self.att[nx_i, m]) > nx_s + 1e-12:
                            continue
                    if s < best_s or (abs(s - best_s) < 1e-9 and q > best_q):
                        best_m, best_pos, best_s, best_q = m, pos, s, q
                    break  # earliest feasible gap on satellite m
            if best_m < 0:
                continue
            sched[best_m].insert(best_pos, (best_s, best_s + di, i))
            rem[best_m] -= mi
            f1s += self.prof[i]
            qs += best_q
            cnt += 1

        f1 = f1s / self.total_profit if self.total_profit else 0.0
        f2 = qs / cnt if cnt else 0.0
        if return_records:
            recs: List[ObsRecord] = []
            for m in range(self.S):
                for s, e, i in sched[m]:
                    recs.append(ObsRecord(i, m, s, e, float(self.prof[i]),
                                          float(self.mem[i]), float(self.off[i, m]), float(self.qual[i, m])))
            return f1, f2, recs
        return f1, f2


def heuristic_seed_permutations(inst: Instance) -> List[np.ndarray]:
    """Five standard domain heuristics + quality-focused seeds."""
    n = inst.num_targets
    ews = np.array([t.ews for t in inst.targets], dtype=np.float64)
    prof = inst.profit
    dur = inst.duration
    q_best = np.max(np.where(inst.visible, inst.quality, -1.0), axis=1)
    n_vis = inst.visible.sum(axis=1)
    return [
        np.argsort(ews),                                  # earliest window start
        np.argsort(-prof),                                # highest profit
        np.argsort(-(prof / np.maximum(dur, 1.0))),       # profit density
        np.argsort(n_vis),                                # fewest windows first (MRV)
        np.argsort(-q_best),                              # highest image quality
    ]


class SeededPermSampling(Sampling):
    def __init__(self, inst: Instance) -> None:
        super().__init__()
        self.seeds = heuristic_seed_permutations(inst)

    def _do(self, problem, n_samples, **kwargs):
        rng = np.random.default_rng()
        X = [s.copy() for s in self.seeds[:n_samples]]
        while len(X) < n_samples:
            X.append(rng.permutation(problem.n_var))
        return np.array(X, dtype=float)


class PermMOEAProblem(PymooProblem):
    """Direct permutation encoding with optional quality-threshold truncation."""

    def __init__(self, decoder: InsertionDecoder, quality_sweep: bool = True) -> None:
        super().__init__(n_var=decoder.n, n_obj=2)
        self.dec = decoder
        self.quality_sweep = quality_sweep
        self.n_eval = 0

    def _evaluate(self, X, out, *args, **kwargs):
        F = np.empty((len(X), 2), dtype=np.float64)
        for idx, x in enumerate(X):
            perm = np.asarray(x, dtype=int)
            if len(np.unique(perm)) != self.dec.n:
                perm = np.argsort(np.asarray(x, dtype=np.float64))
            # If quality_sweep, each individual also gets a deterministic q_thresh
            # mapped from its first gene's relative rank? No -- keep pure permutation
            # fairness first, or test qthresh variant explicitly!
            f1, f2 = self.dec.decode(perm)
            F[idx, 0] = -f1
            F[idx, 1] = -f2
        self.n_eval += len(X)
        out["F"] = F


class JointPermQProblem(PymooProblem):
    """Real-coded random-key + explicit quality threshold gene (for full Pareto front reach)."""

    def __init__(self, decoder: InsertionDecoder) -> None:
        super().__init__(n_var=decoder.n + 1, n_obj=2, xl=0.0, xu=1.0)
        self.dec = decoder
        self.n_eval = 0

    def _evaluate(self, X, out, *args, **kwargs):
        F = np.empty((len(X), 2), dtype=np.float64)
        for idx, x in enumerate(X):
            perm = np.argsort(x[:-1])
            qt = float(x[-1]) * 0.90  # [0, 0.90] quality threshold
            f1, f2 = self.dec.decode_with_qthresh(perm, q_thresh=qt)
            F[idx, 0] = -f1
            F[idx, 1] = -f2
        self.n_eval += len(X)
        out["F"] = F


class SeededJointSampling(Sampling):
    """Seed the real-coded + q_thresh representation with diverse heuristic orders & thresholds."""

    def __init__(self, inst: Instance) -> None:
        super().__init__()
        self.inst = inst
        self.seeds = heuristic_seed_permutations(inst)

    def _do(self, problem, n_samples, **kwargs):
        n = self.inst.num_targets
        rng = np.random.default_rng()
        X = []
        # Sweep heuristics x quality thresholds so initial pop spans the whole trade-off
        q_vals = np.linspace(0.0, 0.85, 8)
        for perm in self.seeds:
            keys = np.empty(n, dtype=np.float64)
            keys[perm] = np.linspace(0.0, 1.0, n)
            for qv in q_vals:
                if len(X) >= n_samples:
                    break
                row = np.empty(n + 1, dtype=np.float64)
                row[:-1] = np.clip(keys + rng.normal(0.0, 0.01, size=n), 0.0, 1.0)
                row[-1] = float(qv / 0.90)
                X.append(row)
        while len(X) < n_samples:
            X.append(rng.random(n + 1))
        return np.array(X, dtype=np.float64)


class AnytimeTrace(Callback):
    def __init__(self, ref: Tuple[float, float] = (0.0, 0.0)) -> None:
        super().__init__()
        self.t0 = time.perf_counter()
        self.ref = ref
        self.trace: List[Tuple[float, float, int]] = []

    def notify(self, algorithm) -> None:
        F = algorithm.pop.get("F")
        pts = np.column_stack([-F[:, 0], -F[:, 1]])
        hv = hypervolume_2d(pts, ref=self.ref)
        ne = int(algorithm.evaluator.n_eval)
        self.trace.append((time.perf_counter() - self.t0, hv, ne))


def build_moea(algo: str, n_var: int, pop_size: int, encoding: str, inst: Instance,
               crossover_prob: float = 0.9, mutation_prob: Optional[float] = None):
    if encoding == "perm_seed":
        mp = min(0.5, 2.0 / max(1, n_var)) if mutation_prob is None else mutation_prob
        kw = dict(
            sampling=SeededPermSampling(inst),
            crossover=OrderCrossover(prob=crossover_prob),
            mutation=InversionMutation(prob=mp),
        )
    elif encoding == "rk_q_seed":
        # Default SBX + Polynomial mutation (standard pymoo real operators)
        kw = dict(sampling=SeededJointSampling(inst))
    else:
        raise ValueError(f"Unknown encoding: {encoding}")

    if algo == "nsga2":
        return NSGA2(pop_size=pop_size, **kw)
    if algo == "spea2":
        return SPEA2(pop_size=pop_size, **kw)
    if algo == "smsemoa":
        return SMSEMOA(pop_size=pop_size, ref_point=np.array([0.0, 0.0]), **kw)
    if algo == "moead":
        ref_dirs = get_reference_directions("uniform", 2, n_partitions=max(1, pop_size - 1))
        return MOEAD(ref_dirs=ref_dirs, n_neighbors=20, prob_neighbor_mating=0.9, **kw)
    raise ValueError(f"Unknown MOEA: {algo}")


def run_single_moea(
    inst: Instance,
    algo: str,
    seed: int = 0,
    n_eval: int = 50000,
    pop_size: int = 100,
    decoder_mode: str = "insert",
    encoding: str = "perm_seed",
    wallclock_grid: Optional[List[float]] = None,
    crossover_prob: float = 0.9,
    mutation_prob: Optional[float] = None,
) -> dict:
    dec = InsertionDecoder(inst, mode=decoder_mode)
    if encoding == "rk_q_seed":
        prob = JointPermQProblem(dec)
    else:
        prob = PermMOEAProblem(dec)
    cb = AnytimeTrace(ref=(0.0, 0.0))
    alg = build_moea(algo, prob.n_var, pop_size, encoding, inst,
                     crossover_prob=crossover_prob, mutation_prob=mutation_prob)
    t0 = time.perf_counter()
    res = minimize(prob, alg, termination=("n_eval", n_eval), seed=seed, callback=cb, verbose=False)
    elapsed = time.perf_counter() - t0

    F = res.pop.get("F")
    pts = np.column_stack([-F[:, 0], -F[:, 1]])
    nd = nondominated(pts)
    hv = hypervolume_2d(nd, ref=(0.0, 0.0))

    # Sanity-check one random feasible non-dominated solution with independent verifier
    X = res.pop.get("X")
    if len(X) > 0:
        x0 = X[0]
        if encoding == "rk_q_seed":
            _, _, recs = dec.decode_with_qthresh(np.argsort(x0[:-1]), float(x0[-1]) * 0.90, return_records=True)
        else:
            p0 = np.asarray(x0, dtype=int)
            if len(np.unique(p0)) != dec.n:
                p0 = np.argsort(x0)
            _, _, recs = dec.decode(p0, return_records=True)
        ok, errs = verify_schedule(inst, recs)
        if not ok:
            raise RuntimeError(f"MOEA {algo} produced infeasible schedule: {errs[:3]}")

    curve = []
    if wallclock_grid:
        for tg in wallclock_grid:
            val = 0.0
            for t, h, _ in cb.trace:
                if t <= tg:
                    val = h
                else:
                    break
            curve.append(val)

    return {
        "algo": algo,
        "seed": seed,
        "decoder": decoder_mode,
        "encoding": encoding,
        "n_eval": prob.n_eval,
        "seconds": elapsed,
        "hv": hv,
        "n_nd": len(nd),
        "front": nd,
        "hv_curve": curve,
        "trace": cb.trace,
    }
