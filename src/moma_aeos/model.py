"""Shared objective definitions, quality mappings, and independent schedule verifier."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from .data import Instance


QUALITY_MAPS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "linear": lambda theta_deg: 1.0 - np.clip(theta_deg / 90.0, 0.0, 1.0),
    "cos": lambda theta_deg: np.cos(np.deg2rad(np.clip(theta_deg, 0.0, 90.0))),
    "cos2": lambda theta_deg: np.cos(np.deg2rad(np.clip(theta_deg, 0.0, 90.0))) ** 2,
}


@dataclass(frozen=True)
class ObsRecord:
    target_idx: int
    sat_idx: int
    start: float
    end: float
    profit: float
    memory: float
    offnadir_deg: float
    quality: float


def evaluate_schedule(
    inst: Instance,
    records: Sequence[ObsRecord],
    quality_map: str = "linear",
) -> Tuple[float, float]:
    """Return (f1, f2), both maximized in [0, 1]."""
    if not records:
        return 0.0, 0.0
    f1 = float(sum(r.profit for r in records) / inst.total_profit) if inst.total_profit > 0 else 0.0
    qfn = QUALITY_MAPS[quality_map]
    angs = np.array([r.offnadir_deg for r in records], dtype=np.float64)
    f2 = float(np.mean(qfn(angs)))
    return f1, f2


def verify_schedule(
    inst: Instance,
    records: Sequence[ObsRecord],
    tol: float = 1e-6,
) -> Tuple[bool, List[str]]:
    """Independently check EVERY physical and operational constraint.

    Checks:
      1. Uniqueness: each target observed at most once.
      2. Visibility window: ws_{mi} <= st_i and st_i + d_i <= we_{mi}.
      3. Observation duration: end - start == d_i.
      4. Attitude maneuver precedence: st_j >= end_i + trans_{mij} (initial attitude = 0).
      5. Per-orbit onboard storage: sum_{i in sat m} mem_i <= M_max.
    """
    errors: List[str] = []
    seen = set()
    by_sat: Dict[int, List[ObsRecord]] = {m: [] for m in range(inst.num_satellites)}

    for rec in records:
        i, m = rec.target_idx, rec.sat_idx
        if i in seen:
            errors.append(f"duplicate target idx={i}")
        seen.add(i)
        if not (0 <= m < inst.num_satellites) or not (0 <= i < inst.num_targets):
            errors.append(f"invalid index (i={i}, m={m})")
            continue
        if not inst.visible[i, m]:
            errors.append(f"invisible window (i={i}, m={m})")
            continue
        ws, we = inst.ws[i, m], inst.we[i, m]
        dur = inst.duration[i]
        if rec.start < ws - tol or rec.end > we + tol:
            errors.append(f"window violation (i={i}, m={m}): [{rec.start:.3f},{rec.end:.3f}] not in [{ws:.3f},{we:.3f}]")
        if abs((rec.end - rec.start) - dur) > tol:
            errors.append(f"duration mismatch (i={i}, m={m}): {rec.end - rec.start:.3f} != {dur:.3f}")
        by_sat[m].append(rec)

    zero_att = np.zeros(3, dtype=np.float64)
    for m, recs in by_sat.items():
        if not recs:
            continue
        mem_used = sum(inst.memory[r.target_idx] for r in recs)
        if mem_used > inst.memory_capacity + tol:
            errors.append(f"storage violation on sat {m}: {mem_used:.2f} > {inst.memory_capacity:.2f}")
        recs_sorted = sorted(recs, key=lambda r: r.start)
        prev_end = 0.0
        prev_att = zero_att
        for r in recs_sorted:
            tr = inst.transition_time(m, prev_att, r.target_idx)
            if r.start < prev_end + tr - tol:
                errors.append(
                    f"slew violation on sat {m} target {r.target_idx}: "
                    f"start={r.start:.4f} < prev_end({prev_end:.4f})+tr({tr:.4f})={prev_end+tr:.4f}"
                )
            prev_end = r.end
            prev_att = inst.angles[r.target_idx, m]

    return (len(errors) == 0), errors


def scalar_potential(f1: float, f2: float, w1: float, mode: str = "linear", rho: float = 1e-3) -> float:
    """Scalarized potential Phi(Gamma) with ideal point z* = (1, 1) and Phi(empty) = 0 offset."""
    w2 = 1.0 - w1
    if mode == "linear":
        return float(w1 * f1 + w2 * f2)
    if mode == "atc":
        # Shifted so Phi_atc(0, 0) = 0; preserves exact telescoping:
        # sum_t r_t = Phi_atc(f1_T, f2_T) - Phi_atc(0, 0).
        def raw_atc(a: float, b: float) -> float:
            d1, d2 = 1.0 - a, 1.0 - b
            return -(max(w1 * d1, w2 * d2) + rho * (w1 * d1 + w2 * d2))
        return float(raw_atc(f1, f2) - raw_atc(0.0, 0.0))
    raise ValueError(f"Unknown scalarization mode: {mode}")
