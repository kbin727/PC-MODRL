"""Build a large, strictly disjoint multi-scale EOS-Bench target bank for
on-the-fly training instance sampling (WE-CA-U / MONP style).

Generates thousands of distinct ground targets using the EXACT official
EOS-Bench constellations (5, 10, 20 satellites) and multi-region clustered
distribution (distribution_type=1), with J2 secular Keplerian + GMST
propagation and right-handed LVLH attitude geometry.

Seeds (900005, 900010, 900020) are strictly disjoint from Train (1001-1003),
Val (2001), and Test (3101-3303). Zero test leakage!
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from moma_aeos.data import Instance, Target
from generate_eos_suite import (
    R_EARTH,
    REGIONS,
    eci_to_ecef,
    gmst_epoch_rad,
    latlon_to_ecef,
    load_eos_satellites,
    propagate_j2_eci,
)

OUT_PATH = os.path.join(ROOT, "results", "eos_suite", "train_target_bank.pkl")


def build_bank_for_constellation(
    n_sats: int,
    bank_size: int,
    seed: int,
    T_horizon: float = 5700.0,
    dt_step: float = 5.0,
    max_axis_deg: float = 45.0,
    data_rate_gbs: float = 5.0,
) -> dict:
    rng = np.random.default_rng(seed)
    sats = load_eos_satellites(n_sats)
    sat_ids = [s["id"] for s in sats]
    times = np.arange(0.0, T_horizon + 1e-6, dt_step)
    gmst0 = gmst_epoch_rad()

    sat_pos, sat_Xb, sat_Yb, sat_Zb = [], [], [], []
    for s in sats:
        pe, ve = propagate_j2_eci(s, times)
        pf, vf = eci_to_ecef(pe, ve, times, gmst0)
        z_b = -pf / np.linalg.norm(pf, axis=1, keepdims=True)
        y_b = np.cross(z_b, vf)
        y_b = y_b / np.linalg.norm(y_b, axis=1, keepdims=True)
        x_b = np.cross(y_b, z_b)
        x_b = x_b / np.linalg.norm(x_b, axis=1, keepdims=True)
        sat_pos.append(pf)
        sat_Xb.append(x_b)
        sat_Yb.append(y_b)
        sat_Zb.append(z_b)

    records = []
    batch_sz = 800
    t0 = time.time()
    while len(records) < bank_size:
        reg_idx = rng.integers(0, len(REGIONS), size=batch_sz)
        lats = np.array([rng.uniform(*REGIONS[r][0]) for r in reg_idx])
        lons = np.array([rng.uniform(*REGIONS[r][1]) for r in reg_idx])
        tgt_ecef = latlon_to_ecef(lats, lons)
        tgt_up = tgt_ecef / R_EARTH

        win_by_tgt: List[Dict[int, Tuple[float, float]]] = [{} for _ in range(batch_sz)]
        ang_by_tgt: List[Dict[int, Tuple[float, float, float]]] = [{} for _ in range(batch_sz)]
        off_by_tgt: List[Dict[int, float]] = [{} for _ in range(batch_sz)]

        chunk = 200
        for c0 in range(0, batch_sz, chunk):
            c1 = min(batch_sz, c0 + chunk)
            te = tgt_ecef[c0:c1]
            tu = tgt_up[c0:c1]
            for m in range(n_sats):
                sp = sat_pos[m]
                los = te[:, None, :] - sp[None, :, :]
                dist = np.linalg.norm(los, axis=2) + 1e-12
                u = los / dist[:, :, None]
                elev_sin = np.einsum("ckd,cd->ck", -u, tu)
                lz = np.einsum("ckd,kd->ck", u, sat_Zb[m])
                lx = np.einsum("ckd,kd->ck", u, sat_Xb[m])
                ly = np.einsum("ckd,kd->ck", u, sat_Yb[m])
                roll = np.degrees(np.arctan2(-ly, np.maximum(lz, 1e-9)))
                pitch = np.degrees(np.arctan2(lx, np.maximum(lz, 1e-9)))
                feas = (
                    (elev_sin > np.sin(np.radians(5.0)))
                    & (lz > 0.0)
                    & (np.abs(roll) <= max_axis_deg)
                    & (np.abs(pitch) <= max_axis_deg)
                )
                for j in range(c1 - c0):
                    idx_arr = np.flatnonzero(feas[j])
                    if idx_arr.size == 0:
                        continue
                    splits = np.where(np.diff(idx_arr) > 1)[0] + 1
                    runs = np.split(idx_arr, splits)
                    best_run = max(runs, key=lambda r: r.size)
                    ws = float(times[best_run[0]])
                    we = float(times[best_run[-1]])
                    if we - ws < 15.0:
                        continue
                    sub_r = roll[j, best_run]
                    sub_p = pitch[j, best_run]
                    sub_off = np.degrees(np.arccos(np.clip(
                        np.cos(np.radians(sub_r)) * np.cos(np.radians(sub_p)), -1.0, 1.0
                    )))
                    k_best = int(np.argmin(sub_off))
                    g_idx = c0 + j
                    win_by_tgt[g_idx][m] = (ws, we)
                    ang_by_tgt[g_idx][m] = (float(sub_r[k_best]), float(sub_p[k_best]), 0.0)
                    off_by_tgt[g_idx][m] = float(sub_off[k_best])

        for j in range(batch_sz):
            if win_by_tgt[j]:
                records.append({
                    "windows": win_by_tgt[j],
                    "angles": ang_by_tgt[j],
                    "offnadir": off_by_tgt[j],
                    "ews": float(min(v[0] for v in win_by_tgt[j].values())),
                })
                if len(records) >= bank_size:
                    break

    print(f"S{n_sats:2d} bank: {len(records)} distinct visible targets generated in {time.time()-t0:.1f}s", flush=True)
    return {"n_sats": n_sats, "sat_ids": sat_ids, "T": T_horizon, "records": records}


def sample_instance_from_bank(
    bank: dict,
    n_targets: int,
    rng: np.random.Generator,
    name: str = "dyn",
    data_rate_gbs: float = 5.0,
    memory_capacity: float = 1000.0,
) -> Instance:
    """Sample a fresh random EOS-Bench Instance in < 1 ms (random subset + random dur/priority)."""
    recs = bank["records"]
    idxs = rng.choice(len(recs), size=n_targets, replace=False)
    targets: List[Target] = []
    durs = rng.integers(5, 16, size=n_targets).astype(np.float64)
    pris = rng.integers(1, 11, size=n_targets).astype(np.float64)
    for k, ri in enumerate(idxs):
        r = recs[int(ri)]
        d = float(durs[k])
        targets.append(Target(
            id=f"T{k+1}",
            idx=k,
            profit=float(pris[k]),
            duration=d,
            memory=d * data_rate_gbs,
            windows=r["windows"],
            angles=r["angles"],
            offnadir=r["offnadir"],
            ews=r["ews"],
        ))
    return Instance(
        name=name,
        orbit=0,
        T=bank["T"],
        num_satellites=bank["n_sats"],
        sat_ids=bank["sat_ids"],
        targets=targets,
        memory_capacity=memory_capacity,
        data_rate_gbs=data_rate_gbs,
    )


def main() -> None:
    banks = {
        5: build_bank_for_constellation(5, 3000, seed=900005),
        10: build_bank_for_constellation(10, 4500, seed=900010),
        20: build_bank_for_constellation(20, 6000, seed=900020),
    }
    with open(OUT_PATH, "wb") as fh:
        pickle.dump(banks, fh)
    print(f"Saved target bank -> {OUT_PATH} ({os.path.getsize(OUT_PATH)/1024/1024:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
