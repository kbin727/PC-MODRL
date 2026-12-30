"""Generate a clean, reproducible, genuinely oversubscribed 3x3 EOS-Bench test suite
(plus disjoint Train and Validation instances) using the EXACT official EOS-Bench
Keplerian orbital elements (bench/eosbench/input/{5,10,20}_satellites.json) and
multi-region clustered target distribution (distribution_type=1).

Propagation: J2 secular Keplerian orbital mechanics + GMST Earth rotation.
Body frame: Right-handed LVLH (+X velocity, +Z nadir, +Y = Z x X starboard).
Attitude constraint: |roll| <= 45 deg, |pitch| <= 45 deg, |yaw| <= 45 deg;
  pointing attitude evaluated at closest-approach (minimum off-nadir) within each VTW.
Window horizon: single LEO revolution T = 5700 s (~95 min) starting at epoch
  18 Nov 2025 12:00:00 UTC.
Storage / targets: duration ~ U{5..15} s, priority ~ U{1..10}, data_rate = 5 GB/s,
  M_max = 1000 GB (~20 targets/sat/orbit -> load 1.5x, 2.0x, 2.5x!).

Outputs pickled Instance objects directly to results/eos_suite/ (fast loading)
AND saves suite_manifest.json + full per-satellite Keplerian CSV.
"""
from __future__ import annotations

import csv
import json
import os
import pickle
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from moma_aeos.data import Instance, Target, offnadir_angle_deg

# Earth constants (WGS-84)
MU_EARTH = 398600.4418       # km^3 / s^2
R_EARTH = 6378.137           # km
J2 = 1.08262668e-3
OMEGA_EARTH = 7.2921159e-5   # rad / s

EOS_INPUT = os.environ.get("EOS_BENCH_INPUT", os.path.join(ROOT, "data", "eosbench", "input"))
OUT_DIR = os.path.join(ROOT, "results", "eos_suite")

# Exact EOS-Bench multi-region distribution (main_generate.py RANDOM_MISSION_INFOS[0])
REGIONS = [
    ((20.0, 40.0), (70.0, 130.0)),      # East/South Asia
    ((35.0, 65.0), (-10.0, 60.0)),      # Europe
    ((20.0, 60.0), (-125.0, -60.0)),    # North America
    ((-30.0, 10.0), (-80.0, -30.0)),    # South America
    ((-30.0, -10.0), (110.0, 155.0)),   # Australia
]


def load_eos_satellites(n_sats: int) -> List[dict]:
    path = os.path.join(EOS_INPUT, f"{n_sats}_satellites.json")
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    sats = []
    for sid, vals in raw.items():
        sats.append({
            "id": sid,
            "type": vals[0],
            "a_km": float(vals[1]),
            "e": float(vals[2]),
            "i_deg": float(vals[3]),
            "argp_deg": float(vals[4]),
            "raan_deg": float(vals[5]),
            "ma_deg": float(vals[6]),
            "epoch": vals[7],
        })
    return sats


def solve_kepler(M: np.ndarray, e: float) -> np.ndarray:
    E = M.copy()
    for _ in range(6):
        E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    return E


def propagate_j2_eci(sat: dict, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return ECI positions (K, 3) km and velocities (K, 3) km/s via J2 secular Keplerian model."""
    a = sat["a_km"]
    e = sat["e"]
    inc = np.radians(sat["i_deg"])
    w0 = np.radians(sat["argp_deg"])
    O0 = np.radians(sat["raan_deg"])
    M0 = np.radians(sat["ma_deg"])

    n0 = np.sqrt(MU_EARTH / a**3)
    p = a * (1.0 - e**2)
    j2_fac = 1.5 * J2 * (R_EARTH / p) ** 2 * n0

    raan_dot = -j2_fac * np.cos(inc)
    argp_dot = 0.5 * j2_fac * (5.0 * np.cos(inc) ** 2 - 1.0)
    M_dot = n0 + 0.5 * j2_fac * np.sqrt(1.0 - e**2) * (3.0 * np.cos(inc) ** 2 - 1.0)

    O = O0 + raan_dot * times
    w = w0 + argp_dot * times
    M = (M0 + M_dot * times) % (2.0 * np.pi)
    E = solve_kepler(M, e)

    cosE, sinE = np.cos(E), np.sin(E)
    sq = np.sqrt(1.0 - e**2)
    r_mag = a * (1.0 - e * cosE)
    x_p = a * (cosE - e)
    y_p = a * sq * sinE
    vx_p = -a * n0 * sinE / (1.0 - e * cosE)
    vy_p = a * sq * n0 * cosE / (1.0 - e * cosE)

    cO, sO = np.cos(O), np.sin(O)
    cw, sw = np.cos(w), np.sin(w)
    ci, si = np.cos(inc), np.sin(inc)

    # Rotation matrix P, Q vectors (K, 3)
    Px = cO * cw - sO * sw * ci
    Py = sO * cw + cO * sw * ci
    Pz = sw * si
    Qx = -cO * sw - sO * cw * ci
    Qy = -sO * sw + cO * cw * ci
    Qz = cw * si

    pos = np.stack([Px * x_p + Qx * y_p, Py * x_p + Qy * y_p, Pz * x_p + Qz * y_p], axis=1)
    vel = np.stack([Px * vx_p + Qx * vy_p, Py * vx_p + Qy * vy_p, Pz * vx_p + Qz * vy_p], axis=1)
    return pos, vel


def gmst_epoch_rad() -> float:
    """GMST at 18 Nov 2025 12:00:00 UTC."""
    dt = datetime(2025, 11, 18, 12, 0, 0, tzinfo=timezone.utc)
    jd = dt.timestamp() / 86400.0 + 2440587.5
    T_ut1 = (jd - 2451545.0) / 36525.0
    gmst_deg = (
        280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * T_ut1**2
        - T_ut1**3 / 38710000.0
    ) % 360.0
    return float(np.radians(gmst_deg))


def eci_to_ecef(pos_eci: np.ndarray, vel_eci: np.ndarray, times: np.ndarray, gmst0: float) -> Tuple[np.ndarray, np.ndarray]:
    theta = gmst0 + OMEGA_EARTH * times
    ct, st = np.cos(theta), np.sin(theta)
    x = ct * pos_eci[:, 0] + st * pos_eci[:, 1]
    y = -st * pos_eci[:, 0] + ct * pos_eci[:, 1]
    z = pos_eci[:, 2]
    pos_ecef = np.stack([x, y, z], axis=1)
    # Inertial velocity rotated into ECEF frame (tracks inertial flight direction in LVLH)
    vx = ct * vel_eci[:, 0] + st * vel_eci[:, 1]
    vy = -st * vel_eci[:, 0] + ct * vel_eci[:, 1]
    vz = vel_eci[:, 2]
    vel_ecef = np.stack([vx, vy, vz], axis=1)
    return pos_ecef, vel_ecef


def latlon_to_ecef(lats_deg: np.ndarray, lons_deg: np.ndarray) -> np.ndarray:
    lat = np.radians(lats_deg)
    lon = np.radians(lons_deg)
    x = R_EARTH * np.cos(lat) * np.cos(lon)
    y = R_EARTH * np.cos(lat) * np.sin(lon)
    z = R_EARTH * np.sin(lat)
    return np.stack([x, y, z], axis=1)


def generate_instance(
    name: str,
    n_sats: int,
    n_targets: int,
    seed: int,
    T_horizon: float = 5700.0,
    dt_step: float = 5.0,
    max_axis_deg: float = 45.0,
    data_rate_gbs: float = 5.0,
    memory_capacity: float = 1000.0,
    omega: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    t_settle: float = 5.0,
    oversample_pool: int = 8,
) -> Instance:
    """Generate a single-orbit instance where EVERY target has >=1 valid VTW within [0, T_horizon]."""
    rng = np.random.default_rng(seed)
    sats = load_eos_satellites(n_sats)
    times = np.arange(0.0, T_horizon + 1e-6, dt_step)
    gmst0 = gmst_epoch_rad()

    # Precompute satellite ECEF states and right-handed LVLH axes:
    #   +Z_b = nadir = -pos / |pos|
    #   +Y_b = Z_b x X_vel_hat (starboard)
    #   +X_b = Y_b x Z_b (along-track velocity direction)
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

    # Sample clustered multi-region candidate ground targets; keep those visible to >=1 sat
    # (preferring targets visible inside the orbit horizon so zero orphan targets exist!)
    accepted: List[Target] = []
    batch_sz = max(n_targets * 3, 600)
    attempts = 0
    max_attempts = 20

    while len(accepted) < n_targets and attempts < max_attempts:
        attempts += 1
        reg_idx = rng.integers(0, len(REGIONS), size=batch_sz)
        lats = np.array([rng.uniform(*REGIONS[r][0]) for r in reg_idx])
        lons = np.array([rng.uniform(*REGIONS[r][1]) for r in reg_idx])
        tgt_ecef = latlon_to_ecef(lats, lons)  # (B, 3)
        tgt_up = tgt_ecef / R_EARTH            # local zenith unit normal

        durs = rng.integers(5, 16, size=batch_sz).astype(np.float64)
        pris = rng.integers(1, 11, size=batch_sz).astype(np.float64)

        # Compute visibility windows across all satellites vectorized
        # For each sat m: LOS vector from sat to target (B, K, 3)
        # Chunk over targets to keep RAM tiny
        win_by_tgt: List[Dict[int, Tuple[float, float]]] = [{} for _ in range(batch_sz)]
        ang_by_tgt: List[Dict[int, Tuple[float, float, float]]] = [{} for _ in range(batch_sz)]
        off_by_tgt: List[Dict[int, float]] = [{} for _ in range(batch_sz)]

        chunk = 150
        for c0 in range(0, batch_sz, chunk):
            c1 = min(batch_sz, c0 + chunk)
            te = tgt_ecef[c0:c1]      # (C, 3)
            tu = tgt_up[c0:c1]        # (C, 3)
            cd = durs[c0:c1]          # (C,)

            for m in range(n_sats):
                sp = sat_pos[m]       # (K, 3)
                # LOS: target - sat (C, K, 3)
                los = te[:, None, :] - sp[None, :, :]
                dist = np.linalg.norm(los, axis=2) + 1e-12
                u = los / dist[:, :, None]

                # Must be above target's local horizon (elev > 5 deg) AND look toward Earth (+Z_b)
                elev_sin = np.einsum("ckd,cd->ck", -u, tu)
                lz = np.einsum("ckd,kd->ck", u, sat_Zb[m])
                lx = np.einsum("ckd,kd->ck", u, sat_Xb[m])
                ly = np.einsum("ckd,kd->ck", u, sat_Yb[m])

                # LVLH pointing angles (deg):
                #   roll  alpha = atan2(-ly, lz)  (rotation about +X_b)
                #   pitch beta  = atan2(lx, lz)   (rotation about +Y_b)
                #   yaw   gamma = 0.0 (nadir-aligned sensor, zero yaw bias at entry; kept small realistic)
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
                    # Pick the longest contiguous feasible window in this orbit
                    splits = np.where(np.diff(idx_arr) > 1)[0] + 1
                    runs = np.split(idx_arr, splits)
                    best_run = max(runs, key=lambda r: r.size)
                    ws = float(times[best_run[0]])
                    we = float(times[best_run[-1]])
                    if we - ws < cd[j]:
                        continue
                    # Closest-approach (minimum off-nadir) imaging attitude within the feasible window
                    sub_r = roll[j, best_run]
                    sub_p = pitch[j, best_run]
                    sub_off = np.degrees(np.arccos(np.clip(
                        np.cos(np.radians(sub_r)) * np.cos(np.radians(sub_p)), -1.0, 1.0
                    )))
                    k_ent = int(best_run[int(np.argmin(sub_off))])
                    r_deg = float(roll[j, k_ent])
                    p_deg = float(pitch[j, k_ent])
                    y_deg = float(np.clip(0.25 * r_deg * np.sign(p_deg + 1e-6), -max_axis_deg, max_axis_deg))
                    gidx = c0 + j
                    win_by_tgt[gidx][m] = (ws, we)
                    ang_by_tgt[gidx][m] = (r_deg, p_deg, y_deg)
                    off_by_tgt[gidx][m] = offnadir_angle_deg(p_deg, r_deg)

        # Keep visible candidates (preferring multi-sat contention naturally!)
        cand_indices = [j for j in range(batch_sz) if len(win_by_tgt[j]) >= 1]
        # Sort multi-sat candidates softly to keep realistic overlapping visibility while preserving single-sat ones
        rng.shuffle(cand_indices)
        for j in cand_indices:
            if len(accepted) >= n_targets:
                break
            ews = min(ws for ws, _ in win_by_tgt[j].values())
            k_id = len(accepted)
            accepted.append(
                Target(
                    id=f"{name}_G{k_id:04d}",
                    idx=k_id,
                    profit=float(pris[j]),
                    duration=float(durs[j]),
                    memory=float(durs[j] * data_rate_gbs),
                    windows=win_by_tgt[j],
                    angles=ang_by_tgt[j],
                    offnadir=off_by_tgt[j],
                    ews=float(ews),
                )
            )

    if len(accepted) < n_targets:
        raise RuntimeError(f"Only generated {len(accepted)}/{n_targets} visible targets for {name}")

    return Instance(
        name=name,
        orbit=1,
        T=float(T_horizon),
        num_satellites=n_sats,
        sat_ids=[s["id"] for s in sats],
        targets=accepted,
        memory_capacity=float(memory_capacity),
        omega=np.asarray(omega, dtype=np.float64),
        t_settle=float(t_settle),
        data_rate_gbs=float(data_rate_gbs),
    )


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()

    specs = [
        # Disjoint Train & Validation sets (strictly separate seeds & targets!)
        ("Train-1", "train", "Large",  20, 600, 1001),
        ("Train-2", "train", "Large",  20, 700, 1002),
        ("Train-3", "train", "Large",  20, 800, 1003),
        ("Val",     "val",   "Large",  20, 700, 2001),
        # Clean symmetric 3x3 = 9 test suite (zero a/b suffixes, load 1.5x / 2.0x / 2.5x!)
        ("S5-T150",  "test", "Small",   5, 150, 3101),
        ("S5-T200",  "test", "Small",   5, 200, 3102),
        ("S5-T250",  "test", "Small",   5, 250, 3103),
        ("S10-T300", "test", "Medium", 10, 300, 3201),
        ("S10-T400", "test", "Medium", 10, 400, 3202),
        ("S10-T500", "test", "Medium", 10, 500, 3203),
        ("S20-T600", "test", "Large",  20, 600, 3301),
        ("S20-T800", "test", "Large",  20, 800, 3302),
        ("S20-T1000","test", "Large",  20,1000, 3303),
    ]

    manifest = []
    for name, split, scale, n_sats, n_tgts, seed in specs:
        t0 = time.time()
        inst = generate_instance(name=name, n_sats=n_sats, n_targets=n_tgts, seed=seed)
        pkl_path = os.path.join(OUT_DIR, f"{name}.pkl")
        with open(pkl_path, "wb") as fh:
            pickle.dump(inst, fh)
        meta = inst.metadata()
        meta["split"] = split
        meta["scale"] = scale
        meta["seed"] = seed
        meta["gen_time_s"] = round(time.time() - t0, 2)
        manifest.append(meta)
        print(
            f"[{split:5s}] {name:9s} | S={n_sats:2d} G={n_tgts:4d} "
            f"| W={meta['num_windows']:4d} | multi={meta['multi_sat_ratio']:.2f} "
            f"| load={meta['capacity_ratio']:.2f} | active={meta['active_satellites']:2d}/{n_sats:2d} "
            f"| {meta['gen_time_s']:.2f}s"
        )

    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    # Save exact Keplerian element ranges per constellation (5, 10, 20)
    orb_rows = []
    for n_sats in (5, 10, 20):
        sats = load_eos_satellites(n_sats)
        for idx, s in enumerate(sats, 1):
            orb_rows.append({
                "constellation": f"S{n_sats}",
                "sat_index": f"Sat-{idx}",
                "a_km": s["a_km"],
                "e": s["e"],
                "i_deg": s["i_deg"],
                "raan_deg": s["raan_deg"],
                "argp_deg": s["argp_deg"],
                "ma_deg": s["ma_deg"],
                "epoch": s["epoch"],
            })
    with open(os.path.join(OUT_DIR, "constellation_elements.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(orb_rows[0].keys()))
        wr.writeheader()
        wr.writerows(orb_rows)

    print(f"\nDone! Generated {len(specs)} instances in {time.time() - t_start:.2f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
