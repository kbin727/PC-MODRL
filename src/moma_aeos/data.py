"""Public EOS-Bench dataset loader, orbit splitter, and multi-scale subset builder."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np


def _parse_iso(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def offnadir_angle_deg(pitch_deg: float, roll_deg: float) -> float:
    """Off-nadir pointing angle theta = arccos(cos(roll) * cos(pitch)) in degrees."""
    r = np.radians(roll_deg)
    p = np.radians(pitch_deg)
    return float(np.degrees(np.arccos(np.clip(np.cos(r) * np.cos(p), -1.0, 1.0))))


@dataclass
class Target:
    id: str
    idx: int
    profit: float
    duration: float
    memory: float
    # satellite_index -> (ws, we) in [0, T]; infeasible satellites are absent
    windows: Dict[int, Tuple[float, float]]
    # satellite_index -> (roll_deg, pitch_deg, yaw_deg) at window entry
    angles: Dict[int, Tuple[float, float, float]]
    # satellite_index -> off-nadir angle in degrees
    offnadir: Dict[int, float]
    ews: float


@dataclass
class Instance:
    name: str
    orbit: int
    T: float
    num_satellites: int
    sat_ids: List[str]
    targets: List[Target]
    memory_capacity: float
    omega: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0], dtype=np.float64))
    t_settle: float = 5.0
    data_rate_gbs: float = 5.0
    t0_epoch: float = 0.0

    def __post_init__(self) -> None:
        self.num_targets = len(self.targets)
        self.total_profit = float(sum(t.profit for t in self.targets))
        self.total_memory = float(sum(t.memory for t in self.targets))
        self.max_profit = float(max((t.profit for t in self.targets), default=1.0)) or 1.0
        self.max_duration = float(max((t.duration for t in self.targets), default=60.0)) or 60.0
        self.max_memory = float(max((t.memory for t in self.targets), default=1.0)) or 1.0

        # Dense float64 arrays for fast exact lookup across Env, MOEAs, and Gurobi
        n, m = self.num_targets, self.num_satellites
        self.profit = np.array([t.profit for t in self.targets], dtype=np.float64)
        self.duration = np.array([t.duration for t in self.targets], dtype=np.float64)
        self.memory = np.array([t.memory for t in self.targets], dtype=np.float64)
        self.ws = np.full((n, m), self.T + 1.0, dtype=np.float64)
        self.we = np.full((n, m), self.T + 1.0, dtype=np.float64)
        self.visible = np.zeros((n, m), dtype=bool)
        self.angles = np.zeros((n, m, 3), dtype=np.float64)  # (roll, pitch, yaw)
        self.offnadir = np.full((n, m), 90.0, dtype=np.float64)
        self.quality = np.zeros((n, m), dtype=np.float64)

        for i, tgt in enumerate(self.targets):
            for s, (ws, we) in tgt.windows.items():
                self.ws[i, s] = ws
                self.we[i, s] = we
                self.visible[i, s] = True
                self.angles[i, s] = tgt.angles[s]
                th = tgt.offnadir[s]
                self.offnadir[i, s] = th
                self.quality[i, s] = 1.0 - np.clip(th / 90.0, 0.0, 1.0)

        # Precompute per-satellite slew matrix? Only computed lazily for speed on large instances
        self.active_satellites = int(np.sum(self.visible.any(axis=0)))
        self.multi_sat_share = float(np.mean(self.visible.sum(axis=1) >= 2)) if n else 0.0

    def transition_time(self, m: int, prev_att: np.ndarray, target_idx: int) -> float:
        """Eq. (3): max(|d_roll|/omega_x, |d_pitch|/omega_y, |d_yaw|/omega_z) + t_settle."""
        d = np.abs(self.angles[target_idx, m] - prev_att)
        return float(np.max(d / self.omega) + self.t_settle)

    def metadata(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "orbit": self.orbit,
            "T_s": round(self.T, 1),
            "num_satellites": self.num_satellites,
            "active_satellites": self.active_satellites,
            "num_targets": self.num_targets,
            "num_windows": int(self.visible.sum()),
            "multi_sat_ratio": round(self.multi_sat_share, 4),
            "memory_capacity_gb": self.memory_capacity,
            "total_memory_gb": round(self.total_memory, 1),
            "capacity_ratio": round(self.total_memory / max(1.0, self.num_satellites * self.memory_capacity), 4),
            "total_profit": self.total_profit,
            "omega": self.omega.tolist(),
            "t_settle_s": self.t_settle,
        }


def load_raw_scenario(scenario_path: str) -> dict:
    with open(scenario_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def list_orbits(raw: dict) -> List[int]:
    orbits = set()
    for w in raw["observation_windows"]:
        for tw in w["time_windows"]:
            orbits.add(int(tw.get("orbit_number", 0)))
    return sorted(orbits)


def build_instance(
    raw: dict,
    orbit: int,
    omega: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    t_settle: float = 5.0,
    data_rate_gbs: float = 5.0,
    memory_capacity: Optional[float] = None,
    sat_indices: Optional[List[int]] = None,
    max_targets: Optional[int] = None,
    target_ids: Optional[List[str]] = None,
    name: Optional[str] = None,
    seed: int = 0,
) -> Instance:
    """Build a single-orbit Instance from a loaded EOS-Bench scenario dict.

    Angle convention (right-handed LVLH body frame):
      angles[i, s] = (alpha=roll about X, beta=pitch about Y, gamma=yaw about Z).
    """
    missions = {m["id"]: m for m in raw["missions"]}
    all_sats = raw["satellites"]
    if sat_indices is None:
        sel_sats = list(range(len(all_sats)))
    else:
        sel_sats = list(sat_indices)
    sat_id_map = {all_sats[s]["id"]: local_idx for local_idx, s in enumerate(sel_sats)}
    sat_ids = [all_sats[s]["id"] for s in sel_sats]
    n_sats = len(sel_sats)

    if memory_capacity is None:
        caps = [float(all_sats[s]["satellite_specs"]["max_data_storage_GB"]) for s in sel_sats]
        memory_capacity = min(caps)

    allowed_targets = set(target_ids) if target_ids is not None else None

    rows = []
    for w in raw["observation_windows"]:
        sid = w["satellite_id"]
        if sid not in sat_id_map:
            continue
        mid = w["mission_id"]
        if allowed_targets is not None and mid not in allowed_targets:
            continue
        dur = float(missions[mid]["observation_requirement"]["duration_s"])
        local_s = sat_id_map[sid]
        for tw in w["time_windows"]:
            if int(tw.get("orbit_number", 0)) != orbit:
                continue
            st = _parse_iso(tw["start_time"])
            en = _parse_iso(tw["end_time"])
            if en - st < dur:
                continue
            ag = tw.get("agile_data") or {}
            # Entry attitude sample (explicitly documented modeling assumption)
            roll = float((ag.get("roll_angles") or [0.0])[0])
            pitch = float((ag.get("pitch_angles") or [0.0])[0])
            yaw = float((ag.get("yaw_angles") or [0.0])[0])
            rows.append((mid, local_s, st, en, roll, pitch, yaw))

    if not rows:
        raise ValueError(f"No feasible windows for orbit={orbit} and selected satellites.")

    t0 = min(r[2] for r in rows)
    T = float(max(r[3] for r in rows) - t0)

    win_map: Dict[str, Dict[int, Tuple[float, float, float, float, float]]] = {}
    for mid, local_s, st, en, roll, pitch, yaw in rows:
        cur = win_map.setdefault(mid, {})
        # Keep the earliest feasible window per (mission, satellite) in this orbit
        if local_s not in cur or st < cur[local_s][0] + t0:
            cur[local_s] = (st - t0, en - t0, roll, pitch, yaw)

    mids = sorted(win_map.keys())
    if max_targets is not None and len(mids) > max_targets:
        rng = np.random.default_rng(seed)
        chosen = sorted(rng.choice(len(mids), size=max_targets, replace=False).tolist())
        mids = [mids[idx] for idx in chosen]

    targets: List[Target] = []
    for k, mid in enumerate(mids):
        m = missions[mid]
        dur = float(m["observation_requirement"]["duration_s"])
        mem = dur * float(data_rate_gbs)
        profit = float(m.get("priority") or 1.0)
        windows: Dict[int, Tuple[float, float]] = {}
        angles: Dict[int, Tuple[float, float, float]] = {}
        offn: Dict[int, float] = {}
        ews = T
        for local_s, (ws, we, roll, pitch, yaw) in win_map[mid].items():
            windows[local_s] = (float(ws), float(we))
            angles[local_s] = (roll, pitch, yaw)
            offn[local_s] = offnadir_angle_deg(pitch, roll)
            if ws < ews:
                ews = float(ws)
        targets.append(
            Target(
                id=mid,
                idx=k,
                profit=profit,
                duration=dur,
                memory=mem,
                windows=windows,
                angles=angles,
                offnadir=offn,
                ews=ews,
            )
        )

    inst_name = name or f"EOS_orb{orbit}_S{n_sats}_G{len(targets)}"
    return Instance(
        name=inst_name,
        orbit=orbit,
        T=T,
        num_satellites=n_sats,
        sat_ids=sat_ids,
        targets=targets,
        memory_capacity=float(memory_capacity),
        omega=np.asarray(omega, dtype=np.float64),
        t_settle=float(t_settle),
        data_rate_gbs=float(data_rate_gbs),
        t0_epoch=t0,
    )


def build_rich_subset(
    raw: dict,
    orbit: int,
    n_sats: int,
    n_targets: int,
    omega: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    t_settle: float = 5.0,
    data_rate_gbs: float = 5.0,
    memory_capacity: Optional[float] = None,
) -> Instance:
    """Select n_sats active satellites and n_targets with highest multi-sat coverage."""
    full = build_instance(raw, orbit=orbit, omega=omega, t_settle=t_settle,
                          data_rate_gbs=data_rate_gbs, memory_capacity=memory_capacity)
    # Pick satellites with most visible windows
    sat_counts = full.visible.sum(axis=0)
    top_sats = sorted(np.argsort(-sat_counts)[:n_sats].tolist())
    sub_all = build_instance(raw, orbit=orbit, omega=omega, t_settle=t_settle,
                             data_rate_gbs=data_rate_gbs, memory_capacity=memory_capacity,
                             sat_indices=top_sats)
    cov = sub_all.visible.sum(axis=1)
    order = sorted(range(sub_all.num_targets), key=lambda i: (-int(cov[i]), sub_all.targets[i].id))
    keep_ids = [sub_all.targets[i].id for i in order[:n_targets]]
    return build_instance(
        raw,
        orbit=orbit,
        omega=omega,
        t_settle=t_settle,
        data_rate_gbs=data_rate_gbs,
        memory_capacity=memory_capacity,
        sat_indices=top_sats,
        target_ids=keep_ids,
        name=f"Rich_orb{orbit}_S{n_sats}_G{n_targets}",
    )


def load_satellite_elements(path: str) -> List[dict]:
    """Load NORAD orbital elements from EOS-Bench input JSON for reproducibility table."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    out = []
    for name, vals in data.items():
        out.append({
            "name": name,
            "type": vals[0],
            "a_km": float(vals[1]),
            "e": float(vals[2]),
            "i_deg": float(vals[3]),
            "raan_deg": float(vals[4]),
            "argp_deg": float(vals[5]),
            "ta_deg": float(vals[6]),
            "epoch": vals[7],
        })
    return out
