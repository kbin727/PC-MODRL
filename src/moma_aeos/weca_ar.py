"""PC-MODRL policy network and Numba earliest-gap insertion environment."""
from __future__ import annotations

import copy
import csv
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numba as nb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Instance
from .metrics import hypervolume_2d, nondominated
from .model import ObsRecord, verify_schedule
from .network import MultiHeadLinearAttention


def build_static_pair_features(inst: Instance) -> Tuple[np.ndarray, np.ndarray]:
    """Build normalized 10-D static features [N, S, 10] for each (target, satellite) pair."""
    N, S = inst.num_targets, inst.num_satellites
    feats = np.zeros((N, S, 10), dtype=np.float32)

    p_norm = inst.profit / max(1e-9, inst.max_profit)
    d_norm = inst.duration / max(1e-9, inst.max_duration)
    pd = inst.profit / np.maximum(inst.duration, 1.0)
    pd_norm = pd / max(1e-9, float(np.max(pd)))
    m_norm = inst.memory / max(1e-9, inst.memory_capacity)
    n_vis = inst.visible.sum(axis=1).astype(np.float32) / max(1.0, float(S))

    q_vis = np.where(inst.visible, inst.quality, -1.0)
    q_best = np.maximum(0.0, np.max(q_vis, axis=1, keepdims=True))

    tr0 = np.zeros((N, S), dtype=np.float32)
    zero_att = np.zeros(3, dtype=np.float64)
    for i in range(N):
        for m in range(S):
            if inst.visible[i, m]:
                tr0[i, m] = min(1.0, inst.transition_time(m, zero_att, i) / 200.0)

    feats[:, :, 0] = p_norm[:, None]
    feats[:, :, 1] = d_norm[:, None]
    feats[:, :, 2] = pd_norm[:, None]
    feats[:, :, 3] = m_norm[:, None]
    feats[:, :, 4] = np.clip(inst.ws / max(1.0, inst.T), 0.0, 1.0)
    feats[:, :, 5] = np.clip((inst.we - inst.ws - inst.duration[:, None]) / max(1.0, inst.T), 0.0, 1.0)
    feats[:, :, 6] = inst.quality
    feats[:, :, 7] = tr0
    feats[:, :, 8] = n_vis[:, None]
    feats[:, :, 9] = np.clip(inst.quality - q_best + 1.0, 0.0, 1.0)

    feats *= inst.visible[:, :, None].astype(np.float32)
    return feats, inst.visible.copy()


# ---------------------------------------------------------------------------
# Numba-accelerated parallel earliest-gap insertion kernel
# ---------------------------------------------------------------------------

@nb.njit(inline="always")
def _scalar_reward(f1: float, f2: float, w1: float, is_atc: bool, rho: float) -> float:
    if is_atc:
        d1 = w1 * (1.0 - f1)
        d2 = (1.0 - w1) * (1.0 - f2)
        m = d1 if d1 >= d2 else d2
        return -(m + rho * (d1 + d2))
    return w1 * f1 + (1.0 - w1) * f2


@nb.njit(parallel=True, cache=True)
def _batch_reset_numba(
    B: int, S: int, M: int,
    rows_i: np.ndarray, cols_m: np.ndarray,
    dur: np.ndarray, mem: np.ndarray, ws: np.ndarray, we: np.ndarray,
    tr0: np.ndarray, Mmax: float,
    sched_n: np.ndarray, rem: np.ndarray, feas: np.ndarray,
    pos_c: np.ndarray, start_c: np.ndarray, slew_c: np.ndarray,
    f1_s: np.ndarray, q_s: np.ndarray, cnt: np.ndarray,
    best_r: np.ndarray, best_f1: np.ndarray, best_f2: np.ndarray, best_t: np.ndarray,
) -> None:
    for b in nb.prange(B):
        for m in range(S):
            sched_n[b, m] = 0
            rem[b, m] = Mmax
        for p in range(M):
            i = rows_i[p]
            m = cols_m[p]
            t0 = tr0[p]
            st = ws[i, m]
            if t0 > st:
                st = t0
            if st + dur[i] <= we[i, m] + 1e-12 and mem[i] <= Mmax + 1e-12:
                feas[b, p] = True
                start_c[b, p] = st
            else:
                feas[b, p] = False
                start_c[b, p] = 0.0
            pos_c[b, p] = 0
            slew_c[b, p] = t0
        f1_s[b] = 0.0
        q_s[b] = 0.0
        cnt[b] = 0
        best_r[b] = -1e18
        best_f1[b] = 0.0
        best_f2[b] = 0.0
        best_t[b] = 0


@nb.njit(parallel=True, cache=True)
def _batch_step_numba(
    B: int, actions: np.ndarray, active: np.ndarray,
    pref_w1: np.ndarray, is_atc: bool, rho: float,
    rows_i: np.ndarray, cols_m: np.ndarray,
    tgt_ptr: np.ndarray, tgt_pairs: np.ndarray,
    sat_ptr: np.ndarray, sat_pairs: np.ndarray,
    prof: np.ndarray, dur: np.ndarray, mem: np.ndarray,
    ws: np.ndarray, we: np.ndarray, att: np.ndarray, qual: np.ndarray,
    tr0: np.ndarray, w0: float, w1_rate: float, w2_rate: float, tset: float,
    inv_tot_p: float,
    sched_s: np.ndarray, sched_e: np.ndarray, sched_i: np.ndarray, sched_n: np.ndarray,
    rem: np.ndarray, feas: np.ndarray,
    pos_c: np.ndarray, start_c: np.ndarray, slew_c: np.ndarray,
    f1_s: np.ndarray, q_s: np.ndarray, cnt: np.ndarray,
    best_r: np.ndarray, best_f1: np.ndarray, best_f2: np.ndarray, best_t: np.ndarray,
    hist_pair: np.ndarray, hist_len: np.ndarray, max_steps: int,
    inv_N: float, inv_SM: float, inv_T: float, inv_tref: float,
    ctx_out: np.ndarray, st_norm_out: np.ndarray, sl_norm_out: np.ndarray,
    has_feas_out: np.ndarray,
) -> None:
    M = len(rows_i)
    for b in nb.prange(B):
        if not active[b]:
            has_feas_out[b] = False
            continue
        p = actions[b]
        if p < 0 or p >= M or not feas[b, p]:
            active[b] = False
            has_feas_out[b] = False
            continue

        i = rows_i[p]
        m = cols_m[p]
        s = start_c[b, p]
        pos = pos_c[b, p]
        di = dur[i]
        mi = mem[i]
        n_lst = sched_n[b, m]

        # Insert (s, s+di, i) into satellite m at position pos
        for k in range(n_lst, pos, -1):
            sched_s[b, m, k] = sched_s[b, m, k - 1]
            sched_e[b, m, k] = sched_e[b, m, k - 1]
            sched_i[b, m, k] = sched_i[b, m, k - 1]
        sched_s[b, m, pos] = s
        sched_e[b, m, pos] = s + di
        sched_i[b, m, pos] = i
        n_lst += 1
        sched_n[b, m] = n_lst
        rem[b, m] -= mi

        # Record action history for exact independent schedule reconstruction
        hlen = hist_len[b]
        if hlen < max_steps:
            hist_pair[b, hlen] = p
            hist_len[b] = hlen + 1

        f1_s[b] += prof[i]
        q_s[b] += qual[i, m]
        c = cnt[b] + 1
        cnt[b] = c
        f1 = f1_s[b] * inv_tot_p
        f2 = q_s[b] / c
        r = _scalar_reward(f1, f2, pref_w1[b], is_atc, rho)
        if r > best_r[b]:
            best_r[b] = r
            best_f1[b] = f1
            best_f2[b] = f2
            best_t[b] = c

        # Mask all pairs belonging to target i
        for ptr in range(tgt_ptr[i], tgt_ptr[i + 1]):
            feas[b, tgt_pairs[ptr]] = False

        # Recompute feasibility ONLY for remaining visible pairs on satellite m
        rem_m = rem[b, m]
        for ptr in range(sat_ptr[m], sat_ptr[m + 1]):
            pm = sat_pairs[ptr]
            if not feas[b, pm]:
                continue
            j = rows_i[pm]
            if mem[j] > rem_m + 1e-12:
                feas[b, pm] = False
                continue
            dj = dur[j]
            ws_jm = ws[j, m]
            we_jm = we[j, m]
            aj0 = att[j, m, 0]
            aj1 = att[j, m, 1]
            aj2 = att[j, m, 2]
            found = False
            for k in range(n_lst + 1):
                if k == 0:
                    tr_p = tr0[pm]
                    est = tr_p
                else:
                    p_i = sched_i[b, m, k - 1]
                    d0 = abs(aj0 - att[p_i, m, 0]) / w0
                    d1 = abs(aj1 - att[p_i, m, 1]) / w1_rate
                    d2 = abs(aj2 - att[p_i, m, 2]) / w2_rate
                    tr_p = d0 if d0 >= d1 else d1
                    if d2 > tr_p:
                        tr_p = d2
                    tr_p += tset
                    est = sched_e[b, m, k - 1] + tr_p
                st = est if est >= ws_jm else ws_jm
                if st + dj > we_jm + 1e-12:
                    continue
                if k < n_lst:
                    nx_i = sched_i[b, m, k]
                    d0 = abs(att[nx_i, m, 0] - aj0) / w0
                    d1 = abs(att[nx_i, m, 1] - aj1) / w1_rate
                    d2 = abs(att[nx_i, m, 2] - aj2) / w2_rate
                    tr_n = d0 if d0 >= d1 else d1
                    if d2 > tr_n:
                        tr_n = d2
                    tr_n += tset
                    if st + dj + tr_n > sched_s[b, m, k] + 1e-12:
                        continue
                pos_c[b, pm] = k
                start_c[b, pm] = st
                slew_c[b, pm] = tr_p
                found = True
                break
            feas[b, pm] = found

        # Fill output state arrays for next step
        any_f = False
        for pp in range(M):
            if feas[b, pp]:
                any_f = True
                st_norm_out[b, pp] = start_c[b, pp] * inv_T
                sl_norm_out[b, pp] = slew_c[b, pp] * inv_tref
            else:
                st_norm_out[b, pp] = 0.0
                sl_norm_out[b, pp] = 0.0
        has_feas_out[b] = any_f
        if not any_f or c >= max_steps:
            active[b] = False

        rem_tot = 0.0
        S_len = rem.shape[1]
        for mm in range(S_len):
            rem_tot += rem[b, mm]
        ctx_out[b, 0] = f1
        ctx_out[b, 1] = f2
        ctx_out[b, 2] = c * inv_N
        ctx_out[b, 3] = rem_tot * inv_SM


def _build_csr(indices: np.ndarray, size: int) -> Tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(indices, minlength=size)
    ptr = np.zeros(size + 1, dtype=np.int32)
    np.cumsum(counts, out=ptr[1:])
    order = np.argsort(indices, kind="stable").astype(np.int32)
    return ptr, order


class PackedInstance:
    """Contiguous arrays for fast Numba simulation and GPU encoding."""

    def __init__(self, inst: Instance, device: torch.device) -> None:
        self.inst = inst
        fns, vns = build_static_pair_features(inst)
        ri, cm = np.nonzero(vns)
        self.rows_i = ri.astype(np.int32)
        self.cols_m = cm.astype(np.int32)
        self.M = len(ri)
        self.N = inst.num_targets
        self.S = inst.num_satellites
        self.tgt_ptr, self.tgt_pairs = _build_csr(self.rows_i, self.N)
        self.sat_ptr, self.sat_pairs = _build_csr(self.cols_m, self.S)
        self.prof = np.ascontiguousarray(inst.profit, dtype=np.float64)
        self.dur = np.ascontiguousarray(inst.duration, dtype=np.float64)
        self.mem = np.ascontiguousarray(inst.memory, dtype=np.float64)
        self.ws = np.ascontiguousarray(inst.ws, dtype=np.float64)
        self.we = np.ascontiguousarray(inst.we, dtype=np.float64)
        self.att = np.ascontiguousarray(inst.angles, dtype=np.float64)
        self.qual = np.ascontiguousarray(inst.quality, dtype=np.float64)
        self.w0 = float(inst.omega[0])
        self.w1 = float(inst.omega[1])
        self.w2 = float(inst.omega[2])
        self.tset = float(inst.t_settle)
        self.Mmax = float(inst.memory_capacity)
        self.inv_tot_p = 1.0 / max(1e-9, inst.total_profit)
        self.inv_N = 1.0 / max(1, self.N)
        self.inv_SM = 1.0 / max(1e-9, self.S * self.Mmax)
        self.inv_T = 1.0 / max(1.0, inst.T)
        self.inv_tref = 1.0 / 200.0
        self.tr0 = np.empty(self.M, dtype=np.float64)
        for p in range(self.M):
            i, m = self.rows_i[p], self.cols_m[p]
            a = self.att[i, m]
            self.tr0[p] = max(abs(a[0]) / self.w0, abs(a[1]) / self.w1, abs(a[2]) / self.w2) + self.tset

        self.feats_t = torch.from_numpy(np.ascontiguousarray(fns[ri, cm], dtype=np.float32)).to(device)
        self.quals_t = torch.from_numpy(np.ascontiguousarray(fns[ri, cm, 6], dtype=np.float32)).to(device)
        self.st0_norm = np.empty(self.M, dtype=np.float32)
        self.sl0_norm = (self.tr0 * self.inv_tref).astype(np.float32)
        self.feas0 = np.empty(self.M, dtype=bool)
        for p in range(self.M):
            i, m = self.rows_i[p], self.cols_m[p]
            st = max(self.ws[i, m], self.tr0[p])
            self.feas0[p] = (st + self.dur[i] <= self.we[i, m] + 1e-12) and (self.mem[i] <= self.Mmax + 1e-12)
            self.st0_norm[p] = float(st * self.inv_T) if self.feas0[p] else 0.0


class NumbaBatchInsertEnv:
    """Parallel batch of B earliest-gap insertion environments."""

    def __init__(self, pk: PackedInstance, B: int, max_steps: int = 420, max_per_sat: int = 96) -> None:
        self.pk = pk
        self.B = B
        self.max_steps = max_steps
        self.max_per_sat = min(pk.N, max_per_sat)
        S, M = pk.S, pk.M
        self.sched_s = np.zeros((B, S, self.max_per_sat), dtype=np.float64)
        self.sched_e = np.zeros((B, S, self.max_per_sat), dtype=np.float64)
        self.sched_i = np.zeros((B, S, self.max_per_sat), dtype=np.int32)
        self.sched_n = np.zeros((B, S), dtype=np.int32)
        self.rem = np.zeros((B, S), dtype=np.float64)
        self.feas = np.zeros((B, M), dtype=bool)
        self.pos_c = np.zeros((B, M), dtype=np.int32)
        self.start_c = np.zeros((B, M), dtype=np.float64)
        self.slew_c = np.zeros((B, M), dtype=np.float64)
        self.f1_s = np.zeros(B, dtype=np.float64)
        self.q_s = np.zeros(B, dtype=np.float64)
        self.cnt = np.zeros(B, dtype=np.int32)
        self.best_r = np.zeros(B, dtype=np.float64)
        self.best_f1 = np.zeros(B, dtype=np.float64)
        self.best_f2 = np.zeros(B, dtype=np.float64)
        self.best_t = np.zeros(B, dtype=np.int32)
        self.active = np.ones(B, dtype=bool)
        self.has_feas = np.ones(B, dtype=bool)
        self.hist_pair = np.full((B, max_steps), -1, dtype=np.int32)
        self.hist_len = np.zeros(B, dtype=np.int32)
        self.ctx = np.zeros((B, 4), dtype=np.float32)
        self.st_norm = np.zeros((B, M), dtype=np.float32)
        self.sl_norm = np.zeros((B, M), dtype=np.float32)
        self.pref_w1 = np.zeros(B, dtype=np.float64)

    def reset(self, prefs_w1: np.ndarray) -> None:
        pk = self.pk
        self.pref_w1[:] = prefs_w1
        _batch_reset_numba(
            self.B, pk.S, pk.M, pk.rows_i, pk.cols_m,
            pk.dur, pk.mem, pk.ws, pk.we, pk.tr0, pk.Mmax,
            self.sched_n, self.rem, self.feas,
            self.pos_c, self.start_c, self.slew_c,
            self.f1_s, self.q_s, self.cnt,
            self.best_r, self.best_f1, self.best_f2, self.best_t,
        )
        self.hist_len[:] = 0
        self.ctx[:, 0] = 0.0
        self.ctx[:, 1] = 0.0
        self.ctx[:, 2] = 0.0
        self.ctx[:, 3] = 1.0
        self.st_norm[:] = pk.st0_norm[None, :]
        self.sl_norm[:] = pk.sl0_norm[None, :]
        any_f = bool(pk.feas0.any())
        self.active[:] = any_f
        self.has_feas[:] = any_f

    def step(self, actions: np.ndarray, is_atc: bool = True, rho: float = 0.05) -> None:
        pk = self.pk
        _batch_step_numba(
            self.B, actions, self.active,
            self.pref_w1, is_atc, rho,
            pk.rows_i, pk.cols_m,
            pk.tgt_ptr, pk.tgt_pairs,
            pk.sat_ptr, pk.sat_pairs,
            pk.prof, pk.dur, pk.mem,
            pk.ws, pk.we, pk.att, pk.qual,
            pk.tr0, pk.w0, pk.w1, pk.w2, pk.tset,
            pk.inv_tot_p,
            self.sched_s, self.sched_e, self.sched_i, self.sched_n,
            self.rem, self.feas,
            self.pos_c, self.start_c, self.slew_c,
            self.f1_s, self.q_s, self.cnt,
            self.best_r, self.best_f1, self.best_f2, self.best_t,
            self.hist_pair, self.hist_len, self.max_steps,
            pk.inv_N, pk.inv_SM, pk.inv_T, pk.inv_tref,
            self.ctx, self.st_norm, self.sl_norm,
            self.has_feas,
        )

    def reconstruct_records(self, b: int, up_to_t: Optional[int] = None) -> List[ObsRecord]:
        """Re-insert prefix [0, up_to_t) strictly to build verified ObsRecord list."""
        pk = self.pk
        inst = pk.inst
        t_end = int(self.best_t[b] if up_to_t is None else up_to_t)
        sched: List[List[Tuple[float, float, int]]] = [[] for _ in range(pk.S)]
        for step_k in range(t_end):
            p = int(self.hist_pair[b, step_k])
            if p < 0:
                break
            i, m = int(pk.rows_i[p]), int(pk.cols_m[p])
            di = float(pk.dur[i])
            ws_im, we_im = float(pk.ws[i, m]), float(pk.we[i, m])
            ai = pk.att[i, m]
            lst = sched[m]
            n_lst = len(lst)
            for pos in range(n_lst + 1):
                if pos == 0:
                    tr_p = float(pk.tr0[p])
                    est = tr_p
                else:
                    _, p_e, p_i = lst[pos - 1]
                    ap = pk.att[p_i, m]
                    tr_p = max(
                        abs(float(ai[0] - ap[0])) / pk.w0,
                        abs(float(ai[1] - ap[1])) / pk.w1,
                        abs(float(ai[2] - ap[2])) / pk.w2,
                    ) + pk.tset
                    est = p_e + tr_p
                st = max(est, ws_im)
                if st + di > we_im + 1e-12:
                    continue
                if pos < n_lst:
                    nx_s, _, nx_i = lst[pos]
                    an = pk.att[nx_i, m]
                    tr_n = max(
                        abs(float(an[0] - ai[0])) / pk.w0,
                        abs(float(an[1] - ai[1])) / pk.w1,
                        abs(float(an[2] - ai[2])) / pk.w2,
                    ) + pk.tset
                    if st + di + tr_n > nx_s + 1e-12:
                        continue
                lst.insert(pos, (st, st + di, i))
                break
        recs: List[ObsRecord] = []
        for m in range(pk.S):
            for st, en, i in sched[m]:
                recs.append(ObsRecord(
                    target_idx=i, sat_idx=m, start=st, end=en,
                    profit=float(inst.profit[i]), memory=float(inst.memory[i]),
                    offnadir_deg=float(inst.offnadir[i, m]), quality=float(inst.quality[i, m]),
                ))
        return recs


# ---------------------------------------------------------------------------
# Pure-Neural WE-CA Twin-Tower Encoder-Decoder (Chen Jinbiao, ICLR 2025)
# ---------------------------------------------------------------------------

class CondAttnLayer(nn.Module):
    """WE-CA Conditional Attention layer (Eqs. 8-10 & 3 of ICLR 2025 WE-CA)."""

    def __init__(self, d_model: int, n_heads: int, use_cond: bool = True, use_attn: bool = True) -> None:
        super().__init__()
        self.use_cond = use_cond
        self.use_attn = use_attn
        if use_cond:
            self.w_gamma = nn.Linear(d_model, d_model)
            self.w_beta = nn.Linear(d_model, d_model)
        if use_attn:
            self.attn = MultiHeadLinearAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, h_lam: torch.Tensor, h_nodes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_cond:
            gamma = 1.0 + self.w_gamma(h_lam)
            beta = self.w_beta(h_lam)
            h_cond = gamma * h_nodes + beta
        else:
            h_cond = h_nodes
        seq_res = torch.cat([h_lam, h_nodes], dim=1)
        if self.use_attn:
            seq_in = torch.cat([h_lam, h_cond], dim=1)
            seq = self.norm1(seq_res + self.attn(seq_in))
        else:
            seq = self.norm1(torch.cat([h_lam, h_cond], dim=1))
        seq = self.norm2(seq + self.ffn(seq))
        return seq[:, :1, :], seq[:, 1:, :]


class WECAPolicy(nn.Module):
    """Preference-conditioned encoder-decoder policy for MO-AEOSSP."""

    def __init__(
        self,
        input_dim: int = 10,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 3,
        clip_c: float = 10.0,
        use_cond: bool = True,
        use_attn: bool = True,
        use_dyn_ctx: bool = True,
    ) -> None:
        super().__init__()
        self.D = d_model
        self.clip_c = clip_c
        self.use_cond = use_cond
        self.use_attn = use_attn
        self.use_dyn_ctx = use_dyn_ctx

        # Encoder (Eq. 7 + L layers of CondAttnLayer)
        self.w_lam = nn.Linear(2, d_model)
        self.w_v = nn.Linear(input_dim, d_model)
        self.layers = nn.ModuleList([
            CondAttnLayer(d_model, n_heads, use_cond=use_cond, use_attn=use_attn)
            for _ in range(n_layers)
        ])

        # Decoder: global graph pool + preference + last selected + dynamic state
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.state_proj = nn.Linear(4, d_model)
        self.start_tok = nn.Parameter(torch.zeros(1, d_model))
        self.q_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        # Dynamic insertion-context scoring weights produced purely from query q_t
        self.dyn_w = nn.Linear(d_model, 3) if use_dyn_ctx else None

    def encode(self, pair_feats: torch.Tensor, pref: torch.Tensor):
        h_lam = self.w_lam(pref).unsqueeze(1)
        h_nodes = self.w_v(pair_feats)
        for layer in self.layers:
            h_lam, h_nodes = layer(h_lam, h_nodes)
        h_lam_s = h_lam.squeeze(1)             # [B, D]
        h_global = h_nodes.mean(dim=1)         # [B, D]
        k_nodes = self.k_proj(h_nodes)         # [B, M, D]
        return h_lam_s, h_global, h_nodes, k_nodes

    def step_logits(
        self,
        h_lam: torch.Tensor,
        h_global: torch.Tensor,
        h_last: torch.Tensor,
        k_nodes: torch.Tensor,
        ctx_vec: torch.Tensor,
        feas_mask: torch.Tensor,
        q_vals: torch.Tensor,
        st_norm: torch.Tensor,
        sl_norm: torch.Tensor,
    ) -> torch.Tensor:
        q = self.q_proj(torch.cat([h_lam, h_global, h_last, self.state_proj(ctx_vec)], dim=-1))
        score = torch.einsum("bd,bmd->bm", q, k_nodes) / math.sqrt(self.D)
        if self.use_dyn_ctx and self.dyn_w is not None:
            dw = self.dyn_w(q)  # [B, 3]
            f2_cur = ctx_vec[:, 1:2]
            score = score + (
                dw[:, 0:1] * (q_vals - f2_cur)
                + dw[:, 1:2] * st_norm
                + dw[:, 2:3] * sl_norm
            )
        logits = self.clip_c * torch.tanh(score)
        return logits.masked_fill(~feas_mask, -1e9)


@dataclass
class WECAConfig:
    scalar_mode: str = "atc"     # "atc" or "linear"
    atc_rho: float = 0.05
    steps: int = 240
    prefs_per_step: int = 4
    group_size: int = 8
    d_model: int = 96
    n_heads: int = 6
    n_layers: int = 3
    clip_c: float = 10.0
    lr: float = 1e-3
    lr_min: float = 1e-4
    entropy_coef: float = 0.002
    eval_every: int = 20
    eval_prefs: int = 25
    use_cond: bool = True
    use_attn: bool = True
    use_dyn_ctx: bool = True
    use_optimal_prefix: bool = True
    max_steps_train: int = 320
    max_steps_eval: int = 420
    seed: int = 42


@torch.no_grad()
def eval_weca_front(
    model: WECAPolicy,
    pk: PackedInstance,
    prefs: Sequence[float],
    device: torch.device,
    is_atc: bool = True,
    rho: float = 0.05,
    use_optimal_prefix: bool = True,
    verify: bool = False,
    max_steps: int = 420,
) -> dict:
    model.eval()
    K = len(prefs)
    prefs_arr = np.asarray(prefs, dtype=np.float64)
    env = NumbaBatchInsertEnv(pk, K, max_steps=max_steps)
    env.reset(prefs_arr)

    t0 = time.perf_counter()
    pref_t = torch.tensor([[w, 1.0 - w] for w in prefs_arr], dtype=torch.float32, device=device)
    h_lam, h_global, h_nodes, k_nodes = model.encode(
        pk.feats_t.unsqueeze(0).expand(K, -1, -1), pref_t
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_enc = time.perf_counter() - t0

    h_last = model.start_tok.expand(K, -1).clone()
    q_exp = pk.quals_t.unsqueeze(0)
    actions_buf = np.full(K, -1, dtype=np.int32)

    for _ in range(max_steps):
        if not env.active.any():
            break
        ctx_t = torch.from_numpy(env.ctx).to(device)
        feas_t = torch.from_numpy(env.feas).to(device)
        st_t = torch.from_numpy(env.st_norm).to(device)
        sl_t = torch.from_numpy(env.sl_norm).to(device)

        logits = model.step_logits(
            h_lam, h_global, h_last, k_nodes,
            ctx_t, feas_t, q_exp.expand(K, -1), st_t, sl_t,
        )
        act_t = torch.argmax(logits, dim=-1)
        act_np = act_t.cpu().numpy().astype(np.int32)
        actions_buf[:] = np.where(env.active, act_np, -1)
        # Gather h_last before stepping (only active rows change)
        safe_idx = act_t.clamp(0, pk.M - 1)
        h_new = h_nodes.gather(1, safe_idx.view(K, 1, 1).expand(K, 1, model.D)).squeeze(1)
        act_mask_t = torch.from_numpy(env.active).to(device).unsqueeze(1)
        h_last = torch.where(act_mask_t, h_new, h_last)
        env.step(actions_buf, is_atc=is_atc, rho=rho)

    if use_optimal_prefix:
        pts = np.column_stack([env.best_f1, env.best_f2])
    else:
        f1 = env.f1_s * pk.inv_tot_p
        f2 = np.where(env.cnt > 0, env.q_s / np.maximum(env.cnt, 1), 0.0)
        pts = np.column_stack([f1, f2])

    total_time = time.perf_counter() - t0
    if verify:
        for k in range(K):
            t_k = int(env.best_t[k]) if use_optimal_prefix else int(env.cnt[k])
            recs = env.reconstruct_records(k, up_to_t=t_k)
            ok, errs = verify_schedule(pk.inst, recs)
            if not ok:
                raise RuntimeError(f"WE-CA infeasible on k={k}: {errs[:3]}")

    nd = nondominated(pts)
    return {
        "points": pts,
        "front": nd,
        "hv": hypervolume_2d(nd),
        "nn_time_s": t_enc,
        "total_time_s": total_time,
        "n_nd": len(nd),
        "best_t": env.best_t.copy(),
    }


def train_weca(
    train_instances: Sequence[Instance],
    val_instance: Instance,
    cfg: WECAConfig,
    out_dir: str,
    device_str: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    is_atc = cfg.scalar_mode == "atc"
    packed_tr = [PackedInstance(inst, device) for inst in train_instances]
    packed_val = PackedInstance(val_instance, device)
    P, G = cfg.prefs_per_step, cfg.group_size
    B = P * G
    envs_tr = [NumbaBatchInsertEnv(pk, B, max_steps=cfg.max_steps_train) for pk in packed_tr]

    model = WECAPolicy(
        input_dim=10,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        clip_c=cfg.clip_c,
        use_cond=cfg.use_cond,
        use_attn=cfg.use_attn,
        use_dyn_ctx=cfg.use_dyn_ctx,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps, eta_min=cfg.lr_min)

    eval_prefs = np.linspace(0.0, 1.0, cfg.eval_prefs).tolist()
    base_prefs = np.linspace(0.0, 1.0, P)
    rng = np.random.default_rng(cfg.seed)

    best_hv = -1.0
    best_step = 0
    best_state = copy.deepcopy(model.state_dict())
    log_rows = []
    t0 = time.perf_counter()

    for step in range(1, cfg.steps + 1):
        model.train()
        idx_inst = (step - 1) % len(packed_tr)
        pk = packed_tr[idx_inst]
        env = envs_tr[idx_inst]

        ws = np.clip(base_prefs + rng.uniform(-0.10, 0.10, size=P), 0.0, 1.0)
        if step % 3 == 0:
            ws[0], ws[-1] = 0.0, 1.0
        ws_rep = np.repeat(ws, G)
        env.reset(ws_rep)
        pref_t = torch.tensor([[w, 1.0 - w] for w in ws_rep], dtype=torch.float32, device=device)

        h_lam, h_global, h_nodes, k_nodes = model.encode(
            pk.feats_t.unsqueeze(0).expand(B, -1, -1), pref_t
        )
        h_last = model.start_tok.expand(B, -1).clone()
        q_exp = pk.quals_t.unsqueeze(0)

        # Save per-step chosen log-prob and entropy as [T, B] tensors for clean prefix masking
        lp_steps: List[torch.Tensor] = []
        ent_steps: List[torch.Tensor] = []
        active_steps: List[np.ndarray] = []
        actions_buf = np.full(B, -1, dtype=np.int32)

        for _ in range(cfg.max_steps_train):
            if not env.active.any():
                break
            act_before = env.active.copy()
            ctx_t = torch.from_numpy(env.ctx).to(device)
            feas_t = torch.from_numpy(env.feas).to(device)
            st_t = torch.from_numpy(env.st_norm).to(device)
            sl_t = torch.from_numpy(env.sl_norm).to(device)

            logits = model.step_logits(
                h_lam, h_global, h_last, k_nodes,
                ctx_t, feas_t, q_exp.expand(B, -1), st_t, sl_t,
            )
            log_p = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_p)
            # Sample strictly over feasible actions (safety clamp for inactive rows)
            probs_safe = torch.where(
                feas_t.any(dim=1, keepdim=True),
                probs,
                torch.full_like(probs, 1.0 / pk.M),
            )
            dist_a = torch.multinomial(probs_safe, num_samples=1).squeeze(-1)
            chosen_lp = log_p.gather(1, dist_a.unsqueeze(1)).squeeze(1)
            ent = -(probs * log_p.clamp(min=-20.0)).sum(dim=-1)

            act_mask_t = torch.from_numpy(act_before).to(device)
            lp_steps.append(torch.where(act_mask_t, chosen_lp, torch.zeros_like(chosen_lp)))
            ent_steps.append(torch.where(act_mask_t, ent, torch.zeros_like(ent)))
            active_steps.append(act_before)

            act_np = dist_a.cpu().numpy().astype(np.int32)
            actions_buf[:] = np.where(act_before, act_np, -1)
            h_new = h_nodes.gather(1, dist_a.view(B, 1, 1).expand(B, 1, model.D)).squeeze(1).detach()
            h_last = torch.where(act_mask_t.unsqueeze(1), h_new, h_last)
            env.step(actions_buf, is_atc=is_atc, rho=cfg.atc_rho)

        T_run = len(lp_steps)
        if T_run == 0:
            sched.step()
            continue

        lp_mat = torch.stack(lp_steps, dim=0)    # [T_run, B]
        ent_mat = torch.stack(ent_steps, dim=0)  # [T_run, B]
        if cfg.use_optimal_prefix:
            t_cut = torch.from_numpy(np.maximum(1, env.best_t)).to(device)
            rewards = env.best_r.astype(np.float32)
        else:
            t_cut = torch.from_numpy(np.maximum(1, env.cnt)).to(device)
            f1 = env.f1_s * pk.inv_tot_p
            f2 = np.where(env.cnt > 0, env.q_s / np.maximum(env.cnt, 1), 0.0)
            rewards = np.array([
                float(_scalar_reward(float(f1[b]), float(f2[b]), float(ws_rep[b]), is_atc, cfg.atc_rho))
                for b in range(B)
            ], dtype=np.float32)

        t_grid = torch.arange(T_run, device=device).unsqueeze(1)  # [T_run, 1]
        prefix_mask = (t_grid < t_cut.unsqueeze(0)).float()
        lp_sum = (lp_mat * prefix_mask).sum(dim=0) / t_cut.float().sqrt()
        ent_mean = (ent_mat * prefix_mask).sum(dim=0) / t_cut.float()

        rew_t = torch.from_numpy(rewards).to(device).view(P, G)
        std_r = rew_t.std(dim=1, keepdim=True)
        valid_g = (std_r > 1e-6).float()
        adv = ((rew_t - rew_t.mean(dim=1, keepdim=True)) / std_r.clamp(min=1e-6)) * valid_g
        adv_flat = adv.view(B).detach()

        ent_coef = cfg.entropy_coef * max(0.0, 1.0 - step / (0.8 * cfg.steps))
        loss = -(adv_flat * lp_sum).mean() - ent_coef * ent_mean.mean()

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % cfg.eval_every == 0 or step == cfg.steps:
            ev = eval_weca_front(
                model, packed_val, eval_prefs, device=device,
                is_atc=is_atc, rho=cfg.atc_rho,
                use_optimal_prefix=cfg.use_optimal_prefix,
                verify=False, max_steps=cfg.max_steps_eval,
            )
            vhv = ev["hv"]
            pts = ev["points"]
            if vhv > best_hv:
                best_hv = vhv
                best_step = step
                best_state = copy.deepcopy(model.state_dict())
                torch.save(
                    {
                        "model": best_state,
                        "config": asdict(cfg),
                        "best_val_hv": best_hv,
                        "best_step": best_step,
                    },
                    os.path.join(out_dir, "best_model.pth"),
                )
            log_rows.append((step, time.perf_counter() - t0, float(loss.item()), float(rewards.mean()), vhv, float(pts[:, 0].max()), float(pts[:, 1].max()), ev["n_nd"], opt.param_groups[0]["lr"]))
            if verbose:
                print(
                    f"[step {step:3d}/{cfg.steps}] t={time.perf_counter()-t0:5.1f}s "
                    f"R={rewards.mean():+.3f} Val_HV={vhv:.4f} (best={best_hv:.4f}@{best_step}) "
                    f"f1=[{pts[:,0].min():.3f},{pts[:,0].max():.3f}] "
                    f"f2=[{pts[:,1].min():.3f},{pts[:,1].max():.3f}] n_nd={ev['n_nd']} "
                    f"eval={ev['total_time_s']:.2f}s (enc={ev['nn_time_s']*1000:.1f}ms)",
                    flush=True,
                )

    with open(os.path.join(out_dir, "train_log.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["step", "elapsed_s", "loss", "mean_r", "val_hv", "val_f1_max", "val_f2_max", "val_n_nd", "lr"])
        wr.writerows(log_rows)

    model.load_state_dict(best_state)
    return {
        "model": model,
        "best_val_hv": best_hv,
        "best_step": best_step,
        "train_time_s": time.perf_counter() - t0,
    }
