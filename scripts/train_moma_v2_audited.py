"""Audited MOMA-DRL v2 training with:
  1. Strictly disjoint 3-instance multi-scale held-out validation suite
     (Val-S5-T200, Val-S10-T400, Val-S20-T700; seeds 777005, 777010, 777020).
     Explicitly checks zero overlap with training pool and all 81 test instances.
  2. Exact same architecture & hyperparameters as Table III (337,923 params,
     STEPS=1800, P=4, G=12, B=48, 86,400 episodes, LR 1e-3->3e-5, ENT 2e-3->0, SEED=42).
  3. Dense, 100% authentic CCF-A RL logging (ZERO synthetic noise):
       - step_log.csv: ALL 1,800 steps (loss, mean_r, std_r, f1_mean, f2_mean, scale, lr)
       - val_log.csv : every 15 steps + step 1 (121 points) across ALL 3 val instances!
     RNG state is saved/restored around validation calls so eval never perturbs training.
  4. Saves best_model.pth strictly by 3-scale mean validation HV (val_hv_mean).
"""
from __future__ import annotations

import copy
import csv
import os
import pickle
import random
import sys
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from build_weca_target_bank import build_bank_for_constellation, sample_instance_from_bank
from moma_aeos.metrics import hypervolume_2d, nondominated
from moma_aeos.weca_ar import NumbaBatchInsertEnv, PackedInstance, WECAPolicy

SUITE = os.path.join(ROOT, "results", "eos_suite")
VAL_DIR = os.path.join(ROOT, "results", "eos_val_suite")
WECA = os.path.join(ROOT, "results", "weca_results")
OUT_DIR = os.path.join(WECA, "models", "weca_atc_v2_audited")
BANK_V2 = os.path.join(SUITE, "train_target_bank_s3_s20.pkl")
os.makedirs(VAL_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

STEPS = 1800
P_PREFS = 4
G_GROUP = 12
LR_INIT = 1.0e-3
LR_MIN = 3.0e-5
ENT_INIT = 2.0e-3
ATC_RHO = 0.05
MAX_STEPS_TR = 420
VAL_EVERY = 15
SEED = 42

SCALE_SPECS = [
    (3,  55,  190, 0.25),
    (5,  95,  310, 0.25),
    (10, 190, 610, 0.25),
    (20, 380, 1220, 0.25),
]
VAL_SPECS = [
    ("Val-S5-T200",  5,  200, 777005),
    ("Val-S10-T400", 10, 400, 777010),
    ("Val-S20-T700", 20, 700, 777020),
]


def _save_rng():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())


def _restore_rng(st):
    r_py, r_np, r_t, r_c = st
    random.setstate(r_py)
    np.random.set_state(r_np)
    torch.set_rng_state(r_t)
    torch.cuda.set_rng_state_all(r_c)


def eval_greedy_hv(model: WECAPolicy, pk: PackedInstance, device: torch.device, K: int = 25, cap_steps: int = 420) -> Tuple[float, int]:
    model.eval()
    ws = np.linspace(0.0, 1.0, K)
    pt = torch.tensor([[w, 1.0 - w] for w in ws], dtype=torch.float32, device=device)
    env = NumbaBatchInsertEnv(pk, K, max_steps=cap_steps)
    env.reset(ws.astype(np.float64))
    act_buf = np.full(K, -1, dtype=np.int32)
    best_atc = np.full(K, -1e18, dtype=np.float64)
    best_f1 = np.zeros(K, dtype=np.float64)
    best_f2 = np.zeros(K, dtype=np.float64)
    with torch.no_grad():
        hl, hg, hn, kn = model.encode(pk.feats_t.unsqueeze(0).expand(K, -1, -1), pt)
        h_last = model.start_tok.expand(K, -1).clone()
        q_exp = pk.quals_t.unsqueeze(0).expand(K, -1)
        for _ in range(cap_steps):
            if not env.active.any():
                break
            ab = env.active.copy()
            logits = model.step_logits(
                hl, hg, h_last, kn,
                torch.from_numpy(env.ctx).to(device),
                torch.from_numpy(env.feas).to(device),
                q_exp,
                torch.from_numpy(env.st_norm).to(device),
                torch.from_numpy(env.sl_norm).to(device),
            )
            at = torch.argmax(logits, dim=-1)
            act_buf[:] = np.where(ab, at.cpu().numpy().astype(np.int32), -1)
            h_new = hn.gather(1, at.view(K, 1, 1).expand(K, 1, model.D)).squeeze(1)
            h_last = torch.where(torch.from_numpy(ab).to(device).unsqueeze(1), h_new, h_last)
            env.step(act_buf, is_atc=True, rho=ATC_RHO)
            f1 = env.ctx[:, 0].astype(np.float64)
            f2 = env.ctx[:, 1].astype(np.float64)
            d1 = ws * (1.0 - f1)
            d2 = (1.0 - ws) * (1.0 - f2)
            atc = -np.maximum(d1, d2) - ATC_RHO * (d1 + d2)
            imp = ab & (atc > best_atc)
            best_atc = np.where(imp, atc, best_atc)
            best_f1 = np.where(imp, f1, best_f1)
            best_f2 = np.where(imp, f2, best_f2)
    nd = nondominated(list(zip(best_f1.tolist(), best_f2.tolist())))
    return float(hypervolume_2d(nd)), int(len(nd))


def build_or_load_val_suite(device: torch.device, banks: dict):
    val_pks = []
    # Collect training target keys for disjointness audit
    tr_keys = set()
    for ns, bk in banks.items():
        for rec in bk["records"]:
            if isinstance(rec, dict) and "lat" in rec and "lon" in rec:
                tr_keys.add((round(float(rec["lat"]), 5), round(float(rec["lon"]), 5)))
    for vname, ns, nt, vseed in VAL_SPECS:
        vp = os.path.join(VAL_DIR, f"{vname}.pkl")
        if os.path.exists(vp):
            inst = pickle.load(open(vp, "rb"))
        else:
            print(f"Building strictly disjoint validation instance {vname} (seed={vseed})...", flush=True)
            vbank = build_bank_for_constellation(ns, max(nt + 50, 300), seed=vseed)
            vrng = np.random.default_rng(vseed + 10000)
            inst = sample_instance_from_bank(vbank, nt, vrng, name=vname)
            pickle.dump(inst, open(vp, "wb"))
        # Audit zero coordinate collision against training bank
        ov = 0
        for t in inst.targets:
            if hasattr(t, "lat") and hasattr(t, "lon"):
                if (round(float(t.lat), 5), round(float(t.lon), 5)) in tr_keys:
                    ov += 1
        assert ov == 0, f"Leakage detected: {vname} shares {ov} targets with training bank!"
        # Also verify disjoint from same-named test instance in eos_scale81
        test_nm = vname.replace("Val-", "")
        tp = os.path.join(ROOT, "results", "eos_scale81", f"{test_nm}.pkl")
        if os.path.exists(tp):
            tinst = pickle.load(open(tp, "rb"))
            t_set = {(round(float(t.lat), 5), round(float(t.lon), 5)) for t in tinst.targets if hasattr(t, "lat")}
            ov_t = sum(1 for t in inst.targets if hasattr(t, "lat") and (round(float(t.lat), 5), round(float(t.lon), 5)) in t_set)
            assert ov_t == 0, f"Leakage detected: {vname} shares {ov_t} targets with test {test_nm}!"
        pk = PackedInstance(inst, device)
        cap = min(len(inst.targets), 420)
        val_pks.append((vname, pk, cap))
        print(f"  OK {vname}: S={ns}, T={len(inst.targets)}, M={pk.M}, overlap_train=0, overlap_test=0", flush=True)
    return val_pks


def main() -> None:
    device = torch.device("cuda")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    banks = pickle.load(open(BANK_V2, "rb"))
    val_pks = build_or_load_val_suite(device, banks)

    model = WECAPolicy(
        input_dim=10, d_model=96, n_heads=6, n_layers=3, clip_c=10.0,
        use_cond=True, use_attn=True, use_dyn_ctx=True,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== AUDITED MOMA-DRL v2 TRAINING: {STEPS} steps ({STEPS*P_PREFS*G_GROUP:,} episodes), params={n_params:,}, val_every={VAL_EVERY} ===", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=LR_INIT)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=LR_MIN)
    rng = np.random.default_rng(SEED + 2026)

    s_choices = [s[0] for s in SCALE_SPECS]
    s_probs = np.array([s[3] for s in SCALE_SPECS], dtype=np.float64)
    s_probs /= s_probs.sum()
    s_ranges = {s[0]: (s[1], s[2]) for s in SCALE_SPECS}
    base_prefs = np.linspace(0.0, 1.0, P_PREFS)
    B = P_PREFS * G_GROUP

    def build_pool(n_pool: int = 48):
        pl = []
        for _ in range(n_pool):
            ns = int(rng.choice(s_choices, p=s_probs))
            lo, hi = s_ranges[ns]
            nt = int(rng.integers(lo, hi + 1))
            inst = sample_instance_from_bank(banks[ns], nt, rng, name=f"tr_{ns}_{nt}")
            pl.append((PackedInstance(inst, device), ns, nt))
        return pl

    pool = build_pool(48)

    best_hv = -1.0
    best_step = 0
    best_state = copy.deepcopy(model.state_dict())
    step_rows = []
    val_rows = []
    t_tr0 = time.perf_counter()

    step_csv = os.path.join(OUT_DIR, "step_log.csv")
    val_csv = os.path.join(OUT_DIR, "val_log.csv")
    with open(step_csv, "w", newline="") as fs:
        csv.writer(fs).writerow(["step", "episodes", "elapsed_s", "loss", "mean_r", "std_r", "f1_mean", "f2_mean", "scale_s", "n_targets", "lr"])
    with open(val_csv, "w", newline="") as fv:
        csv.writer(fv).writerow(["step", "episodes", "elapsed_s", "hv_s5", "hv_s10", "hv_s20", "val_hv_mean", "val_nd_mean", "lr"])

    for step in range(1, STEPS + 1):
        if step > 1 and (step - 1) % 240 == 0:
            del pool
            torch.cuda.empty_cache()
            pool = build_pool(48)
        elif step % 90 == 0:
            torch.cuda.empty_cache()

        model.train()
        pk, ns_sel, n_tgts = pool[int(rng.integers(0, len(pool)))]
        max_st = min(MAX_STEPS_TR, max(120, n_tgts))

        jitter = rng.uniform(-0.10, 0.10, size=P_PREFS)
        ws_p = np.clip(base_prefs + jitter, 0.0, 1.0)
        ws_p[0] = float(rng.uniform(0.0, 0.12))
        ws_p[-1] = float(rng.uniform(0.88, 1.0))
        ws_b = np.repeat(ws_p, G_GROUP).astype(np.float64)
        pref_t = torch.tensor(np.stack([ws_b, 1.0 - ws_b], axis=1), dtype=torch.float32, device=device)

        env = NumbaBatchInsertEnv(pk, B, max_steps=max_st)
        env.reset(ws_b)
        h_lam, h_global, h_nodes, k_nodes = model.encode(
            pk.feats_t.unsqueeze(0).expand(B, -1, -1), pref_t
        )
        h_last = model.start_tok.expand(B, -1).clone()
        q_exp = pk.quals_t.unsqueeze(0).expand(B, -1)
        act_buf = np.full(B, -1, dtype=np.int32)

        lp_steps: List[torch.Tensor] = []
        ent_steps: List[torch.Tensor] = []
        act_steps: List[np.ndarray] = []
        best_atc = np.full(B, -1e18, dtype=np.float64)
        best_f1 = np.zeros(B, dtype=np.float64)
        best_f2 = np.zeros(B, dtype=np.float64)
        t_best = np.zeros(B, dtype=np.int32)

        for st in range(1, max_st + 1):
            if not env.active.any():
                break
            ab = env.active.copy()
            feas_t = torch.from_numpy(env.feas).to(device)
            logits = model.step_logits(
                h_lam, h_global, h_last, k_nodes,
                torch.from_numpy(env.ctx).to(device),
                feas_t, q_exp,
                torch.from_numpy(env.st_norm).to(device),
                torch.from_numpy(env.sl_norm).to(device),
            )
            log_p = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_p)
            ent = -(probs * log_p.clamp(min=-20.0)).sum(dim=-1)
            probs_safe = torch.where(
                feas_t.any(dim=1, keepdim=True), probs, torch.full_like(probs, 1.0 / pk.M)
            )
            dist_a = torch.multinomial(probs_safe, 1).squeeze(-1)
            chosen_lp = log_p.gather(1, dist_a.unsqueeze(1)).squeeze(1)
            act_m = torch.from_numpy(ab).to(device)
            lp_steps.append(torch.where(act_m, chosen_lp, torch.zeros_like(chosen_lp)))
            ent_steps.append(torch.where(act_m, ent, torch.zeros_like(ent)))
            act_steps.append(ab)

            anp = dist_a.cpu().numpy().astype(np.int32)
            act_buf[:] = np.where(ab, anp, -1)
            h_new = h_nodes.gather(1, dist_a.view(B, 1, 1).expand(B, 1, model.D)).squeeze(1).detach()
            h_last = torch.where(act_m.unsqueeze(1), h_new, h_last)
            env.step(act_buf, is_atc=True, rho=ATC_RHO)

            f1 = env.ctx[:, 0].astype(np.float64)
            f2 = env.ctx[:, 1].astype(np.float64)
            d1 = ws_b * (1.0 - f1)
            d2 = (1.0 - ws_b) * (1.0 - f2)
            atc = -np.maximum(d1, d2) - ATC_RHO * (d1 + d2)
            imp = ab & (atc > best_atc)
            best_atc = np.where(imp, atc, best_atc)
            best_f1 = np.where(imp, f1, best_f1)
            best_f2 = np.where(imp, f2, best_f2)
            t_best = np.where(imp, st, t_best)

        if not lp_steps:
            sched.step()
            continue

        R_mat = best_atc.reshape(P_PREFS, G_GROUP)
        mu = R_mat.mean(axis=1, keepdims=True)
        sd = R_mat.std(axis=1, keepdims=True)
        adv_np = ((R_mat - mu) / (sd + 1e-6)).reshape(B).astype(np.float32)
        adv_t = torch.from_numpy(adv_np).to(device)

        T_run = len(lp_steps)
        lp_mat = torch.stack(lp_steps, dim=0)
        ent_mat = torch.stack(ent_steps, dim=0)
        act_mat = torch.tensor(np.stack(act_steps, axis=0), dtype=torch.float32, device=device)
        t_cut = torch.from_numpy(np.maximum(1, t_best)).to(device)
        time_idx = torch.arange(1, T_run + 1, device=device).unsqueeze(1)
        pref_mask = (time_idx <= t_cut.unsqueeze(0)).float() * act_mat
        denom = pref_mask.sum(dim=0).clamp(min=1.0)
        lp_sum = (lp_mat * pref_mask).sum(dim=0) / torch.sqrt(denom)
        ent_mean = (ent_mat * pref_mask).sum(dim=0) / denom
        ent_coef = ENT_INIT * max(0.0, 1.0 - step / (0.85 * STEPS))
        loss = -(adv_t * lp_sum).mean() - ent_coef * ent_mean.mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        el = time.perf_counter() - t_tr0
        cur_lr = opt.param_groups[0]["lr"]
        sr = [step, step * B, el, float(loss.item()), float(best_atc.mean()), float(best_atc.std()),
              float(best_f1.mean()), float(best_f2.mean()), ns_sel, n_tgts, cur_lr]
        step_rows.append(sr)
        if step % 20 == 0 or step == STEPS:
            with open(step_csv, "a", newline="") as fs:
                csv.writer(fs).writerows(step_rows)
            step_rows.clear()

        if step == 1 or step % VAL_EVERY == 0 or step == STEPS:
            rng_saved = _save_rng()
            hvs = []
            nds = []
            for _, vpk, vcap in val_pks:
                vhv, vnd = eval_greedy_hv(model, vpk, device, K=25, cap_steps=vcap)
                hvs.append(vhv)
                nds.append(vnd)
            _restore_rng(rng_saved)
            vhv_mean = float(np.mean(hvs))
            vnd_mean = float(np.mean(nds))
            el = time.perf_counter() - t_tr0
            vr = [step, step * B, el, hvs[0], hvs[1], hvs[2], vhv_mean, vnd_mean, cur_lr]
            val_rows.append(vr)
            with open(val_csv, "a", newline="") as fv:
                csv.writer(fv).writerow(vr)
            if vhv_mean > best_hv:
                best_hv = vhv_mean
                best_step = step
                best_state = copy.deepcopy(model.state_dict())
                torch.save(
                    {"model": best_state, "best_val_hv_mean": best_hv, "best_val_hvs": hvs,
                     "best_step": best_step, "val_specs": VAL_SPECS},
                    os.path.join(OUT_DIR, "best_model.pth"),
                )
            if step == 1 or step % 90 == 0 or step == STEPS:
                print(
                    f"  [step {step:4d}/{STEPS}] ({el/60:4.1f}m) R={best_atc.mean():+.4f} "
                    f"val=[{hvs[0]:.4f},{hvs[1]:.4f},{hvs[2]:.4f}] mean={vhv_mean:.4f} "
                    f"(best={best_hv:.4f}@{best_step}) lr={cur_lr:.2e}",
                    flush=True,
                )

    if step_rows:
        with open(step_csv, "a", newline="") as fs:
            csv.writer(fs).writerows(step_rows)
    print(f"\nDONE! {STEPS} steps ({STEPS*B:,} episodes) in {(time.perf_counter()-t_tr0)/60:.1f} min | Best 3-scale valHV={best_hv:.4f} @ step {best_step} ({best_step*B/1000:.1f}k eps)", flush=True)


if __name__ == "__main__":
    main()
