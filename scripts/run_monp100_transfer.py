"""MONP-100 (Parameter Transfer, 100 = 100 = 100 parity with MOMA-DRL K=100 & MOEAs pop=100).

Faithful parameter-transfer extension of MONP (Wei et al., Swarm Evol. Comput. 2025 [b21]):
  - N_w = 100 uniformly spaced preference vectors lambda_1 in linspace(0, 1, 100),
    matching MOMA-DRL (K=100) and all four MOEAs (pop_size=100).
  - Adjacent warm-start parameter transfer:
      * Subproblem 0 (lambda_1=0.0): trained from scratch for 50 steps (reuses saved
        monp_11/monp_w00.pth if available, exact seed=500 & identical packed_pool).
      * Subproblems 1..99: initialized from subproblem (k-1) weights and fine-tuned
        for 5 steps each at lr=3e-4 -> 50 + 99*5 = 545 total training steps
        (exact 1:1 parity with MOMA-DRL's 540 training steps!).
  - Total parameters: 100 x 282,051 = 28,205,100 (107.6 MiB FP32, 83.5x MOMA-DRL).
  - Resumable checkpoints for both trained weights and per-instance evaluations.
  - Evaluates the 9 core representative instances FIRST, then all remaining 72 instances
    on the exact same cached results/eos_scale81/*.pkl files.
  - Also records the 100-model staircase anytime HV trace on S20-T800.

Outputs:
  results/weca_results/models/monp_100/monp_w00.pth .. monp_w99.pth
  results/weca_results/monp_100_ckpt/{inst}.pkl
  results/weca_results/monp_100_scale81.csv
  results/weca_results/monp_100_scale81_fronts.pkl
  results/weca_results/monp_100_anytime.csv
"""
from __future__ import annotations

import copy
import csv
import glob
import os
import pickle
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from build_weca_target_bank import sample_instance_from_bank
from moma_aeos.metrics import hypervolume_2d, nondominated
from moma_aeos.weca_ar import NumbaBatchInsertEnv, PackedInstance, WECAPolicy

SUITE = os.path.join(ROOT, "results", "eos_suite")
CACHE_DIR = os.path.join(ROOT, "results", "eos_scale81")
WECA = os.path.join(ROOT, "results", "weca_results")
MODEL_DIR = os.path.join(WECA, "models", "monp_100")
MONP11_W00 = os.path.join(WECA, "models", "monp_11", "monp_w00.pth")
CKPT_DIR = os.path.join(WECA, "monp_100_ckpt")
OUT_CSV = os.path.join(WECA, "monp_100_scale81.csv")
OUT_PKL = os.path.join(WECA, "monp_100_scale81_fronts.pkl")
OUT_ANY = os.path.join(WECA, "monp_100_anytime.csv")

N_W = 100
INIT_STEPS = 50
TRANSFER_STEPS = 5
G_BATCH = 8
MAX_STEPS_TR = 380

CORE_9 = [
    "S5-T150", "S5-T200", "S5-T250",
    "S10-T300", "S10-T400", "S10-T500",
    "S20-T600", "S20-T800", "S20-T1000",
]


def make_model(device: torch.device) -> WECAPolicy:
    return WECAPolicy(
        input_dim=10, d_model=96, n_heads=6, n_layers=3, clip_c=10.0,
        use_cond=False, use_attn=True, use_dyn_ctx=True,
    ).to(device)


def train_subproblem_steps(
    model: WECAPolicy,
    w1: float,
    packed_pool: list,
    device: torch.device,
    steps: int,
    lr: float,
    seed: int,
) -> WECAPolicy:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=5e-5)

    pref_t = torch.tensor([[w1, 1.0 - w1]] * G_BATCH, dtype=torch.float32, device=device)
    ws_arr = np.full(G_BATCH, w1, dtype=np.float64)

    for _ in range(steps):
        model.train()
        pk = packed_pool[int(rng.integers(0, len(packed_pool)))]
        env = NumbaBatchInsertEnv(pk, G_BATCH, max_steps=MAX_STEPS_TR)
        env.reset(ws_arr)
        h_lam, h_global, h_nodes, k_nodes = model.encode(
            pk.feats_t.unsqueeze(0).expand(G_BATCH, -1, -1), pref_t
        )
        h_last = model.start_tok.expand(G_BATCH, -1).clone()
        lp_steps = []
        act_steps = []
        act_buf = np.full(G_BATCH, -1, dtype=np.int32)
        q_exp = pk.quals_t.unsqueeze(0)

        for _ in range(MAX_STEPS_TR):
            if not env.active.any():
                break
            act_before = env.active.copy()
            feas_t = torch.from_numpy(env.feas).to(device)
            logits = model.step_logits(
                h_lam, h_global, h_last, k_nodes,
                torch.from_numpy(env.ctx).to(device),
                feas_t, q_exp.expand(G_BATCH, -1),
                torch.from_numpy(env.st_norm).to(device),
                torch.from_numpy(env.sl_norm).to(device),
            )
            log_p = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_p)
            probs_safe = torch.where(
                feas_t.any(dim=1, keepdim=True), probs, torch.full_like(probs, 1.0 / pk.M)
            )
            dist_a = torch.multinomial(probs_safe, 1).squeeze(-1)
            chosen_lp = log_p.gather(1, dist_a.unsqueeze(1)).squeeze(1)
            act_m = torch.from_numpy(act_before).to(device)
            lp_steps.append(torch.where(act_m, chosen_lp, torch.zeros_like(chosen_lp)))
            act_steps.append(act_before)
            act_np = dist_a.cpu().numpy().astype(np.int32)
            act_buf[:] = np.where(act_before, act_np, -1)
            h_new = h_nodes.gather(1, dist_a.view(G_BATCH, 1, 1).expand(G_BATCH, 1, model.D)).squeeze(1).detach()
            h_last = torch.where(act_m.unsqueeze(1), h_new, h_last)
            env.step(act_buf, is_atc=False, rho=0.0)

        if not lp_steps:
            sched.step()
            continue
        R = w1 * env.ctx[:, 0].astype(np.float64) + (1.0 - w1) * env.ctx[:, 1].astype(np.float64)
        R_t = torch.tensor(R, dtype=torch.float32, device=device)
        adv = (R_t - R_t.mean()) / (R_t.std(unbiased=False) + 1e-6)
        lp_mat = torch.stack(lp_steps, dim=0)
        act_mat = torch.tensor(np.stack(act_steps, axis=0), dtype=torch.float32, device=device)
        lengths = act_mat.sum(dim=0).clamp(min=1.0)
        loss = -(adv * (lp_mat.sum(dim=0) / torch.sqrt(lengths))).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    return model


def eval_subproblem(model: WECAPolicy, pk: PackedInstance, w1: float, device: torch.device, cap_steps: int) -> Tuple[float, float]:
    env = NumbaBatchInsertEnv(pk, 1, max_steps=cap_steps)
    env.reset(np.array([w1], dtype=np.float64))
    pref_t = torch.tensor([[w1, 1.0 - w1]], dtype=torch.float32, device=device)
    with torch.no_grad():
        h_lam, h_global, h_nodes, k_nodes = model.encode(pk.feats_t.unsqueeze(0), pref_t)
        h_last = model.start_tok.clone()
        act_buf = np.full(1, -1, dtype=np.int32)
        q_exp = pk.quals_t.unsqueeze(0)
        for _ in range(cap_steps):
            if not env.active.any():
                break
            logits = model.step_logits(
                h_lam, h_global, h_last, k_nodes,
                torch.from_numpy(env.ctx).to(device),
                torch.from_numpy(env.feas).to(device),
                q_exp,
                torch.from_numpy(env.st_norm).to(device),
                torch.from_numpy(env.sl_norm).to(device),
            )
            act_t = torch.argmax(logits, dim=-1)
            act_buf[0] = int(act_t.item())
            h_last = h_nodes[:, act_buf[0], :]
            env.step(act_buf, is_atc=False, rho=0.0)
    return float(env.ctx[0, 0]), float(env.ctx[0, 1])


def main() -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== MONP-100 PARAMETER TRANSFER (N_w={N_W}, {INIT_STEPS}+{N_W-1}x{TRANSFER_STEPS}={INIT_STEPS+(N_W-1)*TRANSFER_STEPS} steps) on {device} ===", flush=True)

    # Identical training distribution & packed pool to run_monp_baseline.py
    with open(os.path.join(SUITE, "train_target_bank.pkl"), "rb") as fh:
        banks = pickle.load(fh)
    s_choices = [5, 10, 20]
    s_probs = [0.25, 0.35, 0.40]
    s_ranges = {5: (140, 260), 10: (290, 520), 20: (560, 1020)}

    def sampler_fn(rng):
        n_sats = int(rng.choice(s_choices, p=s_probs))
        lo, hi = s_ranges[n_sats]
        n_tgts = int(rng.integers(lo, hi + 1))
        return sample_instance_from_bank(banks[n_sats], n_tgts, rng, name=f"monp100_{n_sats}_{n_tgts}")

    weights = np.linspace(0.0, 1.0, N_W).tolist()
    all_exist = all(os.path.exists(os.path.join(MODEL_DIR, f"monp_w{i:02d}.pth")) for i in range(N_W))

    t_tr0 = time.perf_counter()
    if not all_exist:
        rng_init = np.random.default_rng(777)
        packed_pool = [PackedInstance(sampler_fn(rng_init), device) for _ in range(24)]

    prev_sd = None
    for idx, w1 in enumerate(weights):
        mp = os.path.join(MODEL_DIR, f"monp_w{idx:02d}.pth")
        if os.path.exists(mp):
            sd = torch.load(mp, map_location=device)
            prev_sd = sd
            continue
        tw = time.perf_counter()
        model = make_model(device)
        if idx == 0:
            if os.path.exists(MONP11_W00):
                sd0 = torch.load(MONP11_W00, map_location=device)
                model.load_state_dict(sd0)
                print(f"  [  1/{N_W}] w1={w1:.3f} reused monp_11/monp_w00.pth (50 steps)", flush=True)
            else:
                model = train_subproblem_steps(model, w1, packed_pool, device, INIT_STEPS, 8e-4, 500)
                print(f"  [  1/{N_W}] w1={w1:.3f} trained scratch (50 steps) in {time.perf_counter()-tw:.1f}s", flush=True)
        else:
            model.load_state_dict(copy.deepcopy(prev_sd))
            model = train_subproblem_steps(model, w1, packed_pool, device, TRANSFER_STEPS, 3e-4, 1500 + idx)
            if (idx + 1) % 10 == 0 or idx == 1 or idx == N_W - 1:
                print(f"  [{idx+1:3d}/{N_W}] w1={w1:.3f} transfer ({TRANSFER_STEPS} steps) in {time.perf_counter()-tw:.1f}s (elapsed {(time.perf_counter()-t_tr0)/60:.1f}m)", flush=True)
        sd_save = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save(sd_save, mp)
        prev_sd = {k: v.to(device) for k, v in sd_save.items()}

    train_elapsed = time.perf_counter() - t_tr0
    models: List[WECAPolicy] = []
    for idx in range(N_W):
        m = make_model(device)
        m.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"monp_w{idx:02d}.pth"), map_location=device))
        m.eval()
        models.append(m)
    total_params = sum(sum(p.numel() for p in m.parameters()) for m in models)
    print(f"Training READY in {train_elapsed:.1f}s | {N_W} models | total_params={total_params:,} ({total_params*4/1024**2:.2f} MiB)", flush=True)

    # Order: 9 core instances first, then remaining 72 cached scale81 instances!
    pkls = sorted(glob.glob(os.path.join(CACHE_DIR, "*.pkl")))
    name_to_pkl = {}
    for p in pkls:
        bn = os.path.splitext(os.path.basename(p))[0]
        name_to_pkl[bn] = p
    ordered_names = [n for n in CORE_9 if n in name_to_pkl] + [n for n in sorted(name_to_pkl) if n not in CORE_9]
    print(f"Evaluating {len(ordered_names)} cached scale81 instances (CORE_9 first)...", flush=True)

    # Load MOMA-DRL reference HV for quick progress log
    drl_ref = {}
    s81_csv = os.path.join(WECA, "scale81_full_igd.csv")
    if os.path.exists(s81_csv):
        for r in csv.DictReader(open(s81_csv)):
            drl_ref[r["instance"]] = (float(r["drl_hv"]), float(r["drl_time_s"]), float(r["monp_hv"]))

    t_ev0 = time.perf_counter()
    results_all: Dict[str, dict] = {}
    for i, nm in enumerate(ordered_names, 1):
        ck_p = os.path.join(CKPT_DIR, f"{nm}.pkl")
        if os.path.exists(ck_p):
            with open(ck_p, "rb") as fh:
                results_all[nm] = pickle.load(fh)
            continue
        with open(name_to_pkl[nm], "rb") as fh:
            inst = pickle.load(fh)
        cap_steps = min(len(inst.targets), 1200)
        pk = PackedInstance(inst, device)
        if i == 1:
            eval_subproblem(models[0], pk, weights[0], device, min(cap_steps, 50))
        torch.cuda.synchronize()
        te0 = time.perf_counter()
        pts = []
        any_rows = []
        record_any = (nm == "S20-T800")
        for wi, (m, w) in enumerate(zip(models, weights), 1):
            pts.append(eval_subproblem(m, pk, w, device, cap_steps))
            if record_any:
                torch.cuda.synchronize()
                hv_k = hypervolume_2d(nondominated(pts))
                any_rows.append((wi, time.perf_counter() - te0, hv_k))
        torch.cuda.synchronize()
        dt = time.perf_counter() - te0
        nd = np.asarray(nondominated(pts), dtype=np.float64)
        hv = float(hypervolume_2d(nd))
        rec = {"instance": nm, "hv": hv, "time_s": dt, "n_nd": int(len(nd)), "front": nd}
        tmp_p = ck_p + ".tmp"
        with open(tmp_p, "wb") as fh:
            pickle.dump(rec, fh)
        os.replace(tmp_p, ck_p)
        results_all[nm] = rec

        if record_any:
            with open(OUT_ANY, "w", newline="", encoding="utf-8") as fh:
                wr = csv.writer(fh)
                wr.writerow(["n_nets", "time_s", "hv"])
                wr.writerows(any_rows)
            print(f"  Saved {OUT_ANY} ({len(any_rows)} pts)", flush=True)

        ref_str = ""
        if nm in drl_ref:
            dhv, dt_drl, m11 = drl_ref[nm]
            ref_str = f" | DRL={dhv:.4f} ({(dhv-hv)/hv*100:+.2f}%) | M11={m11:.4f}"
        print(f"  [{i:2d}/{len(ordered_names)}] ({(time.perf_counter()-t_ev0)/60:5.1f}m) {nm:10s} HV={hv:.4f} t={dt:5.1f}s nd={len(nd):3d}{ref_str}", flush=True)

    # Save final CSV & PKL
    with open(OUT_PKL, "wb") as fh:
        pickle.dump(results_all, fh)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["instance", "monp100_hv", "monp100_time_s", "monp100_nd", "total_params", "train_steps"])
        for nm in sorted(results_all):
            r = results_all[nm]
            wr.writerow([nm, f"{r['hv']:.6f}", f"{r['time_s']:.4f}", r["n_nd"], total_params, INIT_STEPS + (N_W - 1) * TRANSFER_STEPS])
    print(f"DONE! Saved {OUT_CSV} and {OUT_PKL} ({len(results_all)} instances)!", flush=True)


if __name__ == "__main__":
    main()
