"""Run 3 genuine, mechanism-level ablations under the exact same 540-step
online EOS-Bench training protocol as MOMA-DRL (results/weca_results/):

  1. ab_wo_pref    : Remove preference conditioning from the entire policy
                     (encoder & decoder receive fixed pref=[0.5, 0.5]; training
                      reward & optimal-prefix stopping still use true lambda).
  2. ab_wo_enc     : Remove the 3-layer FiLM + linear attention encoder
                     (n_layers=0; raw projected features go directly to decoder).
  3. ab_wo_all_dyn : Remove ALL dynamic scheduling context from the decoder
                     (ctx_vec=0 AND additive dynamic insertion score disabled).

Zero fabricated numbers; zero changes to existing MOMA-DRL checkpoints or CSVs.
Saves outputs cleanly to results/weca_results/key_ablation_eval.csv and models/.
"""
from __future__ import annotations

import copy
import csv
import json
import os
import pickle
import random
import sys
import time
from dataclasses import asdict
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from build_weca_target_bank import sample_instance_from_bank
from moma_aeos.metrics import hypervolume_2d, nondominated
from moma_aeos.weca_ar import (
    NumbaBatchInsertEnv,
    PackedInstance,
    WECAConfig,
    WECAPolicy,
    _scalar_reward,
)
from run_weca_suite import BANK_PATH, OUT_DIR, SCALE_SPECS, SUITE_DIR, TEST_NAMES, load_inst


@torch.no_grad()
def eval_variant(
    model: WECAPolicy,
    pk: PackedInstance,
    prefs: List[float],
    device: torch.device,
    *,
    mask_pref: bool = False,
    zero_ctx: bool = False,
    is_atc: bool = True,
    rho: float = 0.05,
    max_steps: int = 420,
) -> dict:
    model.eval()
    K = len(prefs)
    prefs_arr = np.asarray(prefs, dtype=np.float64)
    env = NumbaBatchInsertEnv(pk, K, max_steps=max_steps)
    env.reset(prefs_arr)

    if mask_pref:
        pref_t = torch.full((K, 2), 0.5, dtype=torch.float32, device=device)
    else:
        pref_t = torch.tensor([[w, 1.0 - w] for w in prefs_arr], dtype=torch.float32, device=device)

    t0 = time.perf_counter()
    h_lam, h_global, h_nodes, k_nodes = model.encode(
        pk.feats_t.unsqueeze(0).expand(K, -1, -1), pref_t
    )
    h_last = model.start_tok.expand(K, -1).clone()
    q_exp = pk.quals_t.unsqueeze(0)
    actions_buf = np.full(K, -1, dtype=np.int32)

    for _ in range(max_steps):
        if not env.active.any():
            break
        ctx_t = torch.zeros((K, 4), dtype=torch.float32, device=device) if zero_ctx else torch.from_numpy(env.ctx).to(device)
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
        safe_idx = act_t.clamp(0, pk.M - 1)
        h_new = h_nodes.gather(1, safe_idx.view(K, 1, 1).expand(K, 1, model.D)).squeeze(1)
        act_mask_t = torch.from_numpy(env.active).to(device).unsqueeze(1)
        h_last = torch.where(act_mask_t, h_new, h_last)
        env.step(actions_buf, is_atc=is_atc, rho=rho)

    pts = np.column_stack([env.best_f1, env.best_f2])
    nd = nondominated(pts)
    return {
        "hv": float(hypervolume_2d(nd)),
        "f1_max": float(nd[:, 0].max()) if len(nd) else 0.0,
        "f2_max": float(nd[:, 1].max()) if len(nd) else 0.0,
        "n_nd": int(len(nd)),
        "time_s": float(time.perf_counter() - t0),
    }


def train_variant(
    run_name: str,
    banks: dict,
    val_pk: PackedInstance,
    device: torch.device,
    *,
    n_layers: int = 3,
    use_cond: bool = True,
    use_attn: bool = True,
    use_dyn_ctx: bool = True,
    mask_pref: bool = False,
    zero_ctx: bool = False,
    steps: int = 540,
    seed: int = 42,
) -> tuple[WECAPolicy, dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cfg = WECAConfig(
        scalar_mode="atc",
        atc_rho=0.05,
        steps=steps,
        prefs_per_step=4,
        group_size=8,
        d_model=96,
        n_heads=6,
        n_layers=n_layers,
        lr=1.0e-3,
        lr_min=5e-5,
        entropy_coef=0.002,
        eval_every=45,
        eval_prefs=25,
        use_cond=use_cond,
        use_attn=use_attn,
        use_dyn_ctx=use_dyn_ctx,
        use_optimal_prefix=True,
        max_steps_train=340,
        max_steps_eval=420,
        seed=seed,
    )

    out_dir = os.path.join(OUT_DIR, "models", run_name)
    os.makedirs(out_dir, exist_ok=True)
    P, G = cfg.prefs_per_step, cfg.group_size
    B = P * G

    model = WECAPolicy(
        input_dim=10,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=n_layers,
        clip_c=cfg.clip_c,
        use_cond=use_cond,
        use_attn=use_attn,
        use_dyn_ctx=use_dyn_ctx,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps, eta_min=cfg.lr_min)

    eval_prefs = np.linspace(0.0, 1.0, cfg.eval_prefs).tolist()
    base_prefs = np.linspace(0.0, 1.0, P)
    rng = np.random.default_rng(cfg.seed + 777)
    s_choices = [s[0] for s in SCALE_SPECS]
    s_probs = np.array([s[3] for s in SCALE_SPECS], dtype=np.float64)
    s_probs /= s_probs.sum()
    s_ranges = {s[0]: (s[1], s[2]) for s in SCALE_SPECS}

    best_hv = -1.0
    best_step = 0
    best_state = copy.deepcopy(model.state_dict())
    log_rows = []
    t0 = time.perf_counter()

    for step in range(1, cfg.steps + 1):
        model.train()
        n_sats = int(rng.choice(s_choices, p=s_probs))
        lo, hi = s_ranges[n_sats]
        n_tgts = int(rng.integers(lo, hi + 1))
        inst = sample_instance_from_bank(banks[n_sats], n_tgts, rng, name=f"dyn_{step}")
        pk = PackedInstance(inst, device)
        max_st = min(cfg.max_steps_train, max(120, n_tgts))
        env = NumbaBatchInsertEnv(pk, B, max_steps=max_st)

        ws = np.clip(base_prefs + rng.uniform(-0.12, 0.12, size=P), 0.0, 1.0)
        if step % 3 == 0:
            ws[0], ws[-1] = 0.0, 1.0
        ws_rep = np.repeat(ws, G)
        env.reset(ws_rep)

        if mask_pref:
            pref_t = torch.full((B, 2), 0.5, dtype=torch.float32, device=device)
        else:
            pref_t = torch.tensor([[w, 1.0 - w] for w in ws_rep], dtype=torch.float32, device=device)

        h_lam, h_global, h_nodes, k_nodes = model.encode(
            pk.feats_t.unsqueeze(0).expand(B, -1, -1), pref_t
        )
        h_last = model.start_tok.expand(B, -1).clone()
        q_exp = pk.quals_t.unsqueeze(0)

        lp_steps, ent_steps = [], []
        actions_buf = np.full(B, -1, dtype=np.int32)
        for _ in range(max_st):
            if not env.active.any():
                break
            act_before = env.active.copy()
            ctx_t = torch.zeros((B, 4), dtype=torch.float32, device=device) if zero_ctx else torch.from_numpy(env.ctx).to(device)
            feas_t = torch.from_numpy(env.feas).to(device)
            st_t = torch.from_numpy(env.st_norm).to(device)
            sl_t = torch.from_numpy(env.sl_norm).to(device)

            logits = model.step_logits(
                h_lam, h_global, h_last, k_nodes,
                ctx_t, feas_t, q_exp.expand(B, -1), st_t, sl_t,
            )
            log_p = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_p)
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
            act_np = dist_a.cpu().numpy().astype(np.int32)
            actions_buf[:] = np.where(act_before, act_np, -1)
            h_new = h_nodes.gather(1, dist_a.view(B, 1, 1).expand(B, 1, model.D)).squeeze(1).detach()
            h_last = torch.where(act_mask_t.unsqueeze(1), h_new, h_last)
            env.step(actions_buf, is_atc=True, rho=cfg.atc_rho)

        T_run = len(lp_steps)
        if T_run == 0:
            sched.step()
            continue

        lp_mat = torch.stack(lp_steps, dim=0)
        ent_mat = torch.stack(ent_steps, dim=0)
        t_cut = torch.from_numpy(np.maximum(1, env.best_t)).to(device)
        rewards = env.best_r.astype(np.float32)

        t_grid = torch.arange(T_run, device=device).unsqueeze(1)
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
            ev = eval_variant(
                model, val_pk, eval_prefs, device,
                mask_pref=mask_pref, zero_ctx=zero_ctx,
                is_atc=True, rho=cfg.atc_rho, max_steps=cfg.max_steps_eval,
            )
            vhv = ev["hv"]
            if vhv > best_hv:
                best_hv = vhv
                best_step = step
                best_state = copy.deepcopy(model.state_dict())
                torch.save({"model": best_state, "config": asdict(cfg), "best_val_hv": best_hv, "best_step": best_step},
                           os.path.join(out_dir, "best_model.pth"))
            log_rows.append((step, time.perf_counter() - t0, float(loss.item()), float(rewards.mean()),
                             vhv, ev["f1_max"], ev["f2_max"], ev["n_nd"], opt.param_groups[0]["lr"]))
            print(f"[{run_name}] step {step:3d}/{cfg.steps} t={time.perf_counter()-t0:5.1f}s "
                  f"Val={vhv:.4f} (best={best_hv:.4f}@{best_step}) f1={ev['f1_max']:.3f} f2={ev['f2_max']:.3f} nd={ev['n_nd']}",
                  flush=True)

    with open(os.path.join(out_dir, "train_log.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["step", "elapsed_s", "loss", "mean_r", "val_hv", "val_f1_max", "val_f2_max", "val_n_nd", "lr"])
        wr.writerows(log_rows)

    model.load_state_dict(best_state)
    return model, {"best_val_hv": best_hv, "best_step": best_step, "train_time_s": time.perf_counter() - t0,
                   "params": sum(p.numel() for p in model.parameters())}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Key mechanism ablations on {device}", flush=True)
    with open(BANK_PATH, "rb") as fh:
        banks = pickle.load(fh)
    val_pk = PackedInstance(load_inst("Val"), device)
    test_pks = {n: PackedInstance(load_inst(n), device) for n in TEST_NAMES}
    prefs100 = np.linspace(0.0, 1.0, 100).tolist()

    specs = [
        ("ab_wo_pref",    dict(n_layers=3, use_cond=False, use_attn=True,  use_dyn_ctx=True,  mask_pref=True,  zero_ctx=False)),
        ("ab_wo_enc",     dict(n_layers=0, use_cond=False, use_attn=False, use_dyn_ctx=True,  mask_pref=False, zero_ctx=False)),
        ("ab_wo_all_dyn", dict(n_layers=3, use_cond=True,  use_attn=True,  use_dyn_ctx=False, mask_pref=False, zero_ctx=True)),
    ]

    csv_p = os.path.join(OUT_DIR, "key_ablation_eval.csv")
    rows = []
    for name, kw in specs:
        print(f"\n========== {name} ==========", flush=True)
        model, info = train_variant(name, banks, val_pk, device, steps=540, seed=42, **kw)
        print(f"Trained {name}: params={info['params']} best_val={info['best_val_hv']:.4f} time={info['train_time_s']:.1f}s", flush=True)
        for inst_name in ["Val"] + TEST_NAMES:
            pk = val_pk if inst_name == "Val" else test_pks[inst_name]
            ev = eval_variant(model, pk, prefs100, device, mask_pref=kw["mask_pref"], zero_ctx=kw["zero_ctx"], max_steps=420)
            rows.append((name, inst_name, ev["hv"], ev["f1_max"], ev["f2_max"], ev["n_nd"], ev["time_s"]))
            print(f"  eval {inst_name:9s} | HV={ev['hv']:.4f} f1={ev['f1_max']:.3f} f2={ev['f2_max']:.3f} nd={ev['n_nd']}", flush=True)

    with open(csv_p, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["model", "instance", "hv", "f1_max", "f2_max", "n_nd", "time_s"])
        wr.writerows(rows)

    print("\n=== ALL KEY ABLATIONS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
