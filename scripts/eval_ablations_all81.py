"""Evaluate ALL 4 controlled ablation variants across ALL 81 eos_scale81 instances
(K=100, N_s=1 greedy, exact saved config dicts, del pk + empty_cache per instance)!
Produces:
  - results/weca_results/ablation_all81.csv
  - results/weca_results/ablation_all81_summary.json
"""
import json, os, pickle, sys, time
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from moma_aeos.metrics import hypervolume_2d, nondominated
from moma_aeos.weca_ar import NumbaBatchInsertEnv, PackedInstance, WECAPolicy

WECA = os.path.join(ROOT, "results", "weca_results")
CACHE = os.path.join(ROOT, "results", "eos_scale81")
MDIR = os.path.join(WECA, "models")

VARIANTS = [
    ("MOMA-DRL",             "weca_atc_s42", True),
    ("w/o ATC",              "weca_lin_s42", False),
    ("w/o Best-So-Far Reward", "ab_wo_prefix", True),
    ("w/o Pref.-Mod. Attn.", "ab_wo_pref",   True),
]

device = torch.device("cuda")
d3 = pd.read_csv(os.path.join(WECA, "scale81_v2_ns16_vs_300g.csv"))
names = d3["instance"].tolist()
sat_map = dict(zip(d3["instance"], d3["n_sats"]))
ws = np.linspace(0.0, 1.0, 100)
pt = torch.tensor([[w, 1.0 - w] for w in ws], dtype=torch.float32, device=device)

def load_model(folder: str):
    ck = torch.load(os.path.join(MDIR, folder, "best_model.pth"), map_location=device)
    cfg = ck.get("config", {})
    model = WECAPolicy(
        input_dim=int(cfg.get("input_dim", 10)),
        d_model=int(cfg.get("d_model", 96)),
        n_heads=int(cfg.get("n_heads", 6)),
        n_layers=int(cfg.get("n_layers", 3)),
        clip_c=float(cfg.get("clip_c", 10.0)),
        use_cond=bool(cfg.get("use_cond", True)),
        use_attn=bool(cfg.get("use_attn", True)),
        use_dyn_ctx=bool(cfg.get("use_dyn_ctx", True)),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg

def eval_one(model, pk, cap, is_atc: bool, use_prefix: bool, mask_pref: bool = False):
    K = 100
    env = NumbaBatchInsertEnv(pk, K, max_steps=cap)
    env.reset(ws.astype(np.float64))
    act_buf = np.full(K, -1, dtype=np.int32)
    best_r = np.full(K, -1e18, dtype=np.float64)
    best_f1 = np.zeros(K, dtype=np.float64)
    best_f2 = np.zeros(K, dtype=np.float64)
    rho = 0.05 if is_atc else 0.0
    pt_in = torch.full((K, 2), 0.5, dtype=torch.float32, device=device) if mask_pref else pt
    with torch.no_grad():
        hl, hg, hn, kn = model.encode(pk.feats_t.unsqueeze(0).expand(K, -1, -1), pt_in)
        h_last = model.start_tok.expand(K, -1).clone()
        q_exp = pk.quals_t.unsqueeze(0).expand(K, -1)
        for _ in range(cap):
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
            env.step(act_buf, is_atc=is_atc, rho=rho)
            f1 = env.ctx[:, 0].astype(np.float64)
            f2 = env.ctx[:, 1].astype(np.float64)
            if use_prefix:
                if is_atc:
                    d1 = ws * (1.0 - f1); d2 = (1.0 - ws) * (1.0 - f2)
                    r = -np.maximum(d1, d2) - rho * (d1 + d2)
                else:
                    r = ws * f1 + (1.0 - ws) * f2
                imp = ab & (r > best_r)
                best_r = np.where(imp, r, best_r)
                best_f1 = np.where(imp, f1, best_f1)
                best_f2 = np.where(imp, f2, best_f2)
            else:
                # Terminal reward variant: evaluate final schedule!
                best_f1 = np.where(ab, f1, best_f1)
                best_f2 = np.where(ab, f2, best_f2)
    nd = np.asarray(nondominated(list(zip(best_f1.tolist(), best_f2.tolist()))), dtype=np.float64)
    return float(hypervolume_2d(nd)), float(nd[:, 0].max()), float(nd[:, 1].max())

# Preload instances into CPU once to save pickle I/O
t0 = time.perf_counter()
insts = {nm: pickle.load(open(os.path.join(CACHE, f"{nm}.pkl"), "rb")) for nm in names}
rows = []
for vlabel, folder, is_atc in VARIANTS:
    use_prefix = (folder != "ab_wo_prefix")
    mask_pref = (folder == "ab_wo_pref")
    model, cfg = load_model(folder)
    print(f"=== Evaluating {vlabel} ({folder}, is_atc={is_atc}, prefix={use_prefix}, mask_pref={mask_pref}, cfg_cond={cfg.get('use_cond')}, cfg_attn={cfg.get('use_attn')}) ===", flush=True)
    tv = time.perf_counter()
    for i, nm in enumerate(names):
        inst = insts[nm]
        cap = min(len(inst.targets), 1200)
        pk = PackedInstance(inst, device)
        if i == 0:
            eval_one(model, pk, 20, is_atc, use_prefix, mask_pref)
        hv, f1m, f2m = eval_one(model, pk, cap, is_atc, use_prefix, mask_pref)
        rows.append({
            "variant": vlabel, "folder": folder, "instance": nm,
            "n_sats": int(sat_map[nm]), "hv": hv, "f1_max": f1m, "f2_max": f2m,
        })
        del pk
        torch.cuda.empty_cache()
    sub = [r["hv"] for r in rows if r["variant"] == vlabel]
    print(f"  DONE {vlabel}: meanHV={np.mean(sub):.4f} in {time.perf_counter()-tv:.1f}s", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(WECA, "ablation_all81.csv"), index=False)

summary = {}
base_mean = float(df[df.variant == "MOMA-DRL"]["hv"].mean())
print("\n=== ALL-81 ABLATION SUMMARY ===")
for vlabel, _, _ in VARIANTS:
    s = df[df.variant == vlabel]
    sm = float(s[s.n_sats <= 10]["hv"].mean())
    md = float(s[(s.n_sats >= 15) & (s.n_sats <= 25)]["hv"].mean())
    lg = float(s[s.n_sats >= 30]["hv"].mean())
    mn = float(s["hv"].mean())
    f1 = float(s["f1_max"].mean())
    f2 = float(s["f2_max"].mean())
    dlt = (mn - base_mean) / base_mean * 100.0
    summary[vlabel] = {"Small HV": sm, "Medium HV": md, "Large HV": lg, "Mean HV": mn, "delta_pct": dlt, "f1_max": f1, "f2_max": f2}
    print(f"  {vlabel:24s}: Small={sm:.4f}  Med={md:.4f}  Large={lg:.4f}  Mean={mn:.4f}  ({dlt:+.2f}%) | f1={f1:.4f} f2={f2:.4f}")
json.dump(summary, open(os.path.join(WECA, "ablation_all81_summary.json"), "w"), indent=2)
print(f"Total elapsed: {(time.perf_counter()-t0)/60:.2f} min")
